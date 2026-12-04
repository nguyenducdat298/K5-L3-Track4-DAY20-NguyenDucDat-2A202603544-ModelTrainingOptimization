# Nguyễn Đức Đạt (2A202603544) · Lab N20

## 1. Bài toán và dữ liệu

- **Bài toán:** phát hiện vật thể 20 lớp PASCAL VOC. Backbone là MoonViT của `nvidia/LocateAnything-3B` (Hugging Face, dùng theo license trên model card), **đóng băng**. Feature 448×448 được trích một lần rồi lưu cache (`voc_feats_la_448.pt`). Phần train là một **head kiểu DETR tự viết** (`LocateAnythingVisionHead`): 100 query, decoder 3 lớp, ghép Hungarian, loss focal + L1 + GIoU. Code nằm trong [src/build_kaggle_n20.py](src/build_kaggle_n20.py) và [src/build_kaggle_n20_final.py](src/build_kaggle_n20_final.py).
- **Dữ liệu:** PASCAL VOC 2007 (Kaggle `zaraks/pascal-voc-2007`; ảnh Flickr, chỉ dùng cho nghiên cứu theo điều khoản của VOC). Bỏ object `difficult`.
  - **train 1000 ảnh, val 200 ảnh (458 object):** 1300 file annotation đầu tiên của `VOCtrainval` theo thứ tự tên; 1000 file đầu làm train, 200 file sau làm val.
  - **test 500 ảnh (1183 object):** 500 file đầu của `VOCtest`, một tập tách hẳn mà VOC phát hành riêng.
  - VOC2007 là ảnh tĩnh độc lập, không có khung hình video hay chuỗi chụp liên tiếp, nên chia theo tên file không làm rò rỉ. Test chỉ được trích feature một lần và đo đúng **một lần**.
- **Metric:** không dùng mAP (head không xuất danh sách xếp hạng chuẩn COCO). Mỗi dự đoán có confidence ≥ ngưỡng được ghép với ground truth cùng lớp, IoU ≥ 0.5.
  - **Metric chính:** `f1_50`, F1 ở IoU 0.5, ngưỡng mặc định 0.35.
  - **Metric phụ:** `recall`. Kèm thêm precision và IoU trung bình của các TP.
- **Người dùng:** hệ thống gắn thẻ hoặc tìm kiếm ảnh, ví dụ "tìm ảnh có người, xe đạp". Ở đây **bỏ sót đắt hơn báo nhầm**, vì ảnh bị bỏ sót sẽ không bao giờ hiện trong kết quả tìm, còn báo nhầm thì người dùng chỉ cần lướt qua. Vì vậy recall phải được theo dõi song song với F1.

## 2. Baseline

`base_s0` / `base_s1`:
- head như trên, **400 epoch**, batch 32, dropout 0.1, ảnh 448;
- optimizer **AdamW, lr0 = 5e-4 đặt tay** (không có chế độ auto), weight_decay 1e-4, cosine giảm về 1e-5;
- LR thật trong log: epoch 1 là 0.000500, epoch 200 khoảng 0.00026, epoch 400 là 0.000010 (cột `lr` trong `results.csv`);
- giữ checkpoint có val F1 cao nhất, đo mỗi 20 epoch;
- chạy trên Kaggle **Tesla T4**, khoảng **36 phút/run** (feature đã cache; lần trích feature đầu tốn thêm khoảng 6 phút).

| Run | val F1@0.5 | Precision | Recall | IoU TP | Phút |
|---|---:|---:|---:|---:|---:|
| base_s0 | 0.3339 | 0.2737 | 0.4279 | 0.708 | 36.5 |
| base_s1 | 0.2873 | 0.2272 | 0.3908 | 0.716 | 35.2 |

Chỉ riêng việc đổi seed đã làm F1 lệch **0.047**. Con số này là thước đo độ ồn cho mọi so sánh bên dưới.

Lệnh chạy lại: `kaggle kernels push -p kaggle_n20` (base_s0) và `python src/build_kaggle_n20_final.py ep800 && kaggle kernels push -p kaggle_final/base1` (base_s1).

## 3. Chẩn đoán

![Đường cong train/val của mọi run](figures/n20_curves.png)

- **Chưa hội tụ, không overfit.** Loss train của base_s0 vẫn giảm ở cuối (0.85 → 0.76 trong 80 epoch cuối). Val F1 tăng gần như đơn điệu, đạt đỉnh **ở đúng epoch cuối** (0.334 ở epoch 400). Không có giai đoạn val đi xuống trong khi train đi lên. LR cosine đã về 1e-5 trong khi model vẫn đang học, tức **lịch LR kết thúc quá sớm so với lượng học còn cần**.
- **Lỗi chủ yếu là báo nhầm, không phải khoanh hộp sai.** Với các box đúng, IoU trung bình khoảng 0.71, nên định vị khá tốt. Nhưng precision chỉ 0.27 (520 FP so với 196 TP ở base_s0).
- **Phân tích lỗi trên val** (`runs/ep800_s0/val_errors.json`, ngưỡng 0.4, 268 FP):
  - **160 FP là hộp trùng**: cùng lớp, IoU ≥ 0.5 với một GT đã được khớp;
  - 94 FP định vị sai (IoU 0.1–0.5);
  - 13 FP rơi vào nền;
  - chỉ 1 FP sai lớp.
  - Recall theo kích thước: vật nhỏ (< 2% diện tích ảnh) chỉ **4.8%** (4/83), vật lớn 38.7%.
  - Lớp yếu nhất: `bottle` 2/21, `bird` 2/18, `sofa` 2/12. `tvmonitor` có 26 FP chỉ để đổi lấy 4 TP.

![3 ảnh val có nhiều lỗi nhất (xanh: GT, đỏ: dự đoán của ep800_s0 ở ngưỡng 0.4)](figures/val_errors.jpg)

Ba ảnh trên (VOC2007 val, 002311 / 002156 / 002069):
- **Ảnh 1:** chồng hộp `person` ở đám đông phía sau, và bỏ sót người nhỏ.
- **Ảnh 2:** khoảng 6 hộp `diningtable`/`chair` trùng nhau trên cùng một bàn.
- **Ảnh 3:** các đôi `person`/`bicycle` đứng sát nhau, hộp xe đạp bị lệch và trùng.

**Giả thuyết kiểm được:**

- **H1 (chưa hội tụ):** train lâu gấp đôi với cùng LR đỉnh (800 epoch) sẽ tăng val F1, chủ yếu nhờ precision (loss phân loại giảm thêm).
- **H2 (regularization):** nếu có overfit ẩn, weight decay mạnh hơn (1e-2) sẽ giúp. Nếu chẩn đoán "chưa hội tụ" đúng, L2 mạnh sẽ **làm hại**, vì nó kéo trọng số về 0 trong khi model còn thiếu sức học.
- **H3 (optimizer):** Muon (trực giao hoá cập nhật bằng Newton–Schulz, không có trong menu, đọc từ blog/paper của Keller Jordan 2024) giúp head hội tụ nhanh hơn AdamW trong cùng 400 epoch.

## 4. Thí nghiệm

Metric chính là **val F1@0.5** (ngưỡng 0.35), metric phụ là **val recall**. Mỗi run ở seed 0 chỉ đổi đúng một yếu tố so với `base_s0`.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Metric chính trên val | Metric phụ trên val | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.3339 | 0.4279 | 36.5 | mốc so sánh |
| base_s1 | seed 1 | độ ồn giữa các seed | 0.2873 | 0.3908 | 35.2 | đổi seed lệch 0.047 |
| muon_s0 | optimizer Muon (lr 0.01 cho ma trận 2D) + AdamW phụ | H3 | 0.0621 | 0.1004 | 42.7 | **thất bại rõ** |
| l2_s0 | weight_decay 1e-4 → **1e-2** | H2 | 0.2755 | 0.3799 | 34.5 | **xấu hơn** (−0.058) |
| ep800_s0 | epochs 400 → **800** (cosine kéo dài theo) | H1 | 0.3386 | 0.3777 | 73.4 | gần như hoà ở seed 0 |
| ep800_s1 | ep800, seed 1 | H1, cặp thứ hai | 0.4150 | 0.4585 | 68.4 | tốt hơn base_s1 +0.128 |

![F1 và recall trên val theo run](runs/val_bars.png)

**Vì sao từng kỹ thuật có hoặc không có tác dụng:**

- **Muon:** loss bị kẹt ở khoảng 3.5 suốt 200 epoch đầu (AdamW xuống dưới 1.4), và val F1 không bao giờ vượt 0.06. Muon được áp lên mọi ma trận 2D, kể cả `visual_proj` 4608→256, ma trận QKV gộp của attention và lớp ra 4 chiều của box head. Theo hướng dẫn của tác giả, các lớp này nên để AdamW xử lý. Ngoài ra lr 0.01 không được dò lại. Kết luận đúng mức: **"Muon với cấu hình này thất bại"**, không phải "Muon kém hơn AdamW". Muốn kết luận về Muon cần dò lr và chỉ áp cho ma trận ẩn.
- **L2 mạnh (yêu cầu thêm trong buổi lab):** F1 giảm 0.058 ở seed 0, cả precision (0.216) lẫn recall (0.380) đều thấp hơn, và loss cuối cao hơn (0.845 so với 0.760). Kết quả khớp với chẩn đoán: model đang thiếu sức học chứ không overfit, nên regularization mạnh làm hại. Chỉ có một seed nên đây là **hướng** chứ chưa phải bằng chứng. Nhưng độ giảm lớn hơn và cùng chiều với điều chẩn đoán dự đoán.
- **ep800:** xem mục 5.

**Chi phí:** khoảng 291 phút T4 cho 6 run, cộng khoảng 6 phút trích feature train/val và khoảng 11 phút trích feature test.

**Thí nghiệm phụ, không đưa vào bảng:** kernel `ep8000_s0` nạp checkpoint base_s0 rồi train tiếp với lr gần như hằng 2e-4. Run này đổi nhiều thứ cùng lúc và bị huỷ ở epoch 1800 nên không có `eval_val.json`. Log dở dang nằm ở [notes/ep8000_resume_partial.log](notes/ep8000_resume_partial.log): val F1 lên **0.5254** sau +800 epoch. Đây là dấu hiệu mạnh rằng head còn rất xa mới hội tụ, và LR 5e-4 có thể đang quá cao. Dùng làm giả thuyết cho bước tiếp, **không** dùng để chọn cấu hình.

## 5. So sánh công bằng

Cấu hình chốt được chọn **chỉ theo val seed 0**, trong ba kỹ thuật:
- ep800: 0.3386;
- l2: 0.2755;
- muon: 0.0621.

Sau đó chạy thêm seed 1 cho ep800 để ghép cặp với base_s1.

Baseline: base
Cấu hình chốt: ep800

```text
$ python tools/compare.py --a "runs/base_s*" --b "runs/ep800_s*" --metric f1_50
metric: f1_50 (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.3339  B 0.3386  B-A +0.0047
  seed 1:  A 0.2873  B 0.4150  B-A +0.1277
mean B-A +0.0662   [min, max] of 2 paired differences [+0.0047, +0.1277] (too few seeds for a CI)   sign-flip p = 0.500 (smallest possible with n=2: 0.500)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

$ python tools/compare.py --a "runs/base_s*" --b "runs/ep800_s*" --metric recall
metric: recall (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.4279  B 0.3777  B-A -0.0502
  seed 1:  A 0.3908  B 0.4585  B-A +0.0677
mean B-A +0.0088   [min, max] of 2 paired differences [-0.0502, +0.0677] (too few seeds for a CI)   sign-flip p = 1.000 (smallest possible with n=2: 0.500)
verdict: not enough evidence either way: the interval crosses 0 (this is NOT 'the same')

$ python tools/compare.py --a "runs/base_s*" --b "runs/ep800_s*" --metric precision
  seed 0: B-A +0.0330   seed 1: B-A +0.1519   mean +0.0924  [min, max] [+0.0330, +0.1519]
```

**Đọc đúng mức:**

- **F1:** cả hai cặp đều dương, khoảng [+0.005, +0.128] không cắt 0. Nhưng với 2 seed, p nhỏ nhất có thể là 0.5. Hai hiệu lại chênh nhau rất xa: một cặp gần như 0, một cặp lớn hơn cả độ ồn giữa seed (0.047). Kết luận: **ep800 cho thấy hướng tốt hơn baseline, chưa chứng minh được**, và độ lớn thật của lợi ích chưa biết.
- **Precision:** tăng ở cả hai cặp (+0.033, +0.152). Khớp với H1: train lâu hơn chủ yếu làm giảm báo nhầm.
- **Recall (metric phụ, quan trọng với người dùng ở mục 1):** khoảng [−0.050, +0.068] **cắt 0**, tức **chưa đủ bằng chứng** theo chiều nào. Không được nói "recall như nhau". Ở seed 0, ep800 thực sự đổi recall lấy precision. Vì người dùng sợ bỏ sót, đây là điểm cần theo dõi, và là lý do chọn ngưỡng ở mục 6 rồi so với ngưỡng thấp hơn.

File: `runs/compare_base_vs_ep800_val_{f1_50,recall,precision}.json`.

## 6. Ngưỡng

![P/R/F1 theo ngưỡng trên val của ep800_s0](figures/threshold.png)

Quy tắc: **chọn ngưỡng có F1 lớn nhất trên val**, quét 0.05–0.95, bước 0.05, trên run chốt `ep800_s0`. Kết quả lưu trong `runs/ep800_s0/threshold.json` (`chosen.conf = 0.4`).

| Ngưỡng (val, ep800_s0) | Precision | Recall | F1 |
|---|---:|---:|---:|
| **0.40 (chọn)** | 0.357 | 0.325 | **0.341** |
| 0.35 (ngưỡng dùng khi train) | 0.307 | 0.378 | 0.339 |
| 0.25 (mặc định thư viện) | 0.235 | 0.507 | 0.321 |

Đường F1 khá phẳng trong vùng 0.25–0.45 (0.32–0.34). Ngưỡng 0.4 thắng F1 nhưng chỉ còn recall 0.33.

Với người dùng "tìm ảnh" ở mục 1, nơi bỏ sót đắt hơn, tôi khuyên dùng **ngưỡng 0.25**: recall 0.51, đổi lại F1 chỉ thấp hơn khoảng 0.02. Nhưng ngưỡng đã **chốt trước khi đo test** là 0.4 (theo quy tắc F1), nên test bên dưới dùng 0.4. Việc đổi sang 0.25 là quyết định sản phẩm, không dùng test để chọn.

## 7. Test (một lần)

Model chốt: `ep800_s0` (checkpoint có val F1 cao nhất), ngưỡng 0.4 chọn trên val. Đo trên 500 ảnh VOC2007 test (1183 object), **1 lần** theo `runs/TEST_LOG.txt` (giờ UTC của máy Kaggle). Kết quả trong `runs/ep800_s0/eval_test.json`.

| | Precision | Recall | F1@0.5 | IoU TP |
|---|---:|---:|---:|---:|
| val (200 ảnh, ngưỡng 0.4) | 0.357 | 0.325 | 0.341 | 0.715 |
| **test (500 ảnh, ngưỡng 0.4)** | **0.310** | **0.297** | **0.303** | 0.722 |

Test thấp hơn val khoảng 0.04 F1, nằm trong mức dao động giữa các seed (0.047). Điều này là dự kiến vì hai lý do:
1. Val đã bị "dùng" nhiều lần: chọn checkpoint theo epoch, chọn kỹ thuật, chọn ngưỡng. Số trên val vì thế lạc quan.
2. Test có mật độ vật trên ảnh cao hơn (2.4 so với 2.3 object/ảnh), mà model yếu ở vật nhỏ và vùng đông người.

Chất lượng định vị không đổi (IoU 0.72), nên phần tụt nằm ở phân loại và lọc trùng, khớp với chẩn đoán.

## 8. Hạn chế và bước tiếp

**Hạn chế:**
- Chỉ 2 seed ghép cặp cho baseline và ep800. Các kỹ thuật muon và l2 chỉ có seed 0. Độ ồn giữa seed (0.047) cùng cỡ với hầu hết các hiệu, nên mọi kết luận đều là "hướng".
- Val chỉ 200 ảnh / 458 object, và đã dùng để chọn checkpoint, kỹ thuật lẫn ngưỡng.
- ep800 tốn gấp đôi GPU. So với baseline, đó là so sánh "nhiều tính toán hơn", không phải "cùng ngân sách".
- Metric F1@0.5 tại một ngưỡng chứ không phải mAP. Chưa có NMS.

**Nếu có thêm 20 giờ GPU:**
1. Thêm **NMS theo lớp** (IoU 0.5) lúc suy luận. Việc này gần như miễn phí, nhắm thẳng vào 160/268 FP là hộp trùng (mục 3), và không cần train lại.
2. Kiểm tra giả thuyết từ log ep8000: dò lr0 ∈ {1e-4, 2e-4, 5e-4} × {cosine, WSD}, 1 seed, 400 epoch (sàng lọc). Sau đó xác nhận người thắng với 3 seed ghép cặp.
3. Chạy 3–5 seed cho base và ep800 để có CI bootstrap.

**Nếu có thêm 500 ảnh có nhãn:** ưu tiên ảnh có vật nhỏ (bottle, bird, chair) và đám đông. Recall vật nhỏ hiện chỉ 4.8%, và ảnh 448 với lưới 16×16 token sau merge là quá thô cho vật nhỏ. Thử song song feature độ phân giải cao hơn.

## 9. Cách chạy lại

Môi trường: Kaggle Notebook, GPU **Tesla T4**, `transformers==4.57.1`, PyTorch của image Kaggle, dataset `zaraks/pascal-voc-2007`. Máy local chỉ dùng để sinh notebook, vẽ hình và so sánh (Python 3, numpy, matplotlib). Mọi seed được đặt bằng `random/np/torch.manual_seed(seed)`; thứ tự batch là `random.Random(seed*10000+ep)`.

```bash
pip install -r requirements.txt kaggle
# 1) baseline seed 0: trích feature MoonViT + base_s0 (output cache dùng lại cho mọi run sau)
python src/build_kaggle_n20.py && kaggle kernels push -p kaggle_n20
# 2) kỹ thuật, seed 0
python src/build_kaggle_n20_muon.py  && kaggle kernels push -p kaggle_n20_muon     # muon_s0
python src/build_kaggle_n20_ep800.py && kaggle kernels push -p kaggle_n20_ep800    # ep800_s0
python src/build_kaggle_n20_final.py ep800                                         # sinh kaggle_final/{l2,base1,final}
kaggle kernels push -p kaggle_final/l2                                             # l2_s0
# 3) seed 1 cho baseline (+ trích feature test, không đo)
kaggle kernels push -p kaggle_final/base1                                          # base_s1
# 4) sau khi chọn ep800 trên val seed 0: ep800_s1 + ngưỡng trên val + phân tích lỗi val + test MỘT lần
kaggle kernels push -p kaggle_final/final
# 5) tải runs/ về (kaggle kernels output <slug> -p ... --file-pattern 'runs/.*'), rồi:
python tools/compare.py --a "runs/base_s*" --b "runs/ep800_s*" --metric f1_50
python tools/compare.py --a "runs/base_s*" --b "runs/ep800_s*" --metric recall
python src/plot_n20.py --chosen ep800
python verify.py
```

Nếu fork sang tài khoản Kaggle khác, đổi `tommydatlc` trong các `src/build_kaggle_*.py`. Mọi số trong REPORT đến từ `runs/*/eval_val.json`, `runs/ep800_s0/eval_test.json` và log của từng run.
