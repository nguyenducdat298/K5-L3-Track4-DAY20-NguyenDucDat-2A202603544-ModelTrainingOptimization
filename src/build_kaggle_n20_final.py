"""Generate the remaining Day 20 Kaggle notebooks (one change vs base_s0 per run, cached MoonViT features).

    python src/build_kaggle_n20_final.py            # writes kaggle_final/<job>/
    kaggle kernels push -p kaggle_final/<job>

Jobs
  l2       : l2_s0      = base but weight_decay 1e-2 (L2 regularization), 400 ep
  lr2e4    : lr2e4_s0   = base but lr0 2e-4, 400 ep
  base1    : base_s1    = base, seed 1  (+ extracts VOC2007-test features once, no evaluation)
  final    : <CHOSEN>_s1 (chosen on seed-0 val), then threshold on val + ONE test evaluation of <CHOSEN>_s0
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_NB = json.loads((ROOT / "kaggle_n20" / "n20_locateanything_kaggle.ipynb").read_text(encoding="utf-8"))
OWNER = "tommydatlc"
CHOSEN = sys.argv[1] if len(sys.argv) > 1 else "lr2e4"
CHOSEN_KW = {  # one change vs base, must match the seed-0 run exactly
    "lr2e4": "lr0=2e-4",
    "l2": "weight_decay=1e-2",
    "ep800": "epochs=800",
}

RUNNER = r'''
def precompute_gt_tensors(samples):
    gts = []
    for s in samples:
        gl = torch.tensor([VOC_ID[l] for l in s['labels']], device='cuda', dtype=torch.long)
        gb = torch.tensor([[(x1 + x2) / (2 * s['w']), (y1 + y2) / (2 * s['h']), (x2 - x1) / s['w'], (y2 - y1) / s['h']]
                           for x1, y1, x2, y2 in s['boxes']], device='cuda', dtype=torch.float32)
        gts.append((gl, gb))
    return gts

def run_experiment(run_name, seed=0, epochs=400, lr0=5e-4, weight_decay=1e-4, schedule='cosine', batch_size=32,
                   dropout=0.1, log_every=20):
    """Same recipe as base_s0 (kaggle_n20): AdamW, cosine to 1e-5, Hungarian matching, focal+L1+GIoU, best-on-val."""
    print(f'\n=== {run_name} seed={seed} epochs={epochs} lr0={lr0} wd={weight_decay} sched={schedule} ===', flush=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model = LocateAnythingVisionHead(dropout=dropout).to('cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=weight_decay)
    if schedule == 'cosine':
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda ep: 1.0)
    train_gts = precompute_gt_tensors(train_sub)
    gh_m = gw_m = IMG_SIZE // 14 // 2
    order = list(range(len(train_sub)))
    best_val_f1, best_sd = -1.0, None
    rows, log_lines = [], []
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        random.Random(seed * 10000 + ep).shuffle(order)
        ep_loss = []
        for bi in range(0, len(order), batch_size):
            b_idx = order[bi:bi + batch_size]
            raw_b = cached_train_all[b_idx].to('cuda')
            opt.zero_grad(set_to_none=True)
            pb, pl = model.forward_from_backbone_feats(raw_b, gh_m, gw_m, class_ids=c_ids_all.unsqueeze(0).expand(len(b_idx), -1))
            t_cls = torch.zeros_like(pl)
            mp, mg, n_gt = [], [], 0
            pb_xyxy = cxcywh_to_xyxy_t(pb)
            p_sig_det = pl.sigmoid().detach()
            for b_i, s_i in enumerate(b_idx):
                gl, gb = train_gts[s_i]
                n_gt += len(gl)
                cost = (-2.0 * p_sig_det[b_i][:, gl] + 5.0 * torch.cdist(pb[b_i].detach(), gb, p=1)
                        - 2.0 * giou_t(pb_xyxy[b_i].detach(), cxcywh_to_xyxy_t(gb))).cpu().numpy()
                ri, ci = linear_sum_assignment(cost)
                ri_t, ci_t = torch.as_tensor(ri, device='cuda'), torch.as_tensor(ci, device='cuda')
                t_cls[b_i, ri_t, gl[ci_t]] = 1.0
                mp.append(pb[b_i, ri_t]); mg.append(gb[ci_t])
            p_sig = pl.sigmoid()
            ce = F.binary_cross_entropy_with_logits(pl, t_cls, reduction='none')
            pt = p_sig * t_cls + (1 - p_sig) * (1 - t_cls)
            at = 0.75 * t_cls + 0.25 * (1 - t_cls)
            l_cls = (at * ((1 - pt) ** 2) * ce).sum() / max(1, n_gt)
            mp_c, mg_c = torch.cat(mp), torch.cat(mg)
            l_l1 = F.l1_loss(mp_c, mg_c)
            l_giou = (1.0 - torch.diag(giou_t(cxcywh_to_xyxy_t(mp_c), cxcywh_to_xyxy_t(mg_c)))).mean()
            loss = 2.0 * l_cls + 5.0 * l_l1 + 2.0 * l_giou
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss.append(float(loss.item()))
        cur_lr = opt.param_groups[0]['lr']
        sched.step()
        mean_loss = statistics.mean(ep_loss)
        if (ep + 1) % log_every == 0 or ep == 0 or (ep + 1) == epochs:
            m_val = eval_vision_feats(model, val_feats_list, val_sub, threshold=0.35)
            msg = (f'[{run_name}] Ep {ep+1:04d}/{epochs} loss={mean_loss:.4f} lr={cur_lr:.6f} | val F1@0.5={m_val["f1_50"]:.4f} '
                   f'(P={m_val["precision"]:.3f}, R={m_val["recall"]:.3f}, mIoU={m_val["mean_tp_iou"]:.3f})')
            print(msg, flush=True)
            log_lines.append(msg)
            rows.append({'epoch': ep + 1, 'train_loss': round(mean_loss, 5), 'lr': round(cur_lr, 8),
                         'val_f1_50': m_val['f1_50'], 'val_precision': m_val['precision'],
                         'val_recall': m_val['recall'], 'val_mean_tp_iou': m_val['mean_tp_iou']})
            if m_val['f1_50'] >= best_val_f1:
                best_val_f1 = m_val['f1_50']
                best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    train_s = round(time.perf_counter() - t0, 2)
    model.load_state_dict(best_sd)
    final_val = eval_vision_feats(model, val_feats_list, val_sub, threshold=0.35)
    final_val['curves'] = eval_val_curves(model, val_feats_list, val_sub)
    final_val['seed'] = seed
    final_val['threshold'] = 0.35
    with open(run_dir / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (run_dir / 'training.log').write_text('\n'.join(log_lines) + '\n')
    (run_dir / 'eval_val.json').write_text(json.dumps(final_val, indent=2))
    (run_dir / 'run.json').write_text(json.dumps({'run': run_name, 'train_s': train_s, 'best_val_f1_50': best_val_f1,
        'args': {'seed': seed, 'epochs': epochs, 'optimizer': 'AdamW', 'lr0': lr0, 'weight_decay': weight_decay,
                 'schedule': schedule, 'batch_size': batch_size, 'dropout': dropout}}, indent=2))
    torch.save({'head_state_dict': best_sd, 'voc_classes': VOC_CLASSES, 'img_size': IMG_SIZE}, CACHE_DIR / f'{run_name}_best.pt')
    print(f'[DONE] {run_name} in {train_s}s ({train_s/60:.2f}m) | best val F1@0.5={best_val_f1:.4f}', flush=True)
    return final_val

test_root_dir = test_root
test_sub = parse_voc_dir(test_root_dir / 'Annotations', test_root_dir / 'JPEGImages', limit=500)
print(f'[DATA] VOC2007 test subset: {len(test_sub)} images (first 500 annotation files, difficult excluded)', flush=True)
'''

EXTRACT_TEST = r'''
# ---- extract VOC2007-test features ONCE (no evaluation here) ----
LA_DIR = find_cached_path('LocateAnything-3B')
sys.path.insert(0, str(LA_DIR))
from configuration_locateanything import LocateAnythingConfig
from modeling_vit import MoonVitPretrainedModel
from safetensors.torch import load_file as _lf
cfg = LocateAnythingConfig.from_pretrained(str(LA_DIR))
cfg.vision_config._attn_implementation = 'sdpa'
vit = MoonVitPretrainedModel(cfg.vision_config).float()
idx = json.loads((Path(LA_DIR) / 'model.safetensors.index.json').read_text())
sd = {}
for s in sorted(set(v for k, v in idx['weight_map'].items() if k.startswith('vision_model.'))):
    for k, v in _lf(str(Path(LA_DIR) / s)).items():
        if k.startswith('vision_model.'):
            sd[k[len('vision_model.'):]] = v.float()
vit.load_state_dict(sd, strict=True)
vit = vit.to('cuda').eval()
def _load(p):
    im = Image.open(p).convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
    return TF.normalize(TF.to_tensor(im), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
test_feats = []
t_ext0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
    for bi in range(0, len(test_sub), 8):
        b = torch.stack(list(pool.map(_load, [s['path'] for s in test_sub[bi:bi+8]])), 0).to('cuda')
        B, C, H, W = b.shape
        gh, gw = H // 14, W // 14
        pv = b.reshape(B, C, gh, 14, gw, 14).permute(0, 2, 4, 1, 3, 5).contiguous().view(B * gh * gw, C, 14, 14)
        ghw = torch.tensor([[gh, gw]] * B, device='cuda', dtype=torch.long)
        raw = torch.stack(vit(pixel_values=pv, grid_hws=ghw), 0)
        if raw.dim() == 4:
            raw = raw.flatten(2)
        raw = raw.to(torch.bfloat16).cpu()
        test_feats += [raw[i:i+1] for i in range(raw.shape[0])]
torch.save({'test_feats': test_feats, 'paths': [s['path'] for s in test_sub]}, CACHE_DIR / 'voc_test_feats_la_448.pt')
print(f'[CACHE SAVED] test feats {len(test_feats)} in {time.perf_counter()-t_ext0:.1f}s', flush=True)
'''

FINAL_TEST = r'''
# ---- threshold on VAL (F1 rule) for the chosen seed-0 run, then ONE test evaluation ----
import datetime
CH = '{chosen}_s0'
prev = json.loads(Path(find_cached_path(f'runs/{{CH}}/eval_val.json') or next(Path('/kaggle/input').rglob(f'{{CH}}/eval_val.json'))).read_text())
cv = prev['curves']
best_i = max(range(len(cv['conf'])), key=lambda i: cv['f1'][i])
thr = cv['conf'][best_i]
d25 = cv['conf'].index(0.25)
(RUNS_DIR / CH).mkdir(parents=True, exist_ok=True)
(RUNS_DIR / CH / 'threshold.json').write_text(json.dumps({{
    'rule': 'max F1@0.5 on val', 'split': 'val',
    'chosen': {{'conf': thr, 'precision': cv['precision'][best_i], 'recall': cv['recall'][best_i], 'f1': cv['f1'][best_i]}},
    'default_0.25': {{'conf': 0.25, 'precision': cv['precision'][d25], 'recall': cv['recall'][d25], 'f1': cv['f1'][d25]}},
}}, indent=2))
print('[THRESHOLD] chosen on val:', thr, flush=True)
ck = torch.load(next(Path('/kaggle/input').rglob(f'{{CH}}_best.pt')), map_location='cuda')
head = LocateAnythingVisionHead(dropout=0.1).to('cuda')
head.load_state_dict(ck['head_state_dict'])

# ---- error analysis on VAL (not test): per-class counts + error types + a few drawn examples ----
from PIL import ImageDraw
def predict(model, feats, samples, threshold):
    model.eval(); out = []
    with torch.inference_mode():
        for s, f in zip(samples, feats):
            pb, pl = model.forward_from_backbone_feats(f.to('cuda'), IMG_SIZE // 28, IMG_SIZE // 28, class_ids=c_ids_all.unsqueeze(0))
            sc, ci = pl[0].sigmoid().max(-1); keep = sc >= threshold
            xy = cxcywh_to_xyxy_t(pb[0, keep]).cpu().numpy()
            out.append({{'boxes': [[float(a * s['w']), float(b * s['h']), float(c * s['w']), float(d * s['h'])] for a, b, c, d in xy],
                        'labels': [VOC_CLASSES[i] for i in ci[keep].cpu().tolist()], 'scores': sc[keep].cpu().tolist()}})
    return out
def error_breakdown(preds, samples):
    per = {{c: {{'tp': 0, 'fp': 0, 'fn': 0, 'n_gt': 0}} for c in VOC_CLASSES}}
    types = {{'wrong_class': 0, 'bad_localization': 0, 'background': 0, 'duplicate': 0}}
    per_img = []
    small_fn = big_fn = small_gt = big_gt = 0
    for p, s in zip(preds, samples):
        gb = np.array(s['boxes'], np.float32); used = set(); nfp = 0
        iou = box_iou_matrix(np.array(p['boxes'], np.float32).reshape(-1, 4), gb)
        for pi, pl in enumerate(p['labels']):
            cands = [(iou[pi, gi], gi) for gi, gl in enumerate(s['labels']) if gl == pl and gi not in used]
            bi, bg = max(cands) if cands else (0.0, -1)
            if bg >= 0 and bi >= 0.5:
                used.add(bg); per[pl]['tp'] += 1; continue
            per[pl]['fp'] += 1; nfp += 1
            same = [iou[pi, gi] for gi, gl in enumerate(s['labels']) if gl == pl]
            anyc = iou[pi].max() if len(s['labels']) else 0.0
            if same and max(same) >= 0.5: types['duplicate'] += 1
            elif anyc >= 0.5: types['wrong_class'] += 1
            elif anyc >= 0.1: types['bad_localization'] += 1
            else: types['background'] += 1
        for gi, gl in enumerate(s['labels']):
            per[gl]['n_gt'] += 1
            area = (gb[gi, 2] - gb[gi, 0]) * (gb[gi, 3] - gb[gi, 1]) / (s['w'] * s['h'])
            small = area < 0.02
            small_gt += small; big_gt += (not small)
            if gi not in used:
                per[gl]['fn'] += 1; small_fn += small; big_fn += (not small)
        per_img.append(nfp + len(s['labels']) - len(used))
    return {{'per_class': per, 'fp_types': types,
            'recall_small_lt2pct': round(1 - small_fn / max(1, small_gt), 4), 'n_small_gt': int(small_gt),
            'recall_large': round(1 - big_fn / max(1, big_gt), 4), 'n_large_gt': int(big_gt)}}, per_img
val_preds = predict(head, val_feats_list, val_sub, thr)
err, per_img = error_breakdown(val_preds, val_sub)
(RUNS_DIR / CH / 'val_errors.json').write_text(json.dumps(err, indent=2))
print('[VAL ERRORS]', json.dumps({{k: v for k, v in err.items() if k != 'per_class'}}), flush=True)
ed = RUNS_DIR / CH / 'val_errors'; ed.mkdir(exist_ok=True)
for rank, i in enumerate(sorted(range(len(val_sub)), key=lambda i: -per_img[i])[:3]):
    s, p = val_sub[i], val_preds[i]
    im = Image.open(s['path']).convert('RGB'); dr = ImageDraw.Draw(im)
    for b, l in zip(s['boxes'], s['labels']):
        dr.rectangle(b, outline=(0, 200, 0), width=3); dr.text((b[0] + 3, b[1] + 3), 'GT ' + l, fill=(0, 200, 0))
    for b, l, sc in zip(p['boxes'], p['labels'], p['scores']):
        dr.rectangle(b, outline=(230, 40, 40), width=2); dr.text((b[0] + 3, b[3] - 12), f'{{l}} {{sc:.2f}}', fill=(230, 40, 40))
    im.thumbnail((480, 480)); im.save(ed / f'err{{rank}}_{{Path(s["path"]).stem}}.jpg', quality=85)
print('[VAL ERRORS] saved examples to', ed, flush=True)
tf = torch.load(next(Path('/kaggle/input').rglob('voc_test_feats_la_448.pt')), map_location='cpu')
assert tf['paths'] == [s['path'] for s in test_sub]
stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
with open(RUNS_DIR / 'TEST_LOG.txt', 'a') as f:
    f.write(f'{{stamp}}  {{CH}}  threshold={{thr}}\n')
m_test = eval_vision_feats(head, tf['test_feats'], test_sub, threshold=thr)
m_test.update({{'run': CH, 'split': 'test', 'threshold': thr, 'n_images': len(test_sub)}})
(RUNS_DIR / CH / 'eval_test.json').write_text(json.dumps(m_test, indent=2))
print('[TEST once]', m_test, flush=True)
'''

JOBS = {
    "l2": ("n20-final-l2-s0-wd-1e-2", "N20 final l2 s0 wd 1e-2",
           "run_experiment('l2_s0', seed=0, epochs=400, lr0=5e-4, weight_decay=1e-2)\n"),
    "lr2e4": ("n20-final-lr2e4-s0", "N20 final lr2e4 s0",
              "run_experiment('lr2e4_s0', seed=0, epochs=400, lr0=2e-4, weight_decay=1e-4)\n"),
    "base1": ("n20-final-base-s1", "N20 final base s1",
              "run_experiment('base_s1', seed=1, epochs=400, lr0=5e-4, weight_decay=1e-4)\n" + EXTRACT_TEST),
}
kw = dict(seed=1, epochs=400, lr0=5e-4, weight_decay=1e-4)
k, v = CHOSEN_KW[CHOSEN].split("=")
kw[k] = int(v) if k == "epochs" else float(v)
JOBS["final"] = ("n20-final-chosen-s1-test", "N20 final chosen s1 test",
                 f"run_experiment('{CHOSEN}_s1', seed=1, epochs={kw['epochs']}, lr0={kw['lr0']}, weight_decay={kw['weight_decay']}, log_every={40 if kw['epochs'] == 800 else 20})\n"
                 + FINAL_TEST.format(chosen=CHOSEN))

SOURCES = [f"{OWNER}/n20-locateanything-vision-voc2007-1000ep"]
FINAL_SOURCES = SOURCES + [f"{OWNER}/{JOBS[j][0]}" for j in ("l2", "base1")] + [f"{OWNER}/n20-locateanything-ep800-voc2007"]

for job, (slug, title, calls) in JOBS.items():
    nb = json.loads(json.dumps(BASE_NB))
    src = "".join(nb["cells"][4]["source"])
    prefix = src[:src.index("def run_experiment(")]
    nb["cells"][4]["source"] = [l + "\n" for l in (prefix + RUNNER + "\n" + calls).splitlines()]
    out = ROOT / "kaggle_final" / job
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{job}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {"id": f"{OWNER}/{slug}", "title": title, "code_file": f"{job}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": False, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "keywords": ["gpu"], "dataset_sources": ["zaraks/pascal-voc-2007"],
            "kernel_sources": FINAL_SOURCES if job == "final" else SOURCES, "competition_sources": [],
            "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Wrote", out)
