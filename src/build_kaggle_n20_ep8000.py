"""Generate Kaggle notebooks for 8000-epoch resume experiments (standard vs L2 regularization) with pre-tensorized GT and time-budget guard."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_NB = json.loads((ROOT / "kaggle_n20" / "n20_locateanything_kaggle.ipynb").read_text(encoding="utf-8"))

FAST_RUNNER_CODE = '''
def precompute_gt_tensors(samples):
    gts = []
    for s in samples:
        gl = torch.tensor([VOC_ID[l] for l in s['labels']], device='cuda', dtype=torch.long)
        gb = torch.tensor([
            [(x1 + x2) / (2 * s['w']), (y1 + y2) / (2 * s['h']), (x2 - x1) / s['w'], (y2 - y1) / s['h']]
            for x1, y1, x2, y2 in s['boxes']
        ], device='cuda', dtype=torch.float32)
        gts.append((gl, gb))
    return gts

def run_resume_experiment(run_name, resume_ckpt_name='base_s0_best.pt', seed=0, epochs=8000,
                          lr0=2e-4, weight_decay=1e-4, schedule='cosine', batch_size=32,
                          dropout=0.1, max_hours=10.5, log_every=200):
    print(f'\\n=== Starting {run_name} (resume={resume_ckpt_name}, epochs={epochs}, lr0={lr0}, wd={weight_decay}, max_h={max_hours}) ===', flush=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model = LocateAnythingVisionHead(dropout=dropout).to('cuda')
    ckpt_path = find_cached_path(resume_ckpt_name)
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location='cuda')
        model.load_state_dict(ckpt['head_state_dict'], strict=True)
        print(f'[RESUME] Loaded weights from {ckpt_path}', flush=True)
    else:
        print(f'[WARN] {resume_ckpt_name} not found, training from scratch!', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=weight_decay)
    if schedule == 'cosine':
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda ep: 1.0)

    train_gts = precompute_gt_tensors(train_sub)
    gh_m = gw_m = IMG_SIZE // 14 // 2
    order = list(range(len(train_sub)))
    best_val_f1, best_sd = -1.0, None
    rows, log_lines = [], []
    t0 = time.perf_counter()
    max_sec = max_hours * 3600.0

    for ep in range(epochs):
        if (time.perf_counter() - t0) >= max_sec:
            print(f'[TIME GUARD] Reached {max_hours}h limit at epoch {ep}, stopping cleanly.', flush=True)
            break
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
                cost = (
                    -2.0 * p_sig_det[b_i][:, gl]
                    + 5.0 * torch.cdist(pb[b_i].detach(), gb, p=1)
                    - 2.0 * giou_t(pb_xyxy[b_i].detach(), cxcywh_to_xyxy_t(gb))
                ).cpu().numpy()
                ri, ci = linear_sum_assignment(cost)
                ri_t, ci_t = torch.as_tensor(ri, device='cuda'), torch.as_tensor(ci, device='cuda')
                t_cls[b_i, ri_t, gl[ci_t]] = 1.0
                mp.append(pb[b_i, ri_t])
                mg.append(gb[ci_t])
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
            msg = f'[{run_name}] Ep {ep+1:04d}/{epochs} loss={mean_loss:.4f} lr={cur_lr:.6f} | val F1@0.5={m_val["f1_50"]:.4f} (P={m_val["precision"]:.3f}, R={m_val["recall"]:.3f}, mIoU={m_val["mean_tp_iou"]:.3f})'
            print(msg, flush=True)
            log_lines.append(msg)
            rows.append({
                'epoch': ep + 1, 'train_loss': round(mean_loss, 5), 'lr': round(cur_lr, 8),
                'val_f1_50': m_val['f1_50'], 'val_precision': m_val['precision'],
                'val_recall': m_val['recall'], 'val_mean_tp_iou': m_val['mean_tp_iou'],
            })
            if m_val['f1_50'] >= best_val_f1:
                best_val_f1 = m_val['f1_50']
                best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_s = round(time.perf_counter() - t0, 2)
    if best_sd is not None:
        model.load_state_dict(best_sd)
    final_val = eval_vision_feats(model, val_feats_list, val_sub, threshold=0.35)
    final_val['curves'] = eval_val_curves(model, val_feats_list, val_sub)
    final_val['seed'] = seed
    final_val['threshold'] = 0.35

    with open(run_dir / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (run_dir / 'training.log').write_text('\\n'.join(log_lines) + '\\n')
    (run_dir / 'eval_val.json').write_text(json.dumps(final_val, indent=2))
    (run_dir / 'run.json').write_text(json.dumps({
        'run': run_name, 'train_s': train_s, 'best_val_f1_50': best_val_f1,
        'args': {'seed': seed, 'epochs': epochs, 'actual_epochs': rows[-1]['epoch'], 'optimizer': 'AdamW',
                 'lr0': lr0, 'weight_decay': weight_decay, 'schedule': schedule, 'batch_size': batch_size,
                 'dropout': dropout, 'resume_from': resume_ckpt_name},
    }, indent=2))
    torch.save({'head_state_dict': best_sd, 'voc_classes': VOC_CLASSES, 'img_size': IMG_SIZE}, CACHE_DIR / f'{run_name}_best.pt')
    print(f'[DONE] {run_name} in {train_s}s ({train_s/60:.2f}m) | best val F1@0.5={best_val_f1:.4f}', flush=True)
    return final_val
'''

def make_variant(folder_name: str, slug: str, title: str, run_name: str, weight_decay: float, zip_name: str):
    out_dir = ROOT / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(json.dumps(BASE_NB))
    cell4_src = "".join(nb["cells"][4]["source"])
    idx = cell4_src.index("def run_experiment(")
    prefix = cell4_src[:idx]
    call_line = (
        f"res = run_resume_experiment('{run_name}', resume_ckpt_name='base_s0_best.pt', seed=0, "
        f"epochs=8000, lr0=2e-4, weight_decay={weight_decay}, schedule='cosine', batch_size=32, dropout=0.1, max_hours=10.5)\n"
        f"shutil.make_archive(str(WORK_DIR / '{zip_name}'), 'zip', str(WORK_DIR), 'runs')\n"
        f"print('[PACKED]', WORK_DIR / '{zip_name}.zip', flush=True)\n"
    )
    nb["cells"][4]["source"] = [line + "\n" for line in (prefix + FAST_RUNNER_CODE + "\n" + call_line).splitlines()]
    nb_file = f"{run_name}_kaggle.ipynb"
    (out_dir / nb_file).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {
        "id": f"tommydatlc/{slug}",
        "title": title,
        "code_file": nb_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": ["gpu"],
        "dataset_sources": ["zaraks/pascal-voc-2007"],
        "kernel_sources": ["tommydatlc/n20-locateanything-vision-voc2007-1000ep"],
        "competition_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Wrote", out_dir / nb_file)

make_variant("kaggle_n20_ep8000", "n20-locateanything-ep8000-voc2007", "N20 LocateAnything Ep8000 VOC2007", "ep8000_s0", 1e-4, "runs_ep8000")
make_variant("kaggle_n20_ep8000_l2", "n20-locateanything-ep8000-l2-voc2007", "N20 LocateAnything Ep8000 L2 VOC2007", "ep8000_l2_s0", 1e-2, "runs_ep8000_l2")
