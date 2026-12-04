"""Generate separate Kaggle notebook & metadata for Day 20 Muon experiment (muon_s0)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "kaggle_n20_muon"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KERNEL_SLUG = "n20-locateanything-muon-voc2007"
KERNEL_TITLE = "N20 LocateAnything Muon VOC2007"

# Reuse the base notebook generator structure and swap in MuonWithAuxAdam + muon_s0
base_src = (ROOT / "src" / "build_kaggle_n20.py").read_text(encoding="utf-8")

muon_opt_code = '''
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    if X.size(0) > X.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X

class MuonWithAuxAdam(torch.optim.Optimizer):
    def __init__(self, muon_params, adam_params, muon_lr=0.01, momentum=0.95, nesterov=True, ns_steps=5,
                 adam_lr=5e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4):
        defaults = dict(lr=muon_lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        betas=betas, eps=eps, weight_decay=weight_decay)
        param_groups = [
            {'params': list(muon_params), 'use_muon': True, 'lr': muon_lr, 'momentum': momentum,
             'nesterov': nesterov, 'ns_steps': ns_steps, 'weight_decay': weight_decay},
            {'params': list(adam_params), 'use_muon': False, 'lr': adam_lr, 'betas': betas,
             'eps': eps, 'weight_decay': weight_decay},
        ]
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            if group['use_muon']:
                lr = group['lr']
                mom = group['momentum']
                wd = group['weight_decay']
                for p in group['params']:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if 'momentum_buffer' not in state:
                        state['momentum_buffer'] = torch.zeros_like(g)
                    buf = state['momentum_buffer']
                    buf.mul_(mom).add_(g)
                    g_orth = g.add(buf, alpha=mom) if group['nesterov'] else buf
                    u = zeropower_via_newtonschulz5(g_orth, steps=group['ns_steps'])
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd != 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u.to(p.dtype), alpha=-lr * scale)
            else:
                lr = group['lr']
                beta1, beta2 = group['betas']
                eps = group['eps']
                wd = group['weight_decay']
                for p in group['params']:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if 'step' not in state:
                        state['step'] = 0
                        state['exp_avg'] = torch.zeros_like(p)
                        state['exp_avg_sq'] = torch.zeros_like(p)
                    state['step'] += 1
                    t = state['step']
                    exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                    if wd != 0:
                        p.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(g, alpha=1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                    bc1 = 1 - beta1 ** t
                    bc2 = 1 - beta2 ** t
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)
        return loss
'''

# Build notebook directly from the base notebook JSON
base_nb = json.loads((ROOT / "kaggle_n20" / "n20_locateanything_kaggle.ipynb").read_text(encoding="utf-8"))
cell4_src = "".join(base_nb["cells"][4]["source"])

# Inject MuonWithAuxAdam before run_experiment
cell4_src = cell4_src.replace("def run_experiment(", muon_opt_code + "\ndef run_experiment(")

# Support optimizer='muon' in run_experiment
old_opt_block = """    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=weight_decay)"""
new_opt_block = """    muon_params = [p for n, p in model.named_parameters() if p.ndim == 2 and 'class_bank' not in n and 'query_embed' not in n]
    adam_params = [p for n, p in model.named_parameters() if not (p.ndim == 2 and 'class_bank' not in n and 'query_embed' not in n)]
    opt = MuonWithAuxAdam(muon_params, adam_params, muon_lr=0.01, adam_lr=lr0, weight_decay=weight_decay)"""
assert old_opt_block in cell4_src, "Could not find optimizer block"
cell4_src = cell4_src.replace(old_opt_block, new_opt_block)

# Update run name, optimizer metadata, dropout, and output zip name
cell3_src = "".join(base_nb["cells"][3]["source"])
assert "nn.Linear(vit_dim, hidden_dim)," in cell3_src
cell3_src = cell3_src.replace(
    "nn.Linear(vit_dim, hidden_dim),\n            nn.LayerNorm(hidden_dim),",
    "nn.Linear(vit_dim, hidden_dim),\n            nn.LayerNorm(hidden_dim),\n            nn.Dropout(dropout),",
)
cell3_src = cell3_src.replace(
    "nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),\n            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),",
    "nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),\n            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),",
)
assert "nn.Dropout(dropout)" in cell3_src, "Failed to inject Dropout"
base_nb["cells"][3]["source"] = [line + "\n" for line in cell3_src.splitlines()]

cell4_src = cell4_src.replace("'optimizer': 'AdamW'", "'optimizer': 'Muon+AuxAdamW', 'muon_lr': 0.01")
cell4_src = cell4_src.replace(
    "res_base = run_experiment('base_s0', seed=0, epochs=400, lr0=5e-4, weight_decay=1e-4, schedule='cosine', batch_size=32, dropout=0.1)",
    "res_muon = run_experiment('muon_s0', seed=0, epochs=400, lr0=5e-4, weight_decay=1e-4, schedule='cosine', batch_size=32, dropout=0.2)",
)
cell4_src = cell4_src.replace("runs_n20", "runs_muon")

base_nb["cells"][4]["source"] = [line + "\n" for line in cell4_src.splitlines()]
nb_path = OUT_DIR / "n20_muon_kaggle.ipynb"
nb_path.write_text(json.dumps(base_nb, indent=1), encoding="utf-8")

meta = {
    "id": f"tommydatlc/{KERNEL_SLUG}",
    "title": KERNEL_TITLE,
    "code_file": "n20_muon_kaggle.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": False,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "keywords": ["gpu"],
    "dataset_sources": ["zaraks/pascal-voc-2007"],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
    "machine_shape": "NvidiaTeslaT4",
}
(OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Wrote", nb_path)
