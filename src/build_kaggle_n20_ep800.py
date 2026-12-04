"""Generate Kaggle notebook & metadata for Day 20 800-epoch experiment (ep800_s0) using cached features."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "kaggle_n20_ep800"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KERNEL_SLUG = "n20-locateanything-ep800-voc2007"
KERNEL_TITLE = "N20 LocateAnything Ep800 VOC2007"

base_nb = json.loads((ROOT / "kaggle_n20" / "n20_locateanything_kaggle.ipynb").read_text(encoding="utf-8"))
cell4_src = "".join(base_nb["cells"][4]["source"])

cell4_src = cell4_src.replace(
    "if (ep + 1) % 20 == 0 or ep == 0 or (ep + 1) == epochs:",
    "if (ep + 1) % 40 == 0 or ep == 0 or (ep + 1) == epochs:",
)
cell4_src = cell4_src.replace(
    "res_base = run_experiment('base_s0', seed=0, epochs=400, lr0=5e-4, weight_decay=1e-4, schedule='cosine', batch_size=32, dropout=0.1)",
    "res_ep800 = run_experiment('ep800_s0', seed=0, epochs=800, lr0=5e-4, weight_decay=1e-4, schedule='cosine', batch_size=32, dropout=0.1)",
)
cell4_src = cell4_src.replace("runs_n20", "runs_ep800")

base_nb["cells"][4]["source"] = [line + "\n" for line in cell4_src.splitlines()]
nb_path = OUT_DIR / "n20_ep800_kaggle.ipynb"
nb_path.write_text(json.dumps(base_nb, indent=1), encoding="utf-8")

meta = {
    "id": f"tommydatlc/{KERNEL_SLUG}",
    "title": KERNEL_TITLE,
    "code_file": "n20_ep800_kaggle.ipynb",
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
(OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Wrote", nb_path)
