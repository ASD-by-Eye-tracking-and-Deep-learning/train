"""T16 — train + compare the raw-gaze (A) vs fixation-level (B) arms, run from
train/ after render_fixation_drop_v2_t16.py:
`.venv/Scripts/python.exe scripts/run_fixation_drop_v2_t16.py` (v2: ADR 0009 window convention)

Protocol (written before running): repos/doc
notes/dataset-expansion/fixation-drop-v2-protocol.md. Same config
(ghost_convnexttiny_pa3), seed 0, 5-fold grouped CV (random_state=42); both
arms hold identical file names, so ImageFolder order and folds are identical.
Per-fold metrics are resumable via run_torch_cv_experiment's {name}_cv.json.

After training, every fold's checkpoint is re-run on its held-out children
(as in loso_pooled_t5.py); the primary result is the child-level AUC
difference A - B with a paired bootstrap over children.

Output: artifacts/t16_fixation_drop_v2/{raw,fixation}/..., predictions.csv,
fixation_drop_report.md.
"""
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from asd_train.configs import PRESETS_WITH_INCEPTIONV3
from asd_train.data import build_torch_transform, get_participant_groups, make_group_kfold_splits
from asd_train.metrics import ASD_LABEL
from asd_train.train_torch import build_model, run_torch_cv_experiment

CONFIG = "ghost_convnexttiny_pa3"
DATA = "../../data/rendered_t16_v2"
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # protocol appendix A: seeds 1, 2
OUT = "artifacts/t16_fixation_drop_v2" + (f"_seed{SEED}" if SEED else "")
ARMS = ("raw", "fixation")
K = 5



def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


cfg = PRESETS_WITH_INCEPTIONV3[CONFIG]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rows = []
for arm in ARMS:
    set_seed(SEED)
    run_torch_cv_experiment(cfg, dataset_root=f"{DATA}/{arm}", output_dir=f"{OUT}/{arm}", k=K)

    transform = build_torch_transform(cfg.img_size, cfg.extra_transform_augmentation, cfg.grayscale)
    dataset = datasets.ImageFolder(f"{DATA}/{arm}/Images", transform=transform)
    groups = get_participant_groups(dataset)
    splits = make_group_kfold_splits(dataset, k=K)
    for fold_i, (_, _, test_idx) in enumerate(splits):
        model = build_model(cfg, device)
        model.load_state_dict(torch.load(f"{OUT}/{arm}/{cfg.name}_fold{fold_i}.pth", map_location=device))
        model.eval()
        with torch.no_grad():
            for idx_batch in np.array_split(np.array(test_idx), max(1, len(test_idx) // 32)):
                images = torch.stack([dataset[i][0] for i in idx_batch]).to(device)
                probs = torch.sigmoid(model(images)).squeeze(1).cpu().numpy()
                for i, p in zip(idx_batch, probs):
                    y = dataset.samples[i][1]
                    rows.append({"arm": arm, "fold": fold_i, "image": os.path.basename(dataset.samples[i][0]),
                                 "participant": groups[i], "is_asd": int(y == ASD_LABEL),
                                 "p_asd": float(1 - p if ASD_LABEL == 0 else p)})
        del model
        torch.cuda.empty_cache()

pred = pd.DataFrame(rows)
pred.to_csv(f"{OUT}/predictions.csv", index=False)

child = pred.groupby(["arm", "participant"]).agg(is_asd=("is_asd", "first"), p=("p_asd", "mean")).reset_index()
wide = child.pivot(index="participant", columns="arm", values="p").join(
    child.groupby("participant").is_asd.first())
pairs = {arm: set(map(tuple, pred[pred.arm == arm][["fold", "image"]].values)) for arm in ARMS}
assert pairs["raw"] == pairs["fixation"], "arms differ in fold assignment of test images"


def sens_spec(truth, score):
    pred_pos = score >= 0.5
    sens = (pred_pos & (truth == 1)).sum() / (truth == 1).sum()
    spec = (~pred_pos & (truth == 0)).sum() / (truth == 0).sum()
    return sens, spec


y = wide.is_asd.to_numpy()
rng = np.random.default_rng(0)
boot = {arm: [] for arm in ARMS}
diffs = []
for _ in range(2000):
    pick = rng.choice(len(wide), len(wide), replace=True)
    if len(set(y[pick])) < 2:
        continue
    a = roc_auc_score(y[pick], wide["raw"].to_numpy()[pick])
    b = roc_auc_score(y[pick], wide["fixation"].to_numpy()[pick])
    boot["raw"].append(a)
    boot["fixation"].append(b)
    diffs.append(a - b)

lines = [
    f"# T16 — raw gaze vs fixation-level, {cfg.name}, 5-fold grouped CV",
    "",
    f"{len(wide)} children ({int(y.sum())} ASD / {int((1 - y).sum())} TD), {len(pred) // 2} paired images. "
    "Child score = mean P(ASD) over its 11 images; AUC CI = bootstrap over children (2000, seed 0).",
    "",
    "| Arm | Child AUC (95% CI) | Child sens / spec @0.5 | Image AUC (pooled) |",
    "|---|---|---|---|",
]
for arm in ARMS:
    auc = roc_auc_score(y, wide[arm])
    lo, hi = np.percentile(boot[arm], [2.5, 97.5])
    sens, spec = sens_spec(y, wide[arm].to_numpy())
    sub = pred[pred.arm == arm]
    img_auc = roc_auc_score(sub.is_asd, sub.p_asd)
    lines.append(f"| {arm} | {auc:.4f} ({lo:.4f}–{hi:.4f}) | {sens:.4f} / {spec:.4f} | {img_auc:.4f} |")
d = roc_auc_score(y, wide["raw"]) - roc_auc_score(y, wide["fixation"])
lo, hi = np.percentile(diffs, [2.5, 97.5])
lines += ["", f"**Child AUC difference raw − fixation: {d:+.4f} (95% CI {lo:+.4f} to {hi:+.4f})**, "
          f"paired bootstrap, {len(diffs)} valid resamples."]
win = pd.read_csv(f"{DATA}/windows.csv")
lines += ["", f"Windows spanning >= 2 trials: {np.mean(win.n_trials >= 2):.2f}; "
          f"windows with no fixation (empty arm-B image): {int((win.n_fixations == 0).sum())}/{len(win)}; "
          f"median fixation fraction {win.fixation_fraction.median():.2f}."]
with open(f"{OUT}/fixation_drop_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
