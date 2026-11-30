"""T16 — train the expanded-window re-render (M2) and compare with the original
images (O) and the ADR 0008 re-render (M). Run from train/ after
render_expanded_window_t16.py: `.venv/Scripts/python.exe scripts/run_expanded_window_t16.py`

Protocol (written before running): repos/doc
notes/dataset-expansion/expanded-window-protocol.md. O and M predictions are
reused from run t16-matched-window-2026-11-27 (same 544 images, folds, code,
seed); only M2 is trained here (ghost_convnexttiny_pa3, seed 0, 5-fold grouped).
"""
import os
import random

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
from torchvision import datasets

from asd_train.configs import PRESETS_WITH_INCEPTIONV3
from asd_train.data import build_torch_transform, get_participant_groups, make_group_kfold_splits
from asd_train.metrics import ASD_LABEL
from asd_train.train_torch import build_model, run_torch_cv_experiment

CONFIG = "ghost_convnexttiny_pa3"
DATA = "../../data/rendered_t16_expanded"
PREV = "artifacts/t16_matched_window/predictions.csv"
PREV_WIN = "../../data/rendered_t16_matched/windows.csv"
OUT = "artifacts/t16_expanded_window"
K = 5


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


cfg = PRESETS_WITH_INCEPTIONV3[CONFIG]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
set_seed(0)
run_torch_cv_experiment(cfg, dataset_root=f"{DATA}/matched2", output_dir=f"{OUT}/matched2", k=K)

transform = build_torch_transform(cfg.img_size, cfg.extra_transform_augmentation, cfg.grayscale)
dataset = datasets.ImageFolder(f"{DATA}/matched2/Images", transform=transform)
groups = get_participant_groups(dataset)
rows = []
for fold_i, (_, _, test_idx) in enumerate(make_group_kfold_splits(dataset, k=K)):
    model = build_model(cfg, device)
    model.load_state_dict(torch.load(f"{OUT}/matched2/{cfg.name}_fold{fold_i}.pth", map_location=device))
    model.eval()
    with torch.no_grad():
        for idx_batch in np.array_split(np.array(test_idx), max(1, len(test_idx) // 32)):
            images = torch.stack([dataset[i][0] for i in idx_batch]).to(device)
            probs = torch.sigmoid(model(images)).squeeze(1).cpu().numpy()
            for i, p in zip(idx_batch, probs):
                y = dataset.samples[i][1]
                rows.append({"arm": "matched2", "fold": fold_i, "image": os.path.basename(dataset.samples[i][0]),
                             "participant": groups[i], "is_asd": int(y == ASD_LABEL),
                             "p_asd": float(1 - p if ASD_LABEL == 0 else p)})
    del model
    torch.cuda.empty_cache()

pred = pd.concat([pd.read_csv(PREV), pd.DataFrame(rows)], ignore_index=True)
pred.to_csv(f"{OUT}/predictions.csv", index=False)
ARMS = ("original", "matched", "matched2")
pairs = {arm: set(map(tuple, pred[pred.arm == arm][["fold", "image"]].values)) for arm in ARMS}
assert pairs["original"] == pairs["matched2"] == pairs["matched"], "arms differ in fold assignment"


def child_table(p):
    c = p.groupby(["arm", "participant"]).agg(is_asd=("is_asd", "first"), q=("p_asd", "mean")).reset_index()
    return c.pivot(index="participant", columns="arm", values="q").join(c.groupby("participant").is_asd.first())


def boot(wide, contrasts, n=2000):
    y = wide.is_asd.to_numpy()
    rng = np.random.default_rng(0)
    res = {k: [] for k in list(ARMS) + [f"{a}-{b}" for a, b in contrasts]}
    for _ in range(n):
        k = rng.choice(len(wide), len(wide), replace=True)
        if len(set(y[k])) < 2:
            continue
        auc = {arm: roc_auc_score(y[k], wide[arm].to_numpy()[k]) for arm in ARMS}
        for arm in ARMS:
            res[arm].append(auc[arm])
        for a, b in contrasts:
            res[f"{a}-{b}"].append(auc[a] - auc[b])
    return {k: np.percentile(v, [2.5, 97.5]) for k, v in res.items()}


def sens_spec(truth, score):
    pos = score >= 0.5
    return (pos & (truth == 1)).sum() / (truth == 1).sum(), (~pos & (truth == 0)).sum() / (truth == 0).sum()


contrasts = [("original", "matched2"), ("matched2", "matched")]
wide = child_table(pred)
y = wide.is_asd.to_numpy()
ci = boot(wide, contrasts)
lines = [f"# T16 — expanded-window re-render (M2) vs original (O) and ADR 0008 re-render (M), {cfg.name}", "",
         f"{len(wide)} children ({int(y.sum())} ASD / {int((1 - y).sum())} TD), {len(pred) // 3} images per arm. "
         "Child score = mean P(ASD); CI = bootstrap over children (2000, seed 0).", "",
         "| Arm | Child AUC (95% CI) | Child sens / spec @0.5 | Image AUC (pooled) |", "|---|---|---|---|"]
for arm in ARMS:
    s, sp = sens_spec(y, wide[arm].to_numpy())
    sub = pred[pred.arm == arm]
    lines.append(f"| {arm} | {roc_auc_score(y, wide[arm]):.4f} ({ci[arm][0]:.4f}–{ci[arm][1]:.4f}) | "
                 f"{s:.4f} / {sp:.4f} | {roc_auc_score(sub.is_asd, sub.p_asd):.4f} |")
lines.append("")
for a, b in contrasts:
    d = roc_auc_score(y, wide[a]) - roc_auc_score(y, wide[b])
    lo, hi = ci[f"{a}-{b}"]
    lines.append(f"**Child AUC {a} − {b}: {d:+.4f} (95% CI {lo:+.4f} to {hi:+.4f})**, paired bootstrap.  ")

win = pd.read_csv(f"{DATA}/windows.csv")
old = pd.read_csv(PREV_WIN)
mw = mannwhitneyu(win[win["class"] == "ASD"].chamfer, win[win["class"] != "ASD"].chamfer).pvalue
lines += ["", "## Windows (descriptive)", "",
          f"Chamfer median {win.chamfer.median():.2f} px (IQR {win.chamfer.quantile(.25):.2f}–"
          f"{win.chamfer.quantile(.75):.2f}), <=5 px {np.mean(win.chamfer <= 5):.2f}; ADR 0008: median "
          f"{old.chamfer.median():.2f}, <=5 px {np.mean(old.chamfer <= 5):.2f}. IoU median {win.iou.median():.3f}. "
          f"Class difference in chamfer: Mann-Whitney p = {mw:.3f}.", "",
          "Variant counts: " + "; ".join(f"{c}: " + ", ".join(f"{k} {v}" for k, v in win[c].value_counts().items())
                                          for c in ("eye", "filter", "join", "n_trials")) + ".", "",
          "## Exploratory: images with chamfer <= median (new)", ""]
good = set(win[win.chamfer <= win.chamfer.median()].image)
for label, sel in (("<= median", good), ("> median", set(win.image) - good)):
    w2 = child_table(pred[pred.image.isin(sel)])
    lines.append(f"- {label}: {len(sel)} images, {len(w2)} children — child AUC " +
                 ", ".join(f"{arm} {roc_auc_score(w2.is_asd, w2[arm]):.4f}" for arm in ARMS))
with open(f"{OUT}/expanded_window_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
