"""T16 — fixation drop v2, protocol appendix A: aggregate seeds 0, 1, 2. Run from
train/ after run_fixation_drop_v2_t16.py {1,2}:
`.venv/Scripts/python.exe scripts/aggregate_fixation_drop_v2_seeds_t16.py`

Child score = mean P(ASD) over its 11 images, then mean over the 3 seeds;
paired bootstrap over children (2000, seed 0). Per-seed results as secondary.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RUNS = {0: "artifacts/t16_fixation_drop_v2", 1: "artifacts/t16_fixation_drop_v2_seed1",
        2: "artifacts/t16_fixation_drop_v2_seed2"}
ARMS = ("raw", "fixation")
OUT = "artifacts/t16_fixation_drop_v2/seeds_report.md"

pred = pd.concat([pd.read_csv(f"{d}/predictions.csv").assign(seed=s) for s, d in RUNS.items()], ignore_index=True)
child = pred.groupby(["seed", "arm", "participant"]).agg(y=("is_asd", "first"), p=("p_asd", "mean")).reset_index()


def wide_of(c):
    return c.pivot(index="participant", columns="arm", values="p").join(c.groupby("participant").y.first())


def summary(w, boot=True):
    y = w.y.to_numpy()
    auc = {a: roc_auc_score(y, w[a]) for a in ARMS}
    out = {**auc, "diff": auc["raw"] - auc["fixation"]}
    if boot:
        rng = np.random.default_rng(0)
        bs = {k: [] for k in out}
        for _ in range(2000):
            k = rng.choice(len(w), len(w), replace=True)
            if len(set(y[k])) < 2:
                continue
            a = roc_auc_score(y[k], w["raw"].to_numpy()[k])
            b = roc_auc_score(y[k], w["fixation"].to_numpy()[k])
            bs["raw"].append(a), bs["fixation"].append(b), bs["diff"].append(a - b)
        out["ci"] = {k: np.percentile(v, [2.5, 97.5]) for k, v in bs.items()}
    return out


def sens_spec(y, s):
    pos = s >= 0.5
    return (pos & (y == 1)).sum() / (y == 1).sum(), (~pos & (y == 0)).sum() / (y == 0).sum()


ens = wide_of(child.groupby(["arm", "participant"]).agg(y=("y", "first"), p=("p", "mean")).reset_index())
r = summary(ens)
lines = ["# T16 fixation drop v2 — 3-seed ensemble (seeds 0, 1, 2)", "",
         f"{len(ens)} children ({int(ens.y.sum())} ASD / {int((1 - ens.y).sum())} TD). Child score = mean P(ASD) "
         "over 11 images, then over 3 seeds; CI = paired bootstrap over children (2000, seed 0).", "",
         "| Arm | Child AUC (95% CI) | Child sens / spec @0.5 |", "|---|---|---|"]
for a in ARMS:
    s, sp = sens_spec(ens.y.to_numpy(), ens[a].to_numpy())
    lines.append(f"| {a} | {r[a]:.4f} ({r['ci'][a][0]:.4f}–{r['ci'][a][1]:.4f}) | {s:.4f} / {sp:.4f} |")
lines += ["", f"**Child AUC raw − fixation: {r['diff']:+.4f} (95% CI {r['ci']['diff'][0]:+.4f} to "
          f"{r['ci']['diff'][1]:+.4f})**", "", "## Per seed", "", "| Seed | raw | fixation | raw − fixation |",
          "|---|---|---|---|"]
per = []
for s in RUNS:
    q = summary(wide_of(child[child.seed == s]), boot=False)
    per.append(q)
    lines.append(f"| {s} | {q['raw']:.4f} | {q['fixation']:.4f} | {q['diff']:+.4f} |")
lines.append("| SD | " + " | ".join(f"{np.std([q[k] for q in per], ddof=1):.4f}" for k in ("raw", "fixation", "diff")) + " |")
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
