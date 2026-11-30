"""T16 — expanded window search for the original images (follow-up of ADR 0008).
Run from train/: `.venv/Scripts/python.exe scripts/render_expanded_window_t16.py`

Protocol (written before running): repos/doc
notes/dataset-expansion/expanded-window-protocol.md.

For each of the 544 images of the matched-window run, searches ALL of its own
child's rows in every raw CSV: eye {Right, Left} x sample filter {numeric,
numeric + on-screen} x joining {per (file, trial), per file in row order --
windows may cross trial boundaries}. 200-sample windows, step 5; the window
with the smallest symmetric chamfer (640x480, Matplotlib default axes box, as
T11 / ADR 0008) is rendered with rendering.render_original.

Output: ../../data/rendered_t16_expanded/matched2/Images/{ASD,non-ASD}/<name>
and ../../data/rendered_t16_expanded/windows.csv
"""
import csv
import glob
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt as edt

import asd_train.rendering as R

RAW_DIR = "../../data/mahmoud-dataset/Eye-tracking Output"
IMG_DIR = "../../data/mahmoud-dataset/Images"
PREV = "../../data/rendered_t16_matched/windows.csv"
OUT = "../../data/rendered_t16_expanded"
FG = 30
STEP = 5
AX = (80.0, 576.0, 57.6, 427.2)


def raster(xs, ys):
    x0, x1, y0, y1 = AX
    pts = list(zip((x0 + xs / 1280 * (x1 - x0)).tolist(), (y1 - ys / 1024 * (y1 - y0)).tolist()))
    im = Image.new("1", (640, 480), 0)
    ImageDraw.Draw(im).line(pts, fill=1, width=1)
    return np.asarray(im, dtype=bool)


def candidates(only=None):
    """{pid: [(key, x, y, t, category, trial)]} over every variant."""
    out = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")), key=lambda p: int(os.path.basename(p)[:-4])):
        fname = os.path.basename(path)
        header = pd.read_csv(path, nrows=0).columns
        df = pd.read_csv(path, low_memory=False)
        df["pid"] = pd.to_numeric(df["Participant"], errors="coerce")
        if only is not None:
            df = df[df.pid.isin(only)]
        for eye in ("Right", "Left"):
            xc, yc = f"Point of Regard {eye} X [px]", f"Point of Regard {eye} Y [px]"
            if xc not in header:
                continue
            d = pd.DataFrame({"pid": df.pid, "trial": df.Trial, "x": pd.to_numeric(df[xc], errors="coerce"),
                              "y": pd.to_numeric(df[yc], errors="coerce"),
                              "t": pd.to_numeric(df["RecordingTime [ms]"], errors="coerce"),
                              "cat": df[f"Category {eye}"].astype(str)}).dropna(subset=["pid", "x", "y", "t"])
            for filt in ("numeric", "onscreen"):
                f = d if filt == "numeric" else d[(d.x > 0) & (d.y > 0) & (d.x < 1280) & (d.y < 1024)]
                for pid, g in f.groupby("pid", sort=False):
                    parts = [("file", "*", g)] + [("trial", tr, gt) for tr, gt in g.groupby("trial", sort=False)]
                    for join, tr, gg in parts:
                        if len(gg) >= R.MAX_POINTS:
                            out[int(pid)].append(((eye, filt, join, fname, tr), gg.x.to_numpy(), gg.y.to_numpy(),
                                                  gg.t.to_numpy(), gg.cat.tolist(), gg.trial.tolist()))
        print(f"loaded {fname}", flush=True)
    return out


def search(job):
    pid, images, cands = job
    reals = {}
    for name, sub in images:
        m = np.asarray(Image.open(os.path.join(IMG_DIR, sub, name)).convert("RGB")).max(axis=2) > FG
        reals[name] = (sub, m, edt(~m))
    best = {name: (np.inf, None, 0) for name in reals}
    n_starts = 0
    for ci, (key, xs, ys, *_rest) in enumerate(cands):
        for st in range(0, len(xs) - R.MAX_POINTS + 1, STEP):
            r = raster(xs[st:st + R.MAX_POINTS], ys[st:st + R.MAX_POINTS])
            if not r.any():
                continue
            n_starts += 1
            r_dt = edt(~r)
            for name, (_, m, m_dt) in reals.items():
                d = float((m_dt[r].mean() + r_dt[m].mean()) / 2)
                if d < best[name][0]:
                    best[name] = (d, ci, st)
    rows = []
    for name, (d, ci, st) in best.items():
        sub, m, _ = reals[name]
        (eye, filt, join, fname, tr), xs, ys, ts, cats, trials = cands[ci]
        sl = slice(st, st + R.MAX_POINTS)
        window = [R.GazeSample(x=float(x), y=float(y), t_ms=float(t), category=c)
                  for x, y, t, c in zip(xs[sl], ys[sl], ts[sl], cats[sl])]
        dst = os.path.join(OUT, "matched2", "Images", sub, name)
        R.render_original(window, dst)
        ren = np.asarray(Image.open(dst).convert("RGB")).max(axis=2) > FG
        iou = float((binary_dilation(ren) & m).sum() / max((ren | m).sum(), 1))
        spanned = sorted(set(trials[sl]))
        rows.append({"image": name, "participant": pid, "class": sub, "eye": eye, "filter": filt, "join": join,
                     "file": fname, "trial": spanned[0] if len(spanned) == 1 else "|".join(spanned),
                     "n_trials": len(spanned), "start": st, "chamfer": d, "iou": iou})
    print(f"P{pid}: {len(images)} images, {len(cands)} sequences, {n_starts} windows", flush=True)
    return rows


if __name__ == "__main__":
    prev = pd.read_csv(PREV)
    only = [int(a) for a in sys.argv[1:]] or None  # optional child ids, for a timing test
    if only:
        prev = prev[prev.participant.isin(only)]
    for sub in ("ASD", "non-ASD"):
        os.makedirs(os.path.join(OUT, "matched2", "Images", sub), exist_ok=True)
    cands = candidates(only)
    jobs = [(int(pid), list(zip(g.image, g["class"])), cands[int(pid)]) for pid, g in prev.groupby("participant")]
    jobs.sort(key=lambda j: -sum(len(c[1]) for c in j[2]))
    with Pool(6) as pool:
        rows = [r for part in pool.imap_unordered(search, jobs) for r in part]
    rows.sort(key=lambda r: r["image"])
    path = os.path.join(OUT, "windows.csv" if not only else "windows_test.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ch = np.array([r["chamfer"] for r in rows])
    print(f"{len(rows)} images; chamfer median {np.median(ch):.2f} px; <=5 px {np.mean(ch <= 5):.2f}")
