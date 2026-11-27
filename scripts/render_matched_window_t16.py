"""T16 — matched-window check of where the original images' signal comes from.
Run from train/: `uv run python scripts/render_matched_window_t16.py`

Protocol (written before running): repos/doc
notes/dataset-expansion/matched-window-protocol.md.

For each of the 544 original images whose own child has a right-eye segment in
artifacts/rendering_t11/participant_geometry.md, finds the 200-sample window
(step 5) of that segment the image was drawn from -- smallest symmetric
chamfer over every start (the T11 colour-validation criterion) -- and writes:

- ../../data/rendered_t16_matched/original/Images/{ASD,non-ASD}/<name>  (copy)
- ../../data/rendered_t16_matched/matched/Images/{ASD,non-ASD}/<name>   (render_original)
- ../../data/rendered_t16_matched/windows.csv
"""
import csv
import os
import re
import shutil
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt as edt

import asd_train.rendering as R

RAW_DIR = "../../data/mahmoud-dataset/Eye-tracking Output"
IMG_DIR = "../../data/mahmoud-dataset/Images"
GEOM = "artifacts/rendering_t11/participant_geometry.md"
OUT = "../../data/rendered_t16_matched"
FG = 30
STEP = 5
AX = (80.0, 576.0, 57.6, 427.2)  # Matplotlib default axes box, pixel rows top-down


def raster(xs, ys):
    x0, x1, y0, y1 = AX
    pts = list(zip((x0 + xs / 1280 * (x1 - x0)).tolist(), (y1 - ys / 1024 * (y1 - y0)).tolist()))
    im = Image.new("1", (640, 480), 0)
    ImageDraw.Draw(im).line(pts, fill=1, width=1)
    return np.asarray(im, dtype=bool)


def folder_of(name):
    for sub in ("ASD", "non-ASD"):
        if os.path.exists(os.path.join(IMG_DIR, sub, name)):
            return sub
    raise FileNotFoundError(name)


def load_segment(csv_name, trial, pid):
    saved = R.MAX_POINTS
    R.MAX_POINTS = 10**9
    try:
        return R.load_trial(os.path.join(RAW_DIR, csv_name), trial, participant=pid)
    finally:
        R.MAX_POINTS = saved


def match_group(job):
    (csv_name, trial, pid), names = job
    seg = load_segment(csv_name, trial, pid)
    xs = np.array([s.x for s in seg])
    ys = np.array([s.y for s in seg])
    starts = list(range(0, max(len(seg) - R.MAX_POINTS, 0) + 1, STEP))
    reals = {}
    for name in names:
        sub = folder_of(name)
        real_m = np.asarray(Image.open(os.path.join(IMG_DIR, sub, name)).convert("RGB")).max(axis=2) > FG
        reals[name] = (sub, real_m, edt(~real_m))
    # Symmetric chamfer over every start (exactly the T11 colour-validation
    # criterion); each window's distance transform is shared by all images
    # of the segment.
    best = {name: (np.inf, 0) for name in names}
    for st in starts:
        r = raster(xs[st:st + R.MAX_POINTS], ys[st:st + R.MAX_POINTS])
        if not r.any():
            continue
        r_dt = edt(~r)
        for name, (_, real_m, real_dt) in reals.items():
            d = float((real_dt[r].mean() + r_dt[real_m].mean()) / 2)
            if d < best[name][0]:
                best[name] = (d, st)
    out = []
    for name in names:
        sub, real_m, _ = reals[name]
        d, st = best[name]
        window = seg[st:st + R.MAX_POINTS]
        dst = os.path.join(OUT, "matched", "Images", sub, name)
        R.render_original(window, dst)
        ren_m = np.asarray(Image.open(dst).convert("RGB")).max(axis=2) > FG
        iou = float((binary_dilation(ren_m) & real_m).sum() / max((ren_m | real_m).sum(), 1))
        shutil.copy2(os.path.join(IMG_DIR, sub, name), os.path.join(OUT, "original", "Images", sub, name))
        out.append({"image": name, "participant": pid, "class": sub, "file": csv_name, "trial": trial,
                    "segment_len": len(seg), "start": st,
                    "rel_start": st / max(len(seg) - R.MAX_POINTS, 1), "chamfer": d, "iou": iou})
    print(f"{csv_name}/{trial} P{pid}: {len(names)} images, {len(starts)} starts", flush=True)
    return out


if __name__ == "__main__":
    rows = re.findall(r"^\| (\S+\.png) \| (\S+?)/(\S+) \| ([\d.]+) \|$", open(GEOM, encoding="utf-8").read(), re.M)
    groups = defaultdict(list)
    for name, csv_name, trial, _ in rows:
        groups[(csv_name, trial, int(name.rsplit("_", 1)[1].split(".")[0]))].append(name)
    for arm in ("original", "matched"):
        for sub in ("ASD", "non-ASD"):
            os.makedirs(os.path.join(OUT, arm, "Images", sub), exist_ok=True)
    print(f"{len(rows)} images in {len(groups)} segments", flush=True)
    with Pool(6) as pool:
        results = [r for part in pool.imap_unordered(match_group, sorted(groups.items())) for r in part]
    results.sort(key=lambda r: r["image"])
    with open(os.path.join(OUT, "windows.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    ch = np.array([r["chamfer"] for r in results])
    print(f"{len(results)} images; symmetric chamfer median {np.median(ch):.2f} px, "
          f"IoU median {np.median([r['iou'] for r in results]):.3f}")
