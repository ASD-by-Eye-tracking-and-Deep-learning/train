"""T16 — fixation drop v2: same two arms as render_fixation_drop_t16.py, but
windows follow the preprocessing recovered in ADR 0009 (on-screen samples
only, each child's rows joined in file order across trials). Run from train/:
`.venv/Scripts/python.exe scripts/render_fixation_drop_v2_t16.py`

Protocol (written before running): repos/doc
notes/dataset-expansion/fixation-drop-v2-protocol.md. 11 windows per child,
evenly spaced over all of the child's non-overlapping 200-sample windows --
not chosen from the original images.

Output: ../../data/rendered_t16_v2/{raw,fixation}/Images/{ASD,non-ASD}/{TS|TC}nnn_pid.png
and ../../data/rendered_t16_v2/windows.csv
"""
import csv
import glob
import os

import numpy as np
import pandas as pd

from asd_train.rendering import MAX_POINTS, GazeSample, render_fixation, render_original, to_fixations

RAW_DIR = "../../data/mahmoud-dataset/Eye-tracking Output"
META = "../../data/cilia2022-raw/Metadata_Participants.csv"
OUT = "../../data/rendered_t16_v2"
WINDOWS_PER_CHILD = 11
X, Y = "Point of Regard Right X [px]", "Point of Regard Right Y [px]"

label = dict(pd.read_csv(META)[["ParticipantID", "Class"]].itertuples(index=False))

windows: dict[int, list[tuple[str, int, pd.DataFrame]]] = {}
files = sorted(glob.glob(f"{RAW_DIR}/*.csv"), key=lambda f: int(os.path.basename(f)[:-4]))
for path in files:
    df = pd.read_csv(path, low_memory=False,
                     usecols=["Participant", "Trial", "RecordingTime [ms]", "Category Right", "Index Right", X, Y])
    for col in ("Participant", X, Y, "RecordingTime [ms]"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Participant", X, Y, "RecordingTime [ms]"])
    df = df[(df[X] > 0) & (df[Y] > 0) & (df[X] < 1280) & (df[Y] < 1024)]
    for pid, g in df.groupby("Participant", sort=True):  # file row order kept within the group
        for k in range(len(g) // MAX_POINTS):
            windows.setdefault(int(pid), []).append(
                (os.path.basename(path), k * MAX_POINTS, g.iloc[k * MAX_POINTS:(k + 1) * MAX_POINTS]))

rows = []
counter = {"ASD": 0, "TD": 0}
for pid in sorted(windows):
    cls = label[pid]
    folder, prefix = ("ASD", "TS") if cls == "ASD" else ("non-ASD", "TC")
    picks = np.round(np.linspace(0, len(windows[pid]) - 1, WINDOWS_PER_CHILD)).astype(int)
    for w in picks:
        fname, start, g = windows[pid][w]
        counter[cls] += 1
        name = f"{prefix}{counter[cls]:03d}_{pid}.png"
        samples = [GazeSample(x=r[X], y=r[Y], t_ms=r["RecordingTime [ms]"], category=str(r["Category Right"]))
                   for _, r in g.iterrows()]
        # (trial, event index): fixations of different trials are never merged.
        fixations = to_fixations(samples, (g["Trial"].astype(str) + "/" + g["Index Right"].astype(str)).tolist())
        for arm in ("raw", "fixation"):
            os.makedirs(f"{OUT}/{arm}/Images/{folder}", exist_ok=True)
        render_original(samples, f"{OUT}/raw/Images/{folder}/{name}")
        render_fixation(fixations, f"{OUT}/fixation/Images/{folder}/{name}")
        rows.append({"image": name, "participant": pid, "class": cls, "file": fname, "start": start,
                     "n_trials": g["Trial"].nunique(), "n_fixations": len(fixations),
                     "fixation_fraction": float(np.mean([s.category == "Fixation" for s in samples]))})
    print(f"P{pid} ({cls}): {len(windows[pid])} windows, picked {WINDOWS_PER_CHILD}", flush=True)

with open(f"{OUT}/windows.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"{len(rows)} paired images, {counter}")
