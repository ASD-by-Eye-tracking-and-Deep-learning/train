"""T16 — render the paired image sets for the raw-gaze vs fixation-level drop
experiment, run from train/: `uv run python scripts/render_fixation_drop_t16.py`

Protocol (written before running): repos/doc
notes/dataset-expansion/fixation-drop-protocol.md. Same 200-sample windows for
both arms -- 14 per child, evenly spaced over all of the child's windows -- so
the only difference between arm A and arm B is the representation.

Output: ../../data/rendered_t16/{raw,fixation}/Images/{ASD,non-ASD}/{TS|TC}nnn_pid.png
and ../../data/rendered_t16/windows.csv (which window every image came from).
"""
import csv
import glob
import os

import numpy as np
import pandas as pd

from asd_train.rendering import MAX_POINTS, GazeSample, render_fixation, render_original, to_fixations

RAW_DIR = "../../data/mahmoud-dataset/Eye-tracking Output"
META = "../../data/cilia2022-raw/Metadata_Participants.csv"
OUT = "../../data/rendered_t16"
WINDOWS_PER_CHILD = 14
X, Y = "Point of Regard Right X [px]", "Point of Regard Right Y [px]"

label = dict(pd.read_csv(META)[["ParticipantID", "Class"]].itertuples(index=False))

# All windows of every child, in (file, trial, position) order.
windows: dict[int, list[tuple[str, str, int, pd.DataFrame]]] = {}
files = sorted(glob.glob(f"{RAW_DIR}/*.csv"), key=lambda f: int(os.path.basename(f)[:-4]))
for path in files:
    df = pd.read_csv(path, low_memory=False,
                     usecols=["Participant", "Trial", "RecordingTime [ms]", "Category Right", "Index Right", X, Y])
    for col in ("Participant", X, Y, "RecordingTime [ms]"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Participant", X, Y, "RecordingTime [ms]"])
    for (pid, trial), g in df.groupby(["Participant", "Trial"], sort=True):
        for k in range(len(g) // MAX_POINTS):
            windows.setdefault(int(pid), []).append(
                (os.path.basename(path), trial, k * MAX_POINTS, g.iloc[k * MAX_POINTS:(k + 1) * MAX_POINTS]))

rows = []
counter = {"ASD": 0, "TD": 0}
for pid in sorted(windows):
    cls = label[pid]
    folder, prefix = ("ASD", "TS") if cls == "ASD" else ("non-ASD", "TC")
    picks = np.round(np.linspace(0, len(windows[pid]) - 1, WINDOWS_PER_CHILD)).astype(int)
    for w in picks:
        fname, trial, start, g = windows[pid][w]
        counter[cls] += 1
        name = f"{prefix}{counter[cls]:03d}_{pid}.png"
        samples = [GazeSample(x=r[X], y=r[Y], t_ms=r["RecordingTime [ms]"], category=str(r["Category Right"]))
                   for _, r in g.iterrows()]
        fixations = to_fixations(samples, g["Index Right"].astype(str).tolist())
        for arm in ("raw", "fixation"):
            os.makedirs(f"{OUT}/{arm}/Images/{folder}", exist_ok=True)
        render_original(samples, f"{OUT}/raw/Images/{folder}/{name}")
        render_fixation(fixations, f"{OUT}/fixation/Images/{folder}/{name}")
        rows.append({"image": name, "participant": pid, "class": cls, "file": fname, "trial": trial,
                     "start": start, "n_fixations": len(fixations),
                     "fixation_fraction": float(np.mean([s.category == "Fixation" for s in samples]))})
    print(f"P{pid} ({cls}): {len(windows[pid])} windows, picked {WINDOWS_PER_CHILD}", flush=True)

with open(f"{OUT}/windows.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"{len(rows)} paired images, {counter}")
