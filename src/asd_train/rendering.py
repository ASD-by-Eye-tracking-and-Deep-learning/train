"""T31 -- reimplementation of the ORIGINAL ML4Autism scanpath-rendering
algorithm (Carette et al. 2018 IEEE ICDIM Sec III.D; Carette/Elbattah 2019
HEALTHINF Sec 3.4), confirmed by reading both papers directly -- no public
source code exists anywhere for this (T30, ``record.md`` Decision #20).

Deliberately separate from ``app/api/diagnose.py`` (the team's own deploy-time
webcam approximation) -- this module targets the SMI raw-export format the
547 *training* images were actually rendered from, and is meant to be
validated against those real images (T31) before informing any change to the
deployed app (T32).

Exact spec, quoted from the papers (not guessed):
- "A line is drawn for each transition from position [x(t), y(t)] to
  [x(t+1), y(t+1)]."
- RGB = (velocity, acceleration, jerk) at instant t. No smoothing of any
  kind is mentioned in either paper -- the EMA step in ``app/api/diagnose.py``
  is this team's own addition for noisier webcam input, confirmed not part
  of the original algorithm.
- "All values were capped to one-quarter of the diagonal length of the
  screen" -- a FIXED cap, not per-trial min-max (unlike the current app
  code). The recording screen was 1280x1024, so
  cap = sqrt(1280**2 + 1024**2) / 4.
- "The images constructed were vertically mirrored as the y origin was
  located at the bottom of the screen."
- Exactly 200 consecutive coordinates per image.
- Matplotlib, black background, 640x480 output.

Open question this module's validation (T31) is meant to resolve empirically,
not assume: whether velocity/acceleration/jerk are computed against the raw
per-sample SMI timestamps (this module's default) or per-sample-index with
unit time step -- the papers don't specify units precisely enough to know
which the original implementation used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Recording screen resolution both original papers report (1280x1024),
# NOT the 640x480 output image size -- confirmed via direct quote, see
# module docstring and record.md Decision #20.
RECORDING_SCREEN_W = 1280
RECORDING_SCREEN_H = 1024
CAP = math.sqrt(RECORDING_SCREEN_W**2 + RECORDING_SCREEN_H**2) / 4  # ~409.9

OUTPUT_SIZE = (640, 480)  # (width, height), matches the real dataset images
MAX_POINTS = 200
FIXATION_COLOR = (0.0, 1.0, 1.0)  # cyan; see render_original


@dataclass
class GazeSample:
    x: float
    y: float
    t_ms: float
    category: str = ""  # SMI "Category <eye>": Fixation / Saccade / Blink / ...


def load_trial(
    csv_path: str, trial: str, eye: str = "Right", participant: int | None = None, start: int = 0
) -> list[GazeSample]:
    """Load one trial's raw gaze samples from an SMI export CSV
    (``data/mahmoud-dataset/Eye-tracking Output/*.csv``), filtered to a
    single ``Trial`` column value. Drops rows with missing/non-numeric POR
    coordinates (SMI marks blinks/track-loss as ``-`` or blank).

    ``participant``: the public export (Figshare 20113592) holds several
    children per file and trial, identified by the ``Participant`` column —
    without this filter, samples of different children get concatenated.
    ``start``: offset of the ``MAX_POINTS`` window within the trial.

    NOTE (T16, ADR 0003 addendum / ADR 0009): this per-trial loader is only
    right for T11's geometry checks. The original images were drawn from each
    child's samples joined in CSV row order across trials, with off-screen
    points (outside 0<x<1280, 0<y<1024) dropped; new renders should build
    windows that way (see scripts/render_fixation_drop_v2_t16.py)."""
    df = pd.read_csv(csv_path, low_memory=False)
    df = df[df["Trial"] == trial]
    if participant is not None:
        df = df[pd.to_numeric(df["Participant"], errors="coerce") == participant]
    x_col, y_col = f"Point of Regard {eye} X [px]", f"Point of Regard {eye} Y [px]"
    cat_col = f"Category {eye}"
    category = df[cat_col].astype(str)
    df = df[[x_col, y_col, "RecordingTime [ms]"]].apply(pd.to_numeric, errors="coerce")
    df["category"] = category
    df = df.dropna()
    samples = [
        GazeSample(x=row[x_col], y=row[y_col], t_ms=row["RecordingTime [ms]"], category=row["category"])
        for _, row in df.iterrows()
    ]
    return samples[start : start + MAX_POINTS]


def compute_kinematics(
    samples: list[GazeSample], time_unit: str = "sample"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Velocity/acceleration/jerk via finite differences on raw (unsmoothed)
    samples -- no EMA, matching the original papers (see module docstring).
    Returns arrays aligned to segments (length len(samples)-1 for velocity,
    shorter for acceleration/jerk since each derivative drops one point).

    ``time_unit``: neither paper specifies the exact time unit used for the
    derivatives precisely enough to know for certain (T31 open question, see
    module docstring) -- tested empirically against real images:
    - "ms": divide by real ``RecordingTime [ms]`` deltas each derivative
      step. Produces acceleration/jerk many orders of magnitude smaller than
      velocity (compounding division by small ms deltas), which does not
      match the real images' observed per-channel intensities (R/G/B maxima
      all in a comparable 0-255 range) -- tested and rejected.
    - "sample" (default): dt=1 (raw per-sample-index differencing, no time
      normalization) -- since SMI's sampling rate is approximately constant,
      this is a constant-factor rescaling of true time-based derivatives.
      Produces velocity/acceleration/jerk magnitudes in the same
      hundreds-of-pixels order as the fixed cap (``CAP`` ~409.9), consistent
      with a single shared cap making sense across all three channels.
    """
    n = len(samples)
    velocity = np.zeros(n - 1)
    for i in range(n - 1):
        dx = samples[i + 1].x - samples[i].x
        dy = samples[i + 1].y - samples[i].y
        if time_unit == "ms":
            dt = max(samples[i + 1].t_ms - samples[i].t_ms, 1e-6)
        else:
            dt = 1.0
        velocity[i] = math.hypot(dx, dy) / dt

    acceleration = np.zeros(max(n - 2, 0))
    for i in range(len(acceleration)):
        if time_unit == "ms":
            dt = max(samples[i + 2].t_ms - samples[i + 1].t_ms, 1e-6)
        else:
            dt = 1.0
        acceleration[i] = (velocity[i + 1] - velocity[i]) / dt

    jerk = np.zeros(max(n - 3, 0))
    for i in range(len(jerk)):
        if time_unit == "ms":
            dt = max(samples[i + 3].t_ms - samples[i + 2].t_ms, 1e-6)
        else:
            dt = 1.0
        jerk[i] = (acceleration[i + 1] - acceleration[i]) / dt

    return velocity, acceleration, jerk


def render_original(samples: list[GazeSample], output_path: str, time_unit: str = "sample") -> None:
    """Render one trial's raw gaze samples using the confirmed original
    spec: line per transition, RGB=(velocity,acceleration,jerk) capped at a
    FIXED 1/4-screen-diagonal bound, vertically mirrored, black background,
    Matplotlib, 640x480 output. See ``compute_kinematics`` for ``time_unit``."""
    velocity, acceleration, jerk = compute_kinematics(samples, time_unit=time_unit)

    fig_w, fig_h = OUTPUT_SIZE[0] / 100, OUTPUT_SIZE[1] / 100
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=100)
    ax.set_facecolor("black")
    fig.patch.set_facecolor("black")
    ax.set_xlim(0, RECORDING_SCREEN_W)
    # Raw SMI y (0 = screen top) plotted on a y-up axis IS the papers'
    # "vertical mirror". T11 (scripts/validate_rendering_t11_participant.py)
    # confirmed this against the real images; the earlier invert_yaxis()
    # undid the mirror and matched no child better than chance.
    ax.set_ylim(0, RECORDING_SCREEN_H)
    ax.axis("off")

    n_segments = len(velocity)
    for i in range(n_segments):
        v = velocity[i]
        a = acceleration[i - 1] if 0 <= i - 1 < len(acceleration) else 0.0
        j = jerk[i - 2] if 0 <= i - 2 < len(jerk) else 0.0

        p1, p2 = samples[i], samples[i + 1]
        if p1.category == "Fixation" and p2.category == "Fixation":
            # T11 (scripts/validate_rendering_t11_fixation.py): fixation
            # transitions in the real images have R≈0, G≈B (Spearman 0.98) —
            # one fixed cyan, taken from SMI's own label, not from kinematics.
            color = FIXATION_COLOR
        else:
            color = (min(abs(v) / CAP, 1.0), min(abs(a) / CAP, 1.0), min(abs(j) / CAP, 1.0))
        ax.plot([p1.x, p2.x], [p1.y, p2.y], color=color, linewidth=1)

    # No subplots_adjust: the real images keep Matplotlib's default axes box
    # (left=0.125, right=0.9, bottom=0.11, top=0.88) with the axes hidden —
    # every line pixel of the 547 images lies inside x 80-576, y 58-427 px.
    fig.savefig(output_path, facecolor="black")
    plt.close(fig)


@dataclass
class Fixation:
    x: float
    y: float
    duration_ms: float


def to_fixations(samples: list[GazeSample], index: list[str]) -> list[Fixation]:
    """Collapse raw samples into fixation events, keeping only what a
    fixation-level dataset (x, y, duration) provides: consecutive samples
    labelled ``Fixation`` by SMI with the same event index (``Index <eye>``,
    aligned with ``samples``) become one fixation at their mean position;
    duration = last - first sample time. Non-fixation samples are dropped."""
    fixations, run = [], []
    for s, idx in zip(samples, index):
        if run and (s.category != "Fixation" or idx != run[-1][1]):
            fixations.append(run)
            run = []
        if s.category == "Fixation":
            run.append((s, idx))
    if run:
        fixations.append(run)
    return [
        Fixation(
            x=float(np.mean([s.x for s, _ in r])),
            y=float(np.mean([s.y for s, _ in r])),
            duration_ms=r[-1][0].t_ms - r[0][0].t_ms,
        )
        for r in fixations
    ]


def render_fixation(fixations: list[Fixation], output_path: str) -> None:
    """T16 fixation-level counterpart of ``render_original`` (same canvas,
    axes box, limits and mirror): lines between consecutive fixation centres
    coloured by (velocity, acceleration, jerk)/CAP over the fixation sequence
    (dt=1 per step), plus one cyan dot per fixation with area duration_ms/4.
    Fixed in the pre-registered protocol
    (repos/doc notes/dataset-expansion/fixation-drop-protocol.md)."""
    fig_w, fig_h = OUTPUT_SIZE[0] / 100, OUTPUT_SIZE[1] / 100
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=100)
    ax.set_facecolor("black")
    fig.patch.set_facecolor("black")
    ax.set_xlim(0, RECORDING_SCREEN_W)
    ax.set_ylim(0, RECORDING_SCREEN_H)
    ax.axis("off")

    if len(fixations) >= 2:
        centres = [GazeSample(x=f.x, y=f.y, t_ms=0.0) for f in fixations]
        velocity, acceleration, jerk = compute_kinematics(centres)
        for i in range(len(velocity)):
            a = acceleration[i - 1] if 0 <= i - 1 < len(acceleration) else 0.0
            j = jerk[i - 2] if 0 <= i - 2 < len(jerk) else 0.0
            color = (min(abs(velocity[i]) / CAP, 1.0), min(abs(a) / CAP, 1.0), min(abs(j) / CAP, 1.0))
            ax.plot([centres[i].x, centres[i + 1].x], [centres[i].y, centres[i + 1].y], color=color, linewidth=1)
    if fixations:
        ax.scatter(
            [f.x for f in fixations], [f.y for f in fixations],
            s=[f.duration_ms / 4 for f in fixations], color=FIXATION_COLOR, linewidths=0,
        )

    fig.savefig(output_path, facecolor="black")
    plt.close(fig)
