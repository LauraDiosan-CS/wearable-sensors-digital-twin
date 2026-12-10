"""Signal Monitoring agent: cleans every window, scores how clean the result is, and rejects the windows that are
still unusable.

Policy ("check", the default)
- Every window is band-passed and then cleaned by the denoising autoencoder (denoise.py).
- Quality: every beat of the cleaned window is compared with up to two templates, the medians of the two largest
  groups of mutually similar beats. Quality = share of beats whose correlation with one of the templates is
  above CORR_MIN. Regular ectopic beats (a run of V beats, bigeminy) form the second group; beats distorted by
  noise match neither.
- quality < Q_REJECT: the window is rejected and the three middle agents skip it.
- Without a trained autoencoder (outputs/denoiser.pt, from scripts/run_denoising.py) the window is cleaned with
  the band-pass only, and the agent says so once in the log.

Other policies, compared in experiment E1 (scripts/exp_quality_gate.py): "bandpass" and "autoencoder" clean
every window one way and never reject; "gate" was the first design, which chose the cleaning from the quality of
the band-passed beats (band-pass only from Q_HIGH, the autoencoder from Q_LOW, rejection below). E1 showed that
the autoencoder helps on every window and that rejecting on the band-passed quality loses real beats.
All thresholds were chosen on the training patients only (scripts/exp_quality_gate.py --tune).

Writes: state.quality, state.usable, state.beats.
"""
from functools import cache
from pathlib import Path
from typing import Literal, override

import numpy as np
import torch

from .. import data, denoise as dn
from .state import BEAT_LEN, Agent, FloatArray, PatientState

type Policy = Literal["check", "gate", "bandpass", "autoencoder"]

CORR_MIN = 0.8     # a beat matches a template above this correlation
MIN_SECOND = 2     # beats needed to form a second template
Q_REJECT = 0.59    # "check": quality after cleaning below this rejects the window (1st percentile, clean windows)
Q_HIGH = 0.75      # "gate": band-passed quality at or above this, band-pass only (5th percentile, clean windows)
Q_LOW = 0.53       # "gate": band-passed quality below this rejects the window (1st percentile, clean windows)
DENOISER_FILE = data.APP_DIR / "outputs" / "denoiser.pt"


@cache
def load_denoiser(path: Path = DENOISER_FILE):
    """The trained autoencoder, or None if scripts/run_denoising.py has not run."""
    if not path.exists():
        return None
    model = dn.DenoisingAutoencoder()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


def cut_beats(signal: FloatArray, r_peaks) -> FloatArray:
    return (np.stack([signal[r - data.PRE:r + data.POST] for r in r_peaks]) if len(r_peaks)
            else np.empty((0, BEAT_LEN)))


def beat_quality(beats: FloatArray) -> tuple[float, FloatArray]:
    """Quality of a window (share of beats that match a template) and every beat's best correlation.

    Templates are found by clustering, not as the median of all beats: with as many ventricular as normal beats
    (bigeminy) that median is a blend of both shapes that matches neither. The first template is the median of
    the largest group of mutually similar beats; the second, if at least MIN_SECOND beats are left over, the
    median of the largest such group among them.
    """
    n = len(beats)
    if n < 2:
        return 1.0, np.ones(n)
    centred = beats - beats.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centred, axis=1) + 1e-12
    similar = (centred @ centred.T) / np.outer(norms, norms) > CORR_MIN

    def corr(template: FloatArray) -> FloatArray:
        t = template - template.mean()
        return centred @ t / (norms * (np.linalg.norm(t) + 1e-12))

    best = np.full(n, -1.0)
    left = np.arange(n)
    for k in range(2):
        if k == 1 and len(left) < MIN_SECOND:
            break
        group_size = similar[np.ix_(left, left)].sum(axis=1)
        centre = left[np.argmax(group_size)]
        members = left[similar[centre, left]]
        if k == 1 and len(members) < MIN_SECOND:
            break
        best = np.maximum(best, corr(np.median(beats[members], axis=0)))
        left = np.flatnonzero(best <= CORR_MIN)
    return float(np.mean(best > CORR_MIN)), best


class SignalMonitoringAgent(Agent):
    name = "signal"

    def __init__(self, policy: Policy = "check", denoiser=None) -> None:
        """`policy`: "check" (the policy above), or one of the others compared in experiment E1.
        `denoiser`: a trained autoencoder; None loads it from disk."""
        self.policy = policy
        self.denoiser = denoiser if denoiser is not None else load_denoiser()
        self.warned = False
        self.last: dict = {}

    def _method(self, quality: float) -> str:
        """How to clean a window, from the quality of its band-passed beats ("check" decides on rejection later)."""
        if self.policy == "bandpass":
            return "band-pass"
        if self.policy in ("autoencoder", "check"):
            return "autoencoder"
        if quality < Q_LOW:
            return "reject"
        return "band-pass" if quality >= Q_HIGH else "autoencoder"

    @override
    def step(self, state: PatientState) -> None:
        assert state.window is not None
        w = state.window
        clean = data.bandpass(w.signal)
        beats = cut_beats(clean, w.r_peaks)
        quality, corr = beat_quality(beats)
        method = self._method(quality) if len(beats) else "band-pass"
        if method == "autoencoder" and self.denoiser is None:
            method = "band-pass"
            if not self.warned:
                self.warned = True
                state.decide(self.name, "fallback", "no trained autoencoder (outputs/denoiser.pt), band-pass only")
        if method == "autoencoder":
            clean = dn.denoise_signal(self.denoiser, clean)
            beats = cut_beats(clean, w.r_peaks)
        if self.policy == "check" and len(beats):
            quality, corr = beat_quality(beats)  # judged after cleaning
            if quality < Q_REJECT:
                method = "reject"
        matched = f"{int(np.sum(corr > CORR_MIN))} of {len(beats)} beats match a template"
        cleaned = "band-pass and autoencoder" if method != "band-pass" else "band-pass only"
        if method == "reject":
            state.usable = False
            limit = f"Q_REJECT {Q_REJECT:g} after cleaning" if self.policy == "check" else f"Q_LOW {Q_LOW:g}"
            state.decide(self.name, "reject", f"quality {quality:.2f} < {limit}: {matched}")
        elif self.policy == "gate" and method == "autoencoder":
            state.decide(self.name, "denoise", f"quality {quality:.2f}, below Q_HIGH {Q_HIGH:g}: {cleaned} ({matched})")
        else:
            state.decide(self.name, "accept", f"quality {quality:.2f}: {cleaned} ({matched})")
        state.quality = round(quality, 3) if len(beats) else None
        state.beats = beats
        self.last = {"method": "rejected" if method == "reject" else method, "clean": clean.astype(np.float32),
                     "corr": corr.astype(np.float32)}

    def snapshot(self) -> dict:
        """For the interface: how this window was cleaned, the cleaned signal and each beat's best correlation."""
        return dict(self.last)
