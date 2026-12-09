"""Features that compare every beat with the same patient's recent beats, for the Detection agent.

Detection is trained on one group of patients (DS1) and used on others (DS2). Raw RR intervals and raw beat
shapes vary a lot from one person to the next, so on their own they find supraventricular (S) beats poorly.
These features describe a beat relative to the patient it comes from:
- rhythm: the beat's RR intervals divided by the patient's usual RR (the mean RR of the last LONG_RR_S
  seconds), and the next RR divided by the previous one;
- shape: the beat minus the patient's usual beat (the median of those of the previous TEMPLATE_BEATS beats that
  did not come early, so that frequent ectopic beats do not become the "usual" beat);
- irregularity: how irregular the last IRREGULAR_BEATS RR intervals are. During atrial fibrillation normal
  beats come at irregular times and look early, which is not what an S beat is.
Every value uses only the current beat and beats before it, so the agent can compute it while the
recording plays. `context_features` works on a whole record (training); `BeatContext` gives the same
numbers window by window (the agent).
"""
import numpy as np

from .classify import morphology

LONG_RR_S = 120.0     # the patient's usual RR: mean of the previous RR intervals over the last 2 minutes
TEMPLATE_BEATS = 50   # the patient's usual beat: median shape of the previous 50 beats that were not early
EARLY_RATIO = 0.9     # a beat is early if its previous RR is below 0.9 x the patient's usual RR
IRREGULAR_BEATS = 40  # irregularity of the rhythm over the previous 40 RR intervals
N_FEATURES = 5 + 4 + 42 + 2


def usual_rr(times: np.ndarray, pre: np.ndarray, start: int = 0) -> np.ndarray:
    """Mean RR interval before each beat (from `start` on) over the previous LONG_RR_S seconds; the first
    beats of a record, with fewer than 5 earlier intervals, use the beats they have."""
    out = np.empty(len(pre) - start)
    j = 0
    for i in range(start, len(pre)):
        while times[j] < times[i] - LONG_RR_S:
            j += 1
        prev = pre[j:i]
        if len(prev) < 5:
            prev = pre[max(0, i - 10):i + 1]
        out[i - start] = prev.mean()
    return out


def shape_difference(beats: np.ndarray, early: np.ndarray, start: int = 0) -> np.ndarray:
    """Each beat's downsampled shape (from `start` on) minus the median shape of the previous TEMPLATE_BEATS
    beats that were not early (all previous TEMPLATE_BEATS beats if fewer than 5 of them were not early)."""
    shapes = morphology(beats)
    out = np.empty((len(shapes) - start, shapes.shape[1]))
    for k in range(start, len(shapes)):
        lo = max(0, k - TEMPLATE_BEATS)
        previous = shapes[lo:k][~early[lo:k]]
        if len(previous) < 5:
            previous = shapes[lo:k] if k >= 5 else shapes[:max(k, 1)]
        out[k - start] = shapes[k] - np.median(previous, axis=0)
    return out


def irregularity(pre: np.ndarray, start: int = 0) -> np.ndarray:
    """From the last IRREGULAR_BEATS RR intervals up to each beat (from `start` on): the median change from one
    interval to the next, and the share of intervals more than 15% away from their median (both relative to
    the median)."""
    out = np.zeros((len(pre) - start, 2))
    for k in range(start, len(pre)):
        w = pre[max(0, k - IRREGULAR_BEATS):k + 1]
        med = np.median(w)
        out[k - start] = [np.median(np.abs(np.diff(w))) / med if len(w) > 2 else 0.0, np.mean(np.abs(w - med) > 0.15 * med)]
    return out


def context_features(times, pre, post, local, beats) -> np.ndarray:
    """(n_beats, N_FEATURES) for consecutive beats of one record: 5 RR features (as in Seminar 4), 4 RR
    features relative to the patient's usual RR, 42 shape differences and 2 irregularity values."""
    return _features(times, pre, post, local, beats, 0, np.zeros(0, bool))[0]


def _features(times, pre, post, local, beats, start: int, early_before: np.ndarray):
    """context_features of the beats from `start` on (the earlier ones are only looked back at, and
    `early_before` says which of them were early), and which of the new beats are early."""
    times, pre, post, local = (np.asarray(a, dtype=np.float64) for a in (times, pre, post, local))
    usual = usual_rr(times, pre, start)
    p, q, loc = pre[start:], post[start:], local[start:]
    early = p < EARLY_RATIO * usual
    rr = np.stack([p, q, loc, p / loc, q / loc, p / usual, q / usual, loc / usual, q / p], axis=1)
    shape = shape_difference(np.asarray(beats), np.concatenate([early_before, early]), start)
    return np.concatenate([rr, shape, irregularity(pre, start)], axis=1).astype(np.float32), early


def record_features(split: dict) -> np.ndarray:
    """context_features for a split made by data.load_split, record by record (records are not mixed)."""
    out = np.empty((len(split["labels"]), N_FEATURES), np.float32)
    for r in dict.fromkeys(split["record"].tolist()):  # records in their order in the split
        m = split["record"] == r
        out[m] = context_features(split["time_s"][m], split["pre_rr"][m], split["post_rr"][m],
                                  split["local_rr"][m], split["beats"][m])
    return out


class BeatContext:
    """context_features computed window by window: keeps just enough of the earlier beats (the last LONG_RR_S
    seconds and at least the last TEMPLATE_BEATS beats) to give exactly what the whole record would give."""

    def __init__(self) -> None:
        self.times = np.empty(0)
        self.pre = np.empty(0)
        self.post = np.empty(0)
        self.local = np.empty(0)
        self.beats: np.ndarray | None = None
        self.early = np.zeros(0, bool)

    def features(self, times, pre, post, local, beats) -> np.ndarray:
        """Features of the given (new, consecutive) beats; they are then remembered for the next windows."""
        n = len(times)
        beats = np.asarray(beats, dtype=np.float64)
        old = self.beats if self.beats is not None else np.empty((0, beats.shape[1]))
        all_times = np.concatenate([self.times, times])
        all_pre, all_post = np.concatenate([self.pre, pre]), np.concatenate([self.post, post])
        all_local, all_beats = np.concatenate([self.local, local]), np.concatenate([old, beats])
        x, early = _features(all_times, all_pre, all_post, all_local, all_beats, len(all_times) - n, self.early)
        keep = max(int(np.sum(all_times >= all_times[-1] - LONG_RR_S)) + 10, TEMPLATE_BEATS, IRREGULAR_BEATS + 1)
        self.times, self.pre, self.post, self.local = (a[-keep:] for a in (all_times, all_pre, all_post, all_local))
        self.beats, self.early = all_beats[-keep:], np.concatenate([self.early, early])[-keep:]
        return x
