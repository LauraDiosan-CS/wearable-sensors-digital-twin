"""Train the models the Detection and Prediction agents load, on the DS1 (training) patients only.

- detection.joblib: two gradient-boosted tree models on N, S, V and F beats (Q is left out, so the
  probabilities have exactly the contract's four columns): "plain" (53 features, each beat compared with the
  same patient's recent beats, see cardiactwin/beat_context.py) and "twin" (the same plus the log of the
  twin's deviation score, trained on beats after the 5-minute calibration).
- prediction.joblib: a ridge autoregressive model that predicts the mean RR interval of the next minute
  from the last 20 RR intervals.
Both are checked on the DS2 (test) patients; the numbers go to outputs/agent_models.json.

usage: python scripts/train_agent_models.py   (run from the app/ folder, after download_data.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from cardiactwin import beat_context as bc, classify as cl, data, forecast as fc, twin  # noqa: E402
from cardiactwin.agents import detection, prediction  # noqa: E402
from cardiactwin.style import OUT_DIR, save_json  # noqa: E402

Q = data.CLASSES.index("Q")


def deviations(records):
    """The twin's deviation score of every beat, as the Twin agent computes it after calibration."""
    cached = OUT_DIR / "twin_deviation.npz"
    dev = dict(np.load(cached)) if cached.exists() else {}
    out = []
    for r in records:
        key = f"{r}_d_twin"
        if key not in dev:
            print(f"  calibrating the twin of record {r}", flush=True)
            dev[key] = twin.calibrate_record(data.extract_beats(r))["d_twin"]
        out.append(dev[key])
    return np.concatenate(out)


def minute_windows(records):
    """Last WINDOW RR intervals -> mean RR interval of the next HORIZON_S seconds (all in seconds)."""
    xs, ys = [], []
    for r in records:
        rr = data.extract_beats(r)["rr_all"].astype(np.float64)
        start = np.concatenate([[0.0], np.cumsum(rr)])  # start[k] = time at which interval k begins
        for k in range(fc.WINDOW, len(rr)):
            j = int(np.searchsorted(start, start[k] + prediction.HORIZON_S))
            if j > len(rr):
                break
            xs.append(rr[k - fc.WINDOW:k])
            ys.append(rr[k:j].mean())
    return np.asarray(xs), np.asarray(ys)


def main():
    out_dir = detection.MODEL_FILE.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    # Detection: plain model on all training beats, twin model on training beats after the calibration
    train, test = data.load_split(data.DS1), data.load_split(data.DS2)
    dev_train, dev_test = deviations(data.DS1), deviations(data.DS2)
    x_train, x_test = bc.record_features(train), bc.record_features(test)  # whole records: features look back
    keep = train["labels"] != Q
    plain = cl.train_baseline(x_train[keep], train["labels"][keep])
    late = keep & cl.after_calibration(train)
    twin_model = cl.train_baseline(np.column_stack([x_train[late], np.log(dev_train[late])]), train["labels"][late])
    assert list(plain.classes_) == list(twin_model.classes_) == [0, 1, 2, 3]
    joblib.dump({"plain": plain, "twin": twin_model}, detection.MODEL_FILE)

    mte = cl.after_calibration(test)
    for name, model, x in (("plain", plain, x_test[mte]),
                           ("twin", twin_model, np.column_stack([x_test[mte], np.log(dev_test[mte])]))):
        m = cl.metrics(test["labels"][mte], model.predict(x))
        results[f"detection_{name}"] = {"macro_F1": m["macro_F1"], **{c: m[c] for c in cl.EVAL_CLASSES}}
        print(f"detection {name}: macro-F1 {m['macro_F1']:.3f}, S F1 {m['S']['F1']:.3f}, "
              f"V F1 {m['V']['F1']:.3f}", flush=True)

    # Prediction: mean heart rate over the next minute
    xtr, ytr = minute_windows(data.DS1)
    xte, yte = minute_windows(data.DS2)
    ar = fc.fit_ar(xtr, ytr)
    joblib.dump(ar, prediction.MODEL_FILE)
    hr_true = 60.0 / yte
    hr_ar = 60.0 / fc.predict_ar(ar, xte)
    hr_now = 60.0 / xte[:, -fc.HORIZON:].mean(axis=1)  # persistence: the heart rate of the last 10 beats
    results["prediction_next_minute"] = {
        "train_windows": int(len(xtr)), "test_windows": int(len(xte)),
        "autoregressive_mae_bpm": float(np.mean(np.abs(hr_ar - hr_true))),
        "persistence_mae_bpm": float(np.mean(np.abs(hr_now - hr_true))),
    }
    print("prediction", results["prediction_next_minute"], flush=True)
    save_json(results, "agent_models")
    print(f"saved {detection.MODEL_FILE.name} and {prediction.MODEL_FILE.name} to {out_dir}")


if __name__ == "__main__":
    main()
