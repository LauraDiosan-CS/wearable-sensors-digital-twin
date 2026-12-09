"""Why the Detection agent compares every beat with the same patient's recent beats (beat_context.py).

Supraventricular (S) beats were found poorly in new patients (F1 about 0.2 on DS2). This compares, with
leave-one-patient-out cross-validation on the DS1 (training) patients only, so DS2 stays untouched:
1. the Seminar 4 features (5 RR + 42 shape) with the Seminar 4 boosted trees;
2. the beat context features (RR relative to the patient's usual RR, shape minus the patient's usual beat,
   rhythm irregularity) with the same trees;
3. the beat context features with shallower, more regularized trees (tried, not used: they find more S
   beats but raise more false ones).
Each DS1 patient is labelled by a model trained on the other 21; the labels of all patients are then scored
together. Results go to outputs/supraventricular.json.

usage: python scripts/exp_supraventricular.py   (run from the app/ folder, after download_data.py; ~4 min)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from cardiactwin import beat_context as bc, classify as cl, data  # noqa: E402
from cardiactwin.style import save_json  # noqa: E402

Q = data.CLASSES.index("Q")


def shallow_trees(x, y):
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, min_samples_leaf=200,
                                          l2_regularization=1.0, class_weight="balanced", early_stopping=False,
                                          random_state=0).fit(x, y)


def leave_one_patient_out(x, y, records, train):
    pred = np.empty_like(y)
    for r in np.unique(records):
        test = records == r
        model = train(x[~test], y[~test])
        pred[test] = model.classes_[model.predict_proba(x[test]).argmax(axis=1)]
    return cl.metrics(y, pred)


def main():
    split = data.load_split(data.DS1)
    keep = split["labels"] != Q
    y, records = split["labels"][keep], split["record"][keep]
    seminar4, context = cl.features(split)[keep], bc.record_features(split)[keep]
    results = {}
    for name, x, train in (("seminar 4 features, seminar 4 trees", seminar4, cl.train_baseline),
                           ("beat context features, seminar 4 trees", context, cl.train_baseline),
                           ("beat context features, shallower trees", context, shallow_trees)):
        m = leave_one_patient_out(x, y, records, train)
        results[name] = m
        print(f"{name:40s} S: Se {m['S']['Se']:.3f} +P {m['S']['+P']:.3f} F1 {m['S']['F1']:.3f} | "
              f"V F1 {m['V']['F1']:.3f} | macro-F1 {m['macro_F1']:.3f}", flush=True)
    save_json(results, "supraventricular")


if __name__ == "__main__":
    main()
