"""Fairness check for the governance chapter: results per test patient, and by sex and age group.

The whole system runs on every DS2 record (as in scripts/run_agents.py). For each patient: ventricular
sensitivity and precision, the share of normal beats labelled normal, the share of beats labelled "?" or
rejected, and the priority of the clinical report. Age and sex come from the MIT-BIH record headers. Groups
are compared on all their beats pooled; with 21 patients the groups are small, so differences are a warning
sign to look at, not a measurement.

usage: python scripts/exp_fairness.py   (run from the app/ folder, after train_agent_models.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import wfdb  # noqa: E402

from cardiactwin import classify as cl, data  # noqa: E402
from cardiactwin.agents import run_record  # noqa: E402
from cardiactwin.agents.clinical import ClinicalAgent  # noqa: E402
from cardiactwin.style import save_json  # noqa: E402

N, V = data.CLASSES.index("N"), data.CLASSES.index("V")
AGE_SPLIT = 65


def patient_info(record: int) -> tuple[int | None, str | None]:
    words = wfdb.rdheader(str(data.DATA_DIR / "mitdb" / str(record))).comments[0].split()
    age = int(words[0]) if words and words[0].isdigit() else None
    sex = words[1] if len(words) > 1 and words[1] in ("M", "F") else None
    return age, sex


def index(labels) -> np.ndarray:
    return np.array([data.CLASSES.index(x) if x in data.CLASSES else -1 for x in labels])


def pooled(y: np.ndarray, p: np.ndarray) -> dict:
    m = cl.metrics(y, p)
    return {"beats": int(len(y)), "macro_F1": m["macro_F1"], "V_F1": m["V"]["F1"], "V_Se": m["V"]["Se"],
            "V_P": m["V"]["+P"], "S_F1": m["S"]["F1"], "N_kept": float(np.mean(p[y == N] == N)),
            "unlabelled_pct": float(100 * np.mean(p == -1))}


def main() -> None:
    patients, beats = [], {}
    for i, record in enumerate(data.DS2):
        state, agents, truth = run_record(record)
        y, p = index(truth), index(row["label"] for row in state.beat_log)
        report = next(a for a in agents if isinstance(a, ClinicalAgent)).report(state)
        age, sex = patient_info(record)
        beats[record] = (y, p)
        n_v = int(np.sum(y == V))
        patients.append({
            "record": record, "age": age, "sex": sex, "beats": int(len(y)), "V_beats": n_v,
            "V_Se": float(np.mean(p[y == V] == V)) if n_v else None,
            "V_P": float(np.mean(y[p == V] == V)) if np.any(p == V) else None,
            "N_kept": float(np.mean(p[y == N] == N)), "unsure_pct": float(100 * np.mean(p == -1)),
            "priority": report["priority"]})
        print(f"[{i + 1}/{len(data.DS2)}] record {record}: {age} {sex}, priority {report['priority']}", flush=True)

    def group(members) -> dict:
        y = np.concatenate([beats[r][0] for r in members])
        p = np.concatenate([beats[r][1] for r in members])
        return {"patients": len(members), **pooled(y, p)}

    groups = {
        "all": [x["record"] for x in patients],
        "men": [x["record"] for x in patients if x["sex"] == "M"],
        "women": [x["record"] for x in patients if x["sex"] == "F"],
        f"under {AGE_SPLIT}": [x["record"] for x in patients if x["age"] is not None and x["age"] < AGE_SPLIT],
        f"{AGE_SPLIT} or older": [x["record"] for x in patients if x["age"] is not None and x["age"] >= AGE_SPLIT],
    }
    result = {"patients": patients, "groups": {k: group(v) for k, v in groups.items() if v},
              "priorities": {lvl: sum(1 for x in patients if x["priority"] == lvl)
                             for lvl in ("urgent", "review", "routine")}}
    save_json(result, "fairness")
    for name, g in result["groups"].items():
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in g.items()})
    print("priorities", result["priorities"])


if __name__ == "__main__":
    main()
