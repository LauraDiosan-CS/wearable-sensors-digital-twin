# CardiacTwin

An AI-enabled cardiac digital twin built from wearable ECG data (Advanced Machine Learning, 2026-2027).

Five agents replay a recording in 10-second windows: Signal Monitoring cleans each window and rejects
unusable ones, Twin Calibration fits a per-patient model of the heartbeat and scores how far each beat is
from it, Arrhythmia Detection labels the beats, Physiological Prediction forecasts the heart rate, and
Clinical Recommendation writes a short report with a priority. Data: MIT-BIH Arrhythmia and Noise Stress
Test databases (PhysioNet), with an inter-patient train/test split.

![The five agents and the data passed between them](documentation/presentation/img/diagram.png)

## Interface

The Dash interface reviews one recording as a Holter report (left) and has a demo mode that steps through
the agents on one window and replays the recording (right).

| Review | Demo |
|---|---|
| ![Recording review](documentation/presentation/img/review.png) | ![Demo mode](documentation/presentation/img/demo.png) |

## Repository

| Folder | Contents |
|---|---|
| [`app/`](app/) | code, experiments, tests and the interfaces; see [`app/README.md`](app/README.md) |
| [`documentation/`](documentation/) | report ([`main.pdf`](documentation/main.pdf)) and slides ([`presentation/slides.pdf`](documentation/presentation/slides.pdf)) |

## Quick start

From `app/`:
```bash
uv run scripts/download_data.py        # MIT-BIH data, about 120 MB
uv run scripts/run_denoising.py        # trains the Signal Monitoring autoencoder
uv run scripts/train_agent_models.py   # trains the Detection and Prediction models
uv run python -m ui_dash.app           # interface at http://127.0.0.1:8050
```

## Team

Marc Grec, Mihai Moldovan, Adrien-Jeno Lorincz
