# CardiacTwin app

Code for the AI-enabled cardiac digital twin (Advanced Machine Learning, 2026-2027).

## Setup

```bash
pip install -r requirements.txt
python scripts/download_data.py
```
or
```bash
uv run scripts/download_data.py
```

`download_data.py` downloads the MIT-BIH Arrhythmia and MIT-BIH Noise Stress Test databases from
PhysioNet (about 120 MB) into `data/` and caches the extracted beats. `data/` and `outputs/` are not
committed.

## Seminar 4 experiments

Run from this folder, in this order:

| Script | Agent | What it does |
|---|---|---|
| `scripts/eda.py` | data | class balance, beat shapes, RR timing, patient variability, noise examples |
| `scripts/run_denoising.py` | Signal Monitoring | band-pass filter vs convolutional denoising autoencoder |
| `scripts/run_classification.py` | Arrhythmia Detection | feature baseline vs 1-D CNN, inter-patient split |
| `scripts/run_forecasting.py` | Physiological Prediction | next-RR forecasting: persistence vs autoregression |
| `scripts/run_twin.py` | Twin Calibration | per-patient twin fit and deviation score |
| `scripts/run_ablation.py` | Twin + Detection | classifier with and without the deviation score |

Figures go to `../documentation/Fig/`, numbers to `outputs/*.json`.

## Multi-agent system

`cardiactwin/agents/` holds the agents and the orchestrator; the shared contract is `agents/state.py`.
Run the system with `python scripts/run_agents.py [record ...]` (default: all DS2 records); reports go
to `outputs/agents/`.

| Script | Agent | What it does |
|---|---|---|
| `scripts/run_agents.py` | all | runs the whole system on test records, saves each clinical report |
| `scripts/tune_cusum.py` | Twin Calibration | picks the drift CUSUM thresholds on the training patients (DS1) |
| `scripts/exp_drift.py` | Twin Calibration | E4: never / scheduled / drift-triggered recalibration, with and without an injected T-wave drift (DS2) |
| `scripts/exp_quality_gate.py` | Signal Monitoring | E1: band-pass only / autoencoder always / first quality gate / autoencoder + check, with recorded noise added to 30% of the test windows; `--tune` picks the thresholds on the training patients |
| `scripts/exp_abstention.py` | Arrhythmia Detection | E2: false ventricular alarms avoided, and beats lost, when the agent abstains below a probability threshold (DS2) |
| `scripts/exp_forecast_transformer.py` | Physiological Prediction | E3: small Transformer vs autoregression vs persistence for RR forecasting (DS2) |
| `scripts/exp_supraventricular.py` | Arrhythmia Detection | why each beat is compared with the patient's recent beats: leave-one-patient-out cross-validation on the training patients (DS1) |

`tune_cusum.py` and `exp_drift.py` run with the real Detection agent by default, so run
`scripts/train_agent_models.py` first. With `oracle` as argument they use the cardiologists' labels instead (a
perfect detector), which measures the twin's policy alone.

The Signal Monitoring agent cleans every window with the autoencoder trained by `scripts/run_denoising.py` (`outputs/denoiser.pt`); without it, windows are only band-passed and the agent logs that once.

The Clinical Recommendation agent writes its report as fixed lines of facts.
To add a short summary written by a local LLM above the facts, run [Ollama](https://ollama.com), pull a model and set:
```batch
set CARDIACTWIN_OLLAMA_MODEL=qwen2.5:7b
```
or, for a Claude model through the Anthropic API (`pip install anthropic`, key in `ANTHROPIC_API_KEY`; the report's
facts then leave the machine, never the ECG):
```batch
set CARDIACTWIN_ANTHROPIC_MODEL=claude-opus-5-5
```
The summary is labelled as written by a language model, and only added if it keeps the priority and adds no
number that is not in the report; otherwise only the facts are shown. The choice is written to the decision log.

## Tests

- `tests/test_twin_fit.py` checks the twin calibration on 9 synthetic beats with known parameters
(3 heart rates)
- `tests/test_agents_contract.py` checks the agent contract on a hand-made window
- `tests/test_twin_agent.py` checks the Twin Calibration agent (cold start, scoring, learning, the three
recalibration policies) on synthetic beats. None of them needs downloaded data. Run `pytest tests`.

## Interface

```bash
python scripts/train_agent_models.py   # once, so the Detection and Prediction agents have their models
streamlit run ui/app.py
```

Pick a test patient and press *Run agents*: the recording is replayed window by window and the page
shows the agents and the data between them, what each agent decided in the chosen window, the ECG with
every beat's label, and one tab per agent. Finished runs are kept in `outputs/ui_cache/`. Each file in
`ui/panels/` becomes a tab; `tests/test_ui.py` renders every panel on a hand-made run.

A second interface, built with Dash, shows one recording as a Holter report and has a demo mode that walks
through the agents on one window and replays the recording:
```bash
python -m ui_dash.app   # then open http://127.0.0.1:8050, or http://127.0.0.1:8050/?demo
```

## Layout

```
cardiactwin/
  data.py       loading, AAMI classes, inter-patient split (DS1 train / DS2 test), beats, RR features
  style.py      plotting style and output folders
  denoise.py    Signal Monitoring agent
  classify.py   Arrhythmia Detection agent
  forecast.py   Physiological Prediction agent
  twin.py       Twin Calibration agent (McSharry et al. 2003 ECG model)
  agents/       shared state, orchestrator, one file per agent
scripts/        one script per experiment
ui/             Streamlit interface: app.py, the agent diagram, one file per panel in panels/
ui_dash/        Dash interface: recording review and demo mode
tests/          checks that need no downloaded data
```
