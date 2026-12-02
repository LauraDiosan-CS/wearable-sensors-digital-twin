"""Experiment E3: a small Transformer encoder for RR forecasting vs the autoregressive model and persistence.

Same windows, targets and patient split as Seminar 4 (forecast.py): from the last 20 RR intervals, predict
the next interval and the mean of the next 10. The Transformer trains on 18 DS1 patients and picks its
stopping epoch on the other 4 DS1 patients; the test patients (DS2) are only used for the final numbers.

usage: python scripts/exp_forecast_transformer.py   (run from the app/ folder)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from cardiactwin import data, forecast as fc  # noqa: E402
from cardiactwin.style import plt, save_fig, save_json  # noqa: E402

SEEDS = (0, 1, 2)
VAL_RECORDS = [215, 220, 223, 230]  # DS1 patients held out to choose the stopping epoch
MAX_EPOCHS = 30
PATIENCE = 4  # stop after this many epochs without a better validation loss
BATCH = 256
LR = 1e-3
COLORS = {"Persistence": "#257de0", "Autoregressive": "#f47230", "Transformer": "#00b894"}


class RRTransformer(nn.Module):
    """Each of the 20 relative RR intervals is one token; the last token's output predicts both targets."""

    def __init__(self, window: int = fc.WINDOW, d_model: int = 32, heads: int = 4, layers: int = 2,
                 ff: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.embed = nn.Linear(1, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))  # learned position of each interval
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d_model, 2)  # next RR and mean of the next HORIZON, relative to the window mean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.embed(x.unsqueeze(-1)) + self.pos)
        return self.head(h[:, -1])


def relative_xy(x, y1, yh):
    """Windows and both targets divided by each window's mean (the same trick as the AR model)."""
    xr, m = fc.relative(x)
    y = np.stack([y1 / m, yh / m], axis=1)
    return torch.tensor(xr, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), m


def train_transformer(seed, train, val, log=print):
    torch.manual_seed(seed)
    xtr, ytr, _ = relative_xy(*train)
    xva, yva, _ = relative_xy(*val)
    model = RRTransformer()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()  # the same squared loss the ridge model minimises
    best, best_state, best_epoch, waited = np.inf, None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(model(xtr[idx]), ytr[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(xva), yva))
        log(f"seed {seed} epoch {epoch}: validation loss {val_loss:.5f}")
        if val_loss < best:
            best, best_epoch, waited = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best_epoch


def predict_transformer(model, x):
    xr, m = fc.relative(x)
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(xr, dtype=torch.float32)).numpy()
    return out[:, 0] * m, out[:, 1] * m


def mae_ms(y, p):
    return float(np.mean(np.abs(y - p)) * 1000)


def main():
    fit_records = [r for r in data.DS1 if r not in VAL_RECORDS]
    train, val = fc.windows(fit_records), fc.windows(VAL_RECORDS)
    xall, y1all, yhall = fc.windows(data.DS1)
    xte, y1te, yhte = fc.windows(data.DS2)
    print(f"windows: train {len(train[0])}, validation {len(val[0])}, test {len(xte)}", flush=True)

    results = {"test_windows": int(len(xte)), "validation_records": VAL_RECORDS, "seeds": list(SEEDS)}
    results["persistence"] = {"next_beat_mae_ms": mae_ms(y1te, fc.persistence(xte, 1)),
                              "next_10_beats_mae_ms": mae_ms(yhte, fc.persistence(xte, fc.HORIZON))}
    results["autoregressive"] = {"next_beat_mae_ms": mae_ms(y1te, fc.predict_ar(fc.fit_ar(xall, y1all), xte)),
                                 "next_10_beats_mae_ms": mae_ms(yhte, fc.predict_ar(fc.fit_ar(xall, yhall), xte))}
    runs = []
    for seed in SEEDS:
        model, epoch = train_transformer(seed, train, val, log=lambda m: print(m, flush=True))
        p1, ph = predict_transformer(model, xte)
        runs.append({"seed": seed, "best_epoch": epoch,
                     "next_beat_mae_ms": mae_ms(y1te, p1), "next_10_beats_mae_ms": mae_ms(yhte, ph)})
        print("transformer", runs[-1], flush=True)
    results["transformer_runs"] = runs
    results["transformer"] = {
        k: float(np.mean([r[k] for r in runs])) for k in ("next_beat_mae_ms", "next_10_beats_mae_ms")}
    results["transformer_std"] = {
        k: float(np.std([r[k] for r in runs])) for k in ("next_beat_mae_ms", "next_10_beats_mae_ms")}
    results["transformer_parameters"] = int(sum(p.numel() for p in RRTransformer().parameters()))
    save_json(results, "forecast_transformer")
    print({k: results[k] for k in ("persistence", "autoregressive", "transformer", "transformer_std")})
    plot(results)


def plot(results):
    """Test error of the three methods, one panel per target; the Transformer's bar shows the seed spread."""
    methods = ["Persistence", "Autoregressive", "Transformer"]
    keys = {"Persistence": "persistence", "Autoregressive": "autoregressive", "Transformer": "transformer"}
    ticks = ["Persistence", "Auto-\nregressive", "Transformer"]
    fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.5), gridspec_kw={"wspace": 0.35})
    for ax, (target, title) in zip(axs, [("next_beat_mae_ms", "next RR interval"),
                                         ("next_10_beats_mae_ms", "mean of the next 10 RR intervals")]):
        vals = [results[keys[m]][target] for m in methods]
        err = results["transformer_std"][target]
        top = max(vals) * 1.2
        ax.bar(range(3), vals, width=0.6, color=[COLORS[m] for m in methods], edgecolor="white", linewidth=1)
        ax.errorbar(2, vals[2], yerr=err, color="#191919", capsize=3, linewidth=1)
        for i, v in enumerate(vals):
            ax.text(i, v + (err if i == 2 else 0) + 0.02 * top, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=8, color="#191919")
        ax.set_xticks(range(3), ticks, fontsize=8)
        ax.set_title(title)
        ax.set_ylabel("mean absolute error (ms)")
        ax.set_ylim(0, top)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
    save_fig(fig, "s6_forecast_transformer")


if __name__ == "__main__":
    if "--plot" in sys.argv:  # redraw the figure from saved results, without training again
        import json
        from cardiactwin.style import OUT_DIR
        plot(json.loads((OUT_DIR / "forecast_transformer.json").read_text()))
    else:
        main()
