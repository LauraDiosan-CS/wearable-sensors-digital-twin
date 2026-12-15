"""The five agents and the data that flows between them, drawn as an SVG for one window.

Same layout as the Streamlit diagram (ui/diagram.py): the wearable on the left, Signal Monitoring, the three agents
that work on the beats, Clinical Recommendation and the clinician on the right. Solid arrows carry data forward
within a window; the dashed arrow is the feedback from Detection to the Twin, which learns from confidently normal
beats. Agents that skip a rejected window are hatched.

For the demo one box can be marked as active: it is drawn in ink, and the arrows into and out of it stay at full
strength while the others fade.
"""
import html
from collections import Counter

import numpy as np

from .tokens import FONT_MONO, FONT_SANS, hex_color

INK, MUTED, RULE, PANEL, FOCUS = (hex_color(k) for k in ("ink", "ink-2", "rule", "panel", "focus"))
HATCH = hex_color("rejected")
W, H = 1166, 366
BOX = {  # x, y, width, height
    "wearable": (16, 140, 120, 76),
    "signal": (186, 140, 196, 76),
    "twin": (456, 14, 224, 76),
    "detection": (456, 140, 224, 76),
    "prediction": (456, 254, 224, 76),
    "clinical": (770, 140, 210, 76),
    "clinician": (1030, 140, 120, 76),
}
TITLES = {"wearable": "Wearable ECG", "signal": "Signal Monitoring", "twin": "Twin Calibration",
          "detection": "Arrhythmia Detection", "prediction": "Physiological Prediction",
          "clinical": "Clinical Recommendation", "clinician": "Clinician"}
MIDDLE = ("twin", "detection", "prediction")   # skip a window Signal Monitoring rejected


def details(s, alerts_so_far: Counter) -> dict[str, str]:
    """One line per box: what it did in this window (parts separated by " · " wrap onto two rows)."""
    out = {"wearable": f"10 s window · {s.t_start:.0f}-{s.t_end:.0f} s", "clinician": "reads · decides"}
    q = "" if s.quality is None else f"quality {s.quality:.2f} · "
    out["signal"] = q + ("accepted" if s.usable else "rejected")
    if s.usable:
        twin = "collecting beats" if s.deviation is None else f"median deviation {np.median(s.deviation):.2f}"
        out["twin"] = f"{s.twin_status} · {twin}"
        counts = Counter(s.labels)
        out["detection"] = " · ".join(f"{k} {counts[k]}" for k in "NSVF?" if counts[k]) or "no beats"
        f = s.forecast
        out["prediction"] = (f"now {f['hr_now']:.0f} bpm · next minute {f['hr_next_min']:.0f} bpm" if f
                             else "collecting · 20 RR intervals")
    else:
        for k in MIDDLE:
            out[k] = "skipped · window rejected"
    n = sum(alerts_so_far.values())
    levels = " · ".join(f"{alerts_so_far[k]} {k}" for k in ("urgent", "review", "info") if alerts_so_far.get(k))
    out["clinical"] = f"{n} alert{'' if n == 1 else 's'} so far · {levels}" if n else "no alerts so far"
    return out


def _wrap(text: str, width: int, lines: int = 2) -> list[str]:
    out = [""]
    for part in text.split(" · "):
        candidate = f"{out[-1]} · {part}" if out[-1] else part
        if len(candidate) <= width or not out[-1]:
            out[-1] = candidate
        else:
            out.append(part)
    return out[:lines]


def _box(key: str, detail: str, skipped: bool, active: bool) -> str:
    x, y, w, h = BOX[key]
    outer = key in ("wearable", "clinician")
    fill = INK if active else ("url(#hatch)" if skipped else PANEL)
    border = f'stroke="{MUTED}" stroke-dasharray="4 3"' if outer and not active else f'stroke="{INK}"'
    title_color = PANEL if active else (MUTED if skipped else INK)
    detail_color = PANEL if active else MUTED
    parts = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" {border} stroke-width="1.2"/>',
             f'<text x="{x + 12}" y="{y + 24}" font-family=\'{FONT_SANS}\' font-size="13.5" font-weight="600" '
             f'fill="{title_color}">{html.escape(TITLES[key])}</text>']
    for i, row in enumerate(_wrap(detail, width=(w - 20) // 7)):
        parts.append(f'<text x="{x + 12}" y="{y + 46 + 16 * i}" font-family=\'{FONT_MONO}\' font-size="11.5" '
                     f'fill="{detail_color}">{html.escape(row)}</text>')
    return "".join(parts)


def _edge(ends: tuple[str, str], path: str, label: str, lx: float, ly: float, active: str | None,
          skipped: bool, feedback: bool = False, anchor: str = "middle") -> str:
    on = active is None or active in ends          # no box active (overview) or the edge touches the active box
    faded = skipped and any(k in MIDDLE for k in ends)
    opacity = 0.18 if faded else (1 if on else 0.28)
    width = 2.2 if active in ends else 1.4
    color = FOCUS if feedback else INK
    dash = ' stroke-dasharray="7 5"' if feedback else ""
    rows = "".join(f'<tspan x="{lx}" dy="{0 if i == 0 else 14}">{html.escape(r)}</tspan>'
                   for i, r in enumerate(label.split("\n")))
    return (f'<g opacity="{opacity}"><path d="{path}" fill="none" stroke="{color}" stroke-width="{width}"{dash} '
            f'marker-end="url(#{"fb" if feedback else "fw"})"/>'
            f'<text x="{lx}" y="{ly}" font-family=\'{FONT_MONO}\' font-size="10.5" fill="{FOCUS if feedback else MUTED}"'
            f' text-anchor="{anchor}" paint-order="stroke" stroke="{PANEL}" stroke-width="4">{rows}</text></g>')


def pipeline_svg(s=None, alerts_so_far: Counter | None = None, active: str | None = None) -> str:
    """The diagram for window `s` (None: boxes without details). `active`: the box to mark, or None."""
    d = details(s, alerts_so_far or Counter()) if s is not None else {k: "" for k in TITLES}
    rejected = s is not None and not s.usable
    e = dict(active=active, skipped=rejected)
    edges = [
        _edge(("wearable", "signal"), "M136,178 L184,178", "raw ECG", 160, 170, **e),
        _edge(("signal", "twin"), "M382,158 C419,150 419,52 454,52", "clean beats", 416, 102, **e),
        _edge(("signal", "detection"), "M382,178 L454,178", "beats + RR", 418, 170, **e),
        _edge(("signal", "prediction"), "M382,198 C419,206 419,292 454,292", "RR intervals", 416, 262, **e),
        _edge(("twin", "detection"), "M531,90 L531,138", "deviation score", 523, 119, anchor="end", **e),
        _edge(("detection", "twin"), "M605,140 L605,92", "confident N beats\n(next window)", 613, 112,
              feedback=True, anchor="start", **e),
        _edge(("twin", "clinical"), "M680,52 C730,52 725,158 768,158", "refits, drift alerts", 738, 96,
              anchor="start", **e),
        _edge(("detection", "clinical"), "M680,178 L768,178", "labels", 724, 170, **e),
        _edge(("prediction", "clinical"), "M680,292 C730,292 725,198 768,198", "forecast, alerts", 738, 266,
              anchor="start", **e),
        _edge(("clinical", "clinician"), "M980,178 L1028,178", "report", 1004, 170, **e),
    ]
    defs = (f'<defs><pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><rect width="8" height="8" fill="{PANEL}"/>'
            f'<line x1="0" y1="0" x2="0" y2="8" stroke="{HATCH}" stroke-width="3"/></pattern>'
            f'<marker id="fw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
            f'<marker id="fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{FOCUS}"/></marker></defs>')
    state = (f'<rect x="172" y="4" width="822" height="356" fill="none" stroke="{RULE}" stroke-dasharray="2 3"/>'
             f'<text x="186" y="350" font-family=\'{FONT_MONO}\' font-size="10.5" fill="{MUTED}">shared patient '
             f'state: every agent reads it and writes only its own fields</text>')
    boxes = "".join(_box(k, d[k], rejected and k in MIDDLE, k == active) for k in BOX)
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-label="The five agents and the data that flows between them">{defs}{state}'
            + "".join(edges) + boxes + "</svg>")
