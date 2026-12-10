"""The agents and the data that flows between them, drawn as an SVG for one window.

Hand-placed boxes (not an automatic layout) so the drawing stays readable at any width: the wearable on the
left, Signal Monitoring, then the three agents that work on the beats, Clinical Recommendation and the
clinician on the right. Solid arrows carry data forward within a window; the dashed arrow is the feedback
from Detection to the Twin, which learns from confidently normal beats of the previous window. Agents that
skip a rejected window are hatched.
"""
import html
from collections import Counter

import numpy as np

from .theme import AGENT_TITLES, FONTS, TOKENS

INK, MUTED, RULE, PAPER, PAPER2, FOCUS = (TOKENS[k] for k in ("ink", "ink-2", "rule", "paper", "paper-2", "focus"))
W, H = 1120, 366
BOX = {  # x, y, width, height
    "wearable": (16, 140, 120, 76),
    "signal": (186, 140, 190, 76),
    "twin": (450, 14, 210, 76),
    "detection": (450, 140, 210, 76),
    "prediction": (450, 254, 210, 76),
    "clinical": (750, 140, 200, 76),
    "clinician": (1000, 140, 110, 76),
}
TITLES = {**AGENT_TITLES, "wearable": "Wearable ECG", "clinician": "Clinician"}


def details(snap, alerts_so_far: Counter) -> dict[str, str]:
    """One line per agent: what it did in this window."""
    out = {"wearable": "10 s windows · in time order", "clinician": "the human · in the loop"}
    q = "" if snap.quality is None else f"quality {snap.quality:.2f} · "
    out["signal"] = q + ("accepted" if snap.usable else "rejected")
    method = (snap.extra.get("signal") or {}).get("method")
    if method and snap.usable:
        out["signal"] += f" · {method}"
    if not snap.usable:
        out["twin"] = out["detection"] = out["prediction"] = "skipped · window rejected"
    else:
        out["twin"] = ("collecting beats · to calibrate" if snap.deviation is None
                       else f"median deviation {np.median(snap.deviation):.2f}")
        counts = Counter(snap.labels)
        out["detection"] = " · ".join(f"{k} {counts[k]}" for k in ("N", "S", "V", "F", "?") if counts[k]) or "no beats"
        f = snap.forecast
        out["prediction"] = f"{f['hr_now']:.0f} → {f['hr_next_min']:.0f} bpm" if f else "collecting · 20 RR intervals"
    # most severe first, so when the box has no room left it is the info count that is cut
    n = sum(alerts_so_far.values())
    levels = " · ".join(f"{alerts_so_far[k]} {k}" for k in ("urgent", "review", "info") if alerts_so_far.get(k))
    out["clinical"] = f"{n} alert{'' if n == 1 else 's'} so far · {levels}" if n else "no alerts so far"
    return out


def _wrap(text: str, width: int = 30, lines: int = 2) -> list[str]:
    out = [""]
    for part in text.split(" · "):
        candidate = f"{out[-1]} · {part}" if out[-1] else part
        if len(candidate) <= width or not out[-1]:
            out[-1] = candidate
        else:
            out.append(part)
    return out[:lines]


def _box(key: str, detail: str, off: bool) -> str:
    x, y, w, h = BOX[key]
    outer = key in ("wearable", "clinician")
    fill = "url(#hatch)" if off else PAPER
    border = f'stroke="{MUTED}" stroke-dasharray="4 3"' if outer else f'stroke="{INK}"'
    title_color = MUTED if off else INK
    rows = _wrap(detail, width=(w - 20) // 7)
    parts = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" {border} stroke-width="1.2"/>',
             f'<text x="{x + 14}" y="{y + 24}" font-family={FONTS["cond"]!r} font-size="14" font-weight="600" '
             f'letter-spacing="0.6" fill="{title_color}">{html.escape(TITLES[key].upper())}</text>']
    for i, row in enumerate(rows):
        parts.append(f'<text x="{x + 14}" y="{y + 46 + 16 * i}" font-family={FONTS["mono"]!r} font-size="11.5" '
                     f'fill="{MUTED}">{html.escape(row)}</text>')
    return "".join(parts)


def _edge(path: str, label: str, lx: float, ly: float, feedback: bool = False, faded: bool = False,
          anchor: str = "middle") -> str:
    color = FOCUS if feedback else INK
    dash = ' stroke-dasharray="7 5"' if feedback else ""
    rows = "".join(f'<tspan x="{lx}" dy="{0 if i == 0 else 14}">{html.escape(r)}</tspan>'
                   for i, r in enumerate(label.split("\n")))
    return (f'<g opacity="{0.22 if faded else 1}"><path d="{path}" fill="none" stroke="{color}" stroke-width="1.4"'
            f'{dash} marker-end="url(#{"fb" if feedback else "fw"})"/>'
            f'<text x="{lx}" y="{ly}" font-family={FONTS["mono"]!r} font-size="10.5" '
            f'fill="{FOCUS if feedback else MUTED}" text-anchor="{anchor}" paint-order="stroke" stroke="{PAPER}" '
            f'stroke-width="4">{rows}</text></g>')


def pipeline_svg(snap=None, alerts_so_far: Counter | None = None) -> str:
    d = details(snap, alerts_so_far or Counter()) if snap is not None else {k: "" for k in TITLES}
    rejected = snap is not None and not snap.usable
    off = {k: rejected and k in ("twin", "detection", "prediction") for k in TITLES}
    edges = [
        _edge("M136,178 L184,178", "raw ECG", 160, 170),
        _edge("M376,158 C410,150 410,52 448,52", "clean beats", 400, 100, faded=rejected),
        _edge("M376,178 L448,178", "beats + RR", 412, 170, faded=rejected),
        _edge("M376,198 C410,206 410,292 448,292", "RR intervals", 400, 262, faded=rejected),
        _edge("M525,90 L525,138", "deviation score", 517, 119, faded=rejected, anchor="end"),
        _edge("M585,140 L585,92", "confident N beats\n(next window)", 593, 112, feedback=True, faded=rejected,
              anchor="start"),
        _edge("M660,52 C710,52 705,158 748,158", "refits, drift alerts", 728, 96, faded=rejected, anchor="start"),
        _edge("M660,178 L748,178", "labels", 704, 170, faded=rejected),
        _edge("M660,292 C710,292 705,198 748,198", "forecast, alerts", 728, 266, faded=rejected, anchor="start"),
        _edge("M950,178 L998,178", "report", 974, 170),
    ]
    defs = (f'<defs><pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><rect width="8" height="8" fill="{PAPER}"/>'
            f'<line x1="0" y1="0" x2="0" y2="8" stroke="{PAPER2}" stroke-width="3"/></pattern>'
            f'<marker id="fw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
            f'<marker id="fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{FOCUS}"/></marker></defs>')
    state = (f'<rect x="172" y="4" width="792" height="356" fill="none" stroke="{RULE}" stroke-dasharray="2 3"/>'
             f'<text x="186" y="350" font-family={FONTS["mono"]!r} font-size="10.5" fill="{MUTED}">shared patient '
             f'state: every agent reads it and writes only its own fields</text>')
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-label="The five agents and the data that flows between them">{defs}{state}'
            + "".join(edges) + "".join(_box(k, d[k], off[k]) for k in BOX) + "</svg>")
