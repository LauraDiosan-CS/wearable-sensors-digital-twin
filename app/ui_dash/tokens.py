"""Colours, fonts and spacing of the review screen, in one place.

Colours are written in OKLCH. The stylesheet reads them as CSS variables (see `css_variables`); Plotly cannot
read CSS variables, so the figures get the same colours converted to hex (see `hex_color`).

The palette follows two conventions clinicians already know:
- ECG paper: a light pink sheet with thin lines every 1 mm and bold lines every 5 mm;
- alarm priority (IEC 60601-1-8): red for high, yellow for medium, cyan for low priority.
"""
import math

COLORS: dict[str, tuple[float, float, float]] = {   # name: (lightness %, chroma, hue in degrees)
    "paper": (97.6, 0.004, 80),        # page background
    "panel": (99.5, 0.002, 80),        # sections
    "ink": (21, 0.012, 255),           # text and rules that carry weight
    "ink-2": (42, 0.012, 255),         # secondary text
    "ink-3": (58, 0.010, 255),         # labels
    "rule": (87, 0.006, 255),          # hairlines
    "select": (93, 0.025, 255),        # selected row
    "focus": (52, 0.17, 255),          # keyboard focus ring
    "ecg-paper": (98.4, 0.014, 18),
    "ecg-minor": (90, 0.045, 18),
    "ecg-major": (77, 0.105, 20),
    "ecg-trace": (17, 0.010, 255),
    "ecg-under": (72, 0.012, 255),     # the raw signal drawn under the cleaned one
    "alarm-high": (54, 0.205, 27),     # urgent
    "alarm-high-ink": (99, 0, 0),
    "alarm-medium": (86, 0.165, 95),   # review
    "alarm-medium-ink": (21, 0.012, 255),
    "alarm-medium-line": (70, 0.150, 80),   # review limit drawn as a line: the fill yellow is too faint
    "alarm-low": (82, 0.110, 215),     # rejected signal (technical, low priority)
    "routine": (50, 0.110, 150),
    "beat-n": (46, 0.010, 255),
    "beat-s": (50, 0.150, 262),
    "beat-v": (49, 0.195, 27),
    "beat-f": (50, 0.150, 322),
    "beat-unsure": (62, 0, 0),
    "rejected": (91, 0, 0),
}

FONT_SANS = '"IBM Plex Sans", "Segoe UI", system-ui, sans-serif'
FONT_MONO = '"IBM Plex Mono", Consolas, ui-monospace, monospace'
FONTS_URL = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&"
             "family=IBM+Plex+Sans:wght@400;500;600&display=swap")

SPACE = {"1": 4, "2": 8, "3": 12, "4": 16, "5": 24, "6": 32}   # px, 4 pt scale
TEXT = {"xs": 11, "sm": 12, "base": 14, "md": 16, "lg": 20, "xl": 28}

BEAT_COLORS = {"N": "beat-n", "S": "beat-s", "V": "beat-v", "F": "beat-f", "?": "beat-unsure", "-": "ink-3"}
BEAT_NAMES = {"N": "normal", "S": "supraventricular", "V": "ventricular", "F": "fusion", "?": "not sure",
              "-": "signal rejected"}
PRIORITY_COLORS = {"urgent": "alarm-high", "review": "alarm-medium", "signal": "alarm-low", "routine": "routine"}


def oklch(name: str) -> str:
    lightness, chroma, hue = COLORS[name]
    return f"oklch({lightness}% {chroma} {hue})"


def hex_color(name: str) -> str:
    """The colour as #rrggbb (OKLCH -> OKLab -> linear sRGB -> sRGB), for Plotly."""
    lightness, chroma, hue = COLORS[name]
    lum, a, b = lightness / 100, chroma * math.cos(math.radians(hue)), chroma * math.sin(math.radians(hue))
    l_ = (lum + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (lum - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (lum - 0.0894841775 * a - 1.2914855480 * b) ** 3
    linear = (4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
              -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
              -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_)

    def encode(x: float) -> int:
        x = min(max(x, 0.0), 1.0)
        x = 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
        return round(255 * x)
    return "#" + "".join(f"{encode(x):02x}" for x in linear)


def css_variables() -> str:
    """The :root block the stylesheet reads."""
    lines = [f"--color-{name}: {oklch(name)};" for name in COLORS]
    lines += [f"--font-sans: {FONT_SANS};", f"--font-mono: {FONT_MONO};"]
    lines += [f"--space-{k}: {v}px;" for k, v in SPACE.items()]
    lines += [f"--text-{k}: {v}px;" for k, v in TEXT.items()]
    return ":root {\n  " + "\n  ".join(lines) + "\n}"
