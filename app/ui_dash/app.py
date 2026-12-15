"""Recording review screen, with a demo mode for presenting how the agents work.

Review: one recording, laid out like an ambulatory ECG (Holter) report: the patient and the priority across the
top, the summary table and the heart rate of every window, the list of events, and the strip of the selected
window on standard ECG paper with every beat's label. Below, the interpretation (the Clinical agent's report, with
a language model's summary when one is configured) and what each agent decided in the selected window.

Demo, for presenting: the agents' diagram and a walk through one window agent by agent, with a replay of the
recording. Keys: arrow keys or PageUp/PageDown (presentation clickers) move through the steps, K plays or pauses,
comma and full stop move one window, F toggles full screen. Open http://127.0.0.1:8050/?demo to start in demo.

The summary needs a language model: see cardiactwin/agents/llm.py (CARDIACTWIN_ANTHROPIC_MODEL or
CARDIACTWIN_OLLAMA_MODEL, set before the app starts).

usage: python -m ui_dash.app   (run from the app/ folder; then open http://127.0.0.1:8050)
"""
from collections import Counter
from pathlib import Path

import dash_ag_grid as dag
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from cardiactwin import data
from cardiactwin.agents import llm
from . import demo, diagram, figures, interpretation, review
from .tokens import BEAT_NAMES, FONT_SANS, FONTS_URL, css_variables, hex_color

RECORDS = list(data.DS2)
GRAPH_CONFIG = {"displayModeBar": False, "responsive": True}

app = Dash(__name__, assets_folder=str(Path(__file__).parent / "assets"), title="CardiacTwin")
app.index_string = f"""<!DOCTYPE html>
<html lang="en">
<head>
{{%metas%}}<title>{{%title%}}</title>{{%favicon%}}
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="stylesheet" href="{FONTS_URL}">
<style>{css_variables()}</style>
{{%css%}}
</head>
<body>{{%app_entry%}}<footer>{{%config%}}{{%scripts%}}{{%renderer%}}</footer></body>
</html>"""


def record_label(record: int) -> str:
    p = review.patient(record)
    who = " ".join(x for x in (str(p["age"]) if p["age"] else None, (p["sex"] or "")[:1].upper() or None) if x)
    return f"Record {record}" + (f" · {who}" if who else "")


GRID_THEME = {"function": "themeQuartz.withParams({borderRadius: 0, wrapperBorderRadius: 0, "
                          f"fontFamily: {FONT_SANS!r}, fontSize: 13, headerFontWeight: 600, "
                          "spacing: 5, rowBorder: true, wrapperBorder: false, "
                          "headerBackgroundColor: 'transparent', backgroundColor: 'transparent', "
                          f"selectedRowBackgroundColor: '{hex_color('select')}', "
                          f"accentColor: '{hex_color('focus')}', foregroundColor: '{hex_color('ink')}'}})"}

COLUMNS = [
    {"field": "time", "headerName": "Time", "width": 76, "cellClass": "mono"},
    {"field": "priority", "headerName": "Priority", "width": 96,
     "cellClassRules": {f"prio prio-{k}": f"params.value == '{k}'" for k in ("urgent", "review", "signal")}},
    {"field": "event", "headerName": "Event", "flex": 1, "minWidth": 180, "tooltipField": "event"},
    {"field": "agent", "headerName": "Agent", "width": 92},
    {"field": "length", "headerName": "Lasts", "width": 70, "cellClass": "mono"},
]


def section(title: str, *children, aside=None, cls: str = "") -> html.Section:
    head = [html.H2(title)] + ([html.Div(aside, className="aside")] if aside is not None else [])
    return html.Section([html.Div(head, className="section-head"), *children], className=f"section {cls}".strip())


def keys() -> html.Span:
    return html.Span([html.I(className="key key-urgent"), "urgent ", html.I(className="key key-review"), "review ",
                      html.I(className="key key-signal"), "rejected window ", html.I(className="key key-limit"),
                      "50 and 100 bpm"], className="keys")


REVIEW = dcc.Loading(type="default", delay_show=300, color=hex_color("ink"), target_components={"summary": "children"},
                     overlay_style={"visibility": "visible", "opacity": 0.45}, children=html.Main([
    section("Summary", html.Div(id="summary"), cls="summary"),
    section("Heart rate by window", dcc.Graph(id="trend", config=GRAPH_CONFIG, className="trend",
                                              style={"height": "220px"}), aside=keys(), cls="trend-section"),
    section("Events", dag.AgGrid(
        id="events", columnDefs=COLUMNS, rowData=[], getRowId="params.data.id", className="events-grid",
        dashGridOptions={"theme": GRID_THEME, "rowSelection": {"mode": "singleRow", "checkboxes": False,
                                                               "enableClickSelection": True},
                         "rowHeight": 30, "headerHeight": 30, "tooltipShowDelay": 600,
                         "localeText": {"noRowsToShow": "No urgent or review events, and no rejected windows."}},
        style={"height": "100%", "minHeight": "260px"}), cls="events"),
    section("Strip", html.Div([
        html.Div([
            html.Span(id="strip-time", className="strip-time"),
            html.Span("25 mm/s · 10 mm/mV · lead MLII", className="strip-scale"),
            dcc.RadioItems(id="signal-kind", options=[{"label": "Raw", "value": "raw"},
                                                      {"label": "Cleaned", "value": "clean"}],
                           value="clean", className="segmented"),
            dcc.Checklist(id="truth", options=[{"label": "Reference labels", "value": "on"}], value=[],
                          className="check", inputClassName="check-input"),
            html.Div([html.Button("Previous window", id="prev", className="btn"),
                      html.Button("Next window", id="next", className="btn")], className="steps"),
        ], className="strip-tools"),
        html.Div(dcc.Graph(id="strip", config=GRAPH_CONFIG, className="strip-graph"), className="strip-paper"),
        html.Div([html.Span([html.B(k, className=f"beat beat-{'unsure' if k == '?' else k.lower()}"),
                             f" {BEAT_NAMES[k]}"], className="beat-key") for k in "NSVF?"]
                 + [html.Span(id="strip-note", className="strip-note")], className="beat-keys"),
    ]), cls="strip-section"),
    section("Interpretation", html.Div([
        dcc.Loading(html.Div(id="llm-summary"), type="dot", color=hex_color("ink"), delay_show=200),
        html.Div(html.Button("Write summary", id="write-summary", className="btn"), id="review-llm-tools",
                 className="llm-tools"),
        html.Div(id="report"),
    ]), aside="Clinical agent", cls="report"),
    section("Decisions in this window", html.Ol(id="decisions", className="decisions"), cls="decisions-section"),
], className="grid"))

DEMO = html.Main(id="demo-main", children=[
    section("The agents", html.Div(dcc.Markdown(id="demo-diagram", dangerously_allow_html=True),
                                   className="diagram-wrap"),
            aside=html.Span([html.I(className="key key-flow"), "data passed forward in the window ",
                             html.I(className="key key-feedback"), "feedback ",
                             html.I(className="key key-skip"), "skipped: window rejected"], className="keys"),
            cls="demo-diagram"),
    html.Div([
        html.Div([
            html.Button("Previous", id="step-prev", className="btn"),
            html.Button("Next", id="step-next", className="btn btn-strong"),
        ], className="steps-group"),
        html.Span(id="step-count", className="step-count"),
        html.Div([
            html.Button("Previous window", id="win-prev", className="btn"),
            html.Button("Play", id="play", className="btn btn-play"),
            html.Button("Next window", id="win-next", className="btn"),
        ], className="steps-group win-group"),
        html.Div([html.Span("Speed", className="field-label"),
                  dcc.RadioItems(id="speed", options=[{"label": f"×{k}", "value": k} for k in demo.SPEEDS],
                                 value="10", className="segmented")], className="speed"),
        html.Span(id="demo-time", className="strip-time"),
        html.Div([html.Button("Open in Review", id="open-review", className="btn"),
                  html.Button("Full screen", id="fullscreen", className="btn")], className="steps-group end"),
    ], className="transport"),
    html.Div([
        html.Article(id="demo-text", className="demo-text"),
        html.Div([
            html.Div(dcc.Graph(id="demo-strip", config=GRAPH_CONFIG, className="strip-graph"),
                     id="demo-strip-wrap", className="strip-paper"),
            dcc.Graph(id="demo-chart", config=GRAPH_CONFIG, className="demo-chart"),
            html.Div(id="demo-panel", className="demo-panel"),
            html.Div(html.Button("Write summary", id="demo-write-summary", className="btn"), id="demo-llm-tools",
                     className="llm-tools", style={"display": "none"}),
            html.P(id="demo-caption", className="demo-caption"),
        ], className="demo-visual"),
    ], className="demo-body"),
    section("The recording so far", dcc.Graph(id="demo-trend", config=GRAPH_CONFIG, style={"height": "170px"}),
            aside=keys(), cls="demo-trend"),
    html.P("Keys: ← → or PageUp/PageDown next or previous step · K play or pause · , and . move one window · "
           "F full screen", className="demo-keys"),
], className="demo")

app.layout = html.Div([
    dcc.Location(id="url"),
    dcc.Store(id="sel"),
    dcc.Store(id="step", data={"step": 0, "p": 0, "n": 0}),   # the agent on screen and the clicks counted so far
    dcc.Store(id="nwin"),
    dcc.Store(id="clicks", data={"p": 0, "n": 0, "wp": 0, "wn": 0, "tick": 0}),
    dcc.Store(id="playing", data=False),
    dcc.Store(id="summary-tick", data=0),   # counts the summaries written, so the demo redraws its report
    dcc.Interval(id="player", interval=demo.SPEEDS["10"], disabled=True),
    html.Header([
        html.Div([html.Span("CardiacTwin", className="brand-name"), html.Span("recording review")],
                 className="brand"),
        html.Div([
            html.Label("Recording", htmlFor="record", className="field-label"),
            dcc.Dropdown(id="record", options=[{"label": record_label(r), "value": r} for r in RECORDS],
                         value=213, clearable=False, searchable=False, className="record-select"),
        ], className="record-field"),
        html.Div([
            html.Span("View", className="field-label"),
            dcc.RadioItems(id="mode", options=[{"label": "Review", "value": "review"},
                                               {"label": "Demo", "value": "demo"}],
                           value="review", className="segmented"),
        ], className="mode-field"),
        html.Dl(id="patient", className="patient"),
        html.Div(id="priority", className="priority"),
    ], className="bar"),
    html.Div(REVIEW, id="review-view"),
    html.Div(DEMO, id="demo-view", style={"display": "none"}),
], id="page", className="page")


@app.callback(Output("patient", "children"), Output("priority", "children"), Output("priority", "className"),
              Output("summary", "children"), Output("events", "rowData"), Output("report", "children"),
              Output("events", "selectedRows"), Output("events", "scrollTo"), Output("nwin", "data"),
              Input("record", "value"))
def show_record(record: int):
    run = review.get_run(record)
    p = review.patient(record)
    patient = []
    for label, value in (("Age", f"{p['age']}" if p["age"] else "unknown"), ("Sex", p["sex"] or "unknown"),
                         ("Medication", p["medication"] or "none listed"),
                         ("Recording", f"{run.minutes:.1f} min · {len(run.windows)} windows of 10 s")):
        patient.append(html.Div([html.Dt(label), html.Dd(value)]))
    report = run.report
    counts = report["alerts"]
    priority = [html.Span(report["priority"].upper(), className="priority-word"),
                html.Span(f"{counts.get('urgent', 0)} urgent · {counts.get('review', 0)} review alerts",
                          className="priority-count")]
    summary = html.Div([html.Table([
        html.Caption(group),
        html.Tbody([html.Tr([html.Th(k, scope="row"), html.Td(v)]) for k, v in rows]),
    ], className="kv") for group, rows in review.summary(run)], className="kv-groups")
    report_view = interpretation.facts_block(run)
    rows = review.events(run)
    first = review.first_window(rows)
    opened = next((r["id"] for r in rows if r["window"] == first), None)   # the event opened first, if any
    selected = {"ids": [opened]} if opened else []
    scroll = {"rowId": opened, "rowPosition": "middle"} if opened else no_update
    return (patient, priority, f"priority priority-{report['priority']}", summary, rows, report_view,
            selected, scroll, len(run.windows))


@app.callback(Output("llm-summary", "children"), Output("write-summary", "children"),
              Output("review-llm-tools", "style"), Output("summary-tick", "data"),
              Input("record", "value"), Input("write-summary", "n_clicks"), Input("demo-write-summary", "n_clicks"),
              State("summary-tick", "data"),
              running=[(Output("write-summary", "className"), "btn is-busy", "btn"),
                       (Output("demo-write-summary", "className"), "btn is-busy", "btn")])
def show_summary(record: int, _write, _demo_write, tick):
    """The language model's summary of the report; a button press asks the model (one call per press)."""
    if ctx.triggered_id in ("write-summary", "demo-write-summary"):
        review.write_llm_summary(record)
        tick = (tick or 0) + 1
    else:
        tick = no_update
    tools = {"display": "none"} if llm.configured() is None else {}
    return interpretation.summary_block(record), interpretation.button_label(record), tools, tick


@app.callback(Output("sel", "data"), Output("playing", "data"),
              Input("record", "value"), Input("events", "selectedRows"), Input("trend", "clickData"),
              Input("demo-trend", "clickData"), Input("play", "n_clicks"),
              State("sel", "data"), State("playing", "data"))
def select_window(record, selected, click, demo_click, _play, sel, playing):
    """The window on screen, shared by Review and Demo, and whether the demo replay is running. Stepping one window
    and the replay's ticks are handled in the browser (below), so quick presses are not lost."""
    run = review.get_run(record)
    last = len(run.windows) - 1
    trigger = ctx.triggered_id
    if trigger == "record" or not sel or sel.get("record") != record:
        return {"record": record, "window": review.first_window(review.events(run))}, False
    window = sel["window"]
    if trigger == "events":
        if not selected:
            return no_update, no_update
        window = selected[0]["window"]
    elif trigger in ("trend", "demo-trend"):
        point = ((click if trigger == "trend" else demo_click) or {}).get("points", [{}])[0]
        window = int(point["customdata"]) if "customdata" in point else window
    elif trigger == "play":
        if playing:
            return no_update, False
        return {"record": record, "window": 0 if window >= last else window}, True
    return {"record": record, "window": window}, playing


# one window back or forward (buttons, keys, the replay's ticks), in the browser and from the click counts, so every
# press counts even before the server has drawn the previous one; the replay stops itself on the last window
app.clientside_callback(
    """function (p, n, wp, wn, tick, sel, nwin, playing, c) {
        var nu = dash_clientside.no_update;
        c = c || {p: 0, n: 0, wp: 0, wn: 0, tick: 0};
        p = p || 0; n = n || 0; wp = wp || 0; wn = wn || 0; tick = tick || 0;
        var counts = {p: p, n: n, wp: wp, wn: wn, tick: tick};
        if (!sel || !nwin) { return [nu, nu, counts]; }
        var ticks = playing ? tick - c.tick : 0;
        var last = nwin - 1;
        var w = sel.window - (p - c.p) - (wp - c.wp) + (n - c.n) + (wn - c.wn) + ticks;
        w = Math.max(0, Math.min(last, w));
        return [{record: sel.record, window: w}, (ticks > 0 && w >= last) ? false : nu, counts];
    }""",
    Output("sel", "data", allow_duplicate=True), Output("playing", "data", allow_duplicate=True),
    Output("clicks", "data"),
    Input("prev", "n_clicks"), Input("next", "n_clicks"), Input("win-prev", "n_clicks"), Input("win-next", "n_clicks"),
    Input("player", "n_intervals"), State("sel", "data"), State("nwin", "data"), State("playing", "data"),
    State("clicks", "data"), prevent_initial_call=True)


@app.callback(Output("strip", "figure"), Output("strip-time", "children"), Output("strip-note", "children"),
              Output("trend", "figure"), Output("decisions", "children"),
              Output("prev", "disabled"), Output("next", "disabled"),
              Input("sel", "data"), Input("signal-kind", "value"), Input("truth", "value"), Input("mode", "value"))
def show_window(sel, kind, truth, mode):
    if not sel or mode != "review":   # drawn again when the review comes back on screen
        return (no_update,) * 7
    run = review.get_run(sel["record"])
    s = run.windows[sel["window"]]
    strip = review.strip(s, cleaned=kind == "clean")
    note = ""
    if kind == "clean" and not strip["cleaned"]:
        note = "No cleaned signal for this window (band-pass only or rejected): showing the raw signal."
    elif not s.usable:
        note = "Signal Monitoring rejected this window: its beats were not labelled."
    decisions = [html.Li([html.Span(d["agent"], className="decision-agent"),
                          html.Span(d["action"], className="decision-action"),
                          html.Span(d["reason"], className="decision-reason")]) for d in s.decisions]
    time = f"Window {s.index + 1} of {len(run.windows)} · {figures.window_caption(s)}"
    return (figures.ecg_strip(strip, show_truth="on" in (truth or [])), time, note,
            figures.hr_trend(run, review.events(run), s.index), decisions,
            s.index == 0, s.index == len(run.windows) - 1)


@app.callback(Output("mode", "value"), Input("url", "search"), Input("open-review", "n_clicks"),
              prevent_initial_call=False)
def choose_mode(search, _open):
    if ctx.triggered_id == "open-review":
        return "review"
    return "demo" if search and "demo" in search else no_update


@app.callback(Output("review-view", "style"), Output("demo-view", "style"), Output("page", "className"),
              Input("mode", "value"), Input("sel", "data"))
def show_mode(mode, sel):
    at_end = ""
    if sel:
        at_end = " at-end" if sel["window"] == len(review.get_run(sel["record"]).windows) - 1 else ""
    hidden, shown = {"display": "none"}, {}
    if mode == "demo":
        return hidden, shown, "page mode-demo" + at_end
    return shown, hidden, "page mode-review"


# in the browser, from the buttons' click counts: every press of a clicker counts, even two in the same instant
# (a server round trip, or adding 1 per event, would start from a stale step)
app.clientside_callback(
    """function (p, n, st) {
        st = st || {step: 0, p: 0, n: 0};
        p = p || 0; n = n || 0;
        var step = st.step + (n - st.n) - (p - st.p);
        return {step: Math.max(0, Math.min(%d, step)), p: p, n: n};
    }""" % (len(demo.STEPS) - 1),
    Output("step", "data"), Input("step-prev", "n_clicks"), Input("step-next", "n_clicks"), State("step", "data"),
    prevent_initial_call=True)


@app.callback(Output("player", "disabled"), Output("player", "interval"), Output("play", "children"),
              Output("play", "className"), Input("playing", "data"), Input("speed", "value"))
def player(playing, speed):
    return (not playing, demo.SPEEDS.get(speed, 1000), "Pause" if playing else "Play",
            "btn btn-play is-playing" if playing else "btn btn-play")


@app.callback(Output("demo-diagram", "children"), Output("step-count", "children"), Output("demo-text", "children"),
              Output("demo-strip", "figure"), Output("demo-strip-wrap", "style"),
              Output("demo-chart", "figure"), Output("demo-chart", "style"),
              Output("demo-panel", "children"), Output("demo-panel", "style"), Output("demo-caption", "children"),
              Output("demo-trend", "figure"), Output("demo-time", "children"),
              Output("step-prev", "disabled"), Output("step-next", "disabled"),
              Output("win-prev", "disabled"), Output("win-next", "disabled"),
              Output("demo-main", "className"), Output("demo-llm-tools", "style"), Output("demo-write-summary", "children"),
              Input("sel", "data"), Input("step", "data"), Input("mode", "value"), Input("summary-tick", "data"))
def show_demo(sel, step, mode, _tick):
    if not sel or mode != "demo":
        return (no_update,) * 19
    run = review.get_run(sel["record"])
    w = sel["window"]
    s = run.windows[w]
    step = (step or {}).get("step", 0)
    key = demo.STEPS[step]
    count = [html.B(f"{step + 1}/{len(demo.STEPS)}"), f" {demo.STEP_TITLES[key]}"]
    hidden = {"display": "none"}
    last = len(run.windows) - 1
    time = f"Window {w + 1} of {last + 1} · {figures.window_caption(s)}"
    active = None if key == "overview" else key
    so_far = Counter(a["level"] for a in demo.alerts_until(run, s))
    svg = diagram.pipeline_svg(s, so_far, active=active)
    text = [html.H2(demo.STEP_TITLES[key])] + [html.P(x) for x in demo.GENERAL[key]] + [
        html.H3("In this window")] + demo.now_text(key, run, w)
    v = demo.visual(key, run, w)
    trend = figures.hr_trend(run, review.events(run), w, played=w, height=170)
    strip = v["strip"] if v["strip"] is not None else no_update
    chart = v["chart"] if v["chart"] is not None else no_update
    height = v["chart"].layout.height if v["chart"] is not None else None
    tools = {} if key == "clinician" and llm.configured() else hidden
    return (svg, count, text, strip, {} if v["strip"] is not None else hidden,
            chart, {"height": f"{height}px"} if height else hidden,
            v["panel"], {} if v["panel"] is not None else hidden, v["caption"],
            trend, time, step == 0, step == len(demo.STEPS) - 1, w == 0, w == last,
            "demo", tools, interpretation.button_label(run.record))


if __name__ == "__main__":
    app.run(debug=False, port=8050)
