"""The Clinical agent's report as the clinician reads it: the language model's summary, if one was written, above
the facts and the reasons for the priority. Used by the review screen and the demo's Clinician step.
"""
from dash import html

from cardiactwin.agents import llm
from . import review


def _head(title: str, model: str | None) -> html.Div:
    return html.Div([html.Span(title, className="llm-title")]
                    + ([html.Span(model, className="llm-model")] if model else []), className="llm-head")


def summary_block(record: int) -> html.Div | None:
    """The summary, or why it was withheld; None when no language model is configured."""
    s = review.llm_summary(record)
    if s and s["text"]:
        return html.Div([_head("Language-model summary", s["model"]), html.P(s["text"], className="llm-text")],
                        className="llm-summary is-written")
    if s:
        return html.Div([_head("Summary withheld", s["model"]), html.P(s["problem"], className="llm-note")],
                        className="llm-summary is-refused")
    configured = llm.configured()
    if configured:
        return html.Div([_head("Language-model summary", configured),
                         html.P("Not written yet.", className="llm-note")], className="llm-summary")
    return None


def facts_block(run) -> list:
    """The facts and the reasons for the priority."""
    report = run.report
    return [html.H3("Facts"), *[html.P(line) for line in review.facts(run)],
            html.H3(f"Why {report['priority']}"), html.Ul([html.Li(r) for r in report["reasons"]], className="reasons")]


def button_label(record: int) -> str:
    return "Write again" if review.llm_summary(record) else "Write summary"
