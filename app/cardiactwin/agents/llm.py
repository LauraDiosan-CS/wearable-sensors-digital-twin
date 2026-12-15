"""Optional LLM that the Clinical agent uses to rewrite its report as plain text: a local model (Ollama) or a
remote one (Anthropic's Claude API).

Switched off unless an environment variable names a model:
    CARDIACTWIN_OLLAMA_MODEL=qwen2.5:7b            an Ollama model installed on this machine
    CARDIACTWIN_ANTHROPIC_MODEL=claude-opus-5-5    a Claude model; needs the `anthropic` package and an API key in
                                                   ANTHROPIC_API_KEY (or a signed-in `ant auth login` profile)
If both are set, the local model is used. OLLAMA_HOST changes the Ollama address (default http://localhost:11434).

Only the report's facts are sent (counts, percentages, heart rate, priority, reasons), never the ECG signal. With
the Anthropic model these facts leave the machine.
"""
import json
import os
import urllib.request
from collections.abc import Callable

type LLM = Callable[[str, str], str]  # (instructions, text) -> answer

MODEL_ENV = "CARDIACTWIN_OLLAMA_MODEL"
ANTHROPIC_MODEL_ENV = "CARDIACTWIN_ANTHROPIC_MODEL"
DEFAULT_HOST = "http://localhost:11434"
TIMEOUT_S = 120
MAX_TOKENS = 1024  # the summary is 3 to 5 sentences


def ollama(model: str, host: str = DEFAULT_HOST) -> LLM:
    """An LLM function that asks the given Ollama model (temperature 0, so answers are repeatable)."""
    host = host if "://" in host else f"http://{host}"

    def ask(instructions: str, text: str) -> str:
        body = json.dumps({
            "model": model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": instructions},
                         {"role": "user", "content": text}],
        }).encode()
        request = urllib.request.Request(f"{host}/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return str(json.load(response)["message"]["content"])

    return ask


def anthropic(model: str) -> LLM:
    """An LLM function that asks the given Claude model through the Anthropic API. Current Claude models take no
    temperature, so answers can vary a little between calls; the Clinical agent's checks apply to every answer.
    The client is made at the first call, so a missing package or key shows up as a failed call, not a crash."""
    client = None

    def ask(instructions: str, text: str) -> str:
        nonlocal client
        if client is None:
            import anthropic as sdk  # optional dependency, only needed for this model
            client = sdk.Anthropic(timeout=TIMEOUT_S)  # key from ANTHROPIC_API_KEY or an `ant auth login` profile
        response = client.messages.create(model=model, max_tokens=MAX_TOKENS, system=instructions,
                                          messages=[{"role": "user", "content": text}])
        if response.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"the model stopped early ({response.stop_reason})")
        return "".join(block.text for block in response.content if block.type == "text")

    return ask


def configured() -> str | None:
    """Which model the environment selects, for the interface (e.g. "qwen2.5:7b, Ollama on this machine"), or None."""
    if model := os.environ.get(MODEL_ENV):
        return f"{model}, Ollama on this machine"
    if model := os.environ.get(ANTHROPIC_MODEL_ENV):
        return f"{model}, Anthropic API (remote)"
    return None


def from_environment() -> LLM | None:
    """The model the environment selects (Ollama first, then Anthropic), or None if neither is set."""
    if model := os.environ.get(MODEL_ENV):
        return ollama(model, os.environ.get("OLLAMA_HOST", DEFAULT_HOST))
    if model := os.environ.get(ANTHROPIC_MODEL_ENV):
        return anthropic(model)
    return None
