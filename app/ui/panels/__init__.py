"""Panels shown as tabs. Every module in this folder that defines TITLE, ORDER and render(run, w) becomes a tab,
sorted by ORDER, so each agent's owner can add a panel without touching the other files.
"""
import importlib
import pkgutil


def discover() -> list:
    found = []
    for info in pkgutil.iter_modules(__path__):
        module = importlib.import_module(f"{__name__}.{info.name}")
        if all(hasattr(module, attr) for attr in ("TITLE", "ORDER", "render")):
            found.append(module)
    return sorted(found, key=lambda m: m.ORDER)
