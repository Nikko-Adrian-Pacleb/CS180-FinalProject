"""Sandevistan: colorful, world-anchored afterimage trails behind a moving person."""

from .config import EffectConfig
from .effect import SandevistanEffect
from .timeline import Schedule, SmoothToggle

__all__ = ["EffectConfig", "SandevistanEffect", "Schedule", "SmoothToggle", "main"]


def main() -> None:
    from .cli import main as _main

    _main()
