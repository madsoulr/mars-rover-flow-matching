"""Labeled validation scenarios. Coordinates are read from the frozen trajectory metadata."""

from __future__ import annotations

PRESET_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Validation hard pair", "r07040_c05248", "p17"),
    ("Validation high contrast", "r06912_c01024", "p00"),
    ("Validation moderate contrast", "r02432_c03456", "p00"),
    ("Validation low contrast", "r06784_c01920", "p00"),
    ("Short pair on the hard patch", "r07040_c05248", "p00"),
)
