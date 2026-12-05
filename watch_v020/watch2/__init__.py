"""watch2 — private Apple Watch / Apple Health analysis engine, v0.2.0.

Runs fully offline. Fixed, deterministic Python computations produce numbers;
an AI layer (outside this package) only interprets the JSON this package emits.
v0.2.0 runs in *shadow mode* next to the v0.1 reference implementation; it never
replaces v0.1 or writes to the raw health ledger without explicit user action.
"""
__version__ = "0.2.0"
