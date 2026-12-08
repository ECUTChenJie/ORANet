"""Dependency-free test runner (pytest also works: `python -m pytest tests`).

Usage: python tests/run_all.py [module ...]
"""
import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MODULES = ["test_operators", "test_wavelet", "test_losses", "test_model",
           "test_model_x", "test_model_z", "test_round5"]


def run_module(mod) -> int:
    fails = 0
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        t0 = time.time()
        try:
            getattr(mod, name)()
            print(f"PASS {mod.__name__}.{name} ({time.time() - t0:.2f}s)")
        except Exception:
            fails += 1
            print(f"FAIL {mod.__name__}.{name}")
            traceback.print_exc()
    return fails


if __name__ == "__main__":
    names = sys.argv[1:] or MODULES
    total = 0
    for n in names:
        if not os.path.exists(os.path.join(HERE, n + ".py")):
            print(f"[skip] {n}.py not present")
            continue
        total += run_module(importlib.import_module(n))
    print("ALL PASSED" if total == 0 else f"{total} FAILED")
    sys.exit(1 if total else 0)

