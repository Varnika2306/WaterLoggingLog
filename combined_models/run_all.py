"""Run the full combined_models pipeline in order (cross-platform, no /tmp/).

Usage (from repo root):
    venv\\Scripts\\python.exe combined_models\\run_all.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def run_step(args):
    print(f"\n>>> Running: {' '.join(args)}", flush=True)
    subprocess.run([PY] + args, cwd=str(HERE), check=True)


def main():
    # 1. Stage 2 feature sets A-E (indices 0..4)
    for idx in range(5):
        run_step(["run.py", str(idx)])

    # 2. Stage 1 + Stage 2 ward-level ensemble
    run_step(["run_ensemble.py"])

    # 3. Permutation importance + final evaluation (creates cache/df2.pkl, cache/final_scores.csv)
    run_step(["exp_perm2.py"])
    run_step(["final_eval.py"])

    # 4. Street-level and city-wide street-day evaluation
    run_step(["node_level.py"])

    print("\nAll combined_models steps completed successfully.", flush=True)


if __name__ == "__main__":
    main()
