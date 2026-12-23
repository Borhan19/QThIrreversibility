"""Generate main figures and Table S8. Run from the repository root."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    directory = Path(__file__).resolve().parent / "revised"
    scripts = {str(i): next(directory.glob(f"fig{i}_*.py")) for i in range(1, 7)}
    scripts["S8"] = directory / "table_s8.py"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("items", nargs="*", help="Main figure numbers 1 to 6, or S8 for Table S8")
    args = parser.parse_args()
    for item in args.items:
        if item not in scripts:
            parser.error(f"Unknown item {item}")
    # Separate processes keep the plotting styles and memory use independent.
    env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for item in args.items or scripts:
        script = scripts[item]
        print(f"Running {script.name}", flush=True)
        subprocess.run([sys.executable, str(script)], env=env, check=True)


if __name__ == "__main__":
    main()
