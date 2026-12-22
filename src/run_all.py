"""
Run the whole project in the right order.

Usage:
    python src/run_all.py                     everything, starting from the raw data
    python src/run_all.py --from preprocess_skeletons      start at a later step
    python src/run_all.py --list              show the steps

The first steps need data/raw (all groups are listed; only config.EXTRACT_GROUPS are extracted). From preprocess_skeletons on, data/extracted and
data/processed are enough. Extraction takes hours the first time and skips finished videos.
Stops at the first step that fails.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

STEPS = {
    "build_manifest": "list the recordings",
    "extract_blazepose": "extract a skeleton from every video (slow)",
    "build_labels": "read the physicians' ratings",
    "build_splits": "choose recordings and patient folds",
    "preprocess_skeletons": "clean and scale the skeletons",
    "features": "split the two executions and measure them",
    "train_baselines": "first comparison of simple models",
    "evaluate": "test all models on unseen patients",
    "feedback": "test the error messages",
    "sequence_model": "neural network comparison",
    "extra_data": "test the models trained with the healthy groups too",
    "model_metrics": "precision, recall and F1 of every model (from the saved predictions)",
    "final_model": "train and save the models for the demo",
    "self_check": "check that everything fits together",
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the whole project in order.")
    ap.add_argument("--from", dest="start", choices=list(STEPS), default=next(iter(STEPS)), metavar="STEP")
    ap.add_argument("--list", action="store_true", help="show the steps and stop")
    args = ap.parse_args()
    if args.list:
        for name, text in STEPS.items():
            print(f"  {name:22} {text}")
        return
    names = list(STEPS)[list(STEPS).index(args.start):]
    for i, name in enumerate(names, 1):
        print(f"\n===== [{i}/{len(names)}] {name}: {STEPS[name]}", flush=True)
        t = time.time()
        script = Path("src") / f"{name}.py"
        if subprocess.run([sys.executable, str(script)]).returncode:
            sys.exit(f"\n{script.as_posix()} failed. Fix the problem, then: python src/run_all.py --from {name}")
        print(f"----- {name} done in {(time.time() - t) / 60:.1f} min", flush=True)
    print("\nEverything finished.")


if __name__ == "__main__":
    main()
