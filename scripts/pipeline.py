"""Run both training stages and validation using one command."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--epochs", default=100, type=int)
    args, common = p.parse_known_args()
    root = Path(__file__).resolve().parents[1]
    args.run.mkdir(parents=True, exist_ok=False)
    final = f"checkpoint__epoch-{args.epochs:04d}.pt"

    def call(script, folder, *extra):
        subprocess.run([sys.executable, root / script, *common, "--output",
                        args.run / folder, *extra], check=True)

    for stage in ["visual", "weather"]:
        source = ["--visual", args.run / "visual" / final] if stage == "weather" else []
        call("train.py", stage, "--stage", stage, "--epochs", str(args.epochs), *source)
    call("validate.py", "val", "--checkpoint", args.run / "weather" / final)


if __name__ == "__main__":
    main()
