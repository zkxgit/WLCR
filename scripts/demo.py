"""Run both training stages and validation on synthetic RGB caches using the CPU.

The demo generates its inputs in the supplied output directory. It requires
no trained weights and writes separate visual, weather, and validation folders.
"""
import csv
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/demo.py NEW_OUTPUT_DIRECTORY")
    run = Path(sys.argv[1]).resolve()
    data = run / "data"
    run.mkdir(parents=True, exist_ok=False)
    data.mkdir()
    rng = np.random.default_rng(7)
    rgb = rng.normal(size=(8, 3, 16, 16)).astype("float32")
    logits = np.stack([np.zeros_like(rgb[:, 0]), rgb[:, 0] + .4], axis=1)
    labels = np.repeat(np.repeat(rgb[:, 0] > .2, 4, axis=1), 4, axis=2).astype("uint8")
    labels[::2] = 0
    labels[:, :2] = 255
    for name, array in zip("rfy", [logits, rgb, labels]):
        np.save(data / name, array)
    with (data / "manifest.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "split", "score_centered_logit", "valid"])
        for i in range(8):
            writer.writerow([i, "train" if i < 6 else "val", 1 if i % 2 else -1, 1])

    def call(script, folder, *extra):
        subprocess.run([sys.executable, "-B", ROOT / script, "--device", "cpu",
                        "--cache", "--data", data, "--output", run / folder, *extra],
                       check=True, env=dict(os.environ, OMP_NUM_THREADS="2"))

    final = "checkpoint__epoch-0002.pt"
    call("train.py", "visual", "--stage", "visual", "--epochs", "2", "--save-every", "1")
    call("train.py", "weather", "--stage", "weather", "--epochs", "2",
         "--visual", run / "visual" / final)
    call("validate.py", "val", "--checkpoint", run / "weather" / final)


if __name__ == "__main__":
    main()
