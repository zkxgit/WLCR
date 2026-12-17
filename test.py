"""Predict fog masks for one image or a directory of unlabeled images.

Use a centered weather score, a filename-keyed score table, or visual-only
mode. Saved masks use class IDs 0 and 1 at the original image dimensions.
"""
import csv
import math
from pathlib import Path

import torch
from PIL import Image
from dataset import prepare
from dataset.fog import rows
from runtime import build, load, parser


@torch.inference_mode()
def main():
    p = parser("Predict fog masks", data=False)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--score", type=float, help="Single centered logit")
    group.add_argument("--scores", type=Path, help="CSV keyed by filename including extension")
    group.add_argument("--visual-only", action="store_true")
    args = p.parse_args()
    files = [args.input] if args.input.is_file() else sorted(
        f for f in args.input.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not files:
        p.error("No images found")
    table = {r["image_id"]: r for r in rows(args.scores)} if args.scores else {}
    net, head = build(args)
    load(head, args.checkpoint)
    if args.visual_only:
        head.set_stage("visual")
    elif head.stage != "weather":
        p.error("Weather inference requires a weather checkpoint")
    net.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "predictions.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "effective_score", "mask"])
        for path in files:
            score = args.score or 0.
            if args.scores:
                row = table[path.name]
                score = float(row["score_centered_logit"]) if row.get("valid", "1") == "1" else 0.
            score = score if math.isfinite(score) else 0.
            x, ((l, t), (w, h), original) = prepare(path, args.size)
            result = net(x[None].to(args.device), torch.tensor([[score]], device=args.device))
            mask = (result[0, 1] > result[0, 0]).byte().cpu().numpy()
            image = Image.fromarray(mask[t:t+h, l:l+w])
            name = path.name + ".mask.png"
            image.resize(original, Image.Resampling.NEAREST).save(args.output / name)
            writer.writerow([path.name, score, name])
            print(name)


if __name__ == "__main__":
    main()
