"""Evaluate image-mask pairs or cached logits on a labeled split or subset.

Use visual-only mode to close the weather branch with the same trained head.
Save aggregate fog metrics and valid-area alarm counts with per-image records.
"""
import csv
import json
from pathlib import Path
import torch

from metric import counts, summarize
from runtime import build, forward, load, loader, parser


@torch.inference_mode()
def main():
    p = parser("Evaluate fog segmentation")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--subset", type=Path, help="Optional ID list or retained85.csv")
    p.add_argument("--visual-only", action="store_true")
    args = p.parse_args()
    data = loader(args, args.split)
    net, head = build(args)
    state = load(head, args.checkpoint)
    if args.visual_only:
        head.set_stage("visual")
    net.eval()
    rows = []
    for batch in data:
        out, _, labels = forward(net, batch, args)
        pred = (out[:, 1] > out[:, 0]).cpu()
        rows.extend(counts(*item) for item in zip(batch["image_id"], pred, labels.cpu()))
    result = dict(stage=head.stage, epoch=state["epoch"], split=args.split,
                  active_scores=sum(v != 0 for v in data.dataset.scores) if head.stage == "weather" else 0,
                  arguments=vars(args), **summarize(rows))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "per_image.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(result, indent=2, default=str)
    (args.output / "metrics.json").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
