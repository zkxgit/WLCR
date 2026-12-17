"""Train the visual stage or the weather response stage of the retention head.

Use the visual checkpoint to initialize weather training. Use the matching
training configuration and a new output directory to resume from a checkpoint.
"""
import json
from pathlib import Path

import torch

from generate_loss import retention_loss
from runtime import build, forward, load, loader, parser


def main():
    p = parser("Train the local candidate retention head")
    p.add_argument("--stage", choices=["visual", "weather"], required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--visual", type=Path, help="Stage-one checkpoint")
    source.add_argument("--resume", type=Path, help="Same-stage checkpoint")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    if min(args.epochs, args.save_every, args.batch_size) < 1:
        p.error("Epochs, save interval and batch size must be positive")
    if args.stage == "weather" and not (args.visual or args.resume):
        p.error("Weather training requires --visual or --resume")
    if args.visual and args.stage != "weather":
        p.error("--visual initializes the weather stage only")

    torch.manual_seed(args.seed)
    order = torch.Generator().manual_seed(args.seed)
    batches = loader(args, "train", order)
    if args.stage == "weather" and not any(batches.dataset.scores):
        p.error("No active weather scores. Check --scores, valid and score_centered_logit.")
    net, head = build(args)
    if args.visual:
        load(head, args.visual)
        if head.stage != "visual":
            p.error("Expected a visual checkpoint")
    head.set_stage(args.stage)
    optimizer = torch.optim.AdamW([v for v in head.parameters() if v.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * len(batches)
    warmup = max(1, round(.05 * total))

    def schedule(n):
        if n < warmup:
            return (n + 1) / warmup
        return max(0., 1 - (n - warmup) / max(1, total - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    first = 1
    config = json.loads(json.dumps(vars(args), default=str))
    if args.resume:
        state = load(head, args.resume)
        if "config" not in state:
            p.error("Resume requires a checkpoint made by this train.py")
        for key, value in config.items():
            if key not in ("output", "resume", "visual", "device", "workers", "save_every"):
                if state["config"][key] != value:
                    p.error("Resume configuration differs: " + key)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        order.set_state(state["order_rng"])
        first = state["epoch"] + 1
        if first > args.epochs:
            p.error("Checkpoint already reached the requested epoch count")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    net.train()
    for epoch in range(first, args.epochs + 1):
        total_loss, updates = 0., 0
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            _, detail, labels = forward(net, batch, args)
            loss = retention_loss(detail, labels, head.stage)
            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            updates += 1
        if not updates:
            raise RuntimeError("No eligible candidates for optimization in this epoch")
        report = dict(stage=head.stage, epoch=epoch, updates=updates,
                      loss=total_loss / updates, lr=optimizer.param_groups[0]["lr"])
        print(json.dumps(report), flush=True)
        with (args.output / "history.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(report) + "\n")
        if epoch % args.save_every == 0 or epoch == args.epochs:
            path = args.output / f"checkpoint__epoch-{epoch:04d}.pt"
            temp = path.with_suffix(".tmp")
            torch.save(dict(epoch=epoch, stage=head.stage, config=config,
                            model_state=head.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), order_rng=order.get_state()), temp)
            temp.rename(path)


if __name__ == "__main__":
    main()
