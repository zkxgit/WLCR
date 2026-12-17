"""Share local model construction, checkpoint loading, and batch forwarding.

Image mode loads a local two-class SegFormer backbone. Cache mode passes
precomputed RGB logits and features directly to the candidate retention head.
"""
import argparse
from pathlib import Path

import torch
from dataset import FogDataset
from model import CandidateFogRetentionHead, WeatherGuidedFogRetention


def parser(description, data=True):
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--backbone", type=Path, help="Local HF two-class SegFormer directory")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    if data:
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--cache", action="store_true", help="Use r.npy, f.npy, y.npy")
        p.add_argument("--scores", type=Path)
        p.add_argument("--batch-size", type=int, default=2)
        p.add_argument("--workers", type=int, default=0)
    return p


def loader(args, split, generator=None):
    data = FogDataset(args.data, split, args.scores, args.cache, args.size,
                      getattr(args, "subset", None))
    sampler = None
    if generator is not None:
        sampler = torch.utils.data.RandomSampler(data, generator=generator)
    return torch.utils.data.DataLoader(data, batch_size=args.batch_size, sampler=sampler,
                                       num_workers=args.workers)


def build(args):
    if getattr(args, "cache", False):
        if args.backbone:
            raise ValueError("Choose --cache or --backbone")
        head = CandidateFogRetentionHead().to(args.device)
        return head, head
    if not args.backbone:
        raise ValueError("Image mode requires --backbone")
    from transformers import SegformerForSemanticSegmentation
    rgb = SegformerForSemanticSegmentation.from_pretrained(
        str(args.backbone), local_files_only=True)
    if rgb.config.num_labels != 2:
        raise ValueError("Expected background=0, fog=1")
    net = WeatherGuidedFogRetention(rgb).to(args.device)
    return net, net.head


def load(head, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    head.load_state_dict(state["model_state"], strict=True)
    stage = state.get("stage")
    if not stage:
        stage = "weather" if state["model_config"]["visual_frozen"] else "visual"
    head.set_stage(stage)
    return state


def forward(net, batch, args):
    y = batch["labels"].to(args.device)
    score = batch["score"].to(args.device)
    if args.cache:
        out, detail = net(batch["logits"].to(args.device), batch["rgb"].to(args.device),
                          score, output_size=y.shape[-2:], return_details=True)
    else:
        out, detail = net(batch["image"].to(args.device), score, return_details=True)
    return out, detail, y
