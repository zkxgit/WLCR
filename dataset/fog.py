"""Load aligned image-mask pairs or manifest-indexed out-of-fold RGB caches.

Both paths return binary labels with 255 reserved for ignored pixels. Weather
scores join by image ID, and invalid observations receive a zero score.
"""
import csv
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def prepare(path, size, mask_path=None):
    with Image.open(path) as source:
        image = source.convert("RGB")
    w, h = image.size
    scale = size / max(w, h)
    shape = max(1, round(w * scale)), max(1, round(h * scale))
    offset = (size - shape[0]) // 2, (size - shape[1]) // 2
    canvas = Image.new("RGB", (size, size), (124, 116, 104))
    canvas.paste(image.resize(shape, Image.Resampling.BILINEAR), offset)
    x = torch.tensor(np.asarray(canvas), dtype=torch.float32).permute(2, 0, 1) / 255
    x = (x - x.new_tensor([.485, .456, .406])[:, None, None]) / x.new_tensor(
        [.229, .224, .225])[:, None, None]
    if mask_path is None:
        return x, (offset, shape, (w, h))
    with Image.open(mask_path) as mask:
        if mask.size != image.size or mask.mode not in ("L", "P"):
            raise ValueError(f"Expected aligned single-channel label IDs: {mask_path}")
        labels = Image.new("L", (size, size), 255)
        mask = Image.fromarray(np.array(mask))
        labels.paste(mask.resize(shape, Image.Resampling.NEAREST), offset)
    return x, torch.tensor(np.asarray(labels), dtype=torch.long)


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    ids = [r["image_id"] for r in table]
    if len(ids) != len(set(ids)) or not all(ids):
        raise ValueError(f"Duplicate or empty image_id in {path}")
    return table


class FogDataset(Dataset):
    def __init__(self, root, split, scores=None, cache=False, size=512, subset=None):
        self.root, self.size = Path(root), size
        self.table = rows(self.root / "manifest.csv")
        self.indices = [i for i, r in enumerate(self.table) if r["split"] == split]
        if subset:
            keep = {r["image_id"] for r in rows(subset)
                    if r.get("split", split) == split
                    and r.get("decision") != "exclude_confirmed_negative"}
            self.indices = [i for i in self.indices if self.table[i]["image_id"] in keep]
            if len(self.indices) != len(keep):
                raise ValueError("Subset IDs missing from requested split")
        if not self.indices:
            raise ValueError(f"No samples for {split}")
        lookup = {r["image_id"]: r for r in rows(scores)} if scores else None
        self.scores = []
        for i in self.indices:
            row = self.table[i]
            item = lookup[row["image_id"]] if scores else row
            if item.get("split") and item["split"] != split:
                raise ValueError("Score split mismatch: " + row["image_id"])
            value = float(item.get("score_centered_logit") or 0)
            valid = item.get("valid", "1") == "1" and math.isfinite(value)
            self.scores.append(value if valid else 0.)
        self.cache = cache
        if cache:
            self.arrays = [np.load(self.root / name, mmap_mode="r", allow_pickle=False)
                           for name in ("r.npy", "f.npy", "y.npy")]
            if any(len(a) != len(self.table) for a in self.arrays):
                raise ValueError("Cache and manifest lengths differ")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        row = self.table[i]
        if self.cache:
            logits, rgb, y = [torch.from_numpy(a[i].copy()) for a in self.arrays]
            inputs = dict(logits=logits.float(), rgb=rgb.float())
        else:
            x, y = prepare(self.root / row["image_path"], self.size,
                           self.root / row["mask_path"])
            inputs = dict(image=x)
        if y.ndim != 2 or not ((y == 0) | (y == 1) | (y == 255)).all():
            raise ValueError("Expected [H,W] labels 0,1,255: " + row["image_id"])
        return dict(inputs, labels=y.long(), score=torch.tensor([self.scores[index]]),
                    image_id=row["image_id"])
