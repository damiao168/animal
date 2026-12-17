"""Frozen PyTorch encoders and a trainable classifier, explicitly on CPU."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from dataset import Animals, ROOT

CACHE = ROOT / ".features"
SIDES = {"mobile": 160, "dino": 224}


def backbone(name):
    if name == "mobile":
        net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        net.classifier = nn.Identity()
        return net.eval().to(memory_format=torch.channels_last)
    import timm
    return timm.create_model(
        "vit_small_patch14_dinov2.lvd142m", pretrained=True,
        img_size=SIDES[name], num_classes=0
    ).eval()


@torch.inference_mode()
def encode(net, name, x):
    x = x.permute(0, 3, 1, 2).float().div_(255.)
    x.sub_(x.new_tensor([.485, .456, .406])[None, :, None, None])
    x.div_(x.new_tensor([.229, .224, .225])[None, :, None, None])
    if name == "mobile":
        return net(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = net.forward_features(x).float()
    return torch.cat((h[:, 0], h[:, 1:].mean(1)), dim=1)


def features(name, split):
    CACHE.mkdir(exist_ok=True)
    target = CACHE / f"{name}_{SIDES[name]}_{split}.pt"
    if not target.exists():
        net = backbone(name)
        n, start, chunks = 0, time.monotonic(), []
        loader = DataLoader(Animals(split, SIDES[name]), batch_size=64 if name == "mobile" else 16,
                            num_workers=0, shuffle=False)
        for i, (x, _) in enumerate(loader):
            chunks.append(encode(net, name, x))
            n += len(x)
            if i % 16 == 0 or n == len(loader.dataset):
                print(f"{name} {split} {n}/{len(loader.dataset)} {time.monotonic()-start:.1f}s", flush=True)
        torch.save(torch.cat(chunks), target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)
    return torch.load(target, map_location="cpu", weights_only=True)


def matrix(stage, split):
    """Each branch is normalized independently before concatenation."""
    if stage == "baseline":
        return F.normalize(features("mobile", split))
    dino = features("dino", split)
    cls, patches = dino.chunk(2, dim=1)
    blocks = [F.normalize(cls)]
    if stage in ("pooled", "fusion"):
        blocks.append(F.normalize(patches))
    if stage == "fusion":
        blocks.append(0.40 * F.normalize(features("mobile", split)))
    return F.normalize(torch.cat(blocks, dim=1))


class LinearProbe(nn.Module):
    """Train only this head; the pretrained network remains in eval mode."""
    def __init__(self, width):
        super().__init__()
        self.head = nn.Linear(width, 10)

    def forward(self, x):
        return self.head(x)
