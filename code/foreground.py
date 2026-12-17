"""CPU pilot: for uncertain predictions only, localise the subject using DINO tokens."""
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

from dataset import ARCHIVE, rgb, split_rows
from ensemble import predict
from extend import scores
from model import F, LinearProbe, backbone, encode, torch
from retrain import FINAL
from train import labels
from test import compare

GATE = .98
SIDE = 224
RESIZE = Image.Resampling.BICUBIC


def foreground(im, heat):
    # Smoothed saliency, then a connected high-response foreground region.
    sal = ndi.gaussian_filter(heat, sigma=.7)
    fg = sal >= np.quantile(sal, .65)
    groups, n = ndi.label(fg, structure=np.ones((3, 3)))
    if n == 0:
        return im, im
    mass = np.bincount(groups.ravel(), weights=(sal-sal.min()).ravel())
    region = groups == (1 + mass[1:].argmax())
    region = ndi.binary_fill_holes(region)
    mask = Image.fromarray((region * 255).astype(np.uint8)).resize(im.size, Image.Resampling.BILINEAR)
    box = mask.getbbox()
    if not box:
        return im, im
    x1, y1, x2, y2 = box
    px, py = round(.12*im.width), round(.12*im.height)
    crop = im.crop((max(x1-px, 0), max(y1-py, 0), min(x2+px, im.width), min(y2+py, im.height)))
    mask = mask.filter(ImageFilter.GaussianBlur(max(im.size)*.023))
    bg = Image.new("RGB", im.size, (124, 116, 104))
    masked = Image.composite(im, bg, mask)
    return crop, masked


def tensor(ims):
    return torch.from_numpy(np.stack([np.asarray(im.resize((SIDE, SIDE), RESIZE)) for im in ims]))


@torch.inference_mode()
def heatmaps(net, ims):
    # Average the final block's class-to-patch attention across all heads.
    maps = []
    attn = net.blocks[-1].attn
    def save(module, inp, output):
        n, m, _ = output.shape
        q, k, _ = output.reshape(n, m, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4).float()
        weights = ((q[:, :, :1] * attn.scale) @ k.transpose(-1,-2)).softmax(-1)
        maps.append(weights[:, :, 0, 1:].mean(1).reshape(n, 16, 16).float().cpu().numpy())
    hook = attn.qkv.register_forward_hook(save)
    try:
        encode(net, "dino", tensor(ims))
    finally:
        hook.remove()
    return maps[0]


@torch.inference_mode()
def run(split, *, return_views=False):
    source = json.loads((FINAL / "selection.json").read_text())
    if source["selected"] != "pooled":
        raise RuntimeError("This experiment requires the selected CLS+patch model.")
    manifest = source["training"]["training_rows_sha256"]
    full = predict("pooled", split, manifest)
    ids = torch.where(full.amax(1) < GATE)[0]
    state = torch.load(FINAL / "pooled.pt", map_location="cpu", weights_only=True)
    head = LinearProbe(768).eval()
    head.load_state_dict(state["state"])
    net = backbone("dino")
    outs = {k:full.clone() for k in ("crop","mask","flip")}
    print("Triggered:", len(ids), "of", len(full), flush=True)
    rows = split_rows(split)
    with ZipFile(ARCHIVE) as z:
        for idx in ids.split(16):
            ims = [rgb(z, rows[i][0]) for i in idx]
            heat = heatmaps(net, ims)
            crops, masks = zip(*(foreground(im, h) for im, h in zip(ims, heat)))
            flipped = [im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for im in ims]
            for name, view in zip(outs, (crops, masks, flipped)):
                e = encode(net, "dino", tensor(view))
                x = F.normalize(torch.cat([F.normalize(a) for a in e.chunk(2, dim=1)], dim=1))
                outs[name][idx] = head(x).softmax(1)
            print("Scored batch through", int(idx[-1]), flush=True)
    methods = {"original":full, **outs}
    methods.update({"original_"+k:(full+p)*.5 for k,p in outs.items()})
    if return_views:
        return methods
    if split != 'val':
        raise ValueError('Only validation can select the foreground strategy.')
    y = labels(split)
    ref = full.argmax(1)
    results = {}
    for name,p in methods.items():
        pred = p.argmax(1)
        results[name] = {**scores(p, y), "triggered_correct":int((pred[ids] == y[ids]).sum()),
                         "vs_original":compare(pred, y, ref)}
    best = max(results, key=lambda k:(results[k]["correct"], -results[k]["loss"]))
    data = dict(training_rows_sha256=manifest, split=split, gate=GATE, triggered=len(ids),
                selected=best, metrics=results)
    print(json.dumps(data, indent=2))
    (FINAL / f"foreground_{split}.json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    torch.set_num_threads(7)
    run("val")
