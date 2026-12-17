"""Use a larger full-frame input only when the primary model is uncertain."""
import json
import csv
from zipfile import ZipFile

import numpy as np
from PIL import Image

from dataset import ARCHIVE, CLASSES, rgb, split_rows
from ensemble import predict
from extend import scores
from foreground import GATE
from model import F, LinearProbe, SIDES, backbone, encode, torch
from retrain import FINAL
from train import labels
from test import compare

HIGH = 448


@torch.inference_mode()
def run(split, plan=None, *, return_views=False):
    source = json.loads((FINAL / "selection.json").read_text())
    if source["selected"] != "pooled":
        raise ValueError("The protocol was fixed for the pooled model.")
    manifest = source["training"]["training_rows_sha256"]
    origin = predict("pooled", split, manifest)
    ids = torch.where(origin.amax(1) < GATE)[0]
    state = torch.load(FINAL / "pooled.pt", map_location="cpu", weights_only=True)
    head = LinearProbe(768).eval()
    head.load_state_dict(state["state"])
    old = SIDES["dino"]
    try:
        SIDES["dino"] = HIGH
        net = backbone("dino")
    finally:
        SIDES["dino"] = old
    rows = split_rows(split)
    large = origin.clone()
    with ZipFile(ARCHIVE) as z:
        for group in ids.split(8):
            images = [rgb(z, rows[i][0]).resize((HIGH,HIGH),Image.Resampling.BICUBIC) for i in group]
            e = encode(net, "dino", torch.from_numpy(np.stack([np.asarray(im) for im in images])))
            x = F.normalize(torch.cat([F.normalize(a) for a in e.chunk(2, dim=1)], dim=1))
            large[group] = head(x).softmax(1)
            print(split, int(group[-1]), flush=True)
    methods = {"original":origin, "large":large, "mean":(large+origin)*.5}
    if return_views:
        return methods
    if split == 'test' and plan is None:
        raise ValueError('Select a resolution on validation before testing.')
    y = labels(split)
    if plan is not None:
        methods = {plan["selected"]:methods[plan["selected"]]}
    metrics = {k:{**scores(p,y), "vs_original":compare(p.argmax(1), y, origin.argmax(1))}
               for k,p in methods.items()}
    selected = max(metrics, key=lambda k:(metrics[k]["correct"], -metrics[k]["loss"]))
    record = dict(training_rows_sha256=manifest, split=split, high=HIGH, gate=GATE,
                  triggered=len(ids), selected=selected, metrics=metrics)
    print(record, flush=True)
    (FINAL / f"highres_{split}.json").write_text(json.dumps(record, indent=2)+"\n")
    if split == "test":
        with (FINAL / "highres_predictions.csv").open("w", newline="", encoding="utf-8") as f:
            w=csv.writer(f)
            w.writerow(["relative_path","original","pooled","triggered","prediction"])
            pred = methods[selected].argmax(1)
            for i, (path,c) in enumerate(rows):
                w.writerow([path,CLASSES[c],CLASSES[origin[i].argmax()],int(origin[i].max()<GATE),CLASSES[pred[i]]])
    return record


if __name__ == "__main__":
    torch.set_num_threads(7)
    plan = run("val")
    if plan["selected"] != "original":
        run("test", plan)
