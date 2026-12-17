"""Test ONLY the locked uncertainty-gated horizontal flip, without test-time tuning."""
import csv
import json
from zipfile import ZipFile

from PIL import Image

from dataset import ARCHIVE, CLASSES, rgb, split_rows
from ensemble import predict
from extend import scores
from foreground import tensor
from model import F, LinearProbe, backbone, encode, torch
from retrain import FINAL
from train import labels
from test import compare


@torch.inference_mode()
def run():
    plan = json.loads((FINAL / "foreground_val.json").read_text())
    if plan["selected"] != "flip" or plan["split"] != "val":
        raise ValueError("This evaluation is only for the validation-selected flip.")
    manifest = plan["training_rows_sha256"]
    orig = predict("pooled", "test", manifest)
    ids = torch.where(orig.amax(1) < plan["gate"])[0]
    out = orig.clone()
    print("Trigger count", len(ids), flush=True)
    state = torch.load(FINAL / "pooled.pt", map_location="cpu", weights_only=True)
    head = LinearProbe(768).eval()
    head.load_state_dict(state["state"])
    net = backbone("dino")
    rows = split_rows("test")
    with ZipFile(ARCHIVE) as z:
        for idx in ids.split(16):
            im = [rgb(z, rows[i][0]).transpose(Image.Transpose.FLIP_LEFT_RIGHT) for i in idx]
            e = encode(net, "dino", tensor(im))
            x = F.normalize(torch.cat([F.normalize(a) for a in e.chunk(2, dim=1)], dim=1))
            out[idx] = head(x).softmax(1)
    y = labels("test")
    pred, ref = out.argmax(1), orig.argmax(1)
    data = dict(training_rows_sha256=manifest, split="test", gate=plan["gate"], triggered=len(ids),
                selected=plan["selected"], metrics=scores(out,y), vs_original=compare(pred,y,ref),
                original_triggered_correct=int((ref[ids]==y[ids]).sum()),
                flip_triggered_correct=int((pred[ids]==y[ids]).sum()))
    print(json.dumps(data, indent=2))
    (FINAL / "flip_test.json").write_text(json.dumps(data, indent=2)+"\n")
    with (FINAL / "flip_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relative_path","original","pooled","triggered","prediction"])
        gate = orig.amax(1) < plan["gate"]
        for i,(path,c) in enumerate(rows):
            w.writerow([path,CLASSES[c],CLASSES[ref[i]],int(gate[i]),CLASSES[pred[i]]])


if __name__ == "__main__":
    torch.set_num_threads(7)
    run()
