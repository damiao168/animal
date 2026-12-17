"""Score every previously specified variant on the same split. Never rank or tune here."""
import csv
import json

import foreground
import highres
from dataset import CLASSES, split_rows
from extend import candidates, scores
from model import torch
from retrain import FINAL, training_rows
from test import compare
from train import labels


@torch.inference_mode()
def run():
    keep, target, meta = training_rows()
    manifest = meta["training_rows_sha256"]
    records = [json.loads((FINAL / f).read_text()) for f in
               ("extra_selection.json", "foreground_val.json", "highres_val.json")]
    if not all(p["training_rows_sha256"] == manifest for p in records):
        raise ValueError("Training cohort changed after validation.")
    if (records[1]["gate"] != foreground.GATE or records[2]["gate"] != highres.GATE
            or records[2]["high"] != highres.HIGH):
        raise ValueError("Locked image-processing parameters changed.")
    methods = candidates("test", keep, target, meta)
    if list(methods) != list(records[0]["validation"]):
        raise ValueError("Classifier candidate list changed.")
    for module, plan, prefix in [(foreground, records[1], ""), (highres, records[2], "hi_")]:
        p = module.run("test", return_views=True)
        if list(p) != list(plan["metrics"]) or not torch.equal(p["original"], methods["single"]):
            raise ValueError("Mismatched reference or method list.")
        methods.update({prefix+k:v for k,v in p.items() if k != "original"})
    y = labels("test")
    pred = {k:p.argmax(1) for k,p in methods.items()}
    metrics = {k:{**scores(p,y), "vs_original":compare(pred[k], y, pred["single"])}
               for k,p in methods.items()}
    data = dict(training_rows_sha256=manifest, split="test", post_hoc=True,
                selection="none; fixed comparisons only", metrics=metrics)
    (FINAL/"all_test.json").write_text(json.dumps(data, indent=2)+"\n")
    with (FINAL/"all_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["relative_path","original",*pred])
        for i,(path,idx) in enumerate(split_rows("test")):
            w.writerow([path,CLASSES[idx],*[CLASSES[p[i]] for p in pred.values()]])
    for k,m in metrics.items():
        print(k, m["correct"], round(m["accuracy"]*100, 2), m["vs_original"])


if __name__ == "__main__":
    torch.set_num_threads(7)
    run()
