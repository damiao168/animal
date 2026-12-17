"""Frozen comparison: no parameter or model is chosen here."""
import csv
import json
from zipfile import ZipFile

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from dataset import ARCHIVE, CLASSES, OUT, rgb, split_rows
from model import LinearProbe, matrix, torch
from train import score, labels


def predict(checkpoint, out=OUT, manifest=None):
    state = torch.load(out / f"{checkpoint}.pt", map_location="cpu", weights_only=True)
    if manifest and (state.get("training_rows_sha256") != manifest or state["stage"] != checkpoint):
        raise ValueError(f"Wrong reviewed checkpoint: {checkpoint}")
    x = matrix(state["stage"], "test")
    head = LinearProbe(x.shape[1])
    head.load_state_dict(state["state"])
    with torch.inference_mode():
        return head.eval()(x)


def compare(pred, y, ref):
    better = int(((pred == y) & (ref != y)).sum())
    worse = int(((pred != y) & (ref == y)).sum())
    p = binomtest(better, better+worse, .5).pvalue if better+worse else 1.
    return {"newly_correct": better, "newly_wrong": worse, "mcnemar_exact_p": p}


def plots(cm, y, pred, out=OUT):
    fig, ax = plt.subplots(figsize=(8.1, 7.1), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("teal", ["#fffbef", "#a3cfc9", "#015b60"])
    rates = cm / cm.sum(1, keepdims=True)
    ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                color="white" if rates[i, j] > .65 else "#933b23" if cm[i, j] else "#9b9e9d")
    ax.set_xticks(range(10), CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set(xlabel="Predicted class", ylabel="Original test label")
    ax.set_title("Test confusion matrix   /   counts, shaded by row proportion", pad=14)
    fig.savefig(out / "confusion.png", dpi=156)
    plt.close(fig)
    # Deterministic, balanced display: up to one example per original class.
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.4), layout="constrained")
    shown = []
    with ZipFile(ARCHIVE) as z:
        for row, matches in enumerate([pred == y, pred != y]):
            first = [int(ids[0]) for k in range(10) if len(ids := torch.where(matches & (y == k))[0])]
            for col, ax in enumerate(axes[row]):
                ax.axis("off")
                if col >= len(first):
                    continue
                i = first[col]
                path = split_rows("test")[i][0]
                shown.append(path)
                ax.imshow(rgb(z, path))
                ax.set_title(f"{CLASSES[y[i]]} / {CLASSES[pred[i]]}", fontsize=10,
                             color="#015b60" if not row else "#a34839")
    fig.savefig(out / "examples.jpg", dpi=140)
    plt.close(fig)
    return shown


def run(out=OUT):
    plan = json.loads((out / "selection.json").read_text())
    selected = plan["selected"]
    manifest = plan.get("training", {}).get("training_rows_sha256")
    y = labels("test")
    results, predictions = {}, {}
    for name in plan["validation"]:
        logits = predict(name, out, manifest)
        results[name] = score(logits, y)
        predictions[name] = logits.argmax(1)
        if name == selected:
            confidence = logits.softmax(1).amax(1)
        print(name, results[name], flush=True)
    pred = predictions[selected]
    cm = confusion_matrix(y, pred, labels=list(range(len(CLASSES))))
    assert cm.sum() == len(y) and int(cm.trace()) == results[selected]["correct"]
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_path", "original", "predicted", "confidence", *predictions])
        for i, (path, label) in enumerate(split_rows("test")):
            writer.writerow([path, CLASSES[label], CLASSES[pred[i]], round(float(confidence[i]), 7),
                             *[CLASSES[p[i]] for p in predictions.values()]])
    with (out / "confusion.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true / predicted"] + CLASSES)
        writer.writerows([[label] + row for label, row in zip(CLASSES, cm.tolist())])
    report = classification_report(y, pred, labels=list(range(10)), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    ci = binomtest(results[selected]["correct"], len(y)).proportion_ci(method="wilson")
    data = {"selected": selected, "test": results, "report": report,
            "selected_wilson_95": list(ci), "confusion": cm.tolist(),
            "vs_baseline": compare(pred, y, predictions["baseline"]),
            "examples": plots(cm, y, pred, out)}
    if "cleaned" in predictions:
        source = plan["pre_review_best"]
        data["cleaned_vs_source"] = compare(predictions["cleaned"], y, predictions[source])
    else:
        data["training_rows_sha256"] = manifest
    (out / "test.json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    torch.set_num_threads(7)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewed", action="store_true")
    args = parser.parse_args()
    run(OUT / "reviewed" if args.reviewed else OUT)
