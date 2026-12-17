"""Train ALL four heads from scratch after review. No original head is loaded."""
import csv
from collections import Counter
import hashlib
import json

from clean import reviewed_labels
from dataset import CLASSES, OUT, ROOT, split_rows
from model import matrix, torch
from train import STAGES, fit, labels

FINAL = OUT / "reviewed"


def training_rows():
    path = ROOT / "corrections.csv"
    with path.open(encoding="utf-8") as f:
        edits = list(csv.DictReader(f))
    rows = split_rows("train")
    corrected = reviewed_labels(rows, edits)
    keep = corrected >= 0
    changed = keep & (corrected != labels("train"))
    retained = [(p, int(corrected[i])) for i, (p, _) in enumerate(rows) if keep[i]]
    if len(retained) != len(set(p for p, _ in retained)):
        raise ValueError("duplicate training path")
    packed = "".join(f"{p}\t{idx}\n" for p, idx in retained).encode()
    counts = Counter(CLASSES[idx] for _, idx in retained)
    summary = dict(original=len(rows), relabelled=int(changed.sum()), excluded=int((~keep).sum()),
                   retained=len(retained), counts=dict(counts),
                   corrections_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   training_rows_sha256=hashlib.sha256(packed).hexdigest())
    if (summary["relabelled"], summary["excluded"], len(retained)) != (29, 48, 20895):
        raise ValueError("Unexpected review manifest; please verify before refitting.")
    return keep, corrected[keep], summary


def run():
    FINAL.mkdir(exist_ok=True)
    keep, y, summary = training_rows()
    print(summary, flush=True)
    validation = {}
    for stage in STAGES:
        # Only per-image, label-independent pretrained embeddings are reused.
        x = matrix(stage, "train")[keep]
        assert len(x) == len(y)
        state, history = fit(x, y, (matrix(stage, "val"), labels("val")))
        state.update(stage=stage, training_rows_sha256=summary["training_rows_sha256"])
        torch.save(state, FINAL / f"{stage}.pt")
        (FINAL / f"{stage}.json").write_text(json.dumps(history, indent=2) + "\n")
        validation[stage] = state["metrics"]
        print(stage, state["metrics"], flush=True)
    selected = max(STAGES, key=lambda k: (validation[k]["correct"], -validation[k]["loss"]))
    record = dict(training=summary, selected=selected, validation=validation)
    (FINAL / "selection.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(7)
    run()
