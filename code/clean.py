"""Check explicit training-only annotations, refit, then freeze model selection."""
import csv
import json

from dataset import CLASSES, ROOT, OUT, split_rows
from model import matrix, torch
from train import STAGES, labels, fit


def reviewed_labels(entries, decisions):
    idx = {p: i for i, (p, _) in enumerate(entries)}
    y = torch.tensor([v for _, v in entries])
    seen = set()
    for row in decisions:
        path = row["relative_path"]
        if path not in idx or path in seen:
            raise ValueError(f"Unknown training path or duplicate: {path}")
        i = idx[path]
        old, new = row["original"], row["corrected"]
        if CLASSES[y[i]] != old or old == new or not row["evidence"].strip():
            raise ValueError(f"Invalid correction: {path}")
        y[i] = CLASSES.index(new) if new != "exclude" else -1
        seen.add(path)
    return y


def run():
    # Choose the best pre-review configuration by validation only.
    saved = {s: torch.load(OUT / f"{s}.pt", map_location="cpu", weights_only=True)["metrics"]
             for s in STAGES}
    def key(s):
        return (saved[s]["correct"], -saved[s]["loss"])
    source = max(STAGES, key=key)
    with (ROOT / "corrections.csv").open(encoding="utf-8") as f:
        edits = list(csv.DictReader(f))
    y = reviewed_labels(split_rows("train"), edits)
    keep = y >= 0
    x, val = matrix(source, "train"), matrix(source, "val")
    check, history = fit(x[keep], y[keep], (val, labels("val")))
    check["stage"] = source
    torch.save(check, OUT / "cleaned.pt")
    (OUT / "cleaned.json").write_text(json.dumps(history, indent=2)+"\n")
    saved["cleaned"] = check["metrics"]
    # Select once before test extraction. No test feedback enters this decision.
    selected = max(saved, key=key)
    summary = {"pre_review_best": source, "selected": selected, "validation": saved,
               "relabelled": int(((y != labels("train")) & keep).sum()),
               "excluded": int((~keep).sum()), "retained": int(keep.sum())}
    (OUT / "selection.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(7)
    run()
