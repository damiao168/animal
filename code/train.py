"""Train on the official training split; only validation scores select weights."""
import argparse
import copy
import csv
import json

from model import LinearProbe, matrix, torch, F
from dataset import CLASSES, OUT, ROOT, split_rows

STAGES = ["baseline", "cls", "pooled", "fusion"]
SEED = 2026
EPOCHS = 20


def labels(split):
    return torch.tensor([idx for _, idx in split_rows(split)])


def score(logits, y):
    correct = int((logits.argmax(1) == y).sum())
    return {"correct": correct, "n": len(y), "accuracy": correct / len(y),
            "loss": F.cross_entropy(logits, y).item()}


def fit(x, y, valid=None, epochs=EPOCHS):
    torch.manual_seed(SEED)
    head = LinearProbe(x.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=.045, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.001)
    history, best, saved = [], (-1, -float("inf")), None
    for epoch in range(1, epochs + 1):
        total = 0.
        for idx in torch.randperm(len(y)).split(256):
            loss = F.cross_entropy(head(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        schedule.step()
        if valid is not None:
            with torch.no_grad():
                stats = score(head(valid[0]), valid[1])
            row = {"epoch": epoch, "train_loss": total/len(y), **stats}
            history.append(row)
            key = (stats["correct"], -stats["loss"])
            if key > best:
                best = key
                saved = {"state": copy.deepcopy(head.state_dict()), "metrics": row}
    return (saved, history) if valid is not None else head.eval()


def train(stage):
    OUT.mkdir(exist_ok=True)
    x, v = matrix(stage, "train"), matrix(stage, "val")
    y = labels("train")
    saved, history = fit(x, y, (v, labels("val")))
    saved["stage"] = stage
    torch.save(saved, OUT / f"{stage}.pt")
    (OUT / f"{stage}.json").write_text(json.dumps(history, indent=2) + "\n")
    print(stage, saved["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES + ["all"])
    args = parser.parse_args()
    torch.set_num_threads(7)
    for stage in STAGES if args.stage == "all" else [args.stage]:
        train(stage)
