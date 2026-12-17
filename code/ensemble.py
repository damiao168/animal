"""Post-hoc CPU voting experiment. Choose on validation before evaluating test."""
import csv
import json

from sklearn.metrics import f1_score
from model import F, LinearProbe, matrix, torch
from dataset import CLASSES, split_rows
from retrain import FINAL as OUT
from train import labels
from test import compare

# Ordered tie-break for model selection: fewer members, then soft voting.
GROUPS = {
    "three": ("cls", "pooled", "fusion"),
    "four": ("cls", "pooled", "fusion", "baseline"),
}


@torch.inference_mode()
def predict(name, split, manifest):
    state = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)
    if state.get("training_rows_sha256") != manifest or state["stage"] != name:
        raise ValueError(f"Checkpoint does not match reviewed training data: {name}")
    x = matrix(state["stage"], split)
    head = LinearProbe(x.shape[1])
    head.load_state_dict(state["state"])
    return head.eval()(x).softmax(1)


def vote(p):
    """p has shape [classifiers, images, classes]. Return soft, hard, tie count."""
    mean = p.mean(0)
    counts = F.one_hot(p.argmax(2), p.size(2)).sum(0)
    top = counts == counts.amax(1, keepdim=True)
    # Only tied winners may win. An exact probability tie goes to the lower ID.
    hard = mean.masked_fill(~top, -1.).argmax(1)
    return mean.argmax(1), hard, int((top.sum(1) > 1).sum())


def evaluate(split, reference, manifest):
    y = labels(split)
    prob = {k: predict(k, split, manifest) for k in dict.fromkeys(k for g in GROUPS.values() for k in g)}
    ref = prob[reference].argmax(1)
    preds, groups, metrics = {}, {}, {}
    for group, members in GROUPS.items():
        p = torch.stack([prob[k] for k in members])
        soft, hard, ties = vote(p)
        disagree = (p.argmax(2) != p[0].argmax(1)).any(0)
        groups[group] = dict(member_disagreements=int(disagree.sum()), hard_ties=ties)
        for strategy, pred in (("soft", soft), ("hard", hard)):
            key = group + "_" + strategy
            preds[key] = pred
            count = int((y == pred).sum())
            metrics[key] = dict(correct=count, accuracy=count / len(y),
                                macro_f1=float(f1_score(y, pred, average="macro")),
                                vs_reference=compare(pred, y, ref))
    return dict(n=len(y), reference_correct=int((ref == y).sum()),
                groups=groups, metrics=metrics), preds, ref


def run():
    source = json.loads((OUT / "selection.json").read_text())
    selected = source["selected"]
    manifest = source["training"]["training_rows_sha256"]
    val, _, _ = evaluate("val", selected, manifest)
    best = max(val["metrics"], key=lambda k: val["metrics"][k]["correct"])
    plan = dict(post_hoc=True, reference=selected, members=GROUPS, training_rows_sha256=manifest,
                rule="max validation correct; ties prefer fewer heads, then soft",
                selected_vote=best, validation=val)
    (OUT / "vote_selection.json").write_text(json.dumps(plan, indent=2) + "\n")
    print("Validation selected:", best, flush=True)
    test, preds, ref = evaluate("test", selected, manifest)
    (OUT / "vote_test.json").write_text(json.dumps(test, indent=2) + "\n")
    with (OUT / "vote_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relative_path", "original", selected, *preds])
        for i, (path, label) in enumerate(split_rows("test")):
            w.writerow([path, CLASSES[label], CLASSES[ref[i]], *[CLASSES[p[i]] for p in preds.values()]])
    for name in preds:
        print(name, "validation", val["metrics"][name]["correct"], "test", test["metrics"][name])


if __name__ == "__main__":
    torch.set_num_threads(7)
    run()
