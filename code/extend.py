"""Supplement: CPU classifiers using exactly the same reviewed set. No test search."""
import json
from sklearn.metrics import f1_score

from dataset import CLASSES
from model import F, matrix, torch
from retrain import FINAL, training_rows
from train import labels
from ensemble import predict


def scores(p, y):
    pred = p.argmax(1)
    return {"n": len(y), "correct": int((pred == y).sum()),
            "accuracy": float((pred == y).sum()) / len(y),
            "loss": float(F.nll_loss(p.clamp_min(1.e-30).log(), y)),
            "macro_f1": float(f1_score(y, pred, average="macro"))}


def candidates(split, keep, y, meta):
    # Fit discriminants using train rows only; the splits never share labels.
    selected = json.loads((FINAL / "selection.json").read_text())["selected"]
    manifest = meta["training_rows_sha256"]
    ref = predict(selected, split, manifest)
    x = matrix(selected, "train")[keep]
    q = matrix(selected, split)
    y1 = F.one_hot(y, len(CLASSES)).float()
    mu = y1.T @ x / y1.sum(0)[:,None]
    methods = {"single":ref}
    methods["centroid"] = (q @ F.normalize(mu).T * 35).softmax(1)
    # 32 closest training points, exponential distance weighting.
    d, idx = (q @ x.T).topk(32, dim=1)
    methods["knn"] = (y1[idx] * (d / .07).softmax(1).unsqueeze(2)).sum(1)
    centered = x - mu[y]
    scatter = centered.T @ centered
    # A diagonal shrinkage term keeps the solve stable.
    scale = scatter.diagonal().mean()
    for a in (.25, 1., 4.):
        w = torch.linalg.solve(scatter + a*scale*torch.eye(x.size(1)), mu.T)
        logits = (q @ w - .5*(mu.T*w).sum(0))
        methods[f"lda_{a}"] = (logits*scale*(1+a)*45).softmax(1)
    for a in (1., 10., 100.):
        w = torch.linalg.solve(x.T@x + a*torch.eye(x.size(1)), x.T@y1)
        methods[f"ridge_{a}"] = (q@w * 12.).softmax(1)
    for name, prob in list(methods.items()):
        if name != "single":
            methods["blend_"+name] = .5*(ref+prob)
    return methods


def run():
    keep, y, meta = training_rows()
    methods = candidates("val", keep, y, meta)
    val = labels("val")
    results = {k:scores(p,val) for k,p in methods.items()}
    best = max(results, key=lambda k:(results[k]["correct"], -results[k]["loss"]))
    report = {"post_hoc":True, "training_rows_sha256":meta["training_rows_sha256"],
              "rule":"validation correct then smaller log loss", "selected":best,"validation":results}
    (FINAL / "extra_selection.json").write_text(json.dumps(report, indent=2)+"\n")
    for k, r in results.items():
        print(k, r["correct"], round(r["loss"],5))
    print("Selected",best)


if __name__ == "__main__":
    torch.set_num_threads(7)
    run()
