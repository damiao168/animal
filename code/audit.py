"""Five-fold out-of-fold screening, NOT automatic pseudo-labelling."""
import csv
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw
from sklearn.model_selection import StratifiedKFold

from dataset import ARCHIVE, CLASSES, ROOT, OUT, rgb, split_rows
from model import matrix, torch
from train import fit, labels, SEED


def candidates():
    data = split_rows("train")
    x, y = matrix("fusion", "train"), labels("train")
    probs = torch.zeros(len(y), 10)
    folds = torch.empty_like(y)
    split = StratifiedKFold(5, shuffle=True, random_state=SEED)
    # Each image is predicted by a head trained without its entire fold.
    for fold, (train, hold) in enumerate(split.split(x, y), start=1):
        head = fit(x[train], y[train], epochs=12)
        with torch.no_grad():
            probs[hold] = head(x[hold]).softmax(1)
        folds[hold] = fold
        print(f"OOF fold {fold}/5", flush=True)
    pred = probs.argmax(1)
    margin = probs.amax(1) - probs[torch.arange(len(y)), y]
    order = torch.argsort(margin, descending=True, stable=True)
    rows = []
    for i in order.tolist():
        if y[i] != pred[i]:
            rows.append([len(rows) + 1, data[i][0], CLASSES[y[i]], CLASSES[pred[i]],
                         int(folds[i]), round(float(probs[i, y[i]]), 6),
                         round(float(probs[i, pred[i]]), 6)])
    OUT.mkdir(exist_ok=True)
    with (OUT / "review_candidates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "relative_path", "original", "proposed", "fold",
                         "p_original", "p_proposed"])
        writer.writerows(rows)
    return rows


def pages(rows):
    folder = ROOT / "review_pages"
    folder.mkdir(exist_ok=True)
    with ZipFile(ARCHIVE) as z:
        for offset in range(0, len(rows), 48):
            sheet = Image.new("RGB", (8*160, 6*158), "white")
            draw = ImageDraw.Draw(sheet)
            for i, (rank, path, old, new, *_details) in enumerate(rows[offset:offset+48]):
                x, y = i % 8 * 160, i // 8 * 158
                img = rgb(z, path)
                img.thumbnail((156, 133))
                sheet.paste(img, (x+(160-img.width)//2, y+(134-img.height)//2))
                draw.text((x+1, y+135), f"{rank} {old}>{new}", fill="black", font_size=12)
            sheet.save(folder / f"{offset//48+1:02d}.jpg", quality=92)
    print(f"{len(rows)} disagreements; review images in {folder.name}. Do not auto-apply.")


if __name__ == "__main__":
    torch.set_num_threads(4)
    pages(candidates())
