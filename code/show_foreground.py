"""Display the first four uncertainty-triggered validation examples in workbook order."""
import json
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from dataset import ARCHIVE, rgb, split_rows
from ensemble import predict
from foreground import GATE, foreground, heatmaps
from model import backbone, torch
from retrain import FINAL

@torch.inference_mode()
def run():
    manifest = json.loads((FINAL/"selection.json").read_text())["training"]["training_rows_sha256"]
    p = predict("pooled", "val", manifest)
    ids = torch.where(p.amax(1) < GATE)[0][:16]
    with ZipFile(ARCHIVE) as z:
        ims = [rgb(z, split_rows("val")[i][0]) for i in ids]
    heat = heatmaps(backbone("dino"), ims)
    fig, axes = plt.subplots(3,4, figsize=(9,5.5), layout="constrained")
    for i in range(4):
        crop,mask = foreground(ims[i],heat[i])
        for j,view in enumerate([ims[i],crop,mask]):
            ax=axes[j,i]
            ax.imshow(view)
            ax.axis("off")
        axes[0,i].set_title("Validation row "+str(int(ids[i])+2),fontsize=10)
    fig.savefig(FINAL/"foreground_examples.jpg",dpi=140)
    plt.close(fig)

if __name__ == "__main__":
    torch.set_num_threads(7)
    run()
