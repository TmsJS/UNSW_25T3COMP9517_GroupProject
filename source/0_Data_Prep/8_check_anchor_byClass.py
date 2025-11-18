import os
from pathlib import Path
import glob
import numpy as np

ROOT = "/home/thomas/My_Programs/COMP9517_CV/datasets/raw"
IMG_SIZE = 640  # 你说图片全是640x640

CLASS_NAMES = [
    "Ants","Bees","Beetles","Caterpillars","Earthworms","Earwigs",
    "Grasshoppers","Moths","Slugs","Snails","Wasps","Weevils"
]

areas = {i: [] for i in range(12)}
widths = {i: [] for i in range(12)}
heights = {i: [] for i in range(12)}

for split in ["train", "valid", "test"]:
    label_dir = Path(ROOT) / split / "labels"
    for txt in label_dir.glob("*.txt"):
        with open(txt, "r") as f:
            for line in f.readlines():
                c, xc, yc, w, h = map(float, line.split())

                px = w * IMG_SIZE
                py = h * IMG_SIZE
                areas[int(c)].append(px * py)
                widths[int(c)].append(px)
                heights[int(c)].append(py)

print("\n=== Average bbox size per class ===")
for cid, name in enumerate(CLASS_NAMES):
    a = np.mean(areas[cid])
    w = np.mean(widths[cid])
    h = np.mean(heights[cid])
    print(f"{name:<15}  area={a:7.2f} px²   w={w:6.2f} px   h={h:6.2f} px")
