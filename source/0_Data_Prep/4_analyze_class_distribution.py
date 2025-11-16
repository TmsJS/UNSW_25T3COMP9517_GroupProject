import os
import matplotlib.pyplot as plt
from collections import Counter
from pathlib import Path

# =========================================================
# 1. Auto detect project root directory
# =========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "datasets/raw"
OUT_DIR = PROJECT_ROOT / "outputs/0_class_distribution"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
print("Data root   :", DATA_ROOT)
print("Output dir  :", OUT_DIR)

# =========================================================
# 2. Class names
# =========================================================
CLASS_NAMES = [
    "Ants", "Bees", "Beetles", "Caterpillars", "Earthworms", "Earwigs",
    "Grasshoppers", "Moths", "Slugs", "Snails", "Wasps", "Weevils"
]

splits = ["train", "valid", "test"]

# =========================================================
# 3. Count labels for a dataset split
# =========================================================
def count_split(split):
    label_dir = DATA_ROOT / split / "labels"
    cls_list = []

    if not label_dir.exists():
        print(f"Warning: label directory not found: {label_dir}")
        return Counter()

    for root, _, files in os.walk(label_dir):
        for f in files:
            if f.endswith(".txt"):
                with open(os.path.join(root, f), "r") as fp:
                    for line in fp:
                        parts = line.strip().split()
                        if parts:
                            cls_list.append(int(parts[0]))

    return Counter(cls_list)


# =========================================================
# 4. Save histogram plot
# =========================================================
def save_plot(counter, split):
    counts = [counter.get(i, 0) for i in range(len(CLASS_NAMES))]

    plt.figure(figsize=(11, 6))
    plt.bar(CLASS_NAMES, counts)
    plt.xticks(rotation=45)
    plt.ylabel("Instances")
    plt.title(f"Class distribution — {split}")
    plt.tight_layout()

    out_png = OUT_DIR / f"{split}_distribution.png"
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"Saved plot → {out_png}")


# =========================================================
# 5. Process each split
# =========================================================
for split in splits:
    print(f"\n=============== {split.upper()} ===============")

    counter = count_split(split)
    total = sum(counter.values())
    out_txt = OUT_DIR / f"{split}_stats.txt"

    with open(out_txt, "w") as f:
        if total == 0:
            msg = "No labels found.\n"
            f.write(msg)
            print(msg.strip())
            continue

        # Per-class stats
        for i, name in enumerate(CLASS_NAMES):
            c = counter.get(i, 0)
            pct = (c / total * 100) if total > 0 else 0
            line = f"{name:15s} : {c:6d} ({pct:5.2f}%)"
            print(line)
            f.write(line + "\n")

        # Imbalance ratio
        max_cls = max(counter.values()) if counter else 0
        min_cls = min(counter.values()) if counter else 0

        if min_cls == 0:
            imb_ratio = float("inf")
        else:
            imb_ratio = max_cls / min_cls

        imb_line = f"\nImbalance ratio (max/min): {imb_ratio:.2f}x\n"
        f.write(imb_line)
        print(imb_line.strip())

    print(f"Saved stats → {out_txt}")

    # Save histogram
    save_plot(counter, split)
