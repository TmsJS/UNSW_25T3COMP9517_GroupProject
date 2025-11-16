from effdet import get_efficientdet_config, EfficientDet, DetBenchTrain
from effdet.efficientdet import HeadNet
from effdet import create_model, DetBenchTrain, DetBenchPredict

import os, random, json, torch, torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np
from tqdm import tqdm
import platform
import time

import pycocotools
import faster_coco_eval
from torchmetrics.detection import MeanAveragePrecision

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# YOLO Classes
YOLO_CLASSES = [
    "Ants",
    "Bees",
    "Beetles",
    "Caterpillars",
    "Earthworms",
    "Earwigs",
    "Grasshoppers",
    "Moths",
    "Slugs",
    "Snails",
    "Wasps",
    "Weevils"
]

IMG_SIZE = 640  # All images are 640x640
NUM_CLASSES = len(YOLO_CLASSES)  # = 12

DATA_YAML = "/home/thomas/My_Programs/COMP9517_CV/datasets/raw/data.yaml"
OUT_DIR = "/home/thomas/My_Programs/COMP9517_CV/outputs/2.Detector/EfficientDet"
os.makedirs(OUT_DIR, exist_ok=True)

def collate_fn(batch):
    """
    Detection 任务通用 collate:
    返回 (images, targets)，其中
      images: tuple[Tensor]
      targets: tuple[dict]
    """
    return tuple(zip(*batch))


class AgroPestEffDetDataset(Dataset):
    """
    读取 YOLO txt → 训练 EfficientDet：
    - labels: YOLO class (0~11)
    - EfficientDet 内部 cls: 0~11
    - COCO json 用于 image_id 映射 (file_name → COCO id)
    """
    def __init__(self, root, split="train", subset_ratio=1.0, seed=9517):
        self.img_dir = os.path.join(root, split, "images")
        self.label_dir = os.path.join(root, split, "labels")

        self.imgs = sorted([f for f in os.listdir(self.img_dir)
                            if f.endswith(".jpg")])

        # 子集采样（可选）
        if 0 < subset_ratio < 1.0:
            random.seed(seed)
            n = int(len(self.imgs) * subset_ratio)
            self.imgs = random.sample(self.imgs, n)
            self.imgs = sorted(self.imgs)
            print(f"[INFO] Using {n} images for split='{split}'")

        # 读取 COCO JSON，用于 file_name → image_id
        ann_path = os.path.join(root, f"{split}.json")
        coco = json.load(open(ann_path))
        self.id_map = {img["file_name"]: img["id"] for img in coco["images"]}

    def __getitem__(self, idx):
        img_name = self.imgs[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(self.label_dir,
                                  img_name.replace(".jpg", ".txt"))

        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        boxes = []
        labels = []

        if os.path.exists(label_path):
            with open(label_path) as f:
                for line in f:
                    c, x, y, bw, bh = map(float, line.strip().split())

                    xmin = (x - bw / 2) * w
                    ymin = (y - bh / 2) * h
                    xmax = (x + bw / 2) * w
                    ymax = (y + bh / 2) * h

                    xmin = max(0, xmin)
                    ymin = max(0, ymin)
                    xmax = min(w - 1, xmax)
                    ymax = min(h - 1, ymax)

                    if xmax <= xmin or ymax <= ymin:
                        continue

                    boxes.append([xmin, ymin, xmax, ymax])
                    # 对于 EfficientDet: class 从 0 开始
                    labels.append(int(c))  # 0~11

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        coco_image_id = self.id_map[img_name]

        target = {
            "bbox": boxes,         # [N, 4] xyxy
            "cls": labels,         # [N] 0~11
            "image_id": int(coco_image_id)
        }

        img = F.to_tensor(img)    # [3, H, W], 0~1

        return img, target

    def __len__(self):
        return len(self.imgs)


# ============================================================
# 3. EfficientDet 预测结果 → COCO 格式
# ============================================================

def effdet_to_coco(pred_tensor, img_ids, score_thresh=0.01):
    """
    pred_tensor: Tensor[B, num_det, 6]    (x1, y1, x2, y2, score, cls)
    img_ids: list[int]，对应 COCO image_id
    """
    results = []
    B = pred_tensor.shape[0]

    for i in range(B):
        img_id = int(img_ids[i])
        preds = pred_tensor[i]   # [num_det, 6]

        for det in preds:
            x1, y1, x2, y2, score, cls = det.tolist()

            if score < score_thresh:
                continue

            results.append({
                "image_id": img_id,
                "category_id": int(cls) + 1,          # 0~11 → 1~12
                "bbox": [x1, y1, x2 - x1, y2 - y1],   # COCO: xywh
                "score": float(score)
            })

    return results

# ============================================================
# 4. COCO 评估函数
# ============================================================

def compute_coco_metrics(gt_json, dt_json):
    coco_gt = COCO(gt_json)
    coco_dt = coco_gt.loadRes(dt_json)

    evaluator = COCOeval(coco_gt, coco_dt, iouType='bbox')
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    mAP_50_95 = evaluator.stats[0]   # AP@[.50:.95]
    mAP50 = evaluator.stats[1]       # AP50
    mAP75 = evaluator.stats[2]       # AP75

    return {
        "mAP_50_95": mAP_50_95,
        "mAP50": mAP50,
        "mAP75": mAP75
    }


def evaluate_effdet_coco(model_eval, loader, device, gt_json,
                         save_json="pred.json", score_thresh=0.01):
    model_eval.eval()
    all_results = []

    with torch.no_grad():
        for imgs, targets in tqdm(loader, desc="Evaluating EfficientDet"):
            # imgs: tuple[Tensor] → stack
            imgs_gpu = torch.stack([i.to(device) for i in imgs])  # [B,3,H,W]

            # img_scale / img_size 必须传
            B = imgs_gpu.shape[0]
            img_scales = torch.ones((B,), device=device)
            img_sizes = torch.tensor([[IMG_SIZE, IMG_SIZE]] * B,
                                     dtype=torch.float32,
                                     device=device)

            preds = model_eval(imgs_gpu, img_info={"img_scale": img_scales, "img_size": img_sizes})
            preds = preds.detach().cpu()

            img_ids = [int(t["image_id"]) for t in targets]

            all_results.extend(effdet_to_coco(preds, img_ids,
                                              score_thresh=score_thresh))

    json.dump(all_results, open(save_json, "w"), indent=2)
    print(f"Saved pred json: {save_json}")

    return compute_coco_metrics(gt_json, save_json)


# Training Header
def print_header(model, optimizer, scheduler, train_ds_len, val_ds_len, epochs, batch_size, out_dir):

    # ---- Model name ----
    model_name = model.__class__.__name__

    # ---- Optimizer name + params ----
    opt_name = optimizer.__class__.__name__
    opt_params = {k: v for k, v in optimizer.defaults.items()}
    
    # ---- Scheduler name ----
    sched_name = scheduler.__class__.__name__ if scheduler is not None else "None"

    print(f"{model_name} Trainer:\nPython-{platform.python_version()}  "
          f"torch-{torch.__version__}  "
          f"CUDA:{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    
    # ---- Model summary ----
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {model_name}")
    print(f"Layers: {len(list(model.parameters()))}, "
          f"Parameters: {total_params:,}, Trainable: {trainable_params:,}")
    print(f"Optimizer: {opt_name} {opt_params}")
    print(f"Scheduler: {sched_name}")

    print(f"Saving results to: {out_dir}")
    print(f"Start training for {epochs} epochs (batch_size={batch_size})")
    print("")



# ============================================================
# 6. 创建 EfficientDet 模型
# ============================================================

def create_efficientdet(num_classes=NUM_CLASSES,
                        model_name="tf_efficientdet_d4"):
    # effdet 官方接口
    net = create_model(
        model_name,
        pretrained=True,
        num_classes=num_classes,      # 12
        image_size=(IMG_SIZE, IMG_SIZE)
    )

    # 训练 & 预测包装器
    model_train = DetBenchTrain(net)
    model_eval = DetBenchPredict(net)

    return model_train, model_eval


# ============================================================
# 7. 训练主函数
# ============================================================

def train_efficientdet(
    root="/home/thomas/My_Programs/COMP9517_CV/datasets/raw",
    subset_ratio=1.0, 
    num_epochs=50,
    patience=5,
    batch_size=4,
    lr=0.0005,
    device="cuda",
    num_workers=6,
    out_dir="/home/thomas/My_Programs/COMP9517_CV/outputs/2.Detector/EfficientDet",
    score_thresh_eval=0.01
):
    os.makedirs(out_dir, exist_ok=True)

    # 设备
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    device = torch.device(device)

    # ------------------------------
    # Dataset & DataLoader
    # ------------------------------
    train_ds = AgroPestEffDetDataset(root, "train",  subset_ratio=subset_ratio)
    val_ds = AgroPestEffDetDataset(root, "valid", subset_ratio=subset_ratio)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, 
                              num_workers=num_workers, pin_memory=True, persistent_workers=True)
                              
    val_loader   = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=collate_fn, 
                              num_workers=num_workers, pin_memory=True, persistent_workers=True)


    print(f"Train images: {len(train_ds)}, Val images: {len(val_ds)}")

    # ------------------------------
    # Model: tf_efficientdet_d2
    # ------------------------------
    model_train, model_eval = create_efficientdet(num_classes=NUM_CLASSES)
    model_train.to(device)
    model_eval.to(device)

    # ------------------------------
    # Optimizer & Scheduler & AMP
    # ------------------------------
    # EfficientDet 更推荐 AdamW
    optimizer = torch.optim.AdamW(model_train.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[16, 22], gamma=0.1
    )

    # AMP
    from torch.cuda import amp
    scaler = amp.GradScaler()

    print_header(model_train, optimizer, scheduler,
                 len(train_ds), len(val_ds),
                 num_epochs, batch_size, out_dir)

    best_map50_95 = 0.0
    bad_epochs = 0

    # ========================================================
    # Epoch Loop
    # ========================================================
    for epoch in range(1, num_epochs + 1):
        # ------------------------------
        # Training
        # ------------------------------
        model_train.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Training [Epoch {epoch}/{num_epochs}]")

        for imgs, targets in pbar:
            # imgs: tuple[Tensor] → stack to shape [B,3,H,W]
            imgs = torch.stack([i.to(device) for i in imgs])
            B = imgs.shape[0]

            # ──────────────────────────────────────────────
            #   FIX 1: 统计本 batch 的最大框数量
            # ──────────────────────────────────────────────
            max_len = 0
            for t in targets:
                max_len = max(max_len, t["bbox"].shape[0])

            # ──────────────────────────────────────────────
            #   FIX 2: 如果整个 batch 没有任何目标 → 跳过
            # ──────────────────────────────────────────────
            if max_len == 0:
                # EfficientDet 无法处理全空 batch，因此跳过
                continue

            # ──────────────────────────────────────────────
            #   FIX 3: 做 padding（支持 batch 内混合 empty / non-empty）
            # ──────────────────────────────────────────────
            batch_bbox = torch.zeros((B, max_len, 4), device=device)
            batch_cls  = torch.full((B, max_len), -1, device=device)  # -1 = ignore label

            for i, t in enumerate(targets):
                bi = t["bbox"].shape[0]
                if bi > 0:
                    batch_bbox[i, :bi] = t["bbox"].to(device)
                    batch_cls[i, :bi]  = t["cls"].to(device)

            # ──────────────────────────────────────────────
            #   FIX 4: EfficientDet 需要 img_scale / img_size
            # ──────────────────────────────────────────────
            img_scales = torch.ones((B,), device=device)
            img_sizes = torch.tensor([[IMG_SIZE, IMG_SIZE]] * B,
                                     dtype=torch.float32,
                                     device=device)

            targets_eff = {
                "bbox": batch_bbox,
                "cls": batch_cls,
                "img_scale": img_scales,
                "img_size": img_sizes
            }

            optimizer.zero_grad()

            # ──────────────────────────────────────────────
            #   AMP training
            # ──────────────────────────────────────────────
            with amp.autocast():
                out = model_train(imgs, targets_eff)
                loss = out["loss"]

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")


        avg_loss = total_loss / max(1, len(train_loader))
        print(f"[Epoch {epoch}] Train Loss = {avg_loss:.4f}")

        # ------------------------------
        # Validation: COCO mAP
        # ------------------------------
        print(f"Running COCO evaluation for Epoch {epoch} ...")
        pred_json = os.path.join(out_dir, f"pred_epoch{epoch}.json")

        metrics = evaluate_effdet_coco(
            model_eval,
            val_loader,
            device,
            gt_json=os.path.join(root, "valid.json"),
            save_json=pred_json,
            score_thresh=score_thresh_eval
        )

        mAP_50_95 = metrics["mAP_50_95"]
        mAP50 = metrics["mAP50"]

        print(f"[Epoch {epoch}] COCO mAP50:95 = {mAP_50_95:.4f}, "
              f"mAP50 = {mAP50:.4f}")

        # ------------------------------
        # Early Stopping
        # ------------------------------
        if mAP_50_95 > best_map50_95:
            best_map50_95 = mAP_50_95
            bad_epochs = 0
            torch.save(model_train.state_dict(),
                       os.path.join(out_dir, "best_efficientdet.pth"))
            print(f" → New best model saved! (mAP50:95={best_map50_95:.4f})")
        else:
            bad_epochs += 1
            print(f" → [Early stop] No improvement ({bad_epochs}/{patience})")
            if bad_epochs >= patience:
                print("Early stopping triggered.")
                break

        scheduler.step()

    print("\nTraining completed.")
    print(f"Best COCO mAP50:95 = {best_map50_95:.4f}")



if __name__ == "__main__":
    train_efficientdet(
            root="/home/thomas/My_Programs/COMP9517_CV/datasets/raw",
            subset_ratio=1.0, 
            num_epochs=50,
            patience=10,
            batch_size=4,                 #不要开太大，4已经很大了，1个epoch大概25分钟
            lr=2e-4,                      # 建议 EffDet 用稍小 LR
            device="cuda",
            num_workers=12,
            out_dir="/home/thomas/My_Programs/COMP9517_CV/outputs/2.Detector/EfficientDet",
            score_thresh_eval=0.001         # 评估时过滤低分框
        )

