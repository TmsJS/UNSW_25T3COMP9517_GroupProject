#Faster R-CNN training for AgroPest12 dataset
import platform
import time
import os, random, json, torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from tqdm import tqdm
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


DATA_YAML = "/home/thomas/My_Programs/COMP9517_CV/datasets/raw/data.yaml"
OUT_DIR = "/home/thomas/My_Programs/COMP9517_CV/outputs/2.Detector/Faster_RCNN"
os.makedirs(OUT_DIR, exist_ok=True)

def collate_fn(batch):
    '''Faster R-CNN 的每张图片的目标数不一样（有些 1 个，有些 5 个）。
        PyTorch 默认无法把不等长的 label 合并，所以你要：
        返回 (images, targets) 的 tuple, Faster R-CNN 必须用这种 tuple
    '''
    # FRCNN可以训练没有目标的图
    return tuple(zip(*batch))


class AgroPestRCNNDataset(Dataset):
    """
    Convert YOLO txt → FasterRCNN target format
    Load COCO JSON to get correct image_id mapping for COCOeval
    """
    def __init__(self, root, split="train", subset_ratio=1.0, seed=9517):
        self.img_dir = os.path.join(root, split, "images")
        self.label_dir = os.path.join(root, split, "labels")

        # ---- Sorted image list (VERY IMPORTANT) ----
        self.imgs = sorted([f for f in os.listdir(self.img_dir) if f.endswith(".jpg")])

        # ---- Apply subset BEFORE mapping ----
        if 0 < subset_ratio < 1.0:
            random.seed(seed)
            n = int(len(self.imgs) * subset_ratio)
            self.imgs = random.sample(self.imgs, n)
            self.imgs = sorted(self.imgs)
            print(f"[INFO] Using {n} images for split='{split}'")

        # ---- Load COCO annotation to map file_name → image_id ----
        ann_path = os.path.join(root, f"{split}.json")
        coco = json.load(open(ann_path))

        # Build mapping: filename → COCO image_id
        self.id_map = {img["file_name"]: img["id"] for img in coco["images"]}

    def __getitem__(self, idx):
        img_name = self.imgs[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(self.label_dir, img_name.replace(".jpg", ".txt"))

        # load image
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        boxes = []
        labels = []

        # parse YOLO
        if os.path.exists(label_path):
            with open(label_path) as f:
                for line in f:
                    c, x, y, bw, bh = map(float, line.strip().split())

                    xmin = (x - bw/2) * w
                    ymin = (y - bh/2) * h
                    xmax = (x + bw/2) * w
                    ymax = (y + bh/2) * h

                    xmin = max(0, xmin)
                    ymin = max(0, ymin)
                    xmax = min(w - 1, xmax)
                    ymax = min(h - 1, ymax)

                    if xmax <= xmin or ymax <= ymin:
                        continue

                    boxes.append([xmin, ymin, xmax, ymax])
                    labels.append(int(c) + 1)

        # empty target allowed for FasterRCNN
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        area   = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iscrowd = torch.zeros((len(labels),), dtype=torch.int64)

        # IMPORTANT: use COCO image_id instead of idx
        coco_image_id = self.id_map[img_name]

        target = {
            "boxes": boxes,
            "labels": labels,
            "area": area,
            "iscrowd": iscrowd,
            "image_id": int(coco_image_id)
        }

        img = F.to_tensor(img)
        return img, target

    def __len__(self):
        return len(self.imgs)

def frcnn_to_coco(preds):
    results = []
    for pred in preds:
        boxes = pred["boxes"]
        scores = pred["scores"]
        labels = pred["labels"]
        img_id = int(pred["image_id"])

        for b, s, l in zip(boxes, scores, labels):
            x1, y1, x2, y2 = b.tolist()
            results.append({
                "image_id": img_id,
                "category_id": l.item(),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": s.item()
            })
    return results

def compute_coco_metrics(gt_json, dt_json):
    coco_gt = COCO(gt_json)
    coco_dt = coco_gt.loadRes(dt_json)

    evaluator = COCOeval(coco_gt, coco_dt, iouType='bbox')


    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    mAP_50_95 = evaluator.stats[0]   # AP@[.50:.95]
    mAP_50 = evaluator.stats[1]      # AP50
    mAP_75 = evaluator.stats[2]      # AP75

    return {
        "mAP_50_95": mAP_50_95,
        "mAP50": mAP_50,
        "mAP75": mAP_75
    }


def evaluate_frcnn_coco(model, loader, device, gt_json, save_json="pred.json"):
    model.eval()
    all_results = []

    with torch.no_grad():
        for imgs, targets in tqdm(loader, desc="Evaluating FRCNN"):
            imgs_gpu = [i.to(device) for i in imgs]
            preds = model(imgs_gpu)

            # 必须附上 image_id
            for p, t in zip(preds, targets):
                p["image_id"] = int(t["image_id"])

            preds_cpu = [
                {
                    k: (v.cpu() if torch.is_tensor(v) else v)
                    for k, v in p.items()
                }
                for p in preds
            ]

            all_results.extend(frcnn_to_coco(preds_cpu))

    json.dump(all_results, open(save_json, "w"), indent=2)
    print(f"Saved pred json: {save_json}")

    return compute_coco_metrics(gt_json, save_json)



# FRCNN Training Header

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

def train_frcnn(
    root="/home/thomas/My_Programs/COMP9517_CV/datasets/raw",
    subset_ratio = 1.0,
    num_epochs=50,
    patience=5,
    batch_size=4,
    lr=0.005,
    device="cuda",
    num_workers=6,
    out_dir="/home/thomas/My_Programs/COMP9517_CV/outputs/2.Detector/Faster_RCNN"
):
    os.makedirs(out_dir, exist_ok=True)

    # ============================================================
    # 1. Dataset
    # ============================================================
    train_ds = AgroPestRCNNDataset(root, "train", subset_ratio=subset_ratio)
    val_ds   = AgroPestRCNNDataset(root, "valid", subset_ratio=subset_ratio)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, 
                              num_workers=num_workers, pin_memory=True, persistent_workers=True)
                              
    val_loader   = DataLoader(val_ds, batch_size=2, shuffle=False, collate_fn=collate_fn, 
                              num_workers=num_workers, pin_memory=True, persistent_workers=True)

    print(f"Train images: {len(train_ds)}, Val images: {len(val_ds)}")

    # ============================================================
    # 2. Model: fasterrcnn_resnet50_fpn
    # ============================================================
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    
    # 12 class + background = 13
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=13)

    device = torch.device(device)
    model.to(device)

    # ============================================================
    # 3. Optimizer & Scheduler & AMP
    # ============================================================
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[16, 22], gamma=0.1)
    scaler = torch.cuda.amp.GradScaler()

    print_header(model, optimizer, scheduler,
                       len(train_ds), len(val_ds), num_epochs, batch_size, out_dir)

    # ============================================================
    # 4. Warmup: freeze backbone
    # ============================================================
    for p in model.backbone.parameters():
        p.requires_grad = False

    warmup_iters = 1000
    warmup_counter = 0
    print(f"Warmup started — freezing backbone for {warmup_iters} iterations")

    # ============================================================
    # 5. Training Loop
    # ============================================================
    best_map50_95 = 0
    bad_epochs = 0

    for epoch in range(1, num_epochs + 1):

        # ------------------------------
        # Training
        # ------------------------------
        model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Training [Epoch {epoch}/{num_epochs}]")
        for imgs, targets in pbar:

            imgs = [i.to(device) for i in imgs]
            targets = [
                {
                    k: (v.to(device) if torch.is_tensor(v) else v)
                    for k, v in t.items()
                }
                for t in targets
            ]

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                loss_dict = model(imgs, targets)
                loss = sum(loss_dict.values())

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

            warmup_counter += 1
            if warmup_counter == warmup_iters:
                print("Warmup finished — unfreezing backbone")
                for p in model.backbone.parameters():
                    p.requires_grad = True

        avg_loss = total_loss / len(train_loader)
        print(f"[Epoch {epoch}] Train Loss = {avg_loss:.4f}")

        # ------------------------------
        # Validation (COCO mAP)
        # ------------------------------
        print(f"Running COCO evaluation for Epoch {epoch} ...")

        pred_json = os.path.join(out_dir, f"pred_epoch{epoch}.json")
        
        metrics = evaluate_frcnn_coco(
            model,
            val_loader,
            device,
            gt_json=os.path.join(root, "valid.json"),
            save_json=pred_json
        )

        mAP_50_95 = metrics["mAP_50_95"]
        mAP50     = metrics["mAP50"]

        print(f"[Epoch {epoch}] COCO mAP50:95 = {mAP_50_95:.4f}, mAP50 = {mAP50:.4f}")

        # ------------------------------
        # Early Stopping
        # ------------------------------
        if mAP_50_95 > best_map50_95:
            best_map50_95 = mAP_50_95
            bad_epochs = 0
            torch.save(model.state_dict(), f"{out_dir}/best_frcnn.pth")
            print(f" → New best model saved! (mAP50:95={best_map50_95:.4f})")
        else:
            bad_epochs += 1
            print(f" → [Early stop]No improvement ({bad_epochs}/{patience})")
            if bad_epochs >= patience:
                print("Early stopping triggered.")
                break

        scheduler.step()

    print("\nTraining completed.")
    print(f"Best COCO mAP50:95 = {best_map50_95:.4f}")


if __name__ == "__main__":
    train_frcnn(
    root="/home/thomas/My_Programs/COMP9517_CV/datasets/raw", 
    #自行替换为你的数据源目录
    subset_ratio = 1.0,
    num_epochs=40,
    patience=5,       # 在4060的wsl2上可以用pytorch的dataloader，1个epoch大概是20分钟
                      # 5个就是100分钟了
    batch_size=8,     # 3-8，看GPU能力, 8在4060上没问题，一个epoch大概20分钟
    lr=0.005,
    num_workers=12,    #ytorch的dataloader,一定要开启；此外，jupyter调用不了pytorch的dataloader
                      #所以不要在jupyter上训练！！！！！
    device=0,         # GPU using
    out_dir="/home/thomas/My_Programs/COMP9517_CV/outputs/2.Detector/Faster_RCNN"
                       #自行替换为模型结果要保存的数据目录
    )