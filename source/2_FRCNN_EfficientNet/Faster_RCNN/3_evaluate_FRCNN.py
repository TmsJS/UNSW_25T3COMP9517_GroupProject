import os, random
import json
import torch
import numpy as np
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image

CLASS_NAMES = [
    "Ants","Bees","Beetles","Caterpillars","Earthworms","Earwigs",
    "Grasshoppers","Moths","Slugs","Snails","Wasps","Weevils"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 你训练时用的 backbone
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)

# 替换 head（你的类别数是 13）
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 13)

# 加载权重
model.load_state_dict(torch.load(
    "/home/thomas/My_Programs/COMP9517_CV/outputs/2.Detector/Faster_RCNN/best_frcnn.pth",
    map_location=device
))

model.to(device)
model.eval()

print("FRCNN model loaded successfully.")


def collate_fn(batch):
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

val_ds = AgroPestRCNNDataset("/home/thomas/My_Programs/COMP9517_CV/datasets/raw", "valid")
val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=collate_fn)


# ----------------------------------------------------------
# 1. 生成 COCO 可评估格式的 pred.json
# ----------------------------------------------------------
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
                "category_id": int(l.item() ),   # GT 是 1~12 → pred 也必须是 1~12
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(s.item())
            })
    return results


# ----------------------------------------------------------
# 2. 跑 COCOeval → 返回 evaluator
# ----------------------------------------------------------
def run_coco_eval(model, loader, device, gt_json, save_json):
    all_results = []

    model.eval()
    with torch.no_grad():
        for imgs, targets in tqdm(loader, desc="Running FRCNN inference"):
            imgs = [img.to(device) for img in imgs]
            preds = model(imgs)

            for p, t in zip(preds, targets):
                p["image_id"] = int(t["image_id"])

            preds_cpu = [
                {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in p.items()}
                for p in preds
            ]

            all_results.extend(frcnn_to_coco(preds_cpu))

    json.dump(all_results, open(save_json, "w"), indent=2)

    coco_gt = COCO(gt_json)
    coco_dt = coco_gt.loadRes(save_json)

    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    return evaluator, coco_gt


# ----------------------------------------------------------
# 3. overall Precision / Recall (IoU > 0.5)
# ----------------------------------------------------------
def compute_overall_precision_recall(model, loader, device, score_thr=0.01):
    TP = FP = FN = 0

    model.eval()
    with torch.no_grad():
        for imgs, targets in tqdm(loader, desc="Computing P/R"):
            imgs = [img.to(device) for img in imgs]
            preds = model(imgs)

            preds_cpu = [{k: v.cpu() for k, v in p.items()} for p in preds]

            for pred, gt in zip(preds_cpu, targets):
                gtb = gt["boxes"]
                gtl = gt["labels"]

                prb = pred["boxes"]
                prl = pred["labels"]
                prs = pred["scores"]

                # =============================
                # ⭐ 过滤掉 score < score_thr=0.7 的预测框
                # =============================
                mask = prs > score_thr
                prb = prb[mask]
                prl = prl[mask]

                # 若过滤后没框 → 全记作 FP
                if len(prb) == 0:
                    FP += 0
                    FN += len(gtb)
                    continue

                if len(gtb) == 0:
                    FP += len(prb)
                    continue

                # IoU 匹配
                ious = box_iou(prb, gtb)
                max_iou, idx = ious.max(dim=1)

                for i, iou in enumerate(max_iou):
                    if iou > 0.5 and prl[i] == gtl[idx[i]]:
                        TP += 1
                    else:
                        FP += 1

                matched_gt = len(set(idx[max_iou > 0.5].tolist()))
                FN += len(gtb) - matched_gt

    precision = TP / (TP + FP + 1e-9)
    recall    = TP / (TP + FN + 1e-9)
    return precision, recall



# ----------------------------------------------------------
# 4. YOLO-style per-class Precision / Recall
# ----------------------------------------------------------
def get_yolo_style_precision_recall(evaluator, num_classes):
    precisions = evaluator.eval['precision']   # [T, R, K, A, M]
    recalls    = evaluator.eval['recall']      # [T, K, A, M]

    P = {}
    R = {}

    for cls in range(num_classes):

        # ----------------------------
        # Precision (mean over IoU/Recall)
        # ----------------------------
        p_cls = precisions[:, :, cls, 0, 2]   # area=0, maxDet=100
        valid_p = p_cls[p_cls > -1]
        P[cls] = float(valid_p.mean()) if valid_p.size > 0 else 0.0

        # ----------------------------
        # Recall (正确索引！)
        # recall dims: [IoU=10, class=K, area, maxDet]
        # ----------------------------
        r_curve = recalls[:, cls, 0, 2]        # <-- 修复后的正确版本
        valid_r = r_curve[r_curve > -1]
        R[cls] = float(valid_r.max()) if valid_r.size > 0 else 0.0

    return P, R



# ----------------------------------------------------------
# 5. per-class AP50 / AP50-95 / images / instances
# ----------------------------------------------------------
def extract_per_class_stats(evaluator, coco_gt):
    precisions = evaluator.eval["precision"]  # [T, R, K, A, M]
    num_classes = len(CLASS_NAMES)

    # category_id = 1 ~ 12
    cls_img_count = {i: set() for i in range(1, num_classes+1)}
    cls_inst_count = {i: 0 for i in range(1, num_classes+1)}

    for ann in coco_gt.dataset["annotations"]:
        cid = ann["category_id"]
        imgid = ann["image_id"]
        cls_img_count[cid].add(imgid)
        cls_inst_count[cid] += 1

    # AP50 取 IoU index = 0 (0.50)
    per_class_ap50 = precisions[0, :, :, 0, 2].mean(axis=0)
    # AP50-95：所有 IoU
    per_class_ap50_95 = precisions[:, :, :, 0, 2].mean(axis=(0, 1))

    return cls_img_count, cls_inst_count, per_class_ap50, per_class_ap50_95


# ----------------------------------------------------------
# 6. 主函数：YOLO 风格输出
# ----------------------------------------------------------
def evaluate_frcnn_yolo_style(model, loader, device, gt_json, save_dir=None):

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        pred_json = os.path.join(save_dir, "pred.json")
    else:
        pred_json = "temp_pred.json"

    evaluator, coco_gt = run_coco_eval(model, loader, device, gt_json, pred_json)

    mAP50_95 = evaluator.stats[0]
    mAP50 = evaluator.stats[1]

    precision, recall = compute_overall_precision_recall(model, loader, device)

    
    cls_img, cls_inst, ap50, ap50_95 = extract_per_class_stats(evaluator, coco_gt)
    P_dict, R_dict = get_yolo_style_precision_recall(evaluator, len(CLASS_NAMES))

    total_images = len(coco_gt.getImgIds())
    total_instances = sum(cls_inst.values())

    print("\n================== CLASS-WISE RESULTS ==================")
    print(f"{'Class':<15}{'Images':>8}{'Instances':>12}{'P':>10}{'R':>10}{'AP50':>10}{'AP50-95':>12}")
    print("-"*70)

    # ALL
    print(f"{'all':<15}{total_images:>8}{total_instances:>12}"
          f"{precision:>10.3f}{recall:>10.3f}{mAP50:>10.3f}{mAP50_95:>12.3f}")

    # per class
    for cid, name in enumerate(CLASS_NAMES, start=1):
        img_c = len(cls_img[cid])
        inst_c = cls_inst[cid]
        p_c = P_dict[cid-1]
        r_c = R_dict[cid-1]
        ap50_c = ap50[cid-1]
        ap95_c = ap50_95[cid-1]
    
        print(f"{name:<15}{img_c:>8}{inst_c:>12}"
              f"{p_c:>10.3f}{r_c:>10.3f}{ap50_c:>10.3f}{ap95_c:>12.3f}")

    results = {
        "mAP50": float(mAP50),
        "mAP50_95": float(mAP50_95),
        "precision": float(precision),
        "recall": float(recall)
    }

    if save_dir:
        json.dump(results, open(os.path.join(save_dir, "FRCNN_metrics.json"), "w"), indent=4)

    print("\nFRCNN Evaluation completed!")
    print(f"mAP@0.5: {mAP50:.4f}")
    print(f"mAP@0.5:0.95: {mAP50_95:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Saved metrics to {save_dir}/FRCNN_metrics.json")

    return results

if __name__ == "__main__":
    results = evaluate_frcnn_yolo_style(
    model,
    val_loader,
    device,
    gt_json="/home/thomas/My_Programs/COMP9517_CV/datasets/raw/valid.json",
    save_dir="/home/thomas/My_Programs/COMP9517_CV/outputs/2.Detector/Faster_RCNN/FRCNN_eval"
)
