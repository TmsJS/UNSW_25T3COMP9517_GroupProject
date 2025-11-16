import torch
import timm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    classification_report,#= [(1)precision, (2)recall, (3)F1 score, (4)accuracy]
    roc_auc_score,
    confusion_matrix
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def eval_cls(y_true, y_prob, class_names):
    # argmax 得到预测类别
    y_pred = np.argmax(y_prob, axis=1)

    print("ViT Classification Report: ")

    # 1.classification_report = [(1)precision, (2)recall, (3)F1 score, (4)accuracy]
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    # 2.AUC (OVR = (One-vs-Rest)) & AUC (OVO = One-vs-One)
    try:
        auc_ovr = roc_auc_score(y_true, y_prob, multi_class="ovr")
        auc_ovo = roc_auc_score(y_true, y_prob, multi_class="ovo")

        print(f"AUC (OVR): {auc_ovr:.4f}")
        print(f"AUC (OVO): {auc_ovo:.4f}")
    except Exception as e:
        print("AUC skipped:", e)


    # 3.confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()


def evaluate_vit():

    # ---------- 数据 ----------
    tfm_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    root = "/home/thomas/My_Programs/COMP9517_CV/"
    val_dir = root+"datasets/agropest12_cls/valid"
    val_set = datasets.ImageFolder(val_dir, tfm_val)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False)

    class_names = val_set.classes   # 根据文件夹名自动读 12 类名称

    # ---------- 模型 ----------
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = timm.create_model(
        "vit_base_patch16_224",
        pretrained=False,
        num_classes=len(class_names)
    )
    model.load_state_dict(torch.load(
        "outputs/3.Classifier/ViT/vit_b16_best.pth",   # 你的 best.pth 路径
        map_location=device
    ))
    model.to(device)
    model.eval()

    print(f"Loaded model on: {device}")

    # ---------- 分类器ViT做推理 ----------
    y_true = []
    y_prob = []
    #分类器ViT做推理 
    with torch.inference_mode():
        for x, y in val_loader:
            x = x.to(device)
            logits = model(x)
            prob = torch.softmax(logits, dim=1)

            y_true.extend(y.cpu().numpy())
            y_prob.extend(prob.cpu().numpy())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    # ---------- 评估与绘图 ----------
    eval_cls(y_true, y_prob, class_names)

if __name__ == "__main__":
    evaluate_vit()