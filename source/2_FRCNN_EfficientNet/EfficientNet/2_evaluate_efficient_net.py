import torch
from torch import nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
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

    print("EfficientNet Classification Report: ")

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


def evaluate_effic():

    # ---------- 数据 ----------
    tfm_val = transforms.Compose([
        transforms.Resize((380, 380)),       # EfficientNet-B4 默认输入 380×380
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    val_dir = "datasets/agropest12_cls/valid"
    val_set = datasets.ImageFolder(val_dir, tfm_val)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False)

    class_names = val_set.classes   # 根据文件夹名自动读 12 类名称
    num_classes = len(class_names)

    # ---------- 模型 ----------
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = models.efficientnet_b4(
        weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1
    )

    # 替换分类头
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    # 加载训练好的 best.pth
    weight_path = "outputs/3.Classifier/EfficientNet/efficientnet_b4_best.pth"
    model.load_state_dict(torch.load(weight_path, map_location=device))
    
    model.to(device)
    model.eval()

    print(f"Loaded model on: {device}")

    # ---------- EfficientNet 做推理 ----------
    y_true = []
    y_prob = []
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
   evaluate_effic()