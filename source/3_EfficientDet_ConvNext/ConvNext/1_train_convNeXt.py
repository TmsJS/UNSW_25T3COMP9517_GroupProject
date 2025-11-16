import os
import torch
from torch import nn

from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==========================
# Config
# ==========================
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
NUM_CLASSES = 12
EPOCHS = 60
BATCH_SIZE = 32
LR = 3e-4
PATIENCE = 4    #一个epoch要8分半，4个就是多等半小时了
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
root = "/home/thomas/My_Programs/COMP9517_CV/"
print("[INFO] Device:", DEVICE)

# ==========================
# Data
# ==========================
tfm_train = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3,0.3,0.3,0.1),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

tfm_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

train_set = datasets.ImageFolder(root+"datasets/agropest12_cls/train", tfm_train)
val_set = datasets.ImageFolder(root+"datasets/agropest12_cls/valid", tfm_val)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, persistent_workers=True)
val_loader   = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, persistent_workers=True)

os.makedirs(root+"outputs/3.Classifier/ConvNeXt", exist_ok=True)

# ==========================
# Model: ConvNeXt-Base
# ==========================


print("[INFO] Loading ConvNeXt-Base...")
model = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)

model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
model = model.to(DEVICE)

# ==========================
# Optimizer
# ==========================
crit = nn.CrossEntropyLoss()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
scheduler = CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = GradScaler()

# ==========================
# eval function
# ==========================
@torch.inference_mode()
def evaluate():
    model.eval()
    tot = 0; correct = 0; loss_sum = 0.0
    
    val_pbar = tqdm(val_loader, desc="Validating", ncols=100)
    
    for x, y in val_pbar:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        logits = model(x)
        loss = crit(logits, y)
        loss_sum += loss.item() * y.size(0)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        tot += y.size(0)
        
        val_pbar.set_postfix({
            "val_loss": f"{loss_sum / tot:.4f}",
            "val_acc": f"{correct / tot:.4f}"
        })
    return loss_sum / max(1, tot), correct / max(1, tot)

# ==========================
# Train Loop
# ==========================
best_acc = -1
bad_epochs = 0
history = {"train_loss": [], "val_loss": [], "val_acc": []}
best_path = root+"outputs/3.Classifier/ConvNeXt/convnext_base_best.pth"

for epoch in range(EPOCHS):
    model.train()
    running = 0.0
    seen = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", ncols=100)
    for x, y in pbar:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(set_to_none=True)

        with autocast():
            logits = model(x)
            loss = crit(logits, y)

        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        bs = y.size(0)
        running += loss.item() * bs
        seen += bs
        pbar.set_postfix(train_loss=f"{running/seen:.4f}")

    # eval
    val_loss, val_acc = evaluate()
    scheduler.step()
    lr_now = scheduler.get_last_lr()[0]
    train_loss = running / max(1, seen)
    print(f"\nEpoch {epoch+1:02d}/{EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4%} | lr={lr_now:.6f}")


    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    # save best
    if val_acc > best_acc:
        best_acc = val_acc
        bad_epochs = 0
        torch.save(model.state_dict(), best_path)
        print(f"[save] best acc {best_acc:.4%} -> {best_path}")
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print("[early stop]")
            break

print("[DONE] Best val acc =", f"{best_acc:.4%}")

# ==========================
# Plot
# ==========================

df = pd.DataFrame({
    "epoch": range(1, len(history["train_loss"]) + 1),
    "Train Loss": history["train_loss"],
    "Val Loss": history["val_loss"],
    "Val Accuracy": history["val_acc"],
})
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.figure(figsize=(9,6))
sns.lineplot(data=df, x="epoch", y="Train Loss", label="Train Loss")
sns.lineplot(data=df, x="epoch", y="Val Loss", label="Val Loss")
sns.lineplot(data=df, x="epoch", y="Val Accuracy", label="Val Accuracy", color="green")
plt.title("ConvNeXt-Base Training Curve")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.legend()
plt.tight_layout()
plt.savefig(root+"outputs/3.Classifier/ConvNeXt/training_curve.png", dpi=300)
plt.close()
print("[plot] Saved to outputs/3.Classifier/ConvNeXt/training_curve.png")