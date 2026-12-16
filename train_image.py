import argparse
import re
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", choices=["busi", "breakhis"], required=True)
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--model", type=str, default="convnext_tiny")
args = parser.parse_args()

def collect_samples(dataset_name):
    paths, labels, groups = [], [], []
    if dataset_name == "busi":
        root = Path("data/busi_ultrasound")
        for p in root.rglob("*.png"):
            low = p.name.lower()
            if "mask" in low:
                continue  # Exclude ground-truth segmentation masks
            folder = p.parent.name.lower()
            if "benign" in folder:
                paths.append(p); labels.append(0); groups.append(p.stem)
            elif "malignant" in folder:
                paths.append(p); labels.append(1); groups.append(p.stem)
    elif dataset_name == "breakhis":
        root = Path("data/breakhis_histopathology")
        for p in root.rglob("*.png"):
            name = p.name
            if "SOB_B_" in name:
                label = 0
            elif "SOB_M_" in name:
                label = 1
            else:
                continue
            # Extract patient/slide ID (e.g., 14-4659 from SOB_B_TA-14-4659-40-001.png)
            m = re.search(r"-(\d+-\d+)-", name)
            group = m.group(1) if m else p.stem
            paths.append(p); labels.append(label); groups.append(group)
    if not paths:
        raise FileNotFoundError(f"No valid images found for {dataset_name} in ./data")
    return np.array(paths), np.array(labels), np.array(groups)

paths, labels, groups = collect_samples(args.dataset)
print(f"Found {len(paths)} images ({(labels == 0).sum()} benign, {(labels == 1).sum()} malignant)")

if args.dataset == "breakhis":
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(splitter.split(paths, labels, groups))
else:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(splitter.split(paths, labels))

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class ImgDataset(Dataset):
    def __init__(self, p_list, y_list, tf):
        self.p_list, self.y_list, self.tf = p_list, y_list, tf
    def __len__(self):
        return len(self.p_list)
    def __getitem__(self, idx):
        img = Image.open(self.p_list[idx]).convert("RGB")
        return self.tf(img), int(self.y_list[idx])

train_loader = DataLoader(ImgDataset(paths[train_idx], labels[train_idx], train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0)
val_loader   = DataLoader(ImgDataset(paths[val_idx], labels[val_idx], val_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training {args.model} on: {device}")

model = timm.create_model(args.model, pretrained=True, num_classes=2).to(device)
counts = np.bincount(labels[train_idx])
weights = torch.tensor(len(train_idx) / (2.0 * counts), dtype=torch.float32, device=device)
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

best_acc = 0.0
out_path = Path(f"models/breast_cancer_{args.dataset}_best.pt")

for epoch in range(1, args.epochs + 1):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
    scheduler.step()

    model.eval()
    all_y, all_pred, all_prob = [], [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            logits = model(xb.to(device))
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_y.extend(yb.numpy()); all_pred.extend(preds); all_prob.extend(probs)

    acc = accuracy_score(all_y, all_pred)
    rec = recall_score(all_y, all_pred)
    auc = roc_auc_score(all_y, all_prob)
    print(f"Epoch {epoch:02d}/{args.epochs} | Val Acc: {acc*100:.2f}% | Malignant Recall: {rec*100:.2f}% | AUC: {auc:.4f}")
    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), out_path)

print(f"\nBest Val Accuracy: {best_acc*100:.2f}% | Saved to: {out_path.resolve()}")
