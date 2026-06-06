"""
AI Image Detector - Training Script (PyTorch)
Uses MobileNetV2 with fine-tuning to classify AI-generated vs real images.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

CONFIG = {
    'dataset_path': 'dataset',
    'img_size': 224,
    'batch_size': 32,
    'epochs': 20,
    'learning_rate': 0.00001,
    'validation_split': 0.2,
    'num_workers': 0,   # FIXED: must be 0 on Windows to avoid pickle error
}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")


# ─────────────────────────────────────────────
# DATASET CLASSES — at module level for Windows pickling
# ─────────────────────────────────────────────
class PILSubset(torch.utils.data.Dataset):
    def __init__(self, subset):
        self.dataset = subset.dataset
        self.indices = subset.indices

    def __getitem__(self, idx):
        path, label = self.dataset.samples[self.indices[idx]]
        img = self.dataset.loader(path)
        return img, label

    def __len__(self):
        return len(self.indices)


class TransformSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform):
        self.subset    = subset
        self.transform = transform

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.subset)


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
def create_model(num_classes=2):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    for layer in list(model.features.children())[14:]:
        for param in layer.parameters():
            param.requires_grad = True
    classifier_layer = model.classifier[1]
    assert isinstance(classifier_layer, nn.Linear)
    in_features = classifier_layer.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_features, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(p=0.4),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(128, num_classes)
    )
    return model.to(DEVICE)


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
def create_data_loaders():
    train_transform = transforms.Compose([
        transforms.Resize((CONFIG['img_size'], CONFIG['img_size'])),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.2, 0.2), shear=10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((CONFIG['img_size'], CONFIG['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    full_dataset = datasets.ImageFolder(os.path.join(CONFIG['dataset_path'], 'train'))
    total      = len(full_dataset)
    val_size   = int(total * CONFIG['validation_split'])
    train_size = total - val_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_set = TransformSubset(PILSubset(train_dataset), train_transform)
    val_set   = TransformSubset(PILSubset(val_dataset),   val_transform)

    train_labels = [full_dataset.targets[i] for i in train_dataset.indices]
    class_counts = Counter(train_labels)
    weights  = [1.0 / class_counts[label] for label in train_labels]
    sampler  = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(train_set, batch_size=CONFIG['batch_size'],
                              sampler=sampler, num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_set,   batch_size=CONFIG['batch_size'],
                              shuffle=False, num_workers=0, pin_memory=False)

    return train_loader, val_loader, full_dataset.class_to_idx


def check_dataset_balance(class_to_idx, train_loader):
    print("\nClass Distribution Check:")
    all_labels = []
    for _, labels in train_loader:
        all_labels.extend(labels.tolist())
    counts = Counter(all_labels)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    total = sum(counts.values())
    for idx, count in counts.items():
        print(f"   {idx_to_class[idx]}: {count} images ({count/total*100:.1f}%)")


# ─────────────────────────────────────────────
# TRAIN / EVAL
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted  = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total   += labels.size(0)
        if (batch_idx + 1) % 100 == 0:
            print(f"   Batch [{batch_idx+1}/{len(loader)}] "
                  f"Loss: {running_loss/total:.4f} | Acc: {correct/total*100:.2f}%", end='\r')
    print()
    return running_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, predicted  = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total   += labels.size(0)
            all_preds.extend(predicted.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    return running_loss / total, correct / total, all_preds, all_labels


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
def plot_training_history(train_accs, val_accs, train_losses, val_losses):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].plot(train_accs, label='Training Accuracy',   marker='o')
    axes[0].plot(val_accs,   label='Validation Accuracy', marker='o')
    axes[0].set_title('Model Accuracy Over Epochs')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    axes[1].plot(train_losses, label='Training Loss',   marker='o')
    axes[1].plot(val_losses,   label='Validation Loss', marker='o')
    axes[1].set_title('Model Loss Over Epochs')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    plt.tight_layout()
    plt.savefig('outputs/training_history.png', dpi=150)
    print("Training history saved to outputs/training_history.png")


def plot_confusion_matrix(all_labels, all_preds, class_names):
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('outputs/confusion_matrix.png', dpi=150)
    print("Confusion matrix saved to outputs/confusion_matrix.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 80)
    print("AI IMAGE DETECTOR - PYTORCH TRAINING PIPELINE")
    print("=" * 80)

    if not os.path.exists(CONFIG['dataset_path']):
        print(f"Dataset not found at '{CONFIG['dataset_path']}'")
        return

    os.makedirs('outputs', exist_ok=True)

    print("\nSTEP 1: Loading data...")
    train_loader, val_loader, class_to_idx = create_data_loaders()
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names  = [idx_to_class[i] for i in range(len(class_to_idx))]
    print(f"   Classes:            {class_to_idx}")
    print(f"   Training batches:   {len(train_loader)}")
    print(f"   Validation batches: {len(val_loader)}")
    check_dataset_balance(class_to_idx, train_loader)

    print("\nSTEP 2: Building model...")
    model     = create_model(num_classes=len(class_to_idx))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG['learning_rate']
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p   = sum(p.numel() for p in model.parameters())
    print(f"   Trainable params: {trainable:,} / {total_p:,}")

    print("\nSTEP 3: Training...")
    best_val_acc        = 0.0
    patience_counter    = 0
    early_stop_patience = 5
    train_accs,  val_accs   = [], []
    train_losses, val_losses = [], []

    for epoch in range(1, CONFIG['epochs'] + 1):
        print(f"\nEpoch {epoch}/{CONFIG['epochs']} ──────────────────────────")
        train_loss, train_acc    = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, _, _  = evaluate(model, val_loader, criterion)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        train_accs.append(train_acc)
        val_accs.append(val_acc)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"   Val Loss:   {val_loss:.4f}  | Val Acc:   {val_acc*100:.2f}%")
        print(f"   LR: {current_lr:.8f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'outputs/best_model.pth')
            print(f"   Best model saved! (val_acc: {best_val_acc*100:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"   No improvement ({patience_counter}/{early_stop_patience})")
            if patience_counter >= early_stop_patience:
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break

    print("\nSTEP 4: Plotting training history...")
    plot_training_history(train_accs, val_accs, train_losses, val_losses)

    print("\nSTEP 5: Final evaluation...")
    model.load_state_dict(torch.load('outputs/best_model.pth', map_location=DEVICE))
    _, _, all_preds, all_labels = evaluate(model, val_loader, criterion)
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    plot_confusion_matrix(all_labels, all_preds, class_names)

    print("\nSTEP 6: Saving model and metadata...")
    torch.save(model, 'outputs/final_model.pth')
    with open('outputs/class_indices.json', 'w') as f:
        json.dump(class_to_idx, f)
    with open('outputs/config.json', 'w') as f:
        json.dump(CONFIG, f, indent=2)

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE!")
    print(f"   Best Validation Accuracy: {best_val_acc*100:.2f}%")
    print("   Outputs saved in outputs/")
    print("=" * 80)


if __name__ == "__main__":
    main()