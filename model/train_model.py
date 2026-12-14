"""
STEP 2: Train a CNN model on the dataset from Step 1.

Pipeline in this script (each part is labelled below):
  1. Load images from dataset/train, dataset/val, dataset/test
  2. Preprocess: grayscale -> resize 32x32 -> pixels 0-255 become 0.0-1.0
  3. Build a small CNN (neural network) with 36 output classes
  4. Train it on the train set, check accuracy on the val set each epoch
  5. Save the BEST model (highest val accuracy) to character_model.pth
  6. Test the saved model once on the test set and print the final score

Run it with (from the project root):
    python model/train_model.py

Only dependencies: Pillow, NumPy, PyTorch (already installed here).
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------------------------------------------------
# 1. Settings
# ----------------------------------------------------------------------
CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"  # 36 classes, fixed order
CLASSES = list(CHARACTERS)
IMAGE_SIZE = 32        # resize every image to 32x32 before feeding the CNN
BATCH_SIZE = 64        # train on 64 images at a time
EPOCHS = 15            # one epoch = one full pass over the training set
LEARNING_RATE = 0.001  # how big each weight update is (Adam optimiser)

# This script lives in model/ - the saved model/results go here too,
# while the dataset images live in the sibling dataset/ folder.
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / "dataset"
MODEL_PATH = BASE_DIR / "character_model.pth"
RESULTS_PATH = BASE_DIR / "training_results.txt"

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------
# 2. Load + preprocess the dataset
# ----------------------------------------------------------------------
def load_split(split):
    """Read all PNGs in data/<split>/<char>/ as (images, labels).

    Preprocessing per image: grayscale (mode "L") -> resize to 32x32
    -> divide by 255 so pixel values become floats between 0.0 and 1.0.
    Label = index of the folder name in CHARACTERS (A=0, B=1, ..., 9=35).
    """
    images, labels = [], []
    for char in CLASSES:
        folder = DATA_DIR / split / char
        for path in sorted(folder.glob("*.png")):
            img = Image.open(path).convert("L").resize((IMAGE_SIZE, IMAGE_SIZE))
            images.append(np.asarray(img, dtype=np.float32) / 255.0)
            labels.append(CLASSES.index(char))

    # Shape: (N, 1, 32, 32) - 1 channel because the image is grayscale
    x = torch.from_numpy(np.stack(images)).unsqueeze(1)
    y = torch.tensor(labels, dtype=torch.long)
    print(f"{split}: {len(labels)} images")
    return TensorDataset(x, y)


# ----------------------------------------------------------------------
# 3. The CNN model
# ----------------------------------------------------------------------
class CharacterCNN(nn.Module):
    """Small CNN: 3 conv blocks, then 2 fully-connected layers, 36 outputs."""

    def __init__(self, num_classes=36):
        super().__init__()
        # Block 1: 32x32 -> 16x16
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        # Block 2: 16x16 -> 8x8
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        # Block 3: 8x8 -> 4x4
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        # After conv3 + pool the feature map is 128 channels x 4 x 4 = 2048
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)  # flatten for the fully-connected layers
        x = self.dropout(self.relu(self.fc1(x)))
        return self.fc2(x)  # raw scores for the 36 classes


# ----------------------------------------------------------------------
# 4. Training / evaluation helpers
# ----------------------------------------------------------------------
def run_epoch(model, loader, criterion=None, optimiser=None):
    """One pass over `loader`. Trains if an optimiser is given, else evaluates.

    Returns (average loss, accuracy as a percentage).
    """
    training = optimiser is not None
    model.train(training)  # enables dropout/batch-norm training behaviour
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels) if training else None
        if training:
            optimiser.zero_grad()  # clear old gradients
            loss.backward()        # work out how each weight should change
            optimiser.step()       # apply that change
        # .item() detaches the tensor; we only need the number for printing
        total_loss += (loss.item() if training else 0.0) * len(labels)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += len(labels)

    return total_loss / total, 100.0 * correct / total


def evaluate(model, loader, split_name):
    """Accuracy of `model` on a split, without training."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(DEVICE))
            correct += (outputs.argmax(dim=1).cpu() == labels).sum().item()
            total += len(labels)
    accuracy = 100.0 * correct / total
    print(f"{split_name} accuracy: {accuracy:.2f}%  ({correct}/{total} correct)")
    return accuracy


# ----------------------------------------------------------------------
# 5. Main: load, train, save best model, test once
# ----------------------------------------------------------------------
def main():
    print(f"Device: {DEVICE}\n")

    train_set = load_split("train")
    val_set = load_split("val")
    test_set = load_split("test")

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE)

    model = CharacterCNN(num_classes=len(CLASSES)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"\nTraining for {EPOCHS} epochs...\n")
    best_val_accuracy = 0.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimiser)
        val_loss, val_acc = run_epoch(model, val_loader)

        history.append((epoch, train_loss, train_acc, val_acc))
        print(f"Epoch {epoch:2d}/{EPOCHS}  "
              f"loss={train_loss:.4f}  train_acc={train_acc:.2f}%  "
              f"val_acc={val_acc:.2f}%")

        # Save whenever validation accuracy improves (the "best" model)
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "image_size": IMAGE_SIZE,
                "val_accuracy": best_val_accuracy,
            }, MODEL_PATH)
            print(f"  -> new best, saved to {MODEL_PATH.name}")

    # Reload the best model and test it once on the unseen test set
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"\nLoaded best model (val accuracy {best_val_accuracy:.2f}%)")
    test_accuracy = evaluate(model, test_loader, "Test")

    # Show individual test predictions, one per class, so you can see it
    # working on every character (the test set is ordered by class, so
    # taking the first images of the loader would only show 'A's).
    print("\nSample test predictions (true -> predicted), one per class:")
    model.eval()
    xs, ys = test_set.tensors
    per_class = len(ys) // len(CLASSES)
    sample_x = xs[::per_class][:len(CLASSES)].to(DEVICE)
    with torch.no_grad():
        predicted = model(sample_x).argmax(dim=1).cpu().tolist()
    for true_label, pred_label in zip(ys[::per_class].tolist(), predicted):
        print(f"  {CLASSES[true_label]} -> {CLASSES[pred_label]}")

    results = {
        "device": str(DEVICE),
        "epochs": EPOCHS,
        "best_val_accuracy_percent": round(best_val_accuracy, 2),
        "test_accuracy_percent": round(test_accuracy, 2),
        "history_epoch_loss_trainacc_valacc": [
            [e, round(l, 4), round(ta, 2), round(va, 2)] for e, l, ta, va in history
        ],
        "model_file": MODEL_PATH.name,
        "classes": "".join(CLASSES),
        "image_size": IMAGE_SIZE,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved model:   {MODEL_PATH}")
    print(f"Saved results: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
