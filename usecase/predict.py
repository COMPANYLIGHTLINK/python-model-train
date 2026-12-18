"""
STEP 3: Use the trained model to predict characters from your own images.

This is the "sample prediction code" - it loads character_model.pth,
applies the SAME preprocessing used in training, and prints the
predicted character with a confidence percentage.

Usage examples (from the project root):
    python usecase/predict.py my_letter.png                  # one image
    python usecase/predict.py photo1.jpg photo2.png           # several images
    python usecase/predict.py usecase/demo_images/roll_number/  # a whole folder
    python usecase/predict.py my_letter.png --topk 3          # top-3 guesses

You can also import it in your own code:

    from predict import load_model, predict_image
    model = load_model()
    char, confidence = predict_image(model, "my_letter.png")
    print(char, confidence)   # e.g.  ("M", 98.6)

IMPORTANT LIMIT: the model predicts ONE character per image (uppercase
A-Z or a digit 0-9). For a word or a number like "K49", crop each
character into its own image first, then join the predictions.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# This file lives in usecase/, the model definition lives in model/.
# Add model/ to the import path so we can reuse it (single source of truth).
PROJECT_ROOT = Path(__file__).parent.parent #my_character_dataset
sys.path.insert(0, str(PROJECT_ROOT / "model"))

# Reuse the exact model definition / class order / image size from training,
# so prediction can never drift out of sync with how the model was trained.
from train_model import CLASSES, IMAGE_SIZE, CharacterCNN

BASE_DIR = Path(__file__).parent #my_character_dataset\usecase
MODEL_PATH = PROJECT_ROOT / "model" / "character_model.pth"


def load_model(model_path=MODEL_PATH):
    """Load character_model.pth and return the ready-to-use model."""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = CharacterCNN(num_classes=len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()  # prediction mode (turns dropout off)
    return model


def preprocess(image_path):
    """Image -> tensor. Must match training: grayscale -> resize 32x32 -> /255."""
    img = Image.open(image_path)

    # Transparent PNGs: put them on a white background first,
    # otherwise convert("L") can turn transparency black.
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img).convert("L")
    else:
        img = img.convert("L")

    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))  # same size as training
    array = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0).unsqueeze(0)  # (1, 1, 32, 32)


def predict_image(model, image_path, topk=1):
    """Predict one image. Returns (character, confidence_percent, [top guesses])."""
    with torch.no_grad():
        scores = model(preprocess(image_path))
        print(f"Raw model output scores: {scores}")
        probabilities = torch.softmax(scores, dim=1)[0]

    top_probs, top_indices = torch.topk(probabilities, topk)
    guesses = [(CLASSES[i.item()], round(p.item() * 100, 1))
               for p, i in zip(top_probs, top_indices)]
    best_char, best_confidence = guesses[0]
    return best_char, best_confidence, guesses


def collect_images(paths):
    """Expand files/folders into a sorted list of image paths."""
    images = []
    for path in paths:
        p = Path(path)
        if p.is_dir():
            images += sorted(f for f in p.iterdir()
                               if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        else:
            images.append(p)
    return images


def main():
    parser = argparse.ArgumentParser(description="Predict a letters (A-Z, 0-9) from an image.")
    parser.add_argument("paths", nargs="+", help="image file(s) or folder(s)")
    parser.add_argument("--topk", type=int, default=2, help="how many guesses to show (default 1)")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit(f"Model not found: {MODEL_PATH} - run train_model.py first.")

    model = load_model()
    images = collect_images(args.paths)
    if not images:
        raise SystemExit("No .png/.jpg images found in the paths you gave.")

    predicted_chars = []
    for image_path in images:
        char, confidence, guesses = predict_image(model, image_path, topk=args.topk)
        predicted_chars.append(char)
        line = f"{image_path.name:20s} -> {char}  ({confidence:.1f}% confidence)"
        if args.topk > 1:
            alternatives = ", ".join(f"{c} {p}%" for c, p in guesses)
            line += f"   top guesses: {alternatives}"
        print(line)

    if len(images) > 1:
        # The classic use case: characters cropped one-by-one, joined into a string
        print(f"\nCombined string: {''.join(predicted_chars)}")


if __name__ == "__main__":
    main()
