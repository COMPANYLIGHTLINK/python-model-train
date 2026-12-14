"""
STEP 1: Create our own dataset for A-Z and 0-9 (36 character classes).

What this script does (and nothing more - no model/training yet):
  1. Takes each character from A-Z and 0-9.
  2. Draws it as an image using many different fonts, sizes, rotations
     and noisy backgrounds, so the later CNN learns varieties - not
     just one font.
  3. Saves 64x64 grayscale PNG images, split into train / val / test.
  4. Makes one preview sheet (preview_samples.png) so you can SEE
     examples of every character at a glance.

Run it with (from the project root):
    python dataset/create_dataset.py

Re-running it produces the same dataset (fixed random seed = 42).
Only dependency: Pillow  (pip install Pillow)
"""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ----------------------------------------------------------------------
# Settings - change these numbers if you want a bigger/smaller dataset
# ----------------------------------------------------------------------
CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"  # 26 + 10 = 36 classes
TRAIN_PER_CLASS = 200   # images used to train the model later
VAL_PER_CLASS = 50      # images used to check accuracy during training
TEST_PER_CLASS = 50     # images used only at the end for the final test
IMAGE_SIZE = 64         # final image is 64 x 64 pixels, grayscale
WORK_SIZE = 96          # bigger canvas first, so rotation doesn't cut edges
SEED = 42               # fixed seed = same dataset every run

# This script lives in dataset/, and the images are saved right here:
# dataset/train/<char>/, dataset/val/<char>/, dataset/test/<char>/
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR

FONT_DIR = Path(r"C:\Windows\Fonts")
FONT_FILES = [
    "arial.ttf", "arialbd.ttf", "ariali.ttf",
    "times.ttf", "timesbd.ttf",
    "verdana.ttf", "verdanab.ttf",
    "tahoma.ttf", "tahomabd.ttf",
    "comic.ttf", "comicbd.ttf",
    "cour.ttf", "courbd.ttf",
    "georgia.ttf", "georgiab.ttf",
    "segoeui.ttf", "impact.ttf",
]


def load_font(size):
    """Pick one random font file and load it at the given size."""
    font_path = FONT_DIR / random.choice(FONT_FILES)
    return ImageFont.truetype(str(font_path), size)


def make_one_image(char):
    """Create a single 64x64 grayscale image containing `char`."""
    # 90% dark letter on light background, 10% inverted (light on dark)
    if random.random() < 0.10:
        bg = random.randint(0, 40)
        fg = random.randint(200, 255)
    else:
        bg = random.randint(225, 255)
        fg = random.randint(0, 60)

    # Start from white-ish canvas, rotate later, then shrink to 64x64
    img = Image.new("L", (WORK_SIZE, WORK_SIZE), color=bg)
    draw = ImageDraw.Draw(img)

    # Pick a font size that keeps wide letters like 'W' inside the image
    size = random.randint(30, 46)
    font = load_font(size)

    # Jitter: letter is not in exactly the same spot every time
    cx = WORK_SIZE // 2 + random.randint(-6, 6)
    cy = WORK_SIZE // 2 + random.randint(-6, 6)
    draw.text((cx, cy), char, font=font, fill=fg, anchor="mm")

    # Small random rotation: -15 to +15 degrees
    img = img.rotate(random.uniform(-15, 15), resample=Image.BICUBIC,
                     fillcolor=bg)

    # Sometimes a little blur (like a slightly unfocused photo)
    if random.random() < 0.20:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.4, 1.0)))

    # Sometimes a few random speckles (noise)
    if random.random() < 0.30:
        noise = ImageDraw.Draw(img)
        for _ in range(random.randint(10, 40)):
            x, y = random.randint(0, WORK_SIZE - 1), random.randint(0, WORK_SIZE - 1)
            value = random.choice([0, 255])
            noise.point((x, y), fill=value)

    # Finally resize to the dataset size, 64x64
    return img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)


def split_for(index):
    """First 200 images -> train, next 50 -> val, last 50 -> test."""
    if index < TRAIN_PER_CLASS:
        return "train"
    if index < TRAIN_PER_CLASS + VAL_PER_CLASS:
        return "val"
    return "test"


def main():
    random.seed(SEED)
    total_per_class = TRAIN_PER_CLASS + VAL_PER_CLASS + TEST_PER_CLASS

    # Create folders: data/train/A, data/train/B, ... data/test/9, etc.
    for split in ("train", "val", "test"):
        for char in CHARACTERS:
            (DATA_DIR / split / char).mkdir(parents=True, exist_ok=True)

    for char in CHARACTERS:
        for i in range(total_per_class):
            image = make_one_image(char)
            split = split_for(i)
            image.save(DATA_DIR / split / char / f"{char}_{i + 1:04d}.png")
        print(f"{char}: created {total_per_class} images")

    make_preview()
    print("\nDone. Dataset is in:", DATA_DIR)
    print("Open preview_samples.png to see one example of every character.")


def make_preview():
    """Build one contact sheet: 6x6 grid, one test image per character."""
    cell, label_h = 96, 18
    sheet = Image.new("L", (6 * cell, 6 * (cell + label_h)), color=255)
    draw = ImageDraw.Draw(sheet)
    try:
        label_font = ImageFont.truetype(str(FONT_DIR / "arial.ttf"), 14)
    except OSError:
        label_font = ImageFont.load_default()

    for idx, char in enumerate(CHARACTERS):
        sample = DATA_DIR / "test" / char / f"{char}_{TRAIN_PER_CLASS + VAL_PER_CLASS + 1:04d}.png"
        tile = Image.open(sample).resize((cell, cell), Image.LANCZOS)
        x, y = (idx % 6) * cell, (idx // 6) * (cell + label_h)
        sheet.paste(tile, (x, y))
        draw.text((x + 4, y + cell + 2), f"class '{char}'", font=label_font, fill=0)

    sheet.save(BASE_DIR / "preview_samples.png")


if __name__ == "__main__":
    main()
