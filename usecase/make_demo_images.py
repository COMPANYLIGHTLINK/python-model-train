"""
Demo images for Step 3 (prediction) - these are NOT part of the training set.

Creates 256x256 "photo/upload" style images:
  demo_images/upload_M.png        one handwritten-style letter
  demo_images/upload_7.png        a CROSSED handwritten 7 (limitation demo:
                                  this shape was never in the printed training fonts)
  demo_images/word_OCR.png        a 3-letter WORD in one image (limitation demo)
  demo_images/roll_number/01.png  \
  demo_images/roll_number/02.png   > three printed cells spelling a roll number
  demo_images/roll_number/03.png  /   (the use case this model is trained for)

Run:  python usecase/make_demo_images.py
Then: python usecase/predict.py usecase/demo_images/upload_M.png
      python usecase/predict.py usecase/demo_images/roll_number/
"""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).parent
DEMO_DIR = BASE_DIR / "demo_images"
HAND_FONT = r"C:\Windows\Fonts\BRADHITC.TTF"   # Bradley Hand - handwritten style
PRINT_FONT = r"C:\Windows\Fonts\comicbd.ttf"   # printed style (like the training fonts)


def make_image(text, path, font_size=150, rotation=0, font_path=HAND_FONT):
    """Draw `text` big and centred on a 256x256 off-white 'paper' image."""
    img = Image.new("L", (256, 256), color=random.randint(240, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, font_size)
    draw.text((128, 118), text, font=font, fill=random.randint(0, 30), anchor="mm")
    if rotation:
        img = img.rotate(rotation, resample=Image.BICUBIC, fillcolor=255)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    print("created", path.relative_to(BASE_DIR))


def main():
    random.seed(7)  # same demo images every run

    make_image("M", DEMO_DIR / "upload_M.png", rotation=-4)
    make_image("7", DEMO_DIR / "upload_7.png", rotation=3)
    # One image containing a whole word - the single-char model cannot read this directly
    make_image("OCR", DEMO_DIR / "word_OCR.png", font_size=80)

    # Use-case demo: an exam roll number stored as one PRINTED character
    # per box/cell (printed forms/labels are what this model was trained on)
    for index, char in enumerate("K49", start=1):
        make_image(char, DEMO_DIR / "roll_number" / f"{index:02d}.png",
                   rotation=random.randint(-6, 6), font_path=PRINT_FONT)


if __name__ == "__main__":
    main()
