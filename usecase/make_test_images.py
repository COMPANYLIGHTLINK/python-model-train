"""
Extra test images for testing the trained model in usecase/.

These are NOT in the training dataset - they simulate real user uploads:
printed letters/digits, handwritten-style characters, an inverted image,
a blurry image, and a roll number split into single-character cells.

Also writes EXPECTED_RESULTS.txt, which test_model.py scores against.

Two groups:
  - "single" CORE tests: one printed character, moderate size (about half
    the frame - the scale the model was trained on). These are scored.
  - "limitation" STRESS cases: shown for learning, not scored - whole word
    in one image, very small / oversized characters, and handwritten-style
    characters (the model was trained mainly on printed fonts, and it
    reads ONE character per image). Testing showed these stress cases get
    low confidence or outright misreads (e.g. a cursive handwritten "3",
    a crossed "7", an oversized "8") - that is exactly what stress
    tests are for.

Run:  python usecase/make_test_images.py
Then: python usecase/test_model.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = Path(__file__).parent
TEST_DIR = BASE_DIR / "test_images"
FONT_DIR = Path(r"C:\Windows\Fonts")

COMIC_BOLD = FONT_DIR / "comicbd.ttf"      # printed style, like training fonts
ARIAL_BOLD = FONT_DIR / "arialbd.ttf"      # printed style, like training fonts
HAND = FONT_DIR / "BRADHITC.TTF"           # Bradley Hand, handwritten style


def make_image(text, path, font_path=COMIC_BOLD, font_size=125, rotation=0,
               bg=248, fg=15, blur=0):
    """Draw `text` centred on a 256x256 image and save it to `path`."""
    img = Image.new("L", (256, 256), color=bg)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(font_path), font_size)
    draw.text((128, 120), text, font=font, fill=fg, anchor="mm")
    if rotation:
        img = img.rotate(rotation, resample=Image.BICUBIC, fillcolor=bg)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path.relative_to(TEST_DIR).as_posix()


# (file args..., expected, type, note)
# type "single" = core test (scored), "limitation" = stress case (shown only)
CASES = [
    # --- core tests: what the model is trained for (one printed character,
    #     moderate size - about half the frame, like the training images) ---
    (("A", "letter_A_printed.png"), dict(font_path=COMIC_BOLD, rotation=-3), "A", "single", "printed letter, slight tilt"),
    (("R", "letter_R_printed.png"), dict(font_path=ARIAL_BOLD, rotation=4), "R", "single", "printed letter, slight tilt"),
    (("5", "digit_5_printed.png"), dict(font_path=COMIC_BOLD, rotation=-2), "5", "single", "printed digit"),
    (("8", "digit_8_printed.png"), dict(font_path=ARIAL_BOLD, rotation=3), "8", "single", "printed digit, moderate size"),
    (("B", "letter_B_inverted.png"), dict(font_path=COMIC_BOLD, bg=20, fg=240), "B", "single", "white on black (inverted)"),
    (("S", "letter_S_blurry.png"), dict(font_path=COMIC_BOLD, blur=2), "S", "single", "blurry printed letter"),
    # Roll-number use case: one printed character per cell -> K + 4 + 9
    (("K", "roll_number/01.png"), dict(font_path=COMIC_BOLD, rotation=-3), "K", "single", "roll number cell 1 of K49"),
    (("4", "roll_number/02.png"), dict(font_path=COMIC_BOLD, rotation=4), "4", "single", "roll number cell 2 of K49"),
    (("9", "roll_number/03.png"), dict(font_path=COMIC_BOLD, rotation=-2), "9", "single", "roll number cell 3 of K49"),
    # --- stress / limitation cases: shown by the test, not scored ---
    (("Z", "letter_Z_handwritten.png"), dict(font_path=HAND, rotation=-5), "Z", "limitation", "handwritten-style letter - may pass or fail, trained mainly on printed fonts"),
    (("3", "digit_3_handwritten.png"), dict(font_path=HAND, rotation=3), "3", "limitation", "cursive handwritten 3 - stress case, often misread (low trust)"),
    (("7", "digit_7_crossed_hand.png"), dict(font_path=HAND, rotation=3), "7", "limitation", "crossed handwritten 7 - shape never in printed training fonts, low confidence"),
    (("8", "digit_8_oversized.png"), dict(font_path=ARIAL_BOLD, font_size=190, rotation=3), "8", "limitation", "oversized 8 filling the frame - scale stress case, confidence drops sharply"),
    (("E", "letter_E_very_small.png"), dict(font_path=COMIC_BOLD, font_size=55), "E", "limitation", "very small letter in a big canvas - scale stress case"),
    (("HELLO", "word_HELLO.png"), dict(font_path=HAND, font_size=70), "-", "limitation", "whole word in ONE image - model reads 1 char only, crop per letter first"),
]


def main():
    lines = ["# filename<TAB>expected<TAB>type<TAB>note"]
    for (text, filename), kwargs, expected, kind, note in CASES:
        rel_path = make_image(text, TEST_DIR / filename, **kwargs)
        lines.append(f"{rel_path}\t{expected}\t{kind}\t{note}")
        print(f"created test_images/{rel_path}  (expected: {expected}, {kind})")

    (TEST_DIR / "EXPECTED_RESULTS.txt").write_text("\n".join(lines) + "\n")
    print("\nWrote test_images/EXPECTED_RESULTS.txt")
    print("Now run:  python usecase/test_model.py")


if __name__ == "__main__":
    main()
