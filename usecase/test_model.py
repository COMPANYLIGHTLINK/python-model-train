"""
Test the trained model on the images in usecase/test_images/.

Reads test_images/EXPECTED_RESULTS.txt (written by make_test_images.py):
  - "single" rows are the CORE tests: PASS if the prediction matches the
    expected character, FAIL otherwise. One printed character at moderate
    size - the use the model was trained for.
  - "limitation" rows are STRESS cases shown for learning (handwritten
    styles, oversized/very small characters, a whole word in one image).
    Some of them fail - that is the point of a stress test: it teaches
    the model's limits. They do not affect the core score.

Run:  python usecase/test_model.py
Exit code is 0 if every scored case passes, 1 otherwise.
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent #D:\python\my_character_dataset\usecase
sys.path.insert(0, str(BASE_DIR))  # so `import predict` works from anywhere

from predict import load_model, predict_image  # noqa: E402

TEST_DIR = BASE_DIR / "test_images"
MANIFEST = TEST_DIR / "EXPECTED_RESULTS.txt"


def main():
    if not MANIFEST.exists():
        raise SystemExit("EXPECTED_RESULTS.txt not found - run make_test_images.py first.")

    model = load_model()
    passed = failed = 0
    roll_number_chars = []

    print(f"{'image':34s} {'expected':9s} {'predicted':22s} result")
    print("-" * 84)

    for line in MANIFEST.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        filename, expected, kind, note = (line.split("\t") + ["", "", "", ""])[:4]
        char, confidence, _ = predict_image(model, TEST_DIR / filename)
        predicted = f"{char} ({confidence:.1f}%)"

        if kind == "single":
            ok = char == expected
            passed, failed = passed + ok, failed + (not ok)
            result = "PASS" if ok else f"FAIL - {note}"
            if filename.startswith("roll_number/"):
                roll_number_chars.append(char)
        else:
            result = f"shown only - {note}"

        print(f"{filename:34s} {expected:9s} {predicted:22s} {result}")

    total = passed + failed
    print("-" * 84)
    if roll_number_chars:
        print(f"Roll number read from cells: {''.join(roll_number_chars)} (expected K49)")
    print(f"Core tests: {passed}/{total} passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
