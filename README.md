# My Character Dataset — A-Z, 0-9 (36 classes)

Built step-by-step in Python, organized in three folders:
- **Step 1** — `dataset/` create the dataset (`dataset/create_dataset.py`) ✅
- **Step 2** — `model/` train a CNN model (`model/train_model.py`) ✅
- **Step 3** — `usecase/` use the model in Python (`usecase/predict.py`) + testing ✅

> 📖 **Interview / review companion:** [`INTERVIEW_REFERENCE.md`](INTERVIEW_REFERENCE.md) —
> which library is used for which task, PyTorch vs TensorFlow, the full Q&A bank,
> use cases, limitations and the pipeline recap.

## What "36 classes" means

| Classes | Count |
|---|---|
| `A`–`Z` (uppercase letters) | 26 |
| `0`–`9` (digits) | 10 |
| **Total** | **36** |

> Note: we use **uppercase only**. Adding lowercase `a`–`z` would make
> 62 classes instead of 36.

## What was created

```
my_character_dataset/
├── dataset/                       <- STEP 1: the dataset
│   ├── create_dataset.py          <-   script that creates the images
│   ├── preview_samples.png        <-   one example of every character (open first!)
│   ├── train/   36 folders (A-Z, 0-9) × 200 images = 7,200 images
│   ├── val/     36 folders × 50 images               = 1,800 images
│   └── test/    36 folders × 50 images               = 1,800 images
├── model/                         <- STEP 2: the trained model
│   ├── train_model.py             <-   CNN training script
│   ├── character_model.pth        <-   trained model (best val accuracy)
│   └── training_results.txt       <-   epoch history + final test score
├── usecase/                       <- STEP 3: using the model in Python
│   ├── predict.py                 <-   python model-use / prediction code
│   ├── make_demo_images.py        <-   creates 256x256 demo/upload images
│   ├── make_test_images.py        <-   creates the testing images below
│   ├── test_model.py              <-   automated test runner (core + stress)
│   ├── demo_images/               <-   demo uploads + roll_number/ cells
│   └── test_images/               <-   testing pack (15 images + EXPECTED_RESULTS.txt)
├── README.md
└── INTERVIEW_REFERENCE.md    <- libraries, PyTorch vs TF, Q&A bank, use cases
```

**Total: 10,800 training images.** Every dataset image is **64×64 pixels,
grayscale PNG**, named like `dataset/train/A/A_0001.png`.

### Why train / val / test?

- **train** — the model *learns* from these images.
- **val** (validation) — we *check* accuracy while training, to see if it is improving.
- **test** — kept aside and used only **once at the end**, for an honest final score.

### How the images were made (variety is important)

Each image randomly picks:
- a font (Arial, Times, Verdana, Comic Sans, Courier, Georgia, Impact, … — bold/italic included)
- a font size and a small position shift (letter is never in exactly the same place)
- a small rotation (−15° to +15°)
- dark-on-light colours (90%) or inverted light-on-dark (10%)
- sometimes a little blur or random speckle noise

If every `A` looked identical, the model would only memorise that one `A`.
Variety is what teaches it "all of these are the letter A".

Known hard pairs to watch later: `O` vs `0`, and `I` vs `1` — they look
similar in some fonts.

## How to run / regenerate

```bash
cd my_character_dataset
pip install Pillow      # only needed once
python dataset/create_dataset.py
```

The random seed is fixed (`42`), so re-running recreates the *same* dataset.
To change size/quantity, edit the constants at the top of
`dataset/create_dataset.py` (`TRAIN_PER_CLASS`, `VAL_PER_CLASS`, `TEST_PER_CLASS`).

## How to check the dataset yourself

1. Open `dataset/preview_samples.png` — you should see all 36 characters.
2. Open a few folders, e.g. `dataset/train/B/`, and flip through the images.
3. Count check:

```python
from pathlib import Path
for split in ("train", "val", "test"):
    total = sum(1 for _ in Path("dataset", split).rglob("*.png"))
    print(split, total)
# train 7200 / val 1800 / test 1800
```

## Step 2 — Training the model (`model/train_model.py`)

```bash
python model/train_model.py
```

What it does:

1. **Load** the PNGs from `dataset/train|val|test`.
2. **Preprocess** each image: grayscale → resize to **32×32** → divide by 255
   (pixels become numbers between 0.0 and 1.0). The folder name becomes the
   label (`A`=0, `B`=1, …, `9`=35).
3. **Build a CNN**: 3 convolution blocks (32 → 64 → 128 filters, each followed
   by batch-norm, ReLU and max-pooling), then 2 fully-connected layers ending
   in **36 outputs** — one score per character.
4. **Train** for 15 epochs (Adam optimiser, learning rate 0.001, batch 64),
   printing train/val accuracy every epoch.
5. **Save the best model** (highest val accuracy) to `model/character_model.pth`.
   The file also stores the class order and image size, so prediction code
   later uses exactly the same settings.
6. **Test once** on the test set and write full numbers to
   `training_results.txt`.

### Result of the first training run

| Metric | Score |
|---|---|
| Best validation accuracy (epoch 14) | **96.17%** |
| Final test accuracy (unseen images) | **95.33%** (1716 / 1800 correct) |

Accuracy climbed from 27.94% (epoch 1) to ~96% — the model is really learning.
The remaining ~4% errors are mostly on blurry/noisy or unusual-font images.

## Step 3 — Using the model (`usecase/predict.py`, `usecase/make_demo_images.py`)

`predict.py` loads `model/character_model.pth`, applies the **same**
preprocessing as training (grayscale → resize 32×32 → divide by 255), and
prints the predicted character with a confidence %.

```bash
python usecase/make_demo_images.py                        # creates demo_images/ (256x256 uploads)
python usecase/predict.py usecase/demo_images/upload_M.png   # one image
python usecase/predict.py usecase/demo_images/upload_M.png --topk 3
python usecase/predict.py usecase/demo_images/roll_number/   # a whole folder -> combined string
```

Or use it from your own code (run it from inside `usecase/`, or add that
folder to your import path):

```python
from predict import load_model, predict_image

model = load_model()
char, confidence, guesses = predict_image(model, "my_letter.png", topk=3)
print(char, confidence)   # e.g. ('M', 100.0, [('M', 100.0), ('H', 0.0), ('X', 0.0)])
```

Demo results worth noticing:

| Demo image | True | Predicted | Lesson |
|---|---|---|---|
| `upload_M.png` (handwritten-style M) | M | **M, 100%** | Shapes similar to training fonts work fine |
| `upload_7.png` (crossed handwritten 7) | 7 | Y, 38.4% (7 is 3rd at 29.3%) | ❌ crossed-7 never appeared in the printed training fonts — **low confidence = don't trust it** |
| `roll_number/` printed cells `K`, `4`, `9` | K49 | **K49** (95–100%) | ✅ the target use case: one printed char per box |
| `word_OCR.png` (whole word, one image) | OCR | K, 56.2% | ❌ model reads **one** character only — crop each letter first |

### Real-world use cases (fits this model's limits)

One **printed** character per image/cell, uppercase A–Z + 0–9:

1. **Exam roll-number / attendance sheets** — one cell per character, crop each
   cell → predict → join into a string (`K` + `4` + `9` = `K49`, as demoed).
2. **Form fields with boxes** (like railway/exam forms: one letter per box).
3. **Vehicle number-plate characters** — after detecting/cropping each plate
   character, predict it the same way.
4. **Label / code reading** — product codes, coupon codes, ID-card codes made
   of printed letters+digits.
5. **Your screenshot app** — upload one character (256×256 JPG/PNG) →
   grayscale/resize/normalize → predicted character + confidence.

### Limitations — be honest about these

- **One character at a time.** Words/sentences must be split into single
  characters first (`word_OCR.png` demo above).
- **Uppercase + digits only** (36 classes). Lowercase needs a 62-class model.
- **Printed fonts mainly.** Unusual handwriting (e.g. crossed `7`, open `4`)
  can fail. **Confidence % is your warning signal**: under ~70% treat the
  result as unsure. Fix later by adding handwriting-style fonts/images to the
  dataset and retraining.
- Best input: one centred, dark character on a plain light background
  (a photo of printed text cropped to a single character works well).
- **Character size matters:** about half the frame works best (like the
  training images). An `8` filling the whole frame dropped to ~60%
  confidence in testing; a very small `E` actually still worked (97.6%).

## Testing (`usecase/make_test_images.py` + `usecase/test_model.py`)

Besides the dataset's own test split (95.33%), there is a separate testing
pack in `usecase/test_images/` — 15 new 256×256 upload-style images that are
**not** in the training data, plus `EXPECTED_RESULTS.txt` (the answer key):

```bash
python usecase/make_test_images.py   # (re)create test_images/ + answer key
python usecase/test_model.py         # run all tests, print PASS/FAIL per image
```

- **Core tests (scored, 9):** one printed character at moderate size —
  `A`, `R`, `5`, `8`, inverted `B`, blurry `S`, and roll-number cells
  `K` `4` `9`. Result: **9/9 PASS** (96–100%), roll number reads `K49`.
- **Stress cases (shown, not scored, 6):** handwritten-style `Z` (✅ 100%),
  cursive `3` (❌ read as `Z`, 69%), crossed `7` (⚠️ correct char but only
  40.8% — don't trust), oversized `8` (⚠️ 59.6%), very small `E` (✅ 97.6%),
  whole word `HELLO` in one image (reads a single char `H` — crop per letter).

Lesson from testing: the model is solid for its trained use (printed,
moderate-size, single characters). To handle handwriting and any-size
characters better, add those styles/sizes to the dataset and retrain.
