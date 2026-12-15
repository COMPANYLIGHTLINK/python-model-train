# Topic Reference — Libraries, Use Cases & Design Decisions

A companion to [`README.md`](README.md). This document exists to answer interview
questions about **this project**: which library does what, why each choice was made,
what the use cases are, and what the limits are.

* **Project**: `my_character_dataset` — 36-class (A–Z, 0–9) handwritten/printed
    character classifier built with a custom CNN.
* **Stack**: Python 3.13, Pillow 13.0.0, NumPy 2.5.4, PyTorch 2.8.0+cpu.
* **Result**: 95.33% test accuracy (1716/1800), 96.17% best validation accuracy.

***

## Table of Contents

1. [Package → Task map (the one-page answer)](#1-package--task-map-the-one-page-answer)
2. [Why each library, and what the alternative would be](#2-why-each-library-and-what-the-alternative-would-be)
3. [PyTorch vs TensorFlow](#3-pytorch-vs-tensorflow)
4. [Full interview Q&A bank](#4-full-interview-qa-bank)
5. [Use cases](#5-use-cases)
6. [Limitations & how to fix them](#6-limitations--how-to-fix-them)
7. [End-to-end pipeline recap](#7-end-to-end-pipeline-recap)
8. [Favourite questions with short answers](#8-favourite-questions-with-short-answers)

***

## 1\. Package → Task map \(the one\-page answer\)

Only **three third-party packages** are used. Everything else is the Python standard library.

### 🟢 Pillow (`PIL`) — image handling & rendering

```python
from PIL import Image, ImageDraw, ImageFont, ImageFilter
```

| Where | Task |
| ----- | ---- |
| `dataset/create_dataset.py` | **Creates the training images from scratch.** `Image.new("L", ...)` blank grayscale canvas → `ImageDraw.Draw(img).text(...)` renders the glyph → `ImageFont.truetype(...)` loads one of 17 Windows fonts → `.rotate(±15°, Image.BICUBIC)` tilts → `ImageFilter.GaussianBlur(...)` softens → `.resize((64,64), Image.LANCZOS)` downscales → `.save(...)` writes the PNG. |
| `model/train_model.py` | **Reads images into the model.** `Image.open(p).convert("L")` → grayscale, `.resize((32,32))` → fixed input size, `np.array(img)` → numeric array. |
| `usecase/predict.py` | **Preprocesses the user's uploaded image** identically to training, plus alpha-compositing transparent PNGs onto white so screenshots don't turn black. |
| `usecase/make_test_images.py`, `usecase/make_demo_images.py` | **Build the 256×256 demo/test images** (printed A, R, 5, 8, inverted B, blurry S, roll-number cells, handwriting stress cases). |

> **One-liner:** Pillow = the *eyes and hands* — it reads pictures and draws pictures.

### 🟡 NumPy (`import numpy as np`) — numeric arrays / tensors

| Where | Task |
| ----- | ---- |
| `model/train_model.py` | `np.array(img)` converts a PIL image → numpy array of shape (32,32); `np.random.seed(42)` makes the data-shuffle reproducible; `np.stack(images)` builds the (N, 32, 32) batch. |
| `usecase/predict.py` | `np.array(img)` for the same image → array conversion before inference. |

> **One-liner:** NumPy = the *data format* — everything must become a numeric array before math can happen.

### 🔴 PyTorch (`torch`) — the neural-network engine

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
```

| Where | Task |
| ----- | ---- |
| `model/train_model.py` | `nn.Conv2d / nn.Linear / nn.BatchNorm2d / nn.ReLU / nn.MaxPool2d / nn.Dropout` **define the CNN layers**; `nn.CrossEntropyLoss()` is the loss; `torch.optim.Adam()` learns the weights; `torch.tensor(...)` wraps numpy arrays as tensors; `TensorDataset` + `DataLoader` feed mini-batches of 64; `torch.save` / `torch.load` write & read `character_model.pth`; `torch.no_grad()` disables gradient tracking during evaluation; `torch.cuda.is_available()` picks GPU if present else CPU. |
| `usecase/predict.py` | `torch.load("character_model.pth", weights_only=False)` loads the trained model; `model.eval()` switches to inference mode (no dropout, frozen batch-norm); `torch.softmax` converts logits → probabilities; `torch.topk` extracts the top-N guesses. |

> **One-liner:** PyTorch = the *brain* — it builds, trains, saves and runs the neural network.

### ⚪ Standard library (no install needed)

| Module | Task | Where |
| ------ | ---- | ----- |
| `random` | Reproducible randomness — fonts, sizes, jitter, noise, blur probability | `create_dataset.py`, `train_model.py` |
| `pathlib` | Object-oriented file paths — `.mkdir(parents=True, exist_ok=True)`, `.glob("*.png")`, `.exists()` | all scripts |
| `json` | Machine-readable results file `model/training_results.txt` | `train_model.py` |
| `argparse` | CLI flags (`python predict.py img.png --topk 3`), free `--help` | `predict.py` |
| `sys` | `sys.path.insert(0, ...)` so `predict.py` imports the model class from `model/` | `predict.py`, `test_model.py` |

### Pipeline at a glance

```
create_dataset.py   →  Pillow draws 11,700 labeled 64×64 PNGs
        ↓
train_model.py      →  Pillow reads → NumPy arrays → PyTorch trains the CNN
        ↓                    saves model/character_model.pth
predict.py          →  Pillow reads the user's image → NumPy → PyTorch loads
                         the model → softmax → top-k predictions printed
```

***

## 2\. Why each library\, and what the alternative would be

| Decision | Choice | Why | Alternative rejected because |
| -------- | ------ | --- | ---------------------------- |
| **Image I/O + drawing** | Pillow | Full-featured, pure-Python install (no binaries), TTF font rendering, filters, and the only thing needed to *generate* a synthetic dataset. | OpenCV — heavier, C++ backend, and unnecessary for still 64×64 PNGs; matplotlib — a plotting library, wrong tool for pixel work. |
| **Array handling** | NumPy | The universal interchange format between PIL and PyTorch; vectorised ops; `np.stack`/`np.array` for batching. | Pure Python lists — 100× slower and no dtype control. |
| **Deep learning** | PyTorch | Explicit training loop (you can see the backward pass), `state_dict` checkpointing, easy to reuse the exact model class in a separate inference script, CPU-only build was sufficient at this scale. | TensorFlow/Keras — see §3; scikit-learn — wrong tool for raw image CNNs (would need hand-crafted HOG/SVM features and would plateau much lower). |
| **Dataset generation** | Hand-written Pillow script | Full control over the augmentation recipe (font, size, jitter, rotation, blur, speckle, inversion) and a fixed seed → byte-identical dataset on every rerun. | `sklearn.datasets.load_digits` (only 10 classes, 8×8), EMNIST/MNIST (not matching the "printed form character" use case), TensorFlow's `tf.data` generator pipelines (needs TF as a dependency just to draw text). |
| **Train/val/test split** | Folder-per-class on disk | Simple, human-inspectable, works with any loader, and mirrors how real project data arrives. | A single CSV/manifest file — adds a parsing layer for no gain at this size. |

***

## 3\. PyTorch vs TensorFlow

**TensorFlow is not used in this project.** If asked *"why PyTorch and not TensorFlow?"*, the answer below.

### 3.1 Core difference: how you build the model

|  | PyTorch | TensorFlow (Keras) |
| --- | ------- | ------------------ |
| Style | **Define the computation yourself**, step by step | **Describe the model as a stack of layers** |
| You write | the forward pass, the loop, the loss, the optimiser, the training step | `model = Sequential([...])`, `model.compile(...)`, `model.fit(...)` |
| Control | Full control over the training loop | Less control — Keras hides the loop |

**PyTorch (this project):**

```python
model = CharacterCNN()
optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
for images, labels in loader:
    optimiser.zero_grad()
    loss = criterion(model(images), labels)   # forward
    loss.backward()                           # backward
    optimiser.step()                          # update
```

**TensorFlow equivalent:**

```python
model = Sequential([Conv2D(32, 3, activation='relu'),
                    Flatten(), Dense(36, activation='softmax')])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=15, batch_size=64)
```

### 3.2 Feature-by-feature

| Feature | PyTorch | TensorFlow |
| ------- | ------- | ---------- |
| **Who uses it** | Meta/AI, universities, research (most NeurIPS papers) | Google, industry, production/MLOps, mobile & browser |
| **First release** | 2016 | 2015 (Google) / 2016 (TF 2.0) |
| **API style** | Imperative, eager — code runs line by line | Graph mode originally; TF 2.0 + Keras made it eager too |
| **Debugging** | Easy — normal Python, `pdb` works | Harder historically; TF2 eager fixed most of it |
| **Training loop** | **You write it** (visible, flexible) | Keras hides it (`model.fit`) — Keras 3 allows a custom `train_step` |
| **Device placement** | `.to(device)` — explicit | Automatic |
| **Autograd API** | `torch.autograd` | `tf.GradientTape` |
| **Production deploy** | TorchScript, `torch.compile`, ONNX, TorchServe | **TF Lite / TF Serving / TF.js** — stronger mobile & browser story |
| **Apple devices** | Core ML / MPS backend | **TFLite** — best-in-class mobile |
| **Conv layer** | `nn.Conv2d` | `Conv2D` |
| **BatchNorm args** | `nn.BatchNorm2d(num_features)` | `BatchNormalization()` |
| **Dropout** | `nn.Dropout(p=0.3)` | `Dropout(0.3)` |
| **Loss** | `nn.CrossEntropyLoss()` | `CategoricalCrossentropy()` |
| **Saving** | `torch.save(model.state_dict(), path)` | `model.save(path)` / SavedModel |
| **Loading** | `torch.load(path, weights_only=False)` + class definition | `tf.keras.models.load_model(path)` |
| **Data pipeline** | `Dataset`/`DataLoader` | `tf.data.Dataset` (very efficient at scale) |

### 3.3 Ready-made answer

> "This project is entirely PyTorch. For this project I chose PyTorch because it keeps the training loop explicit — I can see exactly how gradients flow through my CNN, which helped me debug a preprocessing mismatch early on. I also needed to load a `state_dict` in a separate prediction script while reusing the same `CharacterCNN` class definition, and PyTorch's `state_dict` approach supports that cleanly. The CPU-only build was sufficient for a 36-class, 11,700-image dataset on my machine.
> 
> TensorFlow/Keras would also work — Keras would be more concise for a simple CNN like this. But PyTorch was the better fit here because the explicit loop shows I understand the mechanics rather than just calling `model.fit`."

**Weak answers to avoid:** ❌ "TensorFlow is bad/outdated" · ❌ "PyTorch is faster" (not meaningfully at this size) · ❌ "It's what everyone uses."

### 3.4 Where TensorFlow would genuinely have been better

| Task | Better with TF |
| ---- | -------------- |
| Deploying on mobile/browser | TF Lite / TF.js — relevant to the "screenshot app" use case |
| One-line deploy of a trained model | `model.save()` + `load_model()` is simpler than `state_dict` + class re-import |
| Big-data pipelines | `tf.data.Dataset` is very efficient for large corpora |
| Production serving | TensorFlow Serving / Triton have mature ecosystems |

### 3.5 If asked: "have you used TensorFlow at all?"

> "This project is entirely PyTorch. I know the TensorFlow/Keras equivalents — `Sequential`/`Conv2D` layers, `model.compile` with `sparse_categorical_crossentropy`, and `model.fit` — and the mapping between the two is mostly mechanical. What I'd miss in TF is the explicit `loss.backward()` / `optimizer.step()` loop."

### 3.6 Wider ecosystem (for orientation)

| Library | What it is | Relation |
| ------- | ---------- | -------- |
| **Keras** | High-level API, now TF's default | Keras 3 supports **both** TF, JAX and **PyTorch** backends |
| **JAX** | Google, functional, XLA-compiled, great for TPU | NumPy-like API, `jax.grad` |
| **scikit-learn** | Classical ML (SVM, RandomForest, k-NN) | Good for tabular data, not raw image CNNs |
| **ONNX** | Model interchange format | Convert PyTorch → ONNX → run in C++, Java, browser |
| **OpenCV** | Computer vision (real-time, video, C++ backend) | Not needed here — Pillow suffices for still images |
| **timm / torchvision** | Pretrained model zoo, data transforms | Could provide a pretrained backbone for higher accuracy |

### 3.7 One-line memory aid

> *"Both do the same job; PyTorch gives you the explicit loop and I/O, TensorFlow/Keras gives you the batteries-included high-level API and the strongest deploy story."*

***

## 4\. Full interview Q&A bank

### 4.1 Pillow — image handling

**Q1. Which library did you use to read and write image files?**

> Pillow (`PIL`). `Image.open(path)` to read, `img.save(path)` to write. It's the standard Python imaging library, successor to PIL.

**Q2. How did you load images into your model?**

> `Image.open(p).convert("L")` → grayscale, `.resize((32,32))` → fixed input size, then `np.array(img)` → numpy array for PyTorch.

**Q3. Why convert to grayscale ("L")?**

> My model has one input channel (`nn.Conv2d(1, 32)`), so RGB would need 3 channels. Grayscale also removes colour variance, which isn't relevant for printed characters, and makes training faster and more robust.

**Q4. How did you generate the training data?**

> Pillow: `Image.new("L", (96,96), 255)` for the canvas, `ImageDraw.Draw(img).text(...)` to render the character, `ImageFont.truetype(path, size)` for the font, then `.rotate(angle, Image.BICUBIC)`, `ImageFilter.GaussianBlur(r)`, `.resize((64,64), Image.LANCZOS)`, `.save(path)`.

**Q5. Difference between `thumbnail()` and `resize()`?**

> `resize()` always returns exactly the size you give (can distort aspect ratio). `thumbnail()` preserves aspect ratio and only shrinks — it never enlarges.

**Q6. Why resize 96 → 64 instead of generating at 64 directly?**

> Generating large then downscaling with LANCZOS produces smoother anti-aliased glyph edges, which behaves like a real photo of text rather than a hard pixel grid.

**Q7. How do you handle a PNG with transparency (RGBA) in prediction?**

> `img.convert("RGBA")` then composite onto white: `Image.alpha_composite(Image.new("RGBA", img.size, (255,255,255,255)), img).convert("L")`. Otherwise transparent pixels read as black and corrupt the input.

**Q8. LANCZOS vs BICUBIC vs NEAREST?**

> All resampling filters. NEAREST = fastest, blocky. BICUBIC = smooth, good quality. LANCZOS = sharpest, best for downscaling. I used BICUBIC for rotation and LANCZOS for downscaling.

**Q9. What is `ImageFilter.GaussianBlur`?**

> A gaussian-kernel blur that smooths edges and adds natural softness — applied to \~20% of samples so the model doesn't only see razor-sharp prints.

**Q10. How did you draw a character in the middle of the canvas?**

> `ImageDraw.Draw(img)` gives a drawing object; `draw.text((x,y), ch, font=font, fill=0)` places the glyph. I jittered x/y by ±6 px so the character isn't always dead-centre.

### 4.2 NumPy — data plumbing

**Q11. Why NumPy, when you already have PyTorch?**

> NumPy is the interchange format: Pillow gives me an image object, `np.array(img)` converts it to an array, `torch.tensor(...)` converts the array to a tensor. PyTorch's data pipeline wants numeric arrays.

**Q12. What does `np.array(img)` return, and what about `np.asarray`?**

> Shape `(H, W)` = (32, 32) for grayscale, dtype uint8. `asarray` avoids a copy when possible; `array` always copies. For a small dataset I used `np.array` for safety.

**Q13. Why divide by 255.0?**

> Pixel values are 0–255. Scaling to 0–1 puts the data in the range neural nets expect and keeps gradients well-conditioned.

**Q14. What shape does the model expect?**

> `(batch, 1, 32, 32)` — NCHW, batch first, 1 channel (grayscale), 32×32 spatial. `TensorDataset(x, y)` with `x` shaped `(N,1,32,32)` and `y` shaped `(N,)`.

**Q15. How did you make training reproducible?**

> `np.random.seed(42)` plus `random.seed(42)` and `torch.manual_seed(42)` — all three RNGs seeded so the dataset, the shuffle order and the noise are identical every run.

**Q16. What does `np.stack` do, and why would you need it?**

> Stacks a list of arrays along a new axis. Stacking 64 single-channel images → `(64, 32, 32)`, then `unsqueeze(1)` adds the channel dim.

### 4.3 PyTorch — the model

**Q17. Which library did you use for the neural network?**

> PyTorch. `torch.nn` for layers, `torch.optim` for the optimiser, `torch.utils.data` for batching.

**Q18. What's your model architecture?**

> A 3-block CNN: `Conv2d(1,32) → BatchNorm2d → ReLU → MaxPool2d(2)`, repeated three times (32→64→128 channels), then flatten → `Linear(2048, 256)` → `ReLU` → `Dropout(0.3)` → `Linear(256, 36)`. 36 classes = A–Z + 0–9.

**Q19. Why BatchNorm2d?**

> It normalises each mini-batch's activations, speeds up training, allows a higher learning rate, and adds a little regularisation.

**Q20. Why ReLU instead of sigmoid/tanh?**

> ReLU is cheap, doesn't saturate for positive inputs (no vanishing gradients), and is sparse. Tanh/sigmoid saturate and kill gradients.

**Q21. Why MaxPool2d instead of AveragePool2d?**

> Max pooling keeps the strongest activation and preserves feature locations — good for detecting a glyph's presence. Average pooling smooths everything and loses the "is this the stroke?" signal.

**Q22. Why Dropout, and why 0.3?**

> It randomly zeroes 30% of units during training so the network can't co-adapt to a single path, reducing overfitting. Kept modest because the dataset is small but the task is simple.

**Q23. Which loss function and why?**

> `nn.CrossEntropyLoss()` — it's `log_softmax` + NLL fused, numerically stable, and standard for multi-class single-label classification. It expects **raw logits**, so I must NOT apply softmax before it.

**Q24. Which optimiser and what learning rate?**

> Adam, `lr=0.001`. Adam adapts a per-parameter learning rate from gradient history, so it converges fast without careful tuning. 0.001 is Adam's default and safe for a small CNN.

**Q25. What is an epoch vs batch size?**

> An epoch = one full pass over all training images. Batch size = images per gradient update. Batch 64 with 7200 training images → \~113 steps per epoch; 15 epochs → \~1695 updates.

**Q26. How did you use DataLoader?**

> `TensorDataset(x_tensor, y_tensor)` → `DataLoader(ds, batch_size=64, shuffle=True)` — it shuffles each epoch (avoiding memorising order) and yields mini-batches.

**Q27. Why `shuffle=True`?**

> Without it the model sees data in the same order every epoch, which can let it memorise position-dependent patterns instead of learning the character.

**Q28. What is `torch.no_grad()` / `model.eval()`?**

> `no_grad()` disables gradient tracking (saves memory, faster). `eval()` switches BatchNorm to running statistics and disables Dropout. **Both are needed** for correct inference — I use both in `predict.py`.

**Q29. How did you avoid overfitting / pick the best model?**

> I saved the checkpoint only when validation accuracy improved, then reloaded that best checkpoint for the final test. I also kept the dataset small per class (200 images) and used Dropout.

**Q30. What did you save in the `.pth` file, and why not just the weights?**

> A dict: `{"model_state_dict":..., "classes":..., "image_size":32, "val_accuracy":...}`. Saving the class list alongside the weights means the prediction code doesn't hardcode the label order — if the class set ever changes, the model file stays consistent. `torch.save` pickles the dict; `torch.load(..., weights_only=False)` is needed because the dict contains non-tensor data.

**Q31. `state_dict()` vs saving the whole model?**

> `state_dict()` is a dict of `{layer_name: tensor}` for each parameter — portable and version friendly. Saving the whole `model` object pickles the class definition too, which breaks if the code changes.

**Q32. Why softmax + topk at inference?**

> The final `Linear(256,36)` outputs raw logits. Softmax converts them to a probability distribution summing to 1; `torch.topk(probs, k)` picks the k highest. k=1 gives the top class; k>1 gives the runner-ups.

**Q33. What does the `model/` folder + `sys.path.insert` do?**

> `predict.py` lives in a different folder from the model definition, so I insert `model/`'s path into `sys.path` and `from train_model import CharacterCNN, CLASSES, IMAGE_SIZE` — reuse instead of copy-pasting the architecture, which would let the two drift apart.

**Q34. Did you use a GPU?**

> Yes — `DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")`. On this machine torch is the CPU build (`2.8.0+cpu`), so it ran on CPU.

**Q35. What is `torch.cuda.is_available()`?**

> Tells you if a CUDA GPU is usable. If not, all tensors must stay on CPU — mixing device tensors raises an error.

### 4.4 Standard library

**Q36. `random` vs `np.random` — why both?**

> `random` for dataset generation (fonts, jitter, noise) and `np.random.seed` + `torch.manual_seed` for the training shuffle. I seeded all of them so a rerun gives identical results.

**Q37. Why `pathlib` instead of `os.path`?**

> `Path("a") / "b" / "c.png"` is cleaner than `os.path.join`, and it's object-oriented — `.mkdir(parents=True, exist_ok=True)`, `.glob("*.png")`, `.exists()`. Modern standard practice.

**Q38. Why `json` for the results file?**

> Structured, machine-readable, and any language can parse it. I stored the training history and final accuracies as JSON in `training_results.txt`.

**Q39. Why `argparse` for the CLI?**

> It's in the stdlib, gives `--topk`, `--help` for free, and validates types. No extra dependency for a CLI.

**Q40. Why `sys.path.insert` instead of packaging the model module?**

> To avoid packaging overhead (no `setup.py` / `pyproject.toml`) for a small project. The insert is explicit and works from anywhere as long as the path is right.

**Q41. Why no `requirements.txt`?**

> Only three small, widely-available dependencies. For reproducibility I documented exact versions in the README (Pillow 13.0.0, NumPy 2.5.4, torch 2.8.0+cpu). In a production project I'd add one.

***

## 5\. Use cases

The model's scope is deliberately narrow: **one printed uppercase character (A–Z) or digit (0–9) per image**, centred, on a plain light background, roughly half the frame.

| # | Use case | How it maps to the model |
| --- | -------- | ------------------------ |
| 1 | **Exam roll-number / attendance sheets** | One cell per character → crop each cell → predict → join into a string. Demoed end-to-end: `K` + `4` + `9` → **K49** at 95–100% confidence. |
| 2 | **Form fields with boxes** (railway/exam forms: one letter per box) | Same as above — the box grid gives you free character segmentation. |
| 3 | **Vehicle number-plate characters** | After detecting/cropping each plate character (e.g. with OpenCV contours), predict each one the same way. |
| 4 | **Label / code reading** | Product codes, coupon codes, ID-card codes made of printed letters + digits. |
| 5 | **Screenshot / upload app** | User uploads one character image (256×256 JPG/PNG) → grayscale / resize / normalise → predicted character + confidence. |
| 6 | **OCR preprocessing / auto-tagging** | A first-stage classifier that tags each cropped glyph before a heavier word-level OCR model handles strings. |

### How the demo proves it

```bash
python usecase/make_demo_images.py                        # build demo_images/
python usecase/predict.py usecase/demo_images/roll_number/ # whole folder -> combined string
```

| Demo image | True | Predicted | Lesson |
| ---------- | ---- | --------- | ------ |
| `upload_M.png` (handwritten-style M) | M | **M, 100%** | Shapes similar to training fonts work fine |
| `upload_7.png` (crossed handwritten 7) | 7 | Y, 38.4% (7 is 3rd at 29.3%) | ❌ crossed-7 never appeared in the printed training fonts — **low confidence = don't trust it** |
| `roll_number/` printed cells `K`, `4`, `9` | K49 | **K49** (95–100%) | ✅ the target use case: one printed char per box |
| `word_OCR.png` (whole word, one image) | OCR | K, 56.2% | ❌ model reads **one** character only — crop each letter first |

***

## 6\. Limitations & how to fix them

| Limitation | Why it happens | How I would fix it |
| ---------- | -------------- | ------------------ |
| **One character per image** | The output layer is 36-way softmax — one class per forward pass | Add a CTC/CRNN model over whole words, or a detector + per-character crop pipeline (OpenCV contours) |
| **Uppercase + digits only (36 classes)** | Class set was defined in `CHARACTERS` | Extend to 62 classes and add lowercase fonts/samples; nothing else in the pipeline changes |
| **Printed fonts mainly** | Training data is generated from Windows print fonts | Add handwriting-style fonts (Bradley Hand, Segoe Script) and real captured samples, then retrain |
| **Unusual glyphs fail** (crossed 7, open 4) | Those shapes were never in the training distribution | Add a shape-augmentation pass — random elastic distortions, stroke thickness changes, slants |
| **Character size sensitivity** | A glyph filling the frame (oversized 8) dropped to \~60% confidence | Scale-normalise the detected glyph box to a fixed height before resize; add scale augmentation |
| **O vs 0, I vs 1 confusion** | Visually near-identical in some fonts | More font variety + these two classes as targeted hard-negative augmentations |
| **CPU-only training here** | `torch 2.8.0+cpu` build installed | Install the CUDA build (`pip install torch --index-url https://download.pytorch.org/whl/cu124`) for large experiments |
| **No confidence threshold in the API** | Predictions always return the argmax | Expose a `--min-confidence` flag; treat <70% as "unsure" and route to manual review |
| **No `requirements.txt`** | Deliberate for a 3-dependency project | Add a pinned `requirements.txt` for reproducible installs |

**Rule of thumb for the demo:** *under \~70% confidence, treat the prediction as unsure.*

***

## 7\. End\-to\-end pipeline recap

**Step 1 — `dataset/create_dataset.py`** (Pillow)

1. `CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"` → 36 classes.
2. For each character: 300 samples (200 train + 50 val + 50 test) → 11,700 PNGs total.
3. Each sample randomises: font (17 Windows fonts), size (30–46 px), position (±6 px), rotation (±15°), colours (90% dark-on-light, 10% inverted), 20% blur, 30% speckle noise.
4. Rendered at 96×96 → resized to 64×64 grayscale (LANCZOS).
5. `preview_samples.png` — a 6×6 contact sheet, one example of every character.

**Step 2 — `model/train_model.py`** (Pillow → NumPy → PyTorch)

1. Load all PNGs per split; preprocess: grayscale → 32×32 → ÷255.
2. Build `CharacterCNN` (36 outputs).
3. Train 15 epochs, Adam lr 0.001, batch 64, CrossEntropyLoss; print train/val loss & accuracy each epoch.
4. Save the checkpoint whenever validation accuracy improves → `model/character_model.pth`.
5. Reload the best checkpoint, evaluate once on the untouched test set, write `model/training_results.txt`.

**Step 3 — `usecase/predict.py`** (inference)

1. Load the `.pth`, rebuild the model, `model.eval()`.
2. Preprocess the user image **identically to training** (this is the #1 source of silent bugs).
3. Softmax → top-k → print character + confidence; join multiple images into a combined string.

**Step 4 — `usecase/test_model.py`** (verification)

1. Reads `test_images/EXPECTED_RESULTS.txt` (filename, expected, type, note).
2. Scored rows (`single`): 9 core cases → PASS/FAIL.
3. `limitation` rows: 6 stress cases, shown but not scored.
4. Exit code 0 if every scored case passes, else 1 — so it can be wired into CI.

***

## 8\. Favourite questions with short answers

| # | Likely question | One-line answer |
| --- | --------------- | --------------- |
| 1 | Why PyTorch over TensorFlow/Keras? | Explicit training loop (I can see the backward pass), `state_dict` checkpointing, and easy reuse of the same model class in the prediction script. |
| 2 | Why only 36 classes? | Scope is uppercase A–Z + 0–9. Lowercase would need 62 classes and a different model. |
| 3 | What if the image contains multiple characters? | The model is single-character; crop/segment first, or train a CTC/CRNN over the full string. |
| 4 | How would you improve accuracy? | More data per class, more font + handwriting diversity, stronger augmentation (elastic, scale, thickness), a wider/deeper CNN, higher input resolution, and a pretrained backbone. |
| 5 | Why 32×32 input when images are 64×64? | Fewer parameters and faster CPU training; the glyph occupies \~half the frame so 32×32 keeps the character large enough while cutting compute. |
| 6 | How do you know the model works? | 95.33% test accuracy on 1800 unseen images (1716/1800), 96.17% best val accuracy, plus a separate 9-case image suite (`usecase/test_model.py`) that exits 0/1 for CI. |
| 7 | Why synthetic data instead of a public dataset? | Full control over the augmentation recipe (font, size, jitter, rotation, blur, speckle, inversion) and a fixed seed → identical dataset on every rerun, plus no licence/download questions. |
| 8 | Why did you save the class list inside the `.pth`? | So the prediction code can never drift out of sync with the training class order. |
| 9 | What is the hardest part of this project? | Keeping preprocessing identical between training and inference — one mismatch silently destroys accuracy. |
| 10 | What would you do differently? | Add a `requirements.txt`, add an evaluation matrix (per-class precision/recall) to spot the O/0 and I/1 confusions, and add handwriting-style augmentation to fix the stress cases. |

***

## 9\. Quick file map for the interview

| File | One-line purpose |
| ---- | ---------------- |
| `dataset/create_dataset.py` | Generates the 11,700-image synthetic dataset with heavy augmentation |
| `dataset/preview_samples.png` | Contact sheet — one example of every character (open this first) |
| `model/train_model.py` | CNN definition, training loop, checkpointing, final test |
| `model/character_model.pth` | The trained checkpoint (weights + class list + image size + val accuracy) |
| `model/training_results.txt` | JSON history of every epoch and the final scores |
| `usecase/predict.py` | CLI + importable API to predict a character from an image |
| `usecase/make_demo_images.py` | Builds the demo/upload images (M, crossed 7, word, roll number) |
| `usecase/make_test_images.py` | Builds the 15-image test pack + `EXPECTED_RESULTS.txt` answer key |
| `usecase/test_model.py` | Automated test runner — scores core cases, shows stress cases, exit code 0/1Question |
