> 

## 1\. Project overview

The project recognizes **one character per image**. It supports 36 classes:

* Uppercase letters: `A–Z`
* Digits: `0–9`

The workflow is:

1. Generate labeled character images.
2. Preprocess images into a consistent format.
3. Train a Convolutional Neural Network (CNN).
4. Save the trained model and class labels.
5. Load the model to predict a character from a new image.

### Main project pipeline

```text
create_dataset.py
    Pillow creates labeled PNG images
             |
             v
train_model.py
    Pillow reads images
    NumPy converts images to arrays
    PyTorch trains the CNN
    Saves character_model.pth
             |
             v
predict.py
    Pillow preprocesses a new image
    NumPy converts it to an array
    PyTorch loads the model and predicts
    Softmax + Top-K returns likely classes
```

## 2\. Libraries: which one is used for what?

### 2.1 Pillow (PIL) – Image handling and rendering

**Purpose:** Read, create, edit, transform, and save images.

| Project task | File | Main functions |
| ------------ | ---- | -------------- |
| Create blank grayscale image | `dataset/create_dataset.py` | `Image.new("L", size, color)` |
| Draw letters and digits | `dataset/create_dataset.py` | `ImageDraw.Draw(img).text(...)` |
| Load fonts | `dataset/create_dataset.py` | `ImageFont.truetype(...)` |
| Rotate and blur images | `dataset/create_dataset.py` | `img.rotate(...)`, `ImageFilter.GaussianBlur(...)` |
| Resize and save images | `dataset/create_dataset.py` | `img.resize(...)`, `img.save(...)` |
| Read and preprocess training images | `model/train_model.py` | `Image.open(...)`, `.convert("L")`, `.resize(...)` |
| Preprocess user images | `usecase/predict.py` | `Image.open(...)`, `.convert(...)`, `.resize(...)` |
| Create demo/test images | `usecase/make_test_images.py`, `make_demo_images.py` | Pillow drawing and image operations |

**Important concepts**

* `Image.open(path)`: opens an image.
* `.convert("L")`: converts an image to grayscale.
* `.convert("RGBA")`: converts an image to four channels, including alpha transparency.
* `Image.new("L", (96, 96), 255)`: creates a white grayscale canvas.
* `ImageDraw.Draw(img).text(...)`: draws text on an image.
* `ImageFont.truetype(path, size)`: loads a font.
* `.rotate(angle, Image.Resampling.BICUBIC)`: rotates an image.
* `ImageFilter.GaussianBlur(radius)`: applies blur.
* `.resize((64, 64), Image.Resampling.LANCZOS)`: resizes an image.
* `.save(path)`: saves an image.

**Resampling filters**

| Filter | Meaning / typical use |
| ------ | --------------------- |
| `NEAREST` | Fast, sharp pixel edges; can look blocky |
| `BICUBIC` | Smooth interpolation; useful for transformations such as rotation |
| `LANCZOS` | High-quality downscaling; preserves detail well |

**`resize()` vs `thumbnail()`**

* `resize((w, h))` returns an image at the exact requested dimensions and may change its aspect ratio.
* `thumbnail((w, h))` preserves the aspect ratio and only reduces the image; it does not enlarge it.

**Why grayscale?**

The CNN uses one input channel. Grayscale produces a single-channel image and removes color information that is not needed for distinguishing printed letters and digits.

**Why generate larger images and then resize?**

Drawing at a larger resolution and downscaling with LANCZOS can produce smoother character edges than drawing directly at a small resolution.

**Transparency handling**

A transparent PNG can produce unexpected dark pixels if its alpha channel is discarded carelessly. The prediction pipeline composites the RGBA image onto a white background before converting it to grayscale.

Example:

```python
from PIL import Image

img = Image.open(path).convert("RGBA")
white_bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
img = Image.alpha_composite(white_bg, img).convert("L")
```

### 2.2 NumPy – Numeric arrays

**Purpose:** Convert image data into numeric arrays that can be normalized, reshaped, and passed to PyTorch.

| Project task | File | Main functions |
| ------------ | ---- | -------------- |
| Convert a Pillow image to an array | `model/train_model.py`, `usecase/predict.py` | `np.array(img)` |
| Normalize pixel values | Training/prediction preprocessing | `array / 255.0` |
| Make array shapes consistent | Training data preparation | `np.stack(...)`, slicing such as `[:, None, :, :]` |
| Set NumPy random seed | `model/train_model.py` | `np.random.seed(42)` |

**Important concepts**

* `np.array(img)`: converts an image into a NumPy array.
* A grayscale image of size `32 × 32` typically becomes an array with shape `(32, 32)`.
* Pixel values are commonly in the range `0–255`.
* Dividing by `255.0` scales pixel values to `0–1`.
* `np.stack(list_of_arrays)`: combines arrays along a new axis.
* `np.asarray()` may avoid copying data when possible; `np.array()` normally creates a new array.

**Why use NumPy if PyTorch is already installed?**

Pillow represents an image as an image object. NumPy provides a convenient numeric-array representation for preprocessing. The array can then be converted into a PyTorch tensor.

### 2.3 PyTorch – Deep learning framework

**Purpose:** Define the CNN, train it, save it, load it, and run predictions.

| Project task | File | Main PyTorch APIs |
| ------------ | ---- | ----------------- |
| Define CNN layers | `model/train_model.py` | `torch.nn` |
| Convert arrays to tensors | `model/train_model.py` | `torch.tensor(...)` |
| Create dataset and batches | `model/train_model.py` | `TensorDataset`, `DataLoader` |
| Calculate prediction error | `model/train_model.py` | `nn.CrossEntropyLoss()` |
| Update model weights | `model/train_model.py` | `torch.optim.Adam(...)` |
| Save and load model data | Training and prediction | `torch.save(...)`, `torch.load(...)` |
| Run inference without gradients | `usecase/predict.py` | `torch.no_grad()` |
| Set inference behavior | `usecase/predict.py` | `model.eval()` |
| Convert logits to probabilities | `usecase/predict.py` | `torch.nn.functional.softmax(...)` |
| Get highest-scoring predictions | `usecase/predict.py` | `torch.topk(...)` |
| Select GPU or CPU | Training and prediction | `torch.cuda.is_available()` |

**Key PyTorch terms**

* **Tensor:** A multi-dimensional numeric data structure used by PyTorch.
* **CNN:** A neural network commonly used to learn visual patterns from images.
* **Convolution:** Applies learnable filters to detect patterns such as edges and strokes.
* **Batch normalization:** Normalizes layer activations during training.
* **ReLU:** Adds non-linearity by replacing negative values with zero.
* **Max pooling:** Reduces spatial dimensions while retaining strong activations.
* **Dropout:** Randomly disables some units during training to help reduce overfitting.
* **Loss function:** Measures how far predictions are from the correct labels.
* **Optimizer:** Updates model parameters to reduce the loss.
* **Epoch:** One complete pass through the training dataset.
* **Batch size:** Number of samples processed in one training step.

**Model architecture in this project**

The documented model is a three-block CNN:

```text
Input: 1 × 32 × 32
    |
Conv2d (1 -> 32)
BatchNorm2d
ReLU
MaxPool2d
    |
Conv2d (32 -> 64)
BatchNorm2d
ReLU
MaxPool2d
    |
Conv2d (64 -> 128)
BatchNorm2d
ReLU
MaxPool2d
    |
Flatten
Linear (2048 -> 256)
ReLU
Dropout (0.3)
Linear (256 -> 36)
    |
36 class scores (A-Z and 0-9)
```

**Training concepts**

* `nn.CrossEntropyLoss()` is used for multi-class, single-label classification. It expects raw logits, so do not apply softmax before passing model outputs to this loss.
* `torch.optim.Adam(model.parameters(), lr=0.001)` updates model weights using Adam.
* `DataLoader(dataset, batch_size=64, shuffle=True)` provides mini-batches and shuffles the training data.
* `model.train()` enables training behavior.
* `model.eval()` switches layers such as Dropout and BatchNorm to evaluation behavior.
* `torch.no_grad()` disables gradient tracking during inference, reducing memory use.
* `torch.cuda.is_available()` checks whether CUDA is available.

**Typical training step**

```python
optimizer.zero_grad()
logits = model(images)
loss = criterion(logits, labels)
loss.backward()
optimizer.step()
```

### 2.4 Python standard library – Supporting tasks

These modules are included with Python; they do not need separate installation.

| Module | Purpose | Project use |
| ------ | ------- | ----------- |
| `random` | Random choices and reproducible randomness | Font selection, position jitter, augmentation |
| `pathlib` | Work with file and folder paths | Create folders, find image files, check paths |
| `json` | Read and write structured data | Store training results/history |
| `argparse` | Parse command-line arguments | Accept image path and options such as `--topk` |
| `sys` | Interact with Python runtime and import paths | Add the model directory to `sys.path` |

Examples:

```python
from pathlib import Path

output_dir = Path("dataset/train")
output_dir.mkdir(parents=True, exist_ok=True)

images = list(output_dir.glob("*.png"))
```

```python
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("image_path")
parser.add_argument("--topk", type=int, default=3)
args = parser.parse_args()
```

## 3\. TensorFlow vs PyTorch

Both TensorFlow and PyTorch are deep learning frameworks. Both can build and train CNNs for character recognition. **This project uses PyTorch; TensorFlow is an alternative, not an additional library used by this project.**

### 3.1 Main difference

| Area | PyTorch | TensorFlow with Keras |
| ---- | ------- | --------------------- |
| Typical style | Explicit, Python-oriented model and training code | High-level Keras model APIs |
| Simple training | Usually write the training loop | Often use `model.fit()` |
| Custom training | Direct control over each step | Custom loops with `tf.GradientTape` or custom training steps |
| Debugging | Eager execution feels like regular Python | TensorFlow 2 also supports eager execution |
| Device use | Commonly select and move tensors with `.to(device)` | Device placement is often handled automatically |
| Deployment options | PyTorch deployment tools and ONNX | TensorFlow Lite, TensorFlow Serving, TensorFlow.js |
| Common layer names | `nn.Conv2d` | `layers.Conv2D` |

### 3.2 Equivalent CNN training examples

**PyTorch**

```python
model = CharacterCNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for images, labels in loader:
    optimizer.zero_grad()
    logits = model(images)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()
```

**TensorFlow / Keras**

```python
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(36, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(x_train, y_train, epochs=15, batch_size=64)
```

These are illustrative equivalents, not identical architectures or a reproduction of the full project model.

### 3.3 Common API mapping

| Task | PyTorch | TensorFlow / Keras |
| ---- | ------- | ------------------ |
| Convolution | `nn.Conv2d` | `layers.Conv2D` |
| Batch normalization | `nn.BatchNorm2d` | `layers.BatchNormalization` |
| Activation | `nn.ReLU` | `layers.ReLU` or activation argument |
| Max pooling | `nn.MaxPool2d` | `layers.MaxPool2D` |
| Dropout | `nn.Dropout(0.3)` | `layers.Dropout(0.3)` |
| Cross-entropy loss | `nn.CrossEntropyLoss()` | `SparseCategoricalCrossentropy` or `CategoricalCrossentropy` |
| Adam optimizer | `torch.optim.Adam(...)` | `tf.keras.optimizers.Adam(...)` |
| Data batching | `DataLoader` | `tf.data.Dataset` |
| Automatic differentiation | `loss.backward()` | `tf.GradientTape` |
| Training | Custom loop | `model.fit()` or custom loop |
| Save/load | `torch.save` / `torch.load` | `model.save` / `load_model` |

### 3.4 Why PyTorch was used in this project

A suitable interview answer:

> I used PyTorch because I wanted direct control over the CNN training process. Its training loop makes the forward pass, loss calculation, backpropagation, and optimizer update explicit. It also allowed me to reuse the model class in the prediction script and save the model parameters with the class labels and image settings. TensorFlow/Keras could also solve this problem, and its `model.fit()` API can make a basic training workflow shorter.

Avoid saying that TensorFlow is bad or outdated, or that PyTorch is always faster. Both are capable frameworks; the better choice depends on the project and deployment requirements.

### 3.5 Other related tools

| Library / format | What it is used for | Relation to this project |
| ---------------- | ------------------- | ------------------------ |
| Keras | High-level deep learning API | Can build and train a similar CNN |
| JAX | Numerical computing and automatic differentiation | Another framework for machine learning research and accelerated computation |
| scikit-learn | Classical machine learning algorithms and utilities | Useful for algorithms such as SVM, Random Forest, and k-NN |
| ONNX | Model exchange format | Can help move a model between supported frameworks and runtimes |
| OpenCV | Image processing, video, and computer vision | Useful for more advanced image processing; not required for this still-image pipeline |
| torchvision | PyTorch vision datasets, transforms, and pretrained models | Can provide image utilities and pretrained model architectures |
| timm | Collection of image models and pretrained weights | Useful when experimenting with pretrained vision models |

## 4\. Interview questions and answers

Answers are written in a concise first-person style where appropriate. Adjust them to match what you actually implemented.

### 4.1 Pillow (PIL)

**Q1. Which library did you use to read and write image files?**

I used Pillow. `Image.open(path)` reads an image, and `img.save(path)` saves it.

**Q2. How did you load images before passing them to the model?**

I opened each image with Pillow, converted it to grayscale using `.convert("L")`, resized it to `32 × 32`, and converted it to a NumPy array.

**Q3. Why did you convert images to grayscale?**

The model expects one input channel. Grayscale removes unnecessary color information and makes the input simpler.

**Q4. How did you generate training images?**

I used `Image.new()` to create a canvas, `ImageDraw.Draw().text()` to draw a character, and `ImageFont.truetype()` to load fonts. I also applied transformations such as rotation and blur before resizing and saving the image.

**Q5. What is the difference between `resize()` and `thumbnail()`?**

`resize()` returns the requested dimensions and may change the aspect ratio. `thumbnail()` preserves the aspect ratio and only shrinks the image.

**Q6. Why did you draw at a larger size and then downscale?**

Downscaling a larger rendered character with LANCZOS can produce smoother edges and reduce harsh pixel artifacts.

**Q7. How do you handle transparent PNG images?**

I convert the image to RGBA, composite it onto a white background using `Image.alpha_composite()`, and then convert it to grayscale.

**Q8. What is the difference between NEAREST, BICUBIC, and LANCZOS?**

They are image resampling filters. NEAREST is fast but can look blocky; BICUBIC gives smoother results; LANCZOS is useful for high-quality downscaling.

**Q9. What does `ImageFilter.GaussianBlur()` do?**

It applies a Gaussian blur to soften image details. In a training dataset, blur augmentation can help the model handle slightly unclear characters.

**Q10. How did you draw a character at a variable position?**

I created a drawing object with `ImageDraw.Draw(img)` and used `.text((x, y), character, font=font, fill=0)`. Varying `x` and `y` adds position variation to the training samples.

### 4.2 NumPy

**Q11. Why did you use NumPy when PyTorch was already available?**

Pillow returns image objects. NumPy converts those images into numeric arrays, which can then be converted into PyTorch tensors.

**Q12. What does `np.array(img)` return?**

For a grayscale image of size `32 × 32`, it returns a two-dimensional array with shape `(32, 32)`. Its pixel data is commonly `uint8` before normalization.

**Q13. Why divide pixel values by 255?**

Image pixels normally range from 0 to 255. Dividing by 255 scales them to the range 0 to 1, which is a common neural-network input normalization step.

**Q14. What input shape does the CNN expect?**

The batched input shape is `(batch_size, 1, 32, 32)`: batch, channel, height, and width. The single channel represents grayscale.

**Q15. How did you make random operations reproducible?**

I set random seeds for the random-number generators used by the project, such as Python's `random`, NumPy, and PyTorch. This helps make repeated runs more consistent.

**Q16. What does `np.stack()` do?**

It combines a sequence of arrays along a new axis. For example, it can combine individual image arrays into one dataset array.

### 4.3 PyTorch and CNN

**Q17. Which library did you use to build the neural network?**

I used PyTorch. I used `torch.nn` for layers, `torch.optim` for optimization, and `torch.utils.data` for datasets and batching.

**Q18. Can you explain your model architecture?**

It is a three-block CNN. Each block uses convolution, batch normalization, ReLU, and max pooling. The features are flattened and passed through fully connected layers, with dropout before the final 36-class output layer.

**Q19. Why did you use BatchNorm2d?**

Batch normalization normalizes activations during training. It can make training more stable and help the model converge.

**Q20. Why did you use ReLU?**

ReLU is simple and computationally efficient. It introduces non-linearity and helps avoid the saturation behavior associated with sigmoid and tanh in many situations.

**Q21. Why did you use MaxPool2d?**

Max pooling reduces the spatial size of feature maps while retaining strong activations, helping the network focus on important visual features.

**Q22. Why did you use Dropout?**

Dropout randomly disables some units during training. This helps reduce overfitting by discouraging the network from relying too heavily on particular units.

**Q23. Which loss function did you use, and why?**

I used `nn.CrossEntropyLoss()` because this is a single-label, multi-class classification problem. It expects raw logits, so I do not apply softmax before calculating the training loss.

**Q24. Which optimizer did you use?**

I used Adam with a learning rate of `0.001`. Adam adapts parameter updates using estimates of gradients and has a commonly used default learning rate of 0.001.

**Q25. What is the difference between an epoch and a batch size?**

An epoch is one complete pass through the training dataset. Batch size is the number of samples processed before a training update. With 7,200 training images and a batch size of 64, there are about 113 batches per epoch.

**Q26. How did you use DataLoader?**

I wrapped the tensors in `TensorDataset` and passed the dataset to `DataLoader` with a batch size and `shuffle=True`. It provides mini-batches to the training loop.

**Q27. Why did you set `shuffle=True`?**

Shuffling changes the sample order between epochs. This reduces dependence on the original ordering of the dataset.

**Q28. What is the difference between `torch.no_grad()` and `model.eval()`?**

`torch.no_grad()` disables gradient tracking. `model.eval()` switches the model to evaluation behavior, including disabling Dropout and using BatchNorm's running statistics. They serve different purposes and are commonly used together during inference.

**Q29. How did you reduce overfitting and select the best model?**

The documented approach uses dropout and saves a checkpoint when validation accuracy improves. The best validation checkpoint is then used for final evaluation.

**Q30. What did you save in the `.pth` file?**

The checkpoint contains the model's `state_dict` and supporting metadata such as the class list, image size, and validation accuracy. Keeping the class order with the model helps the prediction script map output indices to the correct labels.

**Q31. What is the difference between `state_dict()` and saving the entire model?**

A `state_dict` stores the model's parameters and buffers in a dictionary. It is generally more flexible than serializing the complete model object, which can depend on the original Python class and code structure.

**Q32. Why use softmax and top-k during prediction?**

The final layer returns logits. Softmax converts them into scores that sum to 1, which can be interpreted as class probabilities. `torch.topk()` returns the highest-scoring classes.

**Q33. Why did you use `sys.path.insert()` in the prediction script?**

The prediction script and model definition are in different folders. Adding the model folder to the Python import path lets the prediction script import the existing model class rather than duplicating it.

**Q34. Did you use a GPU?**

The project checks `torch.cuda.is_available()` and selects CUDA when available, otherwise CPU. The documented environment used a CPU-only PyTorch build, so training ran on the CPU.

**Q35. What does `torch.cuda.is_available()` do?**

It checks whether a CUDA-capable GPU is available to PyTorch. The model and tensors must be placed on a compatible device for operations to work.

### 4.4 Python standard library

**Q36. Why did you use both `random` and `np.random`?**

They are separate random-number generators. Python's `random` module handles Python-level random choices, while NumPy's generator handles NumPy operations. Seeds must be set for the generators actually used.

**Q37. Why use `pathlib` instead of `os.path`?**

`pathlib` provides a convenient object-oriented way to build paths and work with files and folders. For example, `Path("a") / "b"` and `.mkdir(parents=True, exist_ok=True)` are easy to read.

**Q38. Why did you use JSON?**

JSON stores structured data in a readable, machine-compatible format. It is useful for saving training history and evaluation results.

**Q39. Why did you use argparse?**

`argparse` handles command-line arguments without an extra dependency. It can provide options such as an input image path, `--topk`, and automatic help text.

**Q40. Why use `sys.path.insert()` instead of packaging the model?**

For a small project, adding the model directory to the import path is a simple way to reuse the model class. For a larger application, packaging the shared code would usually be a cleaner long-term approach.

**Q41. Why use a requirements file?**

A requirements file records project dependencies and versions so another developer can recreate the environment more reliably. For a real project, I would maintain one rather than relying only on version notes in the README.

## 5\. Use cases and limitations

### 5.1 Current use cases

| Use case | What the project does | Important condition |
| -------- | --------------------- | ------------------- |
| Single-character recognition | Predicts one uppercase letter or digit from an image | Image should contain one main character |
| Top-K prediction | Returns the most likely classes | Useful when the top prediction is uncertain |
| Synthetic dataset creation | Generates labeled character images with different fonts and variations | Generated labels are known automatically |
| Image preprocessing | Converts images to grayscale and a consistent size | Training and prediction preprocessing should match |
| Demo and test images | Creates sample images to test predictions | Tests should include varied image conditions |

### 5.2 Current scope and limitations

| Limitation | Why it matters | Possible improvement |
| ---------- | -------------- | -------------------- |
| Uppercase letters and digits only | The model has 36 classes: A–Z and 0–9 | Add lowercase or other symbols and retrain |
| One character per image | It does not read a complete word or sentence | Detect/crop individual characters or use a sequence-recognition model |
| Synthetic training data | Generated fonts may not represent every real-world image | Add diverse real, correctly labeled samples |
| Fixed input dimensions | Images must be preprocessed to the expected size | Improve cropping, alignment, and normalization |
| Similar-looking characters | Some characters can be visually ambiguous | Add more examples and evaluate per-class errors |
| CPU-only environment in the documented run | Training can take longer than on a supported GPU | Use a compatible CUDA-enabled environment if available |

**If the image contains multiple characters:** this model is not a full OCR system. A multi-character solution would need a character detection/segmentation stage or a sequence-recognition architecture such as CRNN with CTC.

**If lowercase letters appear:** the current model has no separate lowercase classes. It may predict a visually similar existing class, but it does not truly recognize lowercase as a separate category.

### 5.3 Ways to improve the model

* Add more correctly labeled images for every class.
* Include a wider variety of fonts, sizes, backgrounds, and image quality.
* Apply realistic augmentation such as small rotations, shifts, blur, and noise.
* Inspect a confusion matrix to identify frequently confused characters.
* Tune the model architecture and learning rate based on validation results.
* Test on real images that were not used during training.
* Keep training and inference preprocessing identical.

## 6\. Project results and testing

The supplied project notes report these results:

| Metric | Reported result |
| ------ | --------------: |
| Test images | 1,800 |
| Correct test predictions | 1,716 |
| Test accuracy | 95.33% |
| Best validation accuracy | 96.17% |
| Separate image test suite | 9 cases |

The test accuracy is calculated as:

```text
1716 / 1800 × 100 = 95.33%
```

The notes also describe a test script at `usecase/test_model.py` that returns an exit status of 0 or 1 for automated testing.

> Verify these figures against the latest training output before using them in an interview or public project description.

## 7\. Common project walkthrough questions

**Q. Can you explain the complete project flow?**

I first generate labeled character images using Pillow. Then I load and preprocess them, convert them into NumPy arrays, and turn those arrays into PyTorch tensors. I train a CNN using batches from a DataLoader. After validation, I save the best model checkpoint. For prediction, I preprocess a new image in the same way, load the checkpoint, and return the highest-scoring character classes.

**Q. How does the model learn to recognize a character?**

During training, convolutional filters learn visual patterns such as edges, curves, and strokes. The model combines these features to distinguish between character classes. The loss function measures prediction error, and backpropagation with the optimizer updates the model's weights.

**Q. How do you know the model works?**

I evaluate it on a held-out test set that is separate from training. The supplied results report 95.33% test accuracy on 1,800 images. I also use a separate image test suite. I would confirm the latest results before quoting them.

**Q. Why use 32 × 32 input images?**

A smaller input reduces computation and can be sufficient for a single centered character. The input size must still preserve enough detail for the classes to be distinguished.

**Q. Why choose PyTorch instead of TensorFlow?**

Both frameworks can solve this task. I chose PyTorch because its explicit training loop helped me understand and control each training step. TensorFlow/Keras would also be a valid choice, especially if its APIs or deployment ecosystem better matched the target application.

## 8\. Quick file map

| File | Responsibility |
| ---- | -------------- |
| `dataset/create_dataset.py` | Generates labeled character images |
| `model/train_model.py` | Defines, trains, validates, and saves the CNN |
| `usecase/predict.py` | Loads an image and predicts its character |
| `usecase/make_test_images.py` | Creates test images |
| `usecase/make_demo_images.py` | Creates demonstration images |
| `usecase/test_model.py` | Runs the image-based test suite |
| `character_model.pth` | Saved model checkpoint (location depends on project configuration) |
| `training_results.txt` | Training and evaluation results (format as documented in the project notes) |

## 9\. One\-page interview cheat sheet

| If asked about… | Answer |
| --------------- | ------ |
| Reading, drawing, resizing images | Pillow |
| Converting images to numeric arrays | NumPy |
| Normalizing pixel values | NumPy: divide by `255.0` |
| Building a CNN | PyTorch `torch.nn` |
| Convolution layer | `nn.Conv2d` |
| Normalization layer | `nn.BatchNorm2d` |
| Activation | `nn.ReLU` |
| Downsampling feature maps | `nn.MaxPool2d` |
| Reducing overfitting | `nn.Dropout` |
| Multi-class classification loss | `nn.CrossEntropyLoss()` |
| Updating model weights | `torch.optim.Adam` |
| Loading data in batches | `TensorDataset` and `DataLoader` |
| Inference without gradients | `torch.no_grad()` |
| Evaluation behavior | `model.eval()` |
| Highest-scoring classes | `torch.topk()` |
| File and folder paths | `pathlib` |
| Command-line options | `argparse` |
| Structured training results | `json` |
| Python-level random choices | `random` |
| TensorFlow alternative | TensorFlow with Keras |

### The short answer to remember

> Pillow handles images, NumPy converts image data into arrays, and PyTorch builds and trains the CNN and runs predictions. Python's standard library supports paths, randomness, JSON results, command-line arguments, and imports. TensorFlow/Keras is an alternative deep learning framework; this project uses PyTorch.