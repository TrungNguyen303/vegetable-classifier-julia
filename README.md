# 🥦 Vegetable Image Classification with a Mini-ResNet (Julia + Flux.jl)

![Julia](https://img.shields.io/badge/Julia-1.11-9558B2?logo=julia&logoColor=white)
![Flux.jl](https://img.shields.io/badge/Flux.jl-deep%20learning-6C4C9E)
![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&logoColor=white)
![Test accuracy](https://img.shields.io/badge/test%20accuracy-88.6%25-2E7D32)

A compact **residual CNN built from scratch** in Julia with Flux.jl that recognizes
**15 kinds of vegetables** from photos. It uses no pretrained weights and no model zoo:
every layer, the training loop, the augmentation and the evaluation are written by hand.

Deep Learning course final project by **Trung Nguyen Van** and **Minh Hoang Nguyen**.

📓 **[Open the notebook](vegetable_classifier.ipynb)**

## Results

| Metric | Value |
|---|---:|
| **Test accuracy** (1,441 held-out images) | **88.62%** |
| Test loss | 0.362 |
| Best validation loss | 0.471 (epoch 43, selected checkpoint) |
| Best validation accuracy | 87.0% (epoch 48) |
| Trainable parameters | 679,759 |

<p align="center">
  <img src="images/learning_curves.png" alt="Training and validation loss and accuracy over 50 epochs, with the learning-rate drop after epoch 30 and the best checkpoint at epoch 43" width="900">
</p>

Training is noisy at a learning rate of 1e-3. Dividing it by 10 after epoch 30 stabilizes both
curves straight away and lifts validation accuracy from about 75% to about 85%. The checkpoint with
the lowest validation loss (epoch 43) is the one evaluated on the test set, and only once.

> **Note on the run shown:** this run trained on a stratified **1,000-image subset** of the
> training set (validated on 200 images) to keep development fast. Test accuracy was measured on
> the **full** 1,441-image test set. Training on all 7,110 images (`USE_SUBSET = false`) should
> do better.

## Dataset

15 classes in the standard `train/ valid/ test/<class>/*.jpg` folder layout:

> Bean · Bitter Gourd · Bottle Gourd · Brinjal · Broccoli · Cabbage · Capsicum · Carrot ·
> Cauliflower · Cucumber · Papaya · Potato · Pumpkin · Radish · Tomato

| Split | Images |
|---|---:|
| Train | 7,110 |
| Validation | 1,441 |
| Test | 1,441 |

The images aren't included in this repo. Put your copy in `data/` (or change `DATA_DIR`).

## Model: Mini-ResNet

```
Input 128×128×3
 └─ Conv 3×3, 32 → BatchNorm → ReLU                        (stem)
 └─ ResidualBlock  32 →  32
 └─ ResidualBlock  32 →  64, stride 2                      (downsample)
 └─ ResidualBlock  64 →  64
 └─ ResidualBlock  64 → 128, stride 2                      (downsample)
 └─ ResidualBlock 128 → 128
 └─ Global average pooling → Dropout 0.2 → Dense 128 → 15
```

Each **ResidualBlock** runs Conv 3×3 → BN → ReLU → Conv 3×3 → BN, adds a skip connection
(identity, or a 1×1 conv + BN when the shape changes), then applies ReLU. A plain
Conv-BN-ReLU-MaxPool **baseline CNN** is also included for comparison
(`build_baseline_cnn`).

## Training setup

| | |
|---|---|
| Input | 128 × 128 RGB, normalized with mean and std computed **only on training images** (no leakage) |
| Augmentation (train only) | Random horizontal flip, random crop with 12 px padding |
| Loss | Cross-entropy over logits |
| Optimizer | Adam + weight decay 1e-4 (AdamW style) |
| Schedule | LR 1e-3 for epochs 1 to 30, then 1e-4 for fine-tuning |
| Batch size / epochs | 64 / up to 50, early stopping with patience 10 |
| Model selection | Lowest validation loss; the test set is used once at the end |
| Hardware | NVIDIA RTX 4080 Laptop GPU (CUDA), falls back to CPU automatically |

The data loader fills **preallocated batch buffers** in place, so images stream from disk without
reallocating memory every batch.

## Outputs

Running the notebook writes:

| File | Contents |
|---|---|
| `results/class_counts.csv` | Images per class in each split |
| `results/training_history.csv` | Loss and accuracy per epoch ([included](results/training_history.csv)) |
| `results/confusion_matrix.csv` | Test-set confusion matrix |
| `results/per_class_accuracy.csv` | Accuracy and support per class |
| `results/misclassified.csv` | Every wrong test prediction, with its file path |
| `models/best_model.bson` | Best checkpoint with its normalization stats and class names |

## Run it

```julia
using Pkg
Pkg.add(["Flux", "Optimisers", "BSON", "Glob", "FileIO", "Images", "ImageTransformations", "CUDA"])
```

Then open `vegetable_classifier.ipynb` (Jupyter with IJulia, or VS Code), set `DATA_DIR` and
run all cells. Set `USE_SUBSET = true` for a quick check of the pipeline on 1,000 images.

## Ideas for improvement

- Train on the full training set instead of the debug subset.
- Add stronger augmentation: color jitter, random erasing, small rotations.
- Run a small search over learning rate, weight decay and dropout.
- Use a cosine or one-cycle learning-rate schedule instead of a single step.
