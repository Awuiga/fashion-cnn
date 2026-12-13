# Fashion CNN

[Русский](README.md) · **English**

A small convolutional classifier for 28 × 28 grayscale Fashion-MNIST images. This PyTorch project covers loading data with torchvision, training on CPU or CUDA, saving weights, prediction, and evaluation.

## Data

Fashion-MNIST contains 60,000 training and 10,000 test images. The project splits the training set into **48,000 train and 12,000 validation** images using `random_split` with seed 42. The official test set is evaluated separately. `ToTensor()` produces `[1, 28, 28]` input with pixels in [0, 1]. The code applies no extra normalization or augmentation. torchvision downloads the data into `data/` on the first run. [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) · [Dataset license](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE)

| ID | Class |
|---:|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## Architecture

```text
1 × 28 × 28
→ Conv2d(1, 16, kernel_size=3, padding=1) → ReLU → MaxPool2d(2)
→ Conv2d(16, 32, kernel_size=3, padding=1) → ReLU → MaxPool2d(2)
→ 32 × 7 × 7 → Flatten → Linear(1568, 128) → ReLU → Linear(128, 10)
```

There are **206,922 trainable parameters**. The class prediction is the argmax of the logits. The original training configuration uses 5 epochs, batch size 64, AdamW with learning rate 0.001, and cross-entropy loss.

## Additional evaluation by Codex

My training script computes validation metrics after five epochs. My prediction script classifies a single image. On 16 November 2026, Codex evaluated my saved checkpoint on the complete validation and test sets without retraining. The reports record that separate evaluation.

| Split | Images | Accuracy | Cross-entropy per image |
|---|---:|---:|---:|
| Validation | 12,000 | **90.44%** | 0.2642 |
| Official test | 10,000 | **89.70%** | 0.2826 |

![Confusion matrix for the official test set](reports/confusion_matrix.png)

Validation was reconstructed with split seed 42. The saved checkpoint contains weights and class names. Metrics, environment versions, and the checkpoint hash are available in the report. [Metrics](reports/metrics.json)

## Run on Windows

Verified with Python 3.13.2, PyTorch 2.10.0+cu126, and torchvision 0.25.0+cu126. Use a compatible torch and torchvision pair for your platform. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```powershell
git clone https://github.com/Awuiga/fashion-cnn.git
cd fashion-cnn
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"

python train.py
python predict.py
```

- `train.py` saves the final weights and class names in `fashion_cnn.pt`. It prints training loss and computes validation metrics.
- `predict.py` loads the checkpoint on CPU and classifies the first test image.

The first run needs internet access to obtain Fashion-MNIST. Training creates or overwrites the local checkpoint. The split seed is fixed, while initialization and batch order vary. The project has no early stopping or best-epoch selection. Evaluation averages loss per image, while the training script averages batch losses. Evaluation covers Fashion-MNIST images. The scripts do not accept arbitrary photos. The original training curve is unavailable. [Verification](VERIFICATION.md)
