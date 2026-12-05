# Computer Vision

Local image classification for small labeled image collections. This starter module extracts shape and color features with NumPy and Pillow, then trains a scikit-learn linear SVM. It does not download pretrained weights or send images to a service.

## Dataset layout

Put images in one folder per label. Supported formats are BMP, JPEG, PNG, TIFF, and WebP.

```text
data/images/
├── cats/
│   ├── cat_01.jpg
│   └── cat_02.jpg
└── dogs/
    ├── dog_01.jpg
    └── dog_02.jpg
```

## Install and train

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
python -m cv_engine train --data data/images --output models/image_classifier.joblib
```

Training reports accuracy, balanced accuracy, and macro F1 on a held-out split. Features are extracted from EXIF-corrected RGB images resized to 64×64 pixels. The classifier combines cell-based gradient histograms with per-channel color histograms.

## Predict

```powershell
python -m cv_engine predict --model models/image_classifier.joblib --images data/new/cat.jpg data/new/dog.jpg
```

From Python, use `cv_engine.extract_features` for image features, `cv_engine.train_model` to fit from a class-folder dataset, and `cv_engine.predict` with a loaded model artifact.

## Tests

```powershell
python -m pytest
```

Tests use generated local images and cover feature shape, training, artifact persistence, and predictions.
