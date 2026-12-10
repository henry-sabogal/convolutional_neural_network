# Skin Cancer Classification Using Deep Learning

Comparison of convolutional neural network (CNN) architectures for classifying
dermatoscopic images from the HAM10000 dataset into seven diagnostic categories.

The comparison will consider classification performance, generalization
capability and computational efficiency.

> This project is intended for research and educational purposes. It is not a
> clinically validated diagnostic system.

## Status

The data preparation stage is complete. No model has been trained yet.

- [x] Exploratory analysis of the dataset
- [x] Train / validation / test split by lesion, without leakage between sets
- [x] Splits saved as CSV for reproducible experiments
- [x] Image pipeline with per-architecture preprocessing and reproducible augmentation
- [x] Search for exact duplicate images
- [ ] Search for near-duplicate images across different lesions
- [ ] Training of ResNet50, DenseNet121, EfficientNetB0 and MobileNetV3
- [ ] Evaluation and comparison of the models

## Dataset

[HAM10000](https://doi.org/10.7910/DVN/DBW86T) contains 10,015 images of 7,470
lesions. Some lesions have several images (up to 6).

| Class | Diagnosis | Train | Validation | Test | Total |
|---|---|---:|---:|---:|---:|
| `akiec` | Actinic keratoses | 231 | 51 | 45 | 327 |
| `bcc` | Basal cell carcinoma | 366 | 73 | 75 | 514 |
| `bkl` | Benign keratosis-like lesions | 761 | 174 | 164 | 1,099 |
| `df` | Dermatofibroma | 80 | 14 | 21 | 115 |
| `mel` | Melanoma | 787 | 167 | 159 | 1,113 |
| `nv` | Melanocytic nevi | 4,699 | 1,005 | 1,001 | 6,705 |
| `vasc` | Vascular lesions | 94 | 23 | 25 | 142 |
| | **Images** | **7,018** | **1,507** | **1,490** | **10,015** |
| | **Lesions** | **5,228** | **1,121** | **1,121** | **7,470** |

### Findings

- **Class imbalance:** `nv` accounts for 67% of the images and `df` for about 1%,
  so accuracy alone will not be enough to compare the models.
- **Missing values:** only `age` has them (57 records, 0.57%).
- **Exact duplicates:** two pairs of identical images. Each pair belongs to the
  same lesion and the same set, so there is no leakage:
  `ISIC_0024366` / `ISIC_0029861` (train) and
  `ISIC_0024777` / `ISIC_0029938` (validation).
- **Near duplicates:** not checked yet. Splitting by `lesion_id` does not rule out
  similar images registered under different lesions.

## Project structure

| File | Purpose |
|---|---|
| `SkinCancer.ipynb` | Exploratory analysis and experiments |
| `SkinCancerDataset.py` | Loads and validates the metadata, and creates the stratified 70/15/15 split by lesion |
| `SplitStorage.py` | Saves and loads the splits, checking them against the metadata |
| `ImagePipeline.py` | Builds the `tf.data` datasets: loading, augmentation and preprocessing |
| `splits/` | `image_id` and `lesion_id` of each set |

## Setup

Developed with Python 3.13, TensorFlow 2.21, pandas 3.1, NumPy 2.5,
scikit-learn 1.9, Matplotlib 3.11, seaborn 0.13 and Pillow 12.2.

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn pillow notebook
```

The images are not included in the repository. Download HAM10000 (for example, from
[Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)) and
place it in `data/`:

```
data/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/
└── HAM10000_images_part_2/
```

## Usage

```python
from SkinCancerDataset import SkinCancerDataset
from SplitStorage import SplitStorage
from ImagePipeline import ImagePipeline

dataset = SkinCancerDataset(
    metadata_path="./data/HAM10000_metadata.csv",
    image_dirs=[
        "./data/HAM10000_images_part_1",
        "./data/HAM10000_images_part_2"
    ]
)

# Use the saved splits instead of creating new ones
train_df, validation_df, test_df = SplitStorage("./splits").load(dataset)

# resnet50, densenet121, efficientnetb0 or mobilenetv3
pipeline = ImagePipeline(architecture="resnet50", batch_size=32)
train_ds, validation_ds, test_ds = pipeline.create_datasets(
    train_df, validation_df, test_df
)
```

Augmentation (flips, rotation and zoom) is applied only to the training set. With the
same seed, it produces the same images in every run.

EfficientNetB0 and MobileNetV3 receive pixels in the [0, 255] range because their Keras
models include the preprocessing. Keep `include_preprocessing=True` in MobileNetV3.
