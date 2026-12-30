# Skin Cancer Classification Using Deep Learning

Comparison of convolutional neural network (CNN) architectures for classifying
dermatoscopic images from the HAM10000 dataset into seven diagnostic categories.

The comparison will consider classification performance, generalization
capability and computational efficiency.

> This project is intended for research and educational purposes. It is not a
> clinically validated diagnostic system.

## Status

The data preparation stage is complete, and the training and evaluation code for the
baseline is ready. A first local run of the baseline reached a validation macro-F1 of
0.293; the full run is next, on Kaggle. The steps are in [Models.md](Models.md).

- [x] Exploratory analysis of the dataset
- [x] Train / validation / test split by lesion, without leakage between sets
- [x] Splits saved as CSV for reproducible experiments
- [x] Image pipeline with per-architecture preprocessing and reproducible augmentation
- [x] Search for exact duplicate images
- [x] Search for near-duplicate images across different lesions, with manual review
- [x] Splits corrected so that confirmed duplicates do not cross sets
- [ ] Training of the baseline CNN (trained from scratch)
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
| `nv` | Melanocytic nevi | 4,699 | 1,004 | 1,002 | 6,705 |
| `vasc` | Vascular lesions | 94 | 23 | 25 | 142 |
| | **Images** | **7,018** | **1,506** | **1,491** | **10,015** |
| | **Lesions (`lesion_id`)** | **5,228** | **1,120** | **1,122** | **7,470** |
| | **Lesion groups** | **5,224** | **1,118** | **1,121** | **7,463** |

A lesion group is a lesion, or several `lesion_id`s confirmed as the same lesion
(see near duplicates below). The split unit is the group.

### Findings

- **Class imbalance:** `nv` accounts for 67% of the images and `df` for about 1%,
  so accuracy alone will not be enough to compare the models.
- **Missing values:** only `age` has them (57 records, 0.57%).
- **Exact duplicates:** two pairs of identical images. Each pair belongs to the
  same lesion and the same set, so there is no leakage:
  `ISIC_0024366` / `ISIC_0029861` (train) and
  `ISIC_0024777` / `ISIC_0029938` (validation).
- **Near duplicates:** splitting by `lesion_id` does not rule out the same lesion
  registered under different `lesion_id`s. The search compares EfficientNetB0
  embeddings (ImageNet, central 80% crop, mean-centered) by cosine similarity. With
  a threshold of 0.9 it returned 115 pairs from different lesions, all reviewed by
  eye: **7 are the same lesion** (all with the same diagnosis), and **2 crossed
  sets**:
  `ISIC_0033374` (train) / `ISIC_0033417` (validation) and
  `ISIC_0024879` (train) / `ISIC_0030906` (test).
  They were fixed by moving `ISIC_0033417` to train and `ISIC_0024879` to test, so
  no image left the test set. The 7 pairs are saved as lesion groups in
  `review/lesion_groups.csv`, and the leakage checks also work by group.
- **Limit of the review:** pairs below 0.9 were not reviewed. Between 0.85 and 0.9
  there are 32 pairs from different lesions that cross sets and share all the
  metadata (diagnosis, `dx_type`, age, sex and location).

## Project structure

| File | Purpose |
|---|---|
| `Models.md` | Work plan and progress for training and comparing the models |
| `SkinCancer.ipynb` | Exploratory analysis and experiments |
| `SkinCancerDataset.py` | Loads and validates the metadata, creates the stratified 70/15/15 split by lesion group, and searches for exact and near duplicates |
| `SplitStorage.py` | Saves, loads and corrects the splits, checking them against the metadata |
| `ImagePipeline.py` | Builds the `tf.data` datasets: loading, augmentation and preprocessing |
| `ModelBuilder.py` | Builds and compiles the models (for now, the baseline CNN) |
| `Metrics.py` | Macro-F1 and balanced accuracy computed over the whole epoch |
| `Trainer.py` | Class weights, training, early stopping, best checkpoint and history |
| `Evaluator.py` | Classification metrics, confusion matrix and predictions of each image for one set |
| `splits/` | `image_id` and `lesion_id` of each set |
| `review/near_duplicates.csv` | Decision (`same`, `different`, `unsure`) for each reviewed pair |
| `review/lesion_groups.csv` | `lesion_id`s confirmed as the same lesion, with their `group_id` |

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
    ],
    lesion_groups_path="./review/lesion_groups.csv"
)

# Use the saved splits instead of creating new ones
train_df, validation_df, test_df = SplitStorage("./splits").load(dataset)

# baseline, resnet50, densenet121, efficientnetb0 or mobilenetv3
pipeline = ImagePipeline(architecture="resnet50", batch_size=32)
train_ds, validation_ds, test_ds = pipeline.create_datasets(
    train_df, validation_df, test_df
)
```

Augmentation (flips, rotation and zoom) is applied only to the training set. With the
same seed, it produces the same images in every run.

### Training the baseline

The baseline is a small CNN (four convolutional blocks, 390,215 parameters) trained
from scratch. It is the reference point that shows what transfer learning adds.

```python
from ModelBuilder import ModelBuilder
from Trainer import Trainer

pipeline = ImagePipeline(architecture="baseline", batch_size=32)
train_ds, validation_ds, test_ds = pipeline.create_datasets(
    train_df, validation_df, test_df
)

builder = ModelBuilder(seed=42)
model = builder.compile_model(builder.build_baseline_cnn())

trainer = Trainer(
    model, train_ds, validation_ds,
    output_dir="./experiments/baseline_seed42",
    class_weight=Trainer.compute_class_weight(train_df)
)
history = trainer.training()
```

`best.keras` (best validation macro-F1) and `history.csv` are saved in `output_dir`.
An existing checkpoint is not replaced unless `overwrite=True`. To load a checkpoint
in a new session, import `Metrics` first.

### Evaluation

```python
from Evaluator import Evaluator

evaluator = Evaluator.from_experiment("./experiments/baseline_seed42")
metrics = evaluator.evaluate(validation_df, validation_ds, split="validation")

print(metrics["macro_f1"], metrics["mel_sensitivity"])
print(evaluator.per_class_table(metrics))
evaluator.plot_confusion_matrix(metrics)
```

It saves `metrics_<split>.json` and `predictions_<split>.csv` in the experiment folder.
The test set must only be evaluated once, at the end, when all decisions are frozen.

### Near-duplicate search

```python
pairs = dataset.find_near_duplicates(
    cache_path="./data/processed/embeddings.npz"
)
dataset.plot_pairs(pairs[~pairs["same_lesion"]], n=20)
```

The embeddings take about 8 minutes on CPU the first time; the cache makes later
runs take seconds. The review loop is in `SkinCancer.ipynb`. After new confirmed
pairs, regenerate the groups with `SkinCancerDataset.build_lesion_groups` and, if
`SplitStorage.load` reports leakage, fix it with `SplitStorage.move`.

### Preprocessing

The baseline, EfficientNetB0 and MobileNetV3 receive pixels in the [0, 255] range because their
models include the preprocessing. Keep `include_preprocessing=True` in MobileNetV3.
