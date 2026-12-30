# Model Work Plan

Working plan for training, evaluating and comparing the four CNN architectures
and a baseline CNN trained from scratch.
This file tracks progress step by step; final results and general project status
go in [README.md](README.md).

## Compute environments

| Architecture | Environment | Reason |
|---|---|---|
| Baseline CNN | Kaggle (GPU) | First run was local (about 6 min per epoch); the full run moves to Kaggle |
| MobileNetV3 | Local (CPU, 8 cores, 7 GB RAM) | Light enough for CPU fine-tuning |
| EfficientNetB0 | Local (CPU, 8 cores, 7 GB RAM) | Light enough for CPU fine-tuning |
| ResNet50 | Kaggle (GPU) | Too slow to fine-tune on CPU |
| DenseNet121 | Kaggle (GPU) | Too slow to fine-tune on CPU |

Consequences of using two environments:

- **The experimental design stays identical** in both: same splits, pipeline,
  image size, batch size, seeds, epochs budget, optimizer schedule, loss and
  callbacks. Only the hardware changes.
- **Training time is not comparable across environments.** It is reported per
  environment, not used to rank the models.
- **Efficiency is measured on one machine for all models:** parameters,
  size on disk, FLOPs and inference latency are measured locally on CPU, loading
  the Kaggle checkpoints.
- **Exact reproducibility differs:** CPU runs can be deterministic; GPU runs may
  keep some non-determinism. Several seeds make the comparison robust to it.
- Moving MobileNetV3 and EfficientNetB0 to Kaggle too would make training times
  comparable (see Open decisions).
- On Kaggle, pass only `HAM10000_images_part_1` and `HAM10000_images_part_2`
  (the dataset also has lowercase copies, which would trigger the duplicate-image
  check). `/kaggle/input` is read-only: write outputs to `/kaggle/working/` and
  save each model separately because sessions have a time limit.
- The code, `splits/` and `review/lesion_groups.csv` must be available on Kaggle
  (cloned from GitHub or uploaded as a private Kaggle dataset).
  `SplitStorage.load` must run without errors there, which confirms the splits
  are the same.

## Next session: baseline on Kaggle

The `models` branch is on GitHub and the repository is public, so Kaggle can clone it
without a token.

1. Rename the local `experiments/baseline_seed42` to `baseline_seed42_patience5`, so
   the new run does not overwrite the first one.
2. Create a Kaggle notebook with GPU and Internet on, and add the dataset
   `kmader/skin-cancer-mnist-ham10000`.
3. Run the setup cell. It must print `7018 1506 1491`:

   ```python
   !git clone -b models https://github.com/henry-sabogal/convolutional_neural_network.git /kaggle/working/repo
   %cd /kaggle/working/repo

   from pathlib import Path
   from SkinCancerDataset import SkinCancerDataset
   from SplitStorage import SplitStorage

   metadata_path = next(Path("/kaggle/input").rglob("HAM10000_metadata.csv"))
   data = metadata_path.parent

   dataset = SkinCancerDataset(
       metadata_path=metadata_path,
       image_dirs=[data / "HAM10000_images_part_1", data / "HAM10000_images_part_2"],
       lesion_groups_path="./review/lesion_groups.csv"
   )
   train_df, validation_df, test_df = SplitStorage("./splits").load(dataset)
   print(len(train_df), len(validation_df), len(test_df))
   ```

4. Run the training cell with `EPOCHS = 1` and write down the time per epoch:

   ```python
   from ImagePipeline import ImagePipeline
   from ModelBuilder import ModelBuilder
   from Trainer import Trainer

   EPOCHS = 1  # 30 for the real run
   OUTPUT_DIR = "/kaggle/working/experiments/" + ("baseline_seed42" if EPOCHS > 1 else "check")

   pipeline = ImagePipeline(architecture="baseline", batch_size=32)
   train_ds, validation_ds, test_ds = pipeline.create_datasets(
       train_df, validation_df, test_df
   )

   builder = ModelBuilder(seed=42)
   model = builder.compile_model(builder.build_baseline_cnn())

   trainer = Trainer(
       model, train_ds, validation_ds,
       output_dir=OUTPUT_DIR,
       epochs=EPOCHS,
       class_weight=Trainer.compute_class_weight(train_df)
   )
   history = trainer.training()
   ```

5. If the epoch is not clearly faster than the local 6 minutes, image loading is
   probably the bottleneck: add the RAM cache before training larger models.
6. Set `EPOCHS = 30` and use **Save Version → Save & Run All**, which runs on Kaggle's
   servers with the laptop off.
7. Download the results into `experiments/baseline_seed42` and run `Evaluator` on
   **validation** only. Review F1 per class, the confusion matrix and `mel`
   sensitivity. If the predictions lean towards the rare classes, try
   `compute_class_weight(train_df, smooth=True)`.

Not tested on Kaggle yet: these cells, and the TensorFlow/Keras version installed there.

## Common experimental design

| Aspect | Decision |
|---|---|
| Data | Saved splits, `ImagePipeline`, 224×224, same seed |
| Backbone | ImageNet weights, `include_top=False`; MobileNetV3 **Large** (pending confirmation) |
| Head | `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(7, softmax)` |
| Phase 1 | Frozen backbone, train the head; Adam, lr 1e-3, ~10 epochs |
| Phase 2 | Unfreeze the top of the backbone; lr 1e-5, `ReduceLROnPlateau`, `EarlyStopping` (patience 10), up to ~30 epochs |
| BatchNorm | Kept frozen (inference mode) during fine-tuning |
| Class imbalance | `class_weight` inversely proportional to frequency; sqrt-smoothed variant also evaluated |
| Checkpoint selection | Best **validation macro-F1** |
| Budget | Same maximum epochs and same hyperparameter grid for every model |
| Seeds | 3 per model if compute allows, otherwise 1 (pending decision) |

The **baseline CNN** is the reference point that shows what transfer learning adds.
It uses the same splits, image size, batch size, head, class weights, metrics,
checkpoint rule and seeds. It has no pretrained backbone, so the two phases do not
apply: it is trained in a single phase (Adam, lr 1e-3, up to 30 epochs,
`EarlyStopping` with patience 10), and it has no frozen layers or BatchNorm.

Local CPU notes: cache the resized training images in RAM as `uint8` (~1.05 GB)
before augmentation to avoid decoding the JPEGs every epoch; lower the batch size
to 16 only if memory runs out, and then use the same batch size everywhere.

## Code structure

| File | Purpose |
|---|---|
| `ModelBuilder.py` | Builds and compiles a model by architecture name; freezes and unfreezes the last N layers without touching BatchNorm |
| `Metrics.py` | Macro-F1 and balanced accuracy as Keras metrics, computed over the whole epoch |
| `Trainer.py` | Two-phase training, class weights, callbacks (checkpoint, early stopping, `CSVLogger`, macro-F1 / balanced accuracy), epoch timing |
| `Evaluator.py` | Predictions and the per-model classification metrics listed under Evaluation |
| `experiments/<architecture>_seed<k>/` | `config.json`, `history.csv`, `best.keras`, `metrics_<split>.json`, `predictions_<split>.csv` (weights ignored by git) |
| `SkinCancer.ipynb` | Orchestration and comparison plots (local) |
| Kaggle notebook | Training of ResNet50 and DenseNet121 using the same modules |

## Work plan

### 1. Shared code
- [x] `ModelBuilder.py`: baseline CNN
- [x] `Trainer.py`: single-phase training, class weights, macro-F1 checkpoint, early stopping and `CSVLogger`
- [ ] `ModelBuilder.py` for the four architectures
- [ ] Smoke test: one batch through each model, output shape and parameter count
- [ ] Check the input range each model receives (caffe/BGR for ResNet50, torch for DenseNet121, [0, 255] for EfficientNetB0 and MobileNetV3)
- [ ] `Trainer.py`: two-phase training, `ReduceLROnPlateau` and epoch timing
- [x] `Evaluator.py`: classification metrics, confusion matrix and predictions per image
- [ ] Comparison between models from the saved predictions: bootstrap intervals, McNemar test and robustness check
- [ ] RAM cache of resized images in `ImagePipeline` (keeping augmentation reproducible)
- [ ] Overfit test on ~64 images (loss close to 0)

### 2. Local baseline
- [x] First local baseline run (patience 5, 10 epochs)
- [ ] Baseline CNN trained on Kaggle (patience 10) and evaluated on validation
- [ ] End-to-end MobileNetV3 run, evaluated on validation
- [ ] Measure time per epoch and adjust the epoch budget
- [ ] Small hyperparameter search on validation (phase 2 lr, layers to unfreeze, class weight variant); the resulting grid is applied to all models

### 3. Local training
- [ ] MobileNetV3
- [ ] EfficientNetB0

### 4. Kaggle training
- [ ] Kaggle notebook set up: code, splits and lesion groups available; `SplitStorage.load` passes
- [ ] Short check run (1 epoch) with ResNet50
- [ ] ResNet50
- [ ] DenseNet121
- [ ] Checkpoints, histories and predictions downloaded into `experiments/`

### 5. Evaluation
- [ ] All decisions frozen before touching the test set
- [ ] Test-set evaluation of the four models and the baseline, done once
- [ ] Local efficiency measurements for all models
- [ ] Comparison tables and plots
- [ ] Results summarized in README.md

## Evaluation

**Classification**
- Balanced accuracy, macro-F1, macro ROC-AUC (one-vs-rest)
- Per-class precision, recall and F1; normalized confusion matrix
- Melanoma (`mel`) sensitivity reported explicitly

**Generalization**
- Gap between train, validation and test
- Variation across seeds
- Bootstrap confidence intervals for test macro-F1; McNemar test between pairs of models
- Robustness check: test metrics without the images in the 32 unreviewed
  near-duplicate pairs (similarity 0.85–0.9) that cross sets

**Efficiency** (measured locally on CPU for all models)
- Parameters, size on disk, FLOPs
- Inference latency at batch 1 and batch 32
- Training time per epoch, reported per environment
- Performance vs cost (Pareto) plot

## Open decisions

- [ ] Seeds per model: 1 or 3
- [ ] MobileNetV3 Large (proposed) or Small
- [ ] MobileNetV3 and EfficientNetB0: local, or on Kaggle like the rest (proposed)
- [ ] Class weights only, or also focal loss as an extra comparison

## Progress log

| Date | Update |
|---|---|
| 2026-12-22 | Plan created. MobileNetV3 and EfficientNetB0 will be trained locally; ResNet50 and DenseNet121 on Kaggle. |
| 2026-12-29 | Baseline CNN added as a reference point. `ModelBuilder.py`, `Metrics.py` and `Trainer.py` ready for single-phase training. |
| 2026-12-29 | `Evaluator.py` ready. |
| 2026-12-29 | First baseline run (patience 5) stopped at epoch 10; best validation macro-F1 0.2926 at epoch 5, with training macro-F1 still rising. Patience raised to 10 for every model. |
| 2026-12-29 | The run did not stop because of the computer: early stopping ended it, and the logs show no crash or lack of memory. Repeating it with the same seed ends at the same epoch. |
| 2026-12-29 | `models` branch pushed to GitHub. Next: baseline on Kaggle (see Next session). |
