from pathlib import Path

import numpy as np
import tensorflow as tf

from ImagePipeline import ImagePipeline


class Trainer:
    """
    Trains a compiled model and saves its best checkpoint (by validation
    macro-F1) and its history in output_dir.
    """

    MONITOR = "val_macro_f1"

    def __init__(
        self,
        model,
        train_ds,
        validation_ds,
        output_dir,
        epochs=30,
        patience=10,
        class_weight=None,
        overwrite=False
    ):
        self.model = model
        self.train_ds = train_ds
        self.validation_ds = validation_ds
        self.output_dir = Path(output_dir)
        self.epochs = epochs
        self.patience = patience
        self.class_weight = class_weight
        self.overwrite = overwrite

        self.checkpoint_path = self.output_dir / "best.keras"
        self.history_path = self.output_dir / "history.csv"

    @staticmethod
    def compute_class_weight(train_df, smooth=False):
        """
        Weights inversely proportional to the class frequency in the
        training set. With smooth=True, their square root.
        """
        counts = (
            train_df["dx"].value_counts()
            .reindex(ImagePipeline.CLASSES, fill_value=0)
        )

        if (counts == 0).any():
            raise ValueError(
                f"Classes without images: {list(counts[counts == 0].index)}"
            )

        weights = counts.sum() / (len(counts) * counts.to_numpy())

        if smooth:
            weights = np.sqrt(weights)

        return {index: float(weight) for index, weight in enumerate(weights)}

    def callbacks(self):
        return [
            tf.keras.callbacks.EarlyStopping(
                monitor=self.MONITOR,
                mode="max",
                patience=self.patience,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(self.checkpoint_path),
                monitor=self.MONITOR,
                mode="max",
                save_best_only=True
            ),
            tf.keras.callbacks.CSVLogger(str(self.history_path))
        ]

    def training(self):
        if self.checkpoint_path.exists() and not self.overwrite:
            raise FileExistsError(
                f"{self.checkpoint_path} already exists. Use another "
                "output_dir or overwrite=True."
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)

        return self.model.fit(
            self.train_ds,
            validation_data=self.validation_ds,
            epochs=self.epochs,
            class_weight=self.class_weight,
            callbacks=self.callbacks()
        )
