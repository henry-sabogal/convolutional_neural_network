import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score
)

import Metrics  # noqa: F401  Registers the metrics needed by load_model.
from ImagePipeline import ImagePipeline


class Evaluator:
    """
    Evaluates a trained model on one set and saves its metrics and the
    prediction of each image in output_dir.
    """

    CLASSES = ImagePipeline.CLASSES
    SPLITS = {"train", "validation", "test"}

    def __init__(self, model, output_dir):
        self.model = model
        self.output_dir = Path(output_dir)

    @classmethod
    def from_experiment(cls, output_dir):
        """Load the best checkpoint saved by Trainer."""
        model = tf.keras.models.load_model(Path(output_dir) / "best.keras")
        return cls(model, output_dir)

    def predict(self, dataframe, dataset):
        """
        Return one row per image with its label, prediction and class
        probabilities. The dataset must keep the order of the dataframe
        (created with training=False).
        """
        labels, probabilities = [], []

        for images, batch_labels in dataset:
            probabilities.append(self.model.predict_on_batch(images))
            labels.append(batch_labels.numpy())

        labels = np.concatenate(labels)
        probabilities = np.concatenate(probabilities)

        expected = pd.Categorical(
            dataframe["dx"], categories=self.CLASSES
        ).codes

        if not np.array_equal(labels, expected):
            raise ValueError(
                "The dataset does not match the dataframe. Use the same "
                "dataframe and a dataset created with training=False."
            )

        classes = np.array(self.CLASSES)
        predictions = pd.DataFrame({
            "image_id": dataframe["image_id"].to_numpy(),
            "lesion_id": dataframe["lesion_id"].to_numpy(),
            "dx": classes[labels],
            "predicted": classes[probabilities.argmax(axis=1)]
        })

        for index, name in enumerate(self.CLASSES):
            predictions[f"prob_{name}"] = probabilities[:, index]

        return predictions

    @classmethod
    def compute_metrics(cls, predictions):
        """
        Compute every metric from the predictions table, so they can be
        recomputed from the saved CSV without running the model.
        """
        y_true = predictions["dx"]
        y_pred = predictions["predicted"]

        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=cls.CLASSES, zero_division=0
        )

        per_class = {}
        for index, name in enumerate(cls.CLASSES):
            is_class = y_true == name

            # ROC-AUC and recall are undefined without images of the class.
            present = bool(is_class.any())
            defined = present and not is_class.all()

            per_class[name] = {
                "precision": float(precision[index]),
                "recall": float(recall[index]) if present else None,
                "f1": float(f1[index]),
                "roc_auc": float(
                    roc_auc_score(is_class, predictions[f"prob_{name}"])
                ) if defined else None,
                "support": int(support[index])
            }

        def mean_defined(metric):
            values = [
                row[metric] for row in per_class.values()
                if row[metric] is not None
            ]
            return float(np.mean(values)) if values else None

        return {
            "images": len(predictions),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": mean_defined("recall"),
            "macro_f1": float(f1.mean()),
            "macro_roc_auc": mean_defined("roc_auc"),
            "mel_sensitivity": per_class["mel"]["recall"],
            "per_class": per_class,
            # Rows: true class. Columns: predicted class.
            "confusion_matrix": confusion_matrix(
                y_true, y_pred, labels=cls.CLASSES
            ).tolist()
        }

    def evaluate(self, dataframe, dataset, split, overwrite=False):
        """
        Evaluate one set and save metrics_<split>.json and
        predictions_<split>.csv.
        """
        if split not in self.SPLITS:
            raise ValueError(f"split must be one of {sorted(self.SPLITS)}")

        metrics_path = self.output_dir / f"metrics_{split}.json"
        predictions_path = self.output_dir / f"predictions_{split}.csv"

        if metrics_path.exists() and not overwrite:
            raise FileExistsError(
                f"{metrics_path} already exists. Use overwrite=True to "
                "replace it."
            )

        predictions = self.predict(dataframe, dataset)
        metrics = {"split": split, **self.compute_metrics(predictions)}

        self.output_dir.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(predictions_path, index=False)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

        return metrics

    @staticmethod
    def per_class_table(metrics):
        return pd.DataFrame(metrics["per_class"]).T.astype(
            {"support": int}
        ).round(3)

    @classmethod
    def plot_confusion_matrix(cls, metrics):
        """Plot the matrix normalized by true class (diagonal = recall)."""
        matrix = np.array(metrics["confusion_matrix"], dtype=float)
        support = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix, support, out=np.zeros_like(matrix), where=support > 0
        )

        fig, ax = plt.subplots(figsize=(7, 6))
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        fig.colorbar(image, ax=ax, label="Fraction of the true class")

        positions = range(len(cls.CLASSES))
        ax.set_xticks(positions, cls.CLASSES)
        ax.set_yticks(positions, cls.CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion matrix ({metrics.get('split', '')})")

        for row in positions:
            for column in positions:
                value = normalized[row, column]
                ax.text(
                    column, row, f"{value:.2f}", ha="center", va="center",
                    color="white" if value > 0.5 else "black"
                )

        fig.tight_layout()
        return fig
