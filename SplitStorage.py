from pathlib import Path

import pandas as pd


class SplitStorage:
    """
    Save and load the train / validation / test partitions of a
    SkinCancerDataset as CSV files (one per split) containing only
    the image_id and lesion_id columns.
    """

    COLUMNS = ["image_id", "lesion_id"]

    # CSV file name -> SkinCancerDataset attribute
    SPLITS = {
        "train": "train_df",
        "validation": "validation_df",
        "test": "test_df"
    }

    def __init__(self, output_dir="./splits"):
        self.output_dir = Path(output_dir)

    def get_path(self, split):
        return self.output_dir / f"{split}.csv"

    def exists(self):
        """Return True only if the three CSV files exist."""

        return all(
            self.get_path(split).is_file() for split in self.SPLITS
        )

    # ----------------------------------
    # 1. Save splits
    # ----------------------------------

    def save(self, dataset, overwrite=False):

        if any(
            getattr(dataset, attribute) is None
            for attribute in self.SPLITS.values()
        ):
            raise RuntimeError("Call split_dataset() before save().")

        existing = [
            str(self.get_path(split))
            for split in self.SPLITS
            if self.get_path(split).exists()
        ]

        if existing and not overwrite:
            raise FileExistsError(
                f"Splits already saved: {existing}. "
                "Use overwrite=True to replace them."
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)

        for split, attribute in self.SPLITS.items():
            getattr(dataset, attribute)[self.COLUMNS].to_csv(
                self.get_path(split), index=False
            )

    # ----------------------------------
    # 2. Load splits
    # ----------------------------------

    def load(self, dataset):
        """
        Restore the saved splits into the dataset, replacing the call
        to split_dataset(). Row order is preserved.
        """

        saved = {
            split: self._read_split(split) for split in self.SPLITS
        }

        self._validate(saved, dataset.metadata)

        metadata = dataset.metadata.reset_index().set_index(
            "image_id", drop=False
        )

        for split, attribute in self.SPLITS.items():

            dataframe = (
                metadata.loc[saved[split]["image_id"]]
                .set_index("index")
                .rename_axis(None)
            )

            setattr(dataset, attribute, dataframe)

        return dataset.train_df, dataset.validation_df, dataset.test_df

    def _read_split(self, split):

        path = self.get_path(split)

        if not path.is_file():
            raise FileNotFoundError(f"Split file not found: {path}")

        dataframe = pd.read_csv(path)

        missing = set(self.COLUMNS) - set(dataframe.columns)

        if missing:
            raise ValueError(f"Missing columns in {path}: {missing}")

        return dataframe[self.COLUMNS]

    # ----------------------------------
    # 3. Validate saved splits
    # ----------------------------------

    def _validate(self, saved, metadata):

        combined = pd.concat(saved.values(), ignore_index=True)

        if combined["image_id"].duplicated().any():
            raise ValueError("Duplicate image_id values in saved splits.")

        # Same images and same image -> lesion assignment as the metadata
        saved_pairs = set(
            combined.itertuples(index=False, name=None)
        )
        metadata_pairs = set(
            metadata[self.COLUMNS].itertuples(index=False, name=None)
        )

        if saved_pairs != metadata_pairs:
            raise ValueError(
                "Saved splits do not match the metadata: "
                f"{len(saved_pairs - metadata_pairs)} unknown records, "
                f"{len(metadata_pairs - saved_pairs)} missing records."
            )

        # No lesion may appear in more than one split
        splits_per_lesion = (
            pd.concat(saved, names=["split"])
            .reset_index("split")
            .groupby("lesion_id")["split"]
            .nunique()
        )

        leaked = splits_per_lesion[splits_per_lesion > 1]

        if not leaked.empty:
            raise ValueError(
                "Data leakage detected: "
                f"{len(leaked)} lesions appear in more than one split."
            )
