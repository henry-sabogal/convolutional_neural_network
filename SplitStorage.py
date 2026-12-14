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

        combined = (
            pd.concat(saved, names=["split"])
            .reset_index("split")
        )

        # No lesion, and no lesion group (lesion_ids confirmed as the
        # same lesion), may appear in more than one split
        checks = {"lesions": combined["lesion_id"]}

        if "group_id" in metadata.columns:
            checks["lesion groups"] = combined["image_id"].map(
                metadata.set_index("image_id")["group_id"]
            )

        for name, keys in checks.items():

            splits_per_key = combined["split"].groupby(keys).nunique()
            leaked = splits_per_key[splits_per_key > 1]

            if not leaked.empty:
                raise ValueError(
                    "Data leakage detected: "
                    f"{len(leaked)} {name} appear in more than one split: "
                    f"{list(leaked.index)}"
                )

    # ----------------------------------
    # 4. Move images between splits
    # ----------------------------------

    def move(self, dataset, moves):
        """
        Move images between the saved splits and rewrite the CSV files.

        moves: {image_id: target split}, with target "train",
        "validation" or "test". Moved rows go to the end of the target
        file; every other row keeps its split and order. The result is
        validated against dataset.metadata (including lesion groups)
        before anything is written.

        Returns the splits loaded into the dataset, as load() does.
        """

        saved = {
            split: self._read_split(split) for split in self.SPLITS
        }

        for image_id, target in moves.items():

            if target not in self.SPLITS:
                raise ValueError(f"Unknown split: {target}")

            sources = [
                split for split, dataframe in saved.items()
                if (dataframe["image_id"] == image_id).any()
            ]

            if not sources:
                raise ValueError(f"image_id not in the splits: {image_id}")

            source = sources[0]

            if source == target:
                continue

            moved = saved[source]["image_id"] == image_id

            saved[target] = pd.concat(
                [saved[target], saved[source][moved]], ignore_index=True
            )
            saved[source] = saved[source][~moved].reset_index(drop=True)

            print(f"{image_id}: {source} -> {target}")

        self._validate(saved, dataset.metadata)

        for split, dataframe in saved.items():
            dataframe.to_csv(self.get_path(split), index=False)

        return self.load(dataset)
