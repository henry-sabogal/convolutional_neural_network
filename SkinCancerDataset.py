
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split


class SkinCancerDataset:

    CLASSES = [
        "akiec", "bcc", "bkl", "df",
        "mel", "nv", "vasc"
    ]

    def __init__(
        self,
        metadata_path,
        image_dirs,
        test_size=0.15,
        validation_size=0.15,
        random_state=42
    ):
        self.metadata_path = Path(metadata_path)
        self.image_dirs = [Path(d) for d in image_dirs]

        self.test_size = test_size
        self.validation_size = validation_size
        self.random_state = random_state

        self.metadata = None

        self.train_df = None
        self.validation_df = None
        self.test_df = None

        self.load_metadata()
        self.resolve_image_paths()

    # ----------------------------------
    # 1. Load metadata
    # ----------------------------------

    def load_metadata(self):

        self.metadata = pd.read_csv(self.metadata_path)

        required_columns = {
            "image_id", "lesion_id", "dx"
        }

        missing = required_columns - set(self.metadata.columns)

        if missing:
            raise ValueError(
                f"Missing metadata columns: {missing}"
            )

        if self.metadata["image_id"].duplicated().any():
            raise ValueError("Duplicate image_id values found.")

        if self.metadata[list(required_columns)].isnull().any().any():
            raise ValueError("Missing values in required columns.")

        unknown_classes = (
            set(self.metadata["dx"].unique()) - set(self.CLASSES)
        )

        if unknown_classes:
            raise ValueError(
                f"Unknown diagnosis classes: {unknown_classes}"
            )

        return self.metadata

    # ----------------------------------
    # 2. Resolve image paths
    # ----------------------------------

    def resolve_image_paths(self):

        image_paths = {}

        for directory in self.image_dirs:

            for path in directory.glob("*.jpg"):

                if path.stem in image_paths:
                    raise ValueError(
                        f"Duplicate image file: {path.stem}"
                    )

                image_paths[path.stem] = str(path)

        self.metadata["image_path"] = (
            self.metadata["image_id"].map(image_paths)
        )

        missing_images = self.metadata[
            self.metadata["image_path"].isnull()
        ]

        if not missing_images.empty:
            raise FileNotFoundError(
                f"{len(missing_images)} images were not found."
            )

        return self.metadata

    # ----------------------------------
    # 3. Split dataset
    # ----------------------------------

    def split_dataset(self):

        # Each lesion must have only one diagnosis.
        lesion_data = (
            self.metadata
            .groupby("lesion_id")
            .agg(
                diagnosis=("dx", "nunique")
            )
        )

        if (lesion_data["diagnosis"] > 1).any():
            raise ValueError(
                "Some lesion_id values have multiple diagnoses."
            )

        lesions = (
            self.metadata[
                ["lesion_id", "dx"]
            ]
            .drop_duplicates("lesion_id")
        )

        # First split: train + validation / test
        train_val_lesions, test_lesions = train_test_split(
            lesions,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=lesions["dx"]
        )

        # Second split: train / validation
        relative_validation_size = (
            self.validation_size / (1 - self.test_size)
        )

        train_lesions, validation_lesions = train_test_split(
            train_val_lesions,
            test_size=relative_validation_size,
            random_state=self.random_state,
            stratify=train_val_lesions["dx"]
        )

        # Map lesion IDs back to image records
        self.train_df = self.metadata[
            self.metadata["lesion_id"].isin(
                train_lesions["lesion_id"]
            )
        ].copy()

        self.validation_df = self.metadata[
            self.metadata["lesion_id"].isin(
                validation_lesions["lesion_id"]
            )
        ].copy()

        self.test_df = self.metadata[
            self.metadata["lesion_id"].isin(
                test_lesions["lesion_id"]
            )
        ].copy()

        self._validate_splits()

        return (
            self.train_df,
            self.validation_df,
            self.test_df
        )

    # ----------------------------------
    # 4. Validate splits
    # ----------------------------------

    def _validate_splits(self):     
        train_ids = set(self.train_df["lesion_id"])
        val_ids = set(self.validation_df["lesion_id"])
        test_ids = set(self.test_df["lesion_id"])

        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

        assert (
            len(self.train_df)
            + len(self.validation_df)
            + len(self.test_df)
            == len(self.metadata)
        )

        self._validate_lesion_separation()

    # ----------------------------------
    # 5. Split summary
    # ----------------------------------

    def get_split_summary(self):

        splits = {
            "Train": self.train_df,
            "Validation": self.validation_df,
            "Test": self.test_df
        }

        for name, dataframe in splits.items():

            print(f"\n{name}")
            print("Images:", len(dataframe))
            print(
                "Unique lesions:",
                dataframe["lesion_id"].nunique()
            )

            print(
                dataframe["dx"].value_counts()
                .reindex(self.CLASSES, fill_value=0)
            )

    def get_class_distribution(self):
        splits = {
            "Train": self.train_df,
            "Validation": self.validation_df,
            "Test": self.test_df
        }
    
        reports = {}
    
        for name, dataframe in splits.items():
    
            distribution = (
                dataframe["dx"]
                .value_counts(normalize=True)
                .reindex(self.CLASSES, fill_value=0)
                .mul(100)
                .round(2)
            )
    
            reports[name] = distribution
    
        report = pd.DataFrame(reports)
    
        print(report)

        return report

    def _validate_lesion_separation(self):
        """
        Validate that no lesion_id appears in more than one dataset split.
        """
    
        train_ids = set(self.train_df["lesion_id"])
        validation_ids = set(self.validation_df["lesion_id"])
        test_ids = set(self.test_df["lesion_id"])
    
        overlaps = {
            "Train vs Validation": train_ids.intersection(validation_ids),
            "Train vs Test": train_ids.intersection(test_ids),
            "Validation vs Test": validation_ids.intersection(test_ids)
        }
    
        for comparison, duplicated_ids in overlaps.items():
            if duplicated_ids:
                raise ValueError(
                    f"Data leakage detected in {comparison}. "
                    f"Overlapping lesion_ids: {duplicated_ids}"
                )
    
        return True