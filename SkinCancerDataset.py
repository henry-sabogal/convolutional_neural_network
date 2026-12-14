
from pathlib import Path

import numpy as np
import pandas as pd
import hashlib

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
        random_state=42,
        lesion_groups_path=None
    ):
        """
        lesion_groups_path: optional CSV (lesion_id, group_id) listing
        lesions that are the same lesion registered under different
        lesion_ids. Lesions in a group are kept in the same split. Other
        lesions form their own group (group_id = lesion_id).
        """

        self.metadata_path = Path(metadata_path)
        self.image_dirs = [Path(d) for d in image_dirs]
        self.lesion_groups_path = (
            Path(lesion_groups_path) if lesion_groups_path else None
        )

        self.test_size = test_size
        self.validation_size = validation_size
        self.random_state = random_state

        self.metadata = None

        self.train_df = None
        self.validation_df = None
        self.test_df = None

        self.load_metadata()
        self.resolve_image_paths()
        self.apply_lesion_groups()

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
    # 2b. Lesion groups
    # ----------------------------------

    def apply_lesion_groups(self):
        """
        Add the group_id column: the lesion's group from
        lesion_groups_path, or its own lesion_id if it has none.
        """

        self.metadata["group_id"] = self.metadata["lesion_id"]

        if self.lesion_groups_path is None:
            return self.metadata

        groups = pd.read_csv(self.lesion_groups_path)

        missing = {"lesion_id", "group_id"} - set(groups.columns)

        if missing:
            raise ValueError(f"Missing lesion group columns: {missing}")

        if groups["lesion_id"].duplicated().any():
            raise ValueError("A lesion_id appears in more than one group.")

        unknown = set(groups["lesion_id"]) - set(self.metadata["lesion_id"])

        if unknown:
            raise ValueError(f"Unknown lesion_ids in groups: {unknown}")

        grouped = self.metadata["lesion_id"].isin(groups["lesion_id"])

        self.metadata.loc[grouped, "group_id"] = (
            self.metadata.loc[grouped, "lesion_id"]
            .map(groups.set_index("lesion_id")["group_id"])
        )

        diagnoses = self.metadata.groupby("group_id")["dx"].nunique()
        conflicts = diagnoses[diagnoses > 1]

        if not conflicts.empty:
            raise ValueError(
                "Some lesion groups have multiple diagnoses: "
                f"{list(conflicts.index)}"
            )

        return self.metadata

    @staticmethod
    def build_lesion_groups(review_path, output_path):
        """
        Build the lesion groups file from a near-duplicate review CSV:
        lesions joined by pairs with decision "same" form one group,
        including chains (A = B and B = C). The group_id is the smallest
        lesion_id of the group, so the result does not depend on order.
        """

        review = pd.read_csv(review_path, keep_default_na=False)
        same = review[review["decision"] == "same"]

        parent = {}

        def find(lesion):
            parent.setdefault(lesion, lesion)

            while parent[lesion] != lesion:
                parent[lesion] = parent[parent[lesion]]
                lesion = parent[lesion]

            return lesion

        for first, second in zip(same["lesion_id_a"], same["lesion_id_b"]):
            root_first, root_second = find(first), find(second)

            if root_first != root_second:
                parent[max(root_first, root_second)] = min(
                    root_first, root_second
                )

        groups = pd.DataFrame({
            "lesion_id": list(parent),
            "group_id": [find(lesion) for lesion in parent]
        }).sort_values(["group_id", "lesion_id"], ignore_index=True)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        groups.to_csv(output_path, index=False)

        print(
            f"{groups['group_id'].nunique()} groups "
            f"({len(groups)} lesions) saved to: {output_path}"
        )

        return groups

    # ----------------------------------
    # 3. Split dataset
    # ----------------------------------

    def split_dataset(self):

        # The split unit is the lesion group: a lesion, or several
        # lesion_ids confirmed as the same lesion. Each group must have
        # only one diagnosis.
        group_data = (
            self.metadata
            .groupby("group_id")
            .agg(
                diagnosis=("dx", "nunique")
            )
        )

        if (group_data["diagnosis"] > 1).any():
            raise ValueError(
                "Some lesion groups have multiple diagnoses."
            )

        lesions = (
            self.metadata[
                ["group_id", "dx"]
            ]
            .drop_duplicates("group_id")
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

        # Map group IDs back to image records
        self.train_df = self.metadata[
            self.metadata["group_id"].isin(
                train_lesions["group_id"]
            )
        ].copy()

        self.validation_df = self.metadata[
            self.metadata["group_id"].isin(
                validation_lesions["group_id"]
            )
        ].copy()

        self.test_df = self.metadata[
            self.metadata["group_id"].isin(
                test_lesions["group_id"]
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
        Validate that no lesion_id, and no lesion group, appears in more
        than one dataset split.
        """

        for column in ("lesion_id", "group_id"):

            train_ids = set(self.train_df[column])
            validation_ids = set(self.validation_df[column])
            test_ids = set(self.test_df[column])

            overlaps = {
                "Train vs Validation": train_ids & validation_ids,
                "Train vs Test": train_ids & test_ids,
                "Validation vs Test": validation_ids & test_ids
            }

            for comparison, duplicated_ids in overlaps.items():
                if duplicated_ids:
                    raise ValueError(
                        f"Data leakage detected in {comparison}. "
                        f"Overlapping {column}s: {duplicated_ids}"
                    )

        return True

        
    def find_exact_duplicates(self, save_report=False, output_path=None):
        """
        Find exact duplicate images using SHA-256 hashes.
    
        Returns a DataFrame containing all images that belong
        to a group of exact duplicates.
        """
    
        def calculate_hash(image_path):
            sha256 = hashlib.sha256()
    
            with open(image_path, "rb") as image_file:
                for chunk in iter(
                    lambda: image_file.read(4096),
                    b""
                ):
                    sha256.update(chunk)
    
            return sha256.hexdigest()
    
        # Calculate hash for every image.
        self.metadata["image_hash"] = (
            self.metadata["image_path"].apply(calculate_hash)
        )
    
        # Identify all rows belonging to duplicate groups.
        duplicates = self.metadata[
            self.metadata.duplicated(
                subset=["image_hash"],
                keep=False
            )
        ].copy()
    
        if duplicates.empty:
            print("No exact duplicate images found.")
        else:
            print("Exact duplicate images found:")
            print("Total duplicated files:", len(duplicates))
            print(
                "Number of duplicate groups:",
                duplicates["image_hash"].nunique()
            )
    
        if save_report and not duplicates.empty:
            if output_path is None:
                raise ValueError(
                    "output_path is required when save_report=True."
                )
    
            duplicates.to_csv(output_path, index=False)
            print(f"Duplicate report saved to: {output_path}")
    
        return duplicates

    # ----------------------------------
    # 6. Near-duplicate search
    # ----------------------------------

    def compute_embeddings(
        self,
        image_size=(224, 224),
        center_crop=0.8,
        batch_size=64,
        cache_path=None
    ):
        """
        Compute an L2-normalized EfficientNetB0 (ImageNet) embedding
        for every image in the metadata.

        center_crop keeps the central fraction of each image before
        resizing, so the dark circular border of the dermatoscope weighs
        less than the lesion. Use 1.0 to keep the whole image.

        If cache_path is given, the embeddings are saved there as .npz
        and reused while the image_ids and parameters do not change.

        Returns an array of shape (n_images, 1280) in metadata order.
        """

        image_ids = self.metadata["image_id"].to_numpy(dtype=str)
        settings = np.array([*image_size, center_crop], dtype=np.float64)

        if cache_path is not None and Path(cache_path).is_file():
            cached = np.load(cache_path)

            if (
                np.array_equal(cached["image_ids"], image_ids)
                and np.array_equal(cached["settings"], settings)
            ):
                return cached["embeddings"]

        # Imported here so the rest of the class does not need TensorFlow.
        import tensorflow as tf

        # EfficientNetB0 includes its preprocessing: input in [0, 255].
        model = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            pooling="avg",
            input_shape=(*image_size, 3)
        )

        def load_image(path):
            image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
            image = tf.image.central_crop(image, center_crop)
            image = tf.image.resize(image, image_size)
            return tf.cast(image, tf.float32)

        dataset = (
            tf.data.Dataset.from_tensor_slices(
                self.metadata["image_path"].to_numpy(dtype=str)
            )
            .map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

        embeddings = model.predict(dataset, verbose=1)
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings.astype(np.float32)

        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_path,
                embeddings=embeddings,
                image_ids=image_ids,
                settings=settings
            )

        return embeddings

    def find_near_duplicates(
        self,
        threshold=0.9,
        embeddings=None,
        center=True,
        block_size=1024,
        save_report=False,
        output_path=None,
        **embedding_kwargs
    ):
        """
        Find pairs of visually similar images by the cosine similarity
        of their CNN embeddings.

        With center=True the mean embedding is subtracted before the
        comparison. ImageNet embeddings of dermatoscopic images are all
        alike, and without centering most pairs of unrelated images
        score above 0.9. With centering on HAM10000, known copies of the
        same image score above 0.95 and unrelated images rarely above
        0.9.

        Each row of the returned DataFrame is one pair with similarity
        >= threshold, sorted from most to least similar, with:
            same_lesion     both images share a lesion_id (expected)
            cross_split     the images are in different splits (leakage
                            if they show the same lesion)
            label_conflict  the images have different diagnoses

        The pairs are candidates: review them visually before treating
        them as duplicates. Pairs with same_lesion=False are the ones
        the split by lesion_id cannot protect against.

        embedding_kwargs are passed to compute_embeddings (for example,
        cache_path="./data/processed/embeddings.npz").
        """

        if embeddings is None:
            embeddings = self.compute_embeddings(**embedding_kwargs)

        if len(embeddings) != len(self.metadata):
            raise ValueError(
                "embeddings must have one row per metadata record."
            )

        if center:
            embeddings = embeddings - embeddings.mean(axis=0)
            embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

        # Compare every image with the ones after it, block by block,
        # so the full similarity matrix is never kept in memory.
        first, second, similarity = [], [], []

        for start in range(0, len(embeddings), block_size):
            block = embeddings[start:start + block_size]
            scores = block @ embeddings.T

            rows, cols = np.nonzero(scores >= threshold)
            rows += start
            upper = cols > rows

            first.append(rows[upper])
            second.append(cols[upper])
            similarity.append(scores[rows[upper] - start, cols[upper]])

        first = np.concatenate(first)
        second = np.concatenate(second)

        records = self.metadata.reset_index(drop=True)
        split = self._split_names().reset_index(drop=True)

        pairs = pd.DataFrame({
            "similarity": np.concatenate(similarity).round(4),
            "image_id_a": records["image_id"].to_numpy()[first],
            "image_id_b": records["image_id"].to_numpy()[second],
            "lesion_id_a": records["lesion_id"].to_numpy()[first],
            "lesion_id_b": records["lesion_id"].to_numpy()[second],
            "dx_a": records["dx"].to_numpy()[first],
            "dx_b": records["dx"].to_numpy()[second],
            "split_a": split.to_numpy()[first],
            "split_b": split.to_numpy()[second]
        })

        pairs["same_lesion"] = pairs["lesion_id_a"] == pairs["lesion_id_b"]
        pairs["cross_split"] = (
            split.notna().all()
            & (pairs["split_a"] != pairs["split_b"])
        )
        pairs["label_conflict"] = pairs["dx_a"] != pairs["dx_b"]

        pairs = pairs.sort_values(
            "similarity", ascending=False, ignore_index=True
        )

        different_lesion = pairs[~pairs["same_lesion"]]

        print(f"Pairs with similarity >= {threshold}: {len(pairs)}")
        print("  Same lesion:", int(pairs["same_lesion"].sum()))
        print("  Different lesion:", len(different_lesion))
        print(
            "    Across splits:",
            int(different_lesion["cross_split"].sum())
        )
        print(
            "    With different diagnosis:",
            int(different_lesion["label_conflict"].sum())
        )

        if save_report:
            if output_path is None:
                raise ValueError(
                    "output_path is required when save_report=True."
                )

            pairs.to_csv(output_path, index=False)
            print(f"Near-duplicate report saved to: {output_path}")

        return pairs

    def plot_pairs(self, pairs, n=10, columns=2):
        """
        Show the first n pairs returned by find_near_duplicates side by
        side, to review them visually. Each title starts with the pair's
        index in the DataFrame.
        """

        import matplotlib.pyplot as plt
        from PIL import Image

        pairs = pairs.head(n)

        if pairs.empty:
            print("No pairs to show.")
            return

        paths = self.metadata.set_index("image_id")["image_path"]
        rows = -(-len(pairs) // columns)

        figure, axes = plt.subplots(
            rows, 2 * columns,
            figsize=(4 * columns * 2, 3.2 * rows),
            squeeze=False
        )

        for axis in axes.flat:
            axis.axis("off")

        for k, pair in enumerate(pairs.itertuples()):
            row, column = divmod(k, columns)

            for side in ("a", "b"):
                axis = axes[row, 2 * column + (side == "b")]
                image_id = getattr(pair, f"image_id_{side}")

                axis.imshow(Image.open(paths[image_id]))
                axis.set_title(
                    f"#{pair.Index}  {image_id} "
                    f"{getattr(pair, f'lesion_id_{side}')}\n"
                    f"{getattr(pair, f'dx_{side}')} "
                    f"{getattr(pair, f'split_{side}')} "
                    f"sim={pair.similarity:.3f}",
                    fontsize=8
                )

        figure.tight_layout()
        plt.show()

    def _split_names(self):
        """
        Name of the split of each metadata record, or None for every
        record if the splits have not been created or loaded.
        """

        names = pd.Series(None, index=self.metadata.index, dtype=object)

        splits = {
            "train": self.train_df,
            "validation": self.validation_df,
            "test": self.test_df
        }

        if any(dataframe is None for dataframe in splits.values()):
            return names

        for name, dataframe in splits.items():
            names.loc[dataframe.index] = name

        return names
