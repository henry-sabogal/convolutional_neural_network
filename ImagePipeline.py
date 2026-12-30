
import numpy as np
import pandas as pd
import tensorflow as tf


class ImagePipeline:
    """
    Builds image input pipelines for skin lesion classification
    using TensorFlow and the HAM10000 dataset.
    """

    CLASSES = [
        "akiec", "bcc", "bkl", "df",
        "mel", "nv", "vasc"
    ]

    SUPPORTED_ARCHITECTURES = {
        "resnet50",
        "densenet121",
        "efficientnetb0",
        "mobilenetv3",
        "baseline"
    }

    def __init__(
        self,
        image_size=(224, 224),
        batch_size=32,
        architecture="resnet50",
        augmentation=True,
        shuffle_buffer_size=None,
        seed=42
    ):
        self.image_size = image_size
        self.batch_size = batch_size
        self.architecture = architecture.lower()
        self.augmentation = augmentation
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed

        if self.architecture not in self.SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture: {self.architecture}"
            )

        # Data augmentation layers.
        self.augmentation_layers = tf.keras.Sequential([
            tf.keras.layers.RandomFlip(
                mode="horizontal_and_vertical",
                seed=seed
            ),
            tf.keras.layers.RandomRotation(
                factor=0.1,
                fill_mode="reflect",
                seed=seed
            ),
            tf.keras.layers.RandomZoom(
                height_factor=0.1,
                width_factor=0.1,
                fill_mode="reflect",
                seed=seed
            )
        ])

    @staticmethod
    def preprocess_resnet50(image):
        return tf.keras.applications.resnet50.preprocess_input(image)

    @staticmethod
    def preprocess_densenet121(image):
        return tf.keras.applications.densenet.preprocess_input(image)

    @staticmethod
    def preprocess_efficientnetb0(image):
        # EfficientNetB0 uses integrated preprocessing by default.
        # Input pixel values must remain in the [0, 255] range.
        return image

    @staticmethod
    def preprocess_mobilenetv3(image):
        # MobileNetV3 uses integrated preprocessing by default.
        # Input pixel values must remain in the [0, 255] range.
        return image

    @staticmethod
    def preprocess_baseline(image):
        # CNN uses integrated preprocessing in the ModelBuilder file.
        # Input pixel values must remain in the [0, 255] range.
        return image

    def _preprocess_image(self, image):
        preprocessors = {
            "resnet50": self.preprocess_resnet50,
            "densenet121": self.preprocess_densenet121,
            "efficientnetb0": self.preprocess_efficientnetb0,
            "mobilenetv3": self.preprocess_mobilenetv3,
            "baseline": self.preprocess_baseline
        }

        return preprocessors[self.architecture](image)

    def _load_image(self, image_path, label):
        # Read and decode image.
        image = tf.io.read_file(image_path)
        image = tf.io.decode_jpeg(image, channels=3)

        # Resize and convert to float32.
        image = tf.image.resize(image, self.image_size)
        image = tf.cast(image, tf.float32)

        return image, label

    def _augment_image(self, image, label):
        return self.augmentation_layers(image, training=True), label

    def create_dataset(self, dataframe, training=False):
        required_columns = {"image_path", "dx"}

        missing = required_columns - set(dataframe.columns)
        if missing:
            raise ValueError(
                f"Missing DataFrame columns: {missing}"
            )

        if dataframe.empty:
            raise ValueError("The provided DataFrame is empty.")

        if dataframe["image_path"].isnull().any():
            raise ValueError("Some image paths are missing.")

        if dataframe["dx"].isnull().any():
            raise ValueError("Some labels are missing.")

        unknown_classes = (
            set(dataframe["dx"].unique()) - set(self.CLASSES)
        )

        if unknown_classes:
            raise ValueError(
                f"Unknown diagnosis classes: {unknown_classes}"
            )

        # Convert diagnosis labels into integer values.
        labels = pd.Categorical(
            dataframe["dx"],
            categories=self.CLASSES
        ).codes.astype(np.int32)

        paths = dataframe["image_path"].astype(str).values

        dataset = tf.data.Dataset.from_tensor_slices(
            (paths, labels)
        )

        # Shuffle only the training dataset.
        if training:
            buffer_size = (
                self.shuffle_buffer_size or len(dataframe)
            )

            dataset = dataset.shuffle(
                buffer_size=buffer_size,
                seed=self.seed,
                reshuffle_each_iteration=True
            )

        # Load images in parallel.
        dataset = dataset.map(
            self._load_image,
            num_parallel_calls=tf.data.AUTOTUNE
        )

        # Apply augmentation only during training. This map must stay
        # sequential: in parallel, threads consume the random numbers in
        # a different order and the seed no longer gives the same images.
        if training and self.augmentation:
            dataset = dataset.map(self._augment_image)

        # Apply architecture-specific preprocessing.
        dataset = dataset.map(
            lambda image, label: (self._preprocess_image(image), label),
            num_parallel_calls=tf.data.AUTOTUNE
        )

        # Group samples into batches.
        dataset = dataset.batch(self.batch_size)

        # Prepare subsequent batches while the model is training.
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    def create_datasets(
        self,
        train_df,
        validation_df,
        test_df
    ):
        train_dataset = self.create_dataset(
            train_df,
            training=True
        )

        validation_dataset = self.create_dataset(
            validation_df,
            training=False
        )

        test_dataset = self.create_dataset(
            test_df,
            training=False
        )

        return (
            train_dataset,
            validation_dataset,
            test_dataset
        )
