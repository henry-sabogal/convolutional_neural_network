import tensorflow as tf

from Metrics import BalancedAccuracy, MacroF1


class ModelBuilder:

    def __init__(self, num_classes=7, seed=42):
        self.num_classes = num_classes
        self.seed = seed

    def build_baseline_cnn(self, input_shape=(224, 224, 3)):
        """
        Build a baseline CNN for skin lesion classification.
        """
        # Same initial weights and dropout for the same seed.
        tf.keras.utils.set_random_seed(self.seed)

        inputs = tf.keras.Input(shape=input_shape)

        # Normalize pixel values from [0, 255] to [0, 1].
        x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)

        # Convolutional block 1.
        x = tf.keras.layers.Conv2D(
            32, kernel_size=3, padding="same", activation="relu"
        )(x)
        x = tf.keras.layers.MaxPooling2D()(x)

        # Convolutional block 2.
        x = tf.keras.layers.Conv2D(
            64, kernel_size=3, padding="same", activation="relu"
        )(x)
        x = tf.keras.layers.MaxPooling2D()(x)

        # Convolutional block 3.
        x = tf.keras.layers.Conv2D(
            128, kernel_size=3, padding="same", activation="relu"
        )(x)
        x = tf.keras.layers.MaxPooling2D()(x)

        # Convolutional block 4.
        x = tf.keras.layers.Conv2D(
            256, kernel_size=3, padding="same", activation="relu"
        )(x)
        x = tf.keras.layers.MaxPooling2D()(x)

        # Classification head.
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.3)(x)

        outputs = tf.keras.layers.Dense(
            self.num_classes,
            activation="softmax"
        )(x)
    
        model = tf.keras.Model(
            inputs=inputs,
            outputs=outputs,
            name="baseline_cnn"
        )
    
        return model

    def compile_model(self, model, learning_rate=0.001):
        """
        Compile a classification model.
        """
    
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=learning_rate
            ),
            loss="sparse_categorical_crossentropy",
            metrics=[
                "accuracy",
                MacroF1(self.num_classes),
                BalancedAccuracy(self.num_classes)
            ]
        )
    
        return model