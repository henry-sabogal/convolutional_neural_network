import tensorflow as tf


class ConfusionMatrixMetric(tf.keras.metrics.Metric):
    """
    Base for metrics computed from the confusion matrix of the whole
    epoch, with integer labels. Averaging per-batch values would be wrong,
    because most batches have no images of the rare classes.
    """

    def __init__(self, num_classes=7, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.matrix = self.add_weight(
            name="matrix",
            shape=(num_classes, num_classes),
            initializer="zeros"
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        # sample_weight is ignored: these metrics are always unweighted.
        self.matrix.assign_add(
            tf.math.confusion_matrix(
                tf.reshape(y_true, [-1]),
                tf.argmax(y_pred, axis=-1),
                num_classes=self.num_classes,
                dtype=self.matrix.dtype
            )
        )

    def get_config(self):
        return {**super().get_config(), "num_classes": self.num_classes}


@tf.keras.utils.register_keras_serializable(package="SkinCancer")
class MacroF1(ConfusionMatrixMetric):
    """Mean F1 of all classes (0 for a class without hits)."""

    def __init__(self, num_classes=7, name="macro_f1", **kwargs):
        super().__init__(num_classes=num_classes, name=name, **kwargs)

    def result(self):
        matrix = tf.convert_to_tensor(self.matrix)
        hits = tf.linalg.diag_part(matrix)
        total = tf.reduce_sum(matrix, axis=0) + tf.reduce_sum(matrix, axis=1)

        return tf.reduce_mean(tf.math.divide_no_nan(2.0 * hits, total))


@tf.keras.utils.register_keras_serializable(package="SkinCancer")
class BalancedAccuracy(ConfusionMatrixMetric):
    """Mean recall of the classes present in the labels."""

    def __init__(self, num_classes=7, name="balanced_accuracy", **kwargs):
        super().__init__(num_classes=num_classes, name=name, **kwargs)

    def result(self):
        matrix = tf.convert_to_tensor(self.matrix)
        support = tf.reduce_sum(matrix, axis=1)
        recall = tf.math.divide_no_nan(
            tf.linalg.diag_part(matrix), support
        )
        present = tf.reduce_sum(tf.cast(support > 0, matrix.dtype))

        return tf.math.divide_no_nan(tf.reduce_sum(recall), present)
