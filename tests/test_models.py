import numpy as np
import tensorflow as tf

from src.models.cnn import build_cnn

def test_cnn_output_shape_and_probabilities():
    model = build_cnn(
        input_shape=(64, 64, 3),
        num_classes=8,
        filters=(16, 32),
        dense_units=32,
        dropout_rate=0.2,
        use_augmentation=False,
    )

    images = tf.random.uniform((2, 64, 64, 3))
    predictions = model(images, training=False).numpy()

    assert model.output_shape == (None, 8)
    assert predictions.shape == (2, 8)
    assert np.all(predictions >= 0.0)
    assert np.all(predictions <= 1.0)
    np.testing.assert_allclose(
        predictions.sum(axis=1),
        np.ones(2),
        atol=1e-5,
    )


def test_cnn_has_two_convolutions_per_block():
    model = build_cnn(
        input_shape=(64, 64, 3),
        num_classes=8,
        filters=(16, 32, 64),
        use_augmentation=False,
    )

    convolution_layers = [
        layer
        for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]

    assert len(convolution_layers) == 6


def test_cnn_contains_data_augmentation_layers():
    model = build_cnn(
        input_shape=(64, 64, 3),
        use_augmentation=True,
    )

    augmentation = model.get_layer("data_augmentation")
    augmentation_layer_names = [layer.name for layer in augmentation.layers]

    assert "random_flip" in augmentation_layer_names
    assert "random_rotation" in augmentation_layer_names
