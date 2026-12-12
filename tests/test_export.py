import numpy as np
import tensorflow as tf

from src.export import export_model, load_exported_model


def test_export_and_load_model(tmp_path):
    inputs = tf.keras.Input(shape=(4,))
    outputs = tf.keras.layers.Dense(3, activation="softmax")(inputs)
    model = tf.keras.Model(inputs, outputs)

    sample = np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32)
    expected_predictions = model(sample, training=False).numpy()

    model_path = export_model(model, tmp_path / "test_model")
    loaded_model = load_exported_model(model_path)
    loaded_predictions = loaded_model(sample, training=False).numpy()

    assert model_path.name == "test_model.keras"
    assert model_path.exists()
    np.testing.assert_allclose(
        loaded_predictions,
        expected_predictions,
        rtol=1e-5,
        atol=1e-6,
    )
    