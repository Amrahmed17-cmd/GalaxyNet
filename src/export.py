from pathlib import Path

import tensorflow as tf

def export_model(model, output_path):
    output_path = Path(output_path)

    if output_path.suffix != ".keras":
        output_path = output_path.with_suffix(".keras")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)

    return output_path

def load_exported_model(model_path):

    model = tf.keras.models.load_model(model_path)
    return model