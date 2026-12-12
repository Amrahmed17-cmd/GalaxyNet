
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2

from config import (
    input_shape,
    number_of_classes,
    dropout_rate,
    pretrained_weights
)


def build_mobilenet_model():
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=pretrained_weights
    )

    base_model.trainable = False

    inputs = layers.Input(shape=input_shape)

    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(
        number_of_classes,
        activation="softmax"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="galaxynet_mobilenetv2"
    )

    return model, base_model
