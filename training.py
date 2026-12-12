
from tensorflow.keras.optimizers import Adam
from mobilenet_model import build_mobilenet_model
from callbacks import get_callbacks

from config import (
    learning_rate,
    fine_tuning_learning_rate,
    training_epochs,
    fine_tuning_epochs,
    layers_to_unfreeze
)


model, base_model = build_mobilenet_model()


model.compile(
    optimizer=Adam(learning_rate=learning_rate),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=training_epochs,
    callbacks=get_callbacks()
)


base_model.trainable = True

for i in range(len(base_model.layers) - layers_to_unfreeze):
    base_model.layers[i].trainable = False


model.compile(
    optimizer=Adam(learning_rate=fine_tuning_learning_rate),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


fine_tuning_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=fine_tuning_epochs,
    callbacks=get_callbacks()
)


model.save("models/mobilenetv2/final_model.keras")
