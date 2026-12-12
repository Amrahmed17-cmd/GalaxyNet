
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from config import model_path


def get_callbacks():

    checkpoint = ModelCheckpoint(
        model_path / "best_model.keras",
        save_best_only=True
    )

    early_stop = EarlyStopping(
        patience=5,
        restore_best_weights=True
    )

    reduce_lr = ReduceLROnPlateau(
        patience=3,
        factor=0.2
    )

    return [checkpoint, early_stop, reduce_lr]
