import json
import yaml  # type: ignore[reportMissingModuleSource]
import random

import numpy as np
import tensorflow as tf

from pathlib import Path
from dataclasses import dataclass

def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    return config


@dataclass
class TrainingResult:
    history: tf.keras.callbacks.History
    output_dir: Path
    checkpoint_dir: Path
    history_dir: Path
    summary_dir: Path
    best_epoch: int
    best_monitor_value: float

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

def compile_model(model, training_config):
    optimizer_name = training_config["optimizer"]
    learning_rate = training_config["learning_rate"]

    optimizer_classes = {
        "adam": tf.keras.optimizers.Adam,
        "adamw": tf.keras.optimizers.AdamW,
        "sgd": tf.keras.optimizers.SGD,
        "rmsprop": tf.keras.optimizers.RMSprop,
    }
    optimizer = optimizer_classes[optimizer_name](learning_rate=learning_rate)

    model.compile(optimizer=optimizer,
                  loss=training_config["loss"],
                  metrics=training_config["metrics"])
    return model

def build_callbacks(callback_config, output_dir):
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / callback_config["checkpoint_name"]
    history_path = output_dir / callback_config["history_name"]

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=callback_config["monitor"],
            mode=callback_config["mode"],
            save_best_only=True,
            save_weights_only=True,
            verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor=callback_config["monitor"],
            mode=callback_config["mode"],
            patience=callback_config["early_stop_patience"],
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=callback_config["monitor"],
            mode=callback_config["mode"],
            factor=callback_config["reduce_lr_factor"],
            patience=callback_config["reduce_lr_patience"],
            min_lr=callback_config["minimum_learning_rate"],
            verbose=1
        ),
        tf.keras.callbacks.CSVLogger(
            filename=str(history_path),
            append=False
        )
    ]
    return callbacks, checkpoint_path, history_path

def train_model(model, train_ds, val_ds, config, output_dir=None):
    set_random_seed(config["seed"])

    training_config = config["training"]
    callback_config = config["callbacks"]
    run_dir = Path(config["rundir"] or output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    compile_model(model, training_config)
    callbacks, checkpoint_path, history_path = build_callbacks(callback_config, run_dir)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=training_config["epochs"],
        callbacks=callbacks,
        verbose=training_config["verbose"]
    )

    monitor = callback_config["monitor"]
    monitor_values = history.history[monitor]

    if callback_config["mode"] == "max":
        best_epoch_index = int(np.argmax(monitor_values))
    else:
        best_epoch_index = int(np.argmin(monitor_values))

    best_epoch = best_epoch_index + 1
    best_monitor_value = float(monitor_values[best_epoch_index])

    final_metrics = {
        metric_name: float(metric_values[-1])
        for metric_name, metric_values in history.history.items()
    }

    summary = {
        "model_name": model.name,
        "epochs_requested": training_config["epochs"],
        "epochs_completed": len(history.epochs),
        "monitor": monitor,
        "best_epoch": best_epoch,
        "best_monitor_value": best_monitor_value,
        "final_metrics": final_metrics,
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(history_path)
    }

    summary_path = run_dir / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=4)

    return TrainingResult(
        history=history,
        output_dir=run_dir,
        checkpoint_path=checkpoint_path,
        history_path=history_path,
        summary_path=summary_path,
        best_epoch=best_epoch,
        best_monitor_value=best_monitor_value,
    )