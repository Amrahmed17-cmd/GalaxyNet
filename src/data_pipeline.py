
from pathlib import Path

import pandas as pd
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[1]

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE


PATHS = {
    "train": (
        ROOT / "data/train_merged/train.csv",
        ROOT / "data/train_merged/images"
    ),
    "validation": (
        ROOT / "data/validation/validation_clean.csv",
        ROOT / "data/validation/Images"
    ),
    "test": (
        ROOT / "data/test/test_clean.csv",
        ROOT / "data/test/Images"
    )
}


def load_split(csv_path, image_dir):
    df = pd.read_csv(csv_path)

    if not {"image", "label"}.issubset(df.columns):
        raise ValueError("CSV must contain image and label columns")

    if df[["image", "label"]].isnull().any().any():
        raise ValueError("CSV contains missing values")

    image_paths = [
        str(image_dir / str(name))
        for name in df["image"]
    ]

    missing = [p for p in image_paths if not Path(p).is_file()]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images are missing. Examples: {missing[:5]}"
        )

    return image_paths, df["label"].tolist()


def preprocess_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0

    return image, label


def create_dataset(paths, labels, shuffle=False):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=AUTOTUNE
    )

    return dataset.batch(BATCH_SIZE).prefetch(AUTOTUNE)


def create_data_pipeline():
    data = {}

    for split, (csv_path, image_dir) in PATHS.items():
        paths, labels = load_split(csv_path, image_dir)
        data[split] = (paths, labels)

    train_labels = data["train"][1]

    class_names = sorted(set(train_labels))
    label_to_idx = {
        label: index
        for index, label in enumerate(class_names)
    }

    for split in ("validation", "test"):
        unknown = set(data[split][1]) - set(class_names)

        if unknown:
            raise ValueError(f"Unknown labels in {split}: {unknown}")

    datasets = {}

    for split, (paths, labels) in data.items():
        encoded_labels = [label_to_idx[label] for label in labels]

        datasets[split] = create_dataset(
            paths,
            encoded_labels,
            shuffle=(split == "train")
        )

    return {
        "train_ds": datasets["train"],
        "val_ds": datasets["validation"],
        "test_ds": datasets["test"],
        "class_names": class_names,
        "num_classes": len(class_names),
        "input_shape": (224, 224, 3),
        "split_sizes": {
            split: len(values[0])
            for split, values in data.items()
        },
        "label_to_idx": label_to_idx,
        "idx_to_label": {
            index: label
            for label, index in label_to_idx.items()
        }
    }
