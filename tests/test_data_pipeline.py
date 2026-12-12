
import pytest
import tensorflow as tf

from src.data_pipeline import (
    create_data_pipeline,
    IMAGE_SIZE
)


@pytest.fixture(scope="module")
def data():
    return create_data_pipeline()


def test_number_of_classes(data):
    assert data["num_classes"] == 8


def test_input_shape(data):
    assert data["input_shape"] == (224, 224, 3)


def test_split_sizes(data):
    assert data["split_sizes"]["train"] == 99808
    assert data["split_sizes"]["validation"] == 24952
    assert data["split_sizes"]["test"] == 31191


def test_label_mapping(data):
    assert len(data["label_to_idx"]) == 8
    assert sorted(data["idx_to_label"]) == list(range(8))


def test_train_batch_shape(data):
    images, labels = next(iter(data["train_ds"]))

    assert images.shape[1:] == (224, 224, 3)
    assert labels.shape[0] == images.shape[0]


def test_image_values(data):
    images, _ = next(iter(data["val_ds"]))

    assert images.dtype == tf.float32
    assert float(tf.reduce_min(images)) >= -1
    assert float(tf.reduce_max(images)) <= 1
