
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model


def evaluate_model(model, test_ds, class_names):

    loss, accuracy = model.evaluate(test_ds)

    print("Test Loss:", loss)
    print("Test Accuracy:", accuracy)

    predictions = model.predict(test_ds)

    y_pred = np.argmax(predictions, axis=1)

    y_true = np.concatenate([
        labels.numpy() for images, labels in test_ds
    ])

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=class_names
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


