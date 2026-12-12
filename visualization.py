
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def plot_training_history(history, fine_tuning_history):

    accuracy = history.history["accuracy"] + fine_tuning_history.history["accuracy"]
    val_accuracy = history.history["val_accuracy"] + fine_tuning_history.history["val_accuracy"]

    loss = history.history["loss"] + fine_tuning_history.history["loss"]
    val_loss = history.history["val_loss"] + fine_tuning_history.history["val_loss"]

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(accuracy, label="Training Accuracy")
    plt.plot(val_accuracy, label="Validation Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(loss, label="Training Loss")
    plt.plot(val_loss, label="Validation Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names):

    display = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=class_names,
        xticks_rotation=45,
        cmap="Blues"
    )

    display.ax_.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.show()
