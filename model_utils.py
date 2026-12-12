
from tensorflow.keras.models import load_model
from config import model_path


def save_model(model, model_name="final_model.keras"):

    path = model_path / model_name
    model.save(path)

    print("Model saved successfully!")


def load_trained_model(model_name="final_model.keras"):

    path = model_path / model_name
    model = load_model(path)

    print("Model loaded successfully!")

    return model
