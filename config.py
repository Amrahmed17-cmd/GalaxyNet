
from pathlib import Path

image_size = 224
number_of_classes = 8
input_shape = (image_size, image_size, 3)

batch_size = 32

dropout_rate = 0.3

training_epochs = 15
fine_tuning_epochs = 15

learning_rate = 0.001
fine_tuning_learning_rate = 0.00001

layers_to_unfreeze = 30

pretrained_weights = "imagenet"

model_path = Path("models/mobilenetv2")
results_path = Path("results/mobilenetv2")
