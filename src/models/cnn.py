import tensorflow as tf

INPUT_SHAPE = (224, 224, 3)
NUM_CLASSES = 8
FILTERS = (32, 64, 128, 256)
DENSE_UNIT = 256
DROPOUT_RATE = 0.4
L2_WEIGHT = 0.0001

def build_cnn(input_shape = INPUT_SHAPE,
              num_classes = NUM_CLASSES,
              filters = FILTERS,
              dense_units = DENSE_UNIT,
              dropout_rate = DROPOUT_RATE,
              use_augmentation = True,
              l2_weight = L2_WEIGHT):
    inputs = tf.keras.Input(shape = input_shape, name = "image")
    x = inputs

    if use_augmentation:
        x = tf.keras.Sequential([
            tf.keras.layers.RandomFlip(mode = "horizontal_and_vertical", name = 'random_flip'),
            tf.keras.layers.RandomRotation(factor = 0.25, fill_mode = "reflect", name = 'random_rotation')
        ], name = "data_augmentation")(x)

    regularizer = tf.keras.regularizers.l2(l2_weight)

    for block_number, filters_count in enumerate(filters, start=1):
        x = tf.keras.layers.Conv2D(
            filters = filters_count,
            kernel_size = 3,
            padding = 'same',
            use_bias = False,
            kernel_initializer = 'he_normal',
            kernel_regularizer = regularizer,
            name = f"block_{block_number}_conv_1"
        )(x)

        x = tf.keras.layers.BatchNormalization(name = f"block_{block_number}_bn_1")(x)

        x = tf.keras.layers.Activation("relu", name = f"block_{block_number}_relu_1")(x)

        x = tf.keras.layers.Conv2D(
                    filters = filters_count,
                    kernel_size = 3,
                    padding = 'same',
                    use_bias = False,
                    kernel_initializer = 'he_normal',
                    kernel_regularizer = regularizer,
                    name = f"block_{block_number}_conv_2"
                )(x)
        
        x = tf.keras.layers.BatchNormalization(name = f"block_{block_number}_bn_2")(x)

        x = tf.keras.layers.Activation("relu", name = f"block_{block_number}_relu_2")(x)

        x = tf.keras.layers.MaxPool2D(pool_size = 2, name = f"block_{block_number}_max_pool")(x)

        x = tf.keras.layers.SpatialDropout2D(rate = dropout_rate / 2, name = f"block_{block_number}_spatial_dropout")(x)

        x = tf.keras.layers.GlobalAveragePooling2D(name = "global_average_pooling")(x)

        x = tf.keras.layers.Dense(dense_units,
                                activation = "relu",
                                kernel_initializer = "he_normal",
                                kernel_regularizer = regularizer,
                                name = "classifier_dense",
                                )(x)

        x = tf.keras.layers.Dropout(
                dropout_rate,
                name = "classifier_dropout",
            )(x)
        
        outputs = tf.keras.layers.Dense(
            num_classes,
            activation = "softmax",
            name = "class_probabilities",
        )(x)
    
        model = tf.keras.Model(
            inputs = inputs,
            outputs = outputs,
            name = "galaxynet_custom_cnn",
        )
    
        return model