import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Suppress TF warnings

import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers



from utils import plot_to_image, image_grid


# ----------------------------------------------------------------------
# 1. GPU setup (memory growth)
# ----------------------------------------------------------------------
physical_devices = tf.config.list_physical_devices("GPU")
if physical_devices:
    try:
        tf.config.experimental.set_memory_growth(physical_devices[0], True)
    except RuntimeError as e:
        print("Could not set GPU memory growth:", e)

# ----------------------------------------------------------------------
# 2. Load CIFAR-10 dataset
# ----------------------------------------------------------------------
(ds_train, ds_test), ds_info = tfds.load(
    "cifar10",
    split=["train", "test"],
    shuffle_files=True,
    as_supervised=True,
    with_info=True,
)

# ----------------------------------------------------------------------
# 3. Preprocessing & augmentation
# ----------------------------------------------------------------------
def normalize_img(image, label):
    """Normalizes images to [0,1]"""
    return tf.cast(image, tf.float32) / 255.0, label

def augment(image, label):
    """Simple data augmentation"""
    if tf.random.uniform(()) < 0.1:
        image = tf.tile(tf.image.rgb_to_grayscale(image), [1, 1, 3])
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_flip_left_right(image)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label

AUTOTUNE = tf.data.AUTOTUNE
BATCH_SIZE = 32

ds_train = (
    ds_train
    .map(normalize_img, num_parallel_calls=AUTOTUNE)
    .cache()
    .shuffle(ds_info.splits["train"].num_examples)
    .map(augment, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

ds_test = (
    ds_test
    .map(normalize_img, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

# ----------------------------------------------------------------------
# 4. Model definition
# ----------------------------------------------------------------------
def get_model():
    return keras.Sequential([
        layers.Input((32, 32, 3)),
        layers.Conv2D(8, 3, padding="same", activation="relu"),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.1),
        layers.Dense(10)  # logits
    ])

model = get_model()

# ----------------------------------------------------------------------
# 5. Compile & train
# ----------------------------------------------------------------------
EPOCHS = 5

for epoch in range(EPOCHS):
    for batch_idx, (x, y) in enumerate(ds_train):
        figure = image_grid(x, y , class_names )

