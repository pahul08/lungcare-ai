import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers

DATA_DIR = Path("dataset")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 5
SEED = 42

# Expected folders:
# dataset/
#   cancer/
#   normal/
#
# Put only appropriately licensed, labelled chest X-ray images in these folders.
# The two folder names become the model's class labels.

if not DATA_DIR.exists():
    raise SystemExit("Missing dataset/ folder. Add dataset/cancer/ and dataset/normal/ first.")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)
class_names = train_ds.class_names
if len(class_names) != 2:
    raise SystemExit(f"Expected exactly 2 class folders, found {class_names}.")
print("Class order:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(500).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

augmentation = tf.keras.Sequential([
    layers.RandomRotation(0.03),
    layers.RandomZoom(0.08),
    layers.RandomContrast(0.08),
], name="safe_augmentation")

base = tf.keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base.trainable = False

inputs = layers.Input(shape=(*IMG_SIZE, 3))
x = augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(2, activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True
    )
]

print("\nTraining educational prototype...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

loss, accuracy = model.evaluate(val_ds, verbose=0)
model.save(MODEL_DIR / "lungcare_model.keras")
(MODEL_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2))

print("\nTraining complete.")
print(f"Validation accuracy: {accuracy:.3f}")
print(f"Validation loss: {loss:.3f}")
print("Saved model to models/lungcare_model.keras")
print("Saved class labels to models/class_names.json")
print("\nImportant: This validation result is not clinical evidence. Check for patient-level data leakage and test on an independent external dataset before making any performance claims.")
