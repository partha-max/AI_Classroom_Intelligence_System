import os
import cv2
import json
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.utils import to_categorical

# =====================================
# DATASET PATH
# =====================================

DATASET_PATH = "data/faces"

images = []
labels = []

label_map = {}

current_label = 0

# =====================================
# LOAD DATASET
# =====================================

for person_name in os.listdir(DATASET_PATH):

    person_folder = os.path.join(
        DATASET_PATH,
        person_name
    )

    if not os.path.isdir(person_folder):
        continue

    label_map[current_label] = person_name

    print(
        f"Loading images for {person_name}"
    )

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(
            person_folder,
            image_name
        )

        img = cv2.imread(image_path)

        if img is None:
            continue

        img = cv2.resize(
            img,
            (128, 128)
        )

        img = img.astype("float32") / 255.0

        images.append(img)

        labels.append(current_label)

    current_label += 1

# =====================================
# CONVERT TO NUMPY
# =====================================

images = np.array(images)

labels = np.array(labels)

print("\nTotal Images:", len(images))
print("Total Classes:", len(label_map))
print("Labels:", label_map)

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# =====================================
# ONE HOT ENCODING
# =====================================

y_train = to_categorical(
    y_train,
    num_classes=len(label_map)
)

y_test = to_categorical(
    y_test,
    num_classes=len(label_map)
)

# =====================================
# MODEL
# =====================================

model = Sequential([

    Input(
        shape=(128, 128, 3)
    ),

    Conv2D(
        32,
        (3,3),
        activation="relu"
    ),

    MaxPooling2D(
        (2,2)
    ),

    Conv2D(
        64,
        (3,3),
        activation="relu"
    ),

    MaxPooling2D(
        (2,2)
    ),

    Flatten(),

    Dense(
        128,
        activation="relu"
    ),

    Dropout(
        0.5
    ),

    Dense(
        len(label_map),
        activation="softmax"
    )
])

# =====================================
# COMPILE
# =====================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# =====================================
# SUMMARY
# =====================================

model.summary()

# =====================================
# TRAIN
# =====================================

history = model.fit(
    X_train,
    y_train,
    validation_data=(
        X_test,
        y_test
    ),
    epochs=15,
    batch_size=16
)

# =====================================
# EVALUATE
# =====================================

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nTest Accuracy:", accuracy)

# =====================================
# CREATE MODELS FOLDER
# =====================================

os.makedirs(
    "models",
    exist_ok=True
)

# =====================================
# SAVE MODEL
# =====================================

model.save(
    "models/face_model.keras"
)

# =====================================
# SAVE LABELS
# =====================================

with open(
    "models/labels.json",
    "w"
) as f:

    json.dump(
        label_map,
        f
    )

print("\nModel Saved Successfully")

print("\nLabels Saved:")

print(label_map)