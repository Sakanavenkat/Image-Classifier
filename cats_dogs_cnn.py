import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
import os

TRAIN_DIR = r'C:\IC\training_set\training_set'
TEST_DIR  = r'C:\IC\test_set\test_set'

IMG_SIZE  = 150   # resize all images to 150x150
BATCH     = 32    # process 32 images at a time
EPOCHS    = 10    # train for 10 rounds

train_datagen = ImageDataGenerator(
    rescale=1./255,           # normalize
    rotation_range=40,        # randomly rotate
    width_shift_range=0.2,    # shift left/right
    height_shift_range=0.2,   # shift up/down
    shear_range=0.2,          # shear transform
    zoom_range=0.2,           # random zoom
    horizontal_flip=True,     # flip horizontally
    validation_split=0.2      # 20% for validation
)

test_datagen = ImageDataGenerator(rescale=1./255)

# Load training images
train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    class_mode='binary',
    subset='training'
)

# Load validation images
val_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    class_mode='binary',
    subset='validation'
)

# Load test images
test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    class_mode='binary'
)

print("\nClass labels:", train_data.class_indices)

model = models.Sequential([

    # Block 1 — basic edges and colours
    layers.Conv2D(32, (3,3), activation='relu',
                  input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.MaxPooling2D(2,2),

    # Block 2 — shapes and textures
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    # Block 3 — complex features
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    # Flatten 3D → 1D
    layers.Flatten(),

    # Decision layers
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),

    # Output — 0=cat, 1=dog
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()



history = model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=val_data
)


# Save the model
os.makedirs(r'C:\IC\model', exist_ok=True)
model.save(r'C:\IC\model\cats_dogs_model.h5')
print("\nModel saved to C:\\IC\\model\\")

# Evaluate on test set
test_loss, test_acc = model.evaluate(test_data)
print(f"\nTest Accuracy: {test_acc*100:.2f}%")


plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'],     label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'],     label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.legend()

plt.tight_layout()
plt.savefig(r'C:\IC\training_results.png')
plt.show()
print("Plot saved to C:\\IC\\training_results.png")
