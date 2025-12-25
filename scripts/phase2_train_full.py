import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import os
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# CRITICAL FIX FOR BROKEN IMAGES
# ==========================================
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ==========================================
# CONFIGURATION
# ==========================================
DATASET_DIR = r"C:\Users\sanja\bone_fracture_phase1\dataset_full"
OUTPUT_DIR = r"C:\Users\sanja\bone_fracture_phase1\output1"
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32
EPOCHS = 15

# Create output dir if not exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("============================================================")
print("PHASE 2: MODEL TRAINING (FULL DATASET)")
print("============================================================")

# ==========================================
# 1. DATA GENERATORS
# ==========================================
print("\n[1] Setting up Data Generators...")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_dir = os.path.join(DATASET_DIR, 'train')
val_dir = os.path.join(DATASET_DIR, 'val')

print(f"Loading Train data from: {train_dir}")
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    color_mode='rgb'
)

print(f"Loading Val data from: {val_dir}")
val_generator = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    color_mode='rgb'
)

# ==========================================
# 2. BUILDING THE MODEL
# ==========================================
print("\n[2] Building CNN Architecture...")

model = Sequential([
    Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# ==========================================
# 3. TRAINING
# ==========================================
print("\n[3] Starting Training...")

checkpoint_path = os.path.join(OUTPUT_DIR, 'best_model_full.keras')

callbacks = [
    ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
]

history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=val_generator,
    validation_steps=val_generator.samples // BATCH_SIZE,
    callbacks=callbacks
)

print("\nTRAINING COMPLETE!")
print(f"Best model saved to: {checkpoint_path}")

# ==========================================
# 4. PLOTTING GRAPHS
# ==========================================
print("\n[4] Generating Training Graphs...")

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(len(acc))

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

plt.savefig(os.path.join(OUTPUT_DIR, 'training_history_full.png'))
print(f"Graph saved to: {OUTPUT_DIR}\\training_history_full.png")
plt.close()