import tensorflow as tf
from tensorflow.keras import layers, models
import os

# --- CONFIGURATION ---
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
DATA_DIR = 'Skin_Dataset_Final'

# 1. Data Loading
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

# 2. Model Setup (MobileNetV2)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), 
    include_top=False, 
    weights='imagenet'
)
base_model.trainable = False # Pehle freeze rakhenge

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(len(train_ds.class_names), activation='softmax')
])

# 3. Phase 1: Initial Training
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print("--- Phase 1: Warmup Training (Initial 20 Epochs) ---")
model.fit(train_ds, validation_data=val_ds, epochs=20)

# 4. Phase 2: Fine-Tuning (Asli Magic)
print("\n--- Phase 2: Fine-Tuning Start (Unfreezing Layers) ---")
base_model.trainable = True

# Humne learning rate ko bohot kam rakha hai taaki training stable rahe
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5), 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

# Agle 10 epochs tak mazeed training
model.fit(train_ds, validation_data=val_ds, epochs=10)

# 5. Save Final Model
model.save('skin_disease_pro_model.h5')
print("\nKaam Khatam! 'skin_disease_pro_model.h5' taiyar hai.")