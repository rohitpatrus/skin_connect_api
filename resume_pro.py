import tensorflow as tf
from tensorflow.keras import layers

# 1. Purana Model Load Karein
print("Pichla model load ho raha hai...")
model = tf.keras.models.load_model('skin_disease_final_model.h5')

# 2. Fine-Tuning Settings (Unfreeze Layers)
# MobileNetV2 usually 2nd layer hoti hai Sequential model mein
model.layers[1].trainable = True 

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5), 
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 3. Data Load Karein
IMG_SIZE = (224, 224)
DATA_DIR = 'Skin_Dataset_Final'

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=123,
    image_size=IMG_SIZE, batch_size=32, label_mode='categorical'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=123,
    image_size=IMG_SIZE, batch_size=32, label_mode='categorical'
)

# 4. Phase 2 Shuru Karein (Bache hue epochs)
print("Fine-tuning dobara shuru ho rahi hai...")
model.fit(train_ds, validation_data=val_ds, epochs=10)

# 5. Final Model Save
model.save('skin_disease_pro_model.h5')
print("Mubarak ho! Final model 'skin_disease_pro_model.h5' taiyar hai.")