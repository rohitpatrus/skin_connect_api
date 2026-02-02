import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# 1. Model aur Labels load karein
model = tf.keras.models.load_model('skin_disease_pro_model.h5')
class_names = sorted(os.listdir('Skin_Dataset_Final'))

def predict_image(img_path):
    if not os.path.exists(img_path):
        print("Bhai, ye image file nahi mili! Path check karein.")
        return

    # Image processing
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Wahi normalization jo training mein thi

    # Prediction
    preds = model.predict(img_array)
    pred_class = class_names[np.argmax(preds)]
    confidence = np.max(preds) * 100

    print("\n" + "="*30)
    print(f"RESULT: {pred_class}")
    print(f"CONFIDENCE: {confidence:.2f}%")
    print("="*30)

# --- YAHAN APNI IMAGE KA NAAM LIKHEIN ---
# Manlo aapke folder mein 'test.jpg' pari hai
test_image = r''

predict_image(test_image)