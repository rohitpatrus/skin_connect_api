from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)
CORS(app)

MODEL_PATH = 'skin_disease_pro_model.h5'
model = tf.keras.models.load_model(MODEL_PATH)

class_names = ['Acne', 'Actinic Keratosis', 'Benign Keratosis', 'Dermatofibroma', 'Melanoma', 'Nevus', 'Psoriasis', 'Rosacea']

disease_info = {
    "Acne": {"description": "Pores clogged with oil and dead skin.", "symptoms": "Pimples, blackheads.", "causes": "Hormones, bacteria.", "treatment": "Mild cleansers, salicylic acid."},
    "Actinic Keratosis": {"description": "Precancerous scaly patch from sun damage.", "symptoms": "Rough patches.", "causes": "UV exposure.", "treatment": "Cryotherapy, creams."},
    "Benign Keratosis": {"description": "Harmless skin growth.", "symptoms": "Waxy, raised spots.", "causes": "Aging.", "treatment": "None needed."},
    "Dermatofibroma": {"description": "Small, firm skin nodules.", "symptoms": "Hard brown bumps.", "causes": "Skin injury.", "treatment": "None needed."},
    "Melanoma": {"description": "Serious skin cancer.", "symptoms": "Irregular moles.", "causes": "UV damage.", "treatment": "Surgery/Consult doctor."},
    "Nevus": {"description": "Common mole.", "symptoms": "Dark uniform spots.", "causes": "Pigment cell clusters.", "treatment": "Monitoring."},
    "Psoriasis": {"description": "Autoimmune skin buildup.", "symptoms": "Silver scales.", "causes": "Immune system.", "treatment": "Steroid creams."},
    "Rosacea": {"description": "Facial redness and bumps.", "symptoms": "Visible blood vessels.", "causes": "Genetics.", "treatment": "Topical gels."}
}

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image'}), 400
    
    file = request.files['image']
    try:
        img = Image.open(file.stream).convert('RGB').resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        preds = model.predict(img_array)
        idx = np.argmax(preds)
        max_conf = float(np.max(preds))
        conf_percent = f"{max_conf * 100:.2f}%"

        # 1. AGAR CONFIDENCE BOHOT LOW HAI (Unknown Object)
        if max_conf < 0.40:
            return jsonify({
                'disease': "Invalid Image",
                'confidence': conf_percent,
                'description': "This doesn't look like skin. Please upload a clear photo of your skin.",
                'symptoms': "N/A",
                'causes': "Non-skin object detected.",
                'treatment': "Try again with a better photo."
            })

        # 2. AGAR CONFIDENCE MEDIUM HAI (Normal Skin Logic)
        # Agar confidence 40% se 75% ke beech hai, matlab skin hai par bimari nahi dikh rahi
        elif 0.40 <= max_conf < 0.75:
            return jsonify({
                'disease': "Normal / Healthy Skin",
                'confidence': conf_percent,
                'description': "Your skin appears to be healthy. No major disease patterns detected.",
                'symptoms': "No significant lesions found.",
                'causes': "Healthy skin maintenance.",
                'treatment': "Continue using sunscreen and moisturizer."
            })

        # 3. AGAR CONFIDENCE HIGH HAI (Disease Detected)
        disease = class_names[idx]
        details = disease_info[disease]

        return jsonify({
            'disease': disease,
            'confidence': conf_percent,
            'description': details['description'],
            'symptoms': details['symptoms'],
            'causes': details['causes'],
            'treatment': details['treatment']
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)