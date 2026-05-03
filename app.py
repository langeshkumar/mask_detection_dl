import io
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)

model = load_model('mask_model.h5')

def prepare_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes))
    img = img.resize((128, 128))
    img = img.convert('RGB')
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    try:
        file = request.files['file'].read()
        processed_img = prepare_image(file)

        prediction = model.predict(processed_img)
        raw_value = float(prediction[0][0])

        print(f"Prediction Score: {raw_value}")

        if raw_value > 0.7: 
            result = "With Mask"
            color = "green"
        else:
            result = "Without Mask"
            color = "red"

        return jsonify({
            'label': result, 
            'color': color, 
            'score': round(raw_value, 4)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)