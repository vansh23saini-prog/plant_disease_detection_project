import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

MODEL_PATH = Path('models/plant_disease_cnn.keras')
CLASS_NAMES_PATH = Path('models/class_names.json')
IMG_SIZE = (224, 224)


def load_model_and_classes():
    if not MODEL_PATH.exists():
        raise FileNotFoundError('Model not found. Run python train_model.py first.')
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError('class_names.json not found. Run python train_model.py first.')

    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH, 'r', encoding='utf-8') as f:
        class_names = json.load(f)
    return model, class_names


def predict_image(img_path: str):
    model, class_names = load_model_and_classes()

    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    confidence = float(predictions[predicted_index]) * 100

    print('\n🌿 Prediction Result')
    print('--------------------')
    print(f'Class      : {class_names[predicted_index]}')
    print(f'Confidence : {confidence:.2f}%')

    top_3 = predictions.argsort()[-3:][::-1]
    print('\nTop 3 Predictions:')
    for idx in top_3:
        print(f'  {class_names[int(idx)]}: {predictions[int(idx)] * 100:.2f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict plant disease from leaf image')
    parser.add_argument('--image', required=True, help='Path to leaf image')
    args = parser.parse_args()
    predict_image(args.image)
