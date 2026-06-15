import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path('models/plant_disease_cnn.keras')
CLASS_NAMES_PATH = Path('models/class_names.json')
IMG_SIZE = (224, 224)

st.set_page_config(
    page_title='Plant Disease Detection',
    page_icon='🌿',
    layout='centered'
)


@st.cache_resource
def load_model_and_classes():
    if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH, 'r', encoding='utf-8') as f:
        class_names = json.load(f)
    return model, class_names


def preprocess_image(uploaded_img: Image.Image):
    img = uploaded_img.convert('RGB')
    img = img.resize(IMG_SIZE)
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def format_class_name(name: str):
    return name.replace('___', ' - ').replace('_', ' ')


st.title('🌿 Plant Disease Detection using CNN')
st.write('Upload a plant leaf image and the deep learning model will predict the disease category.')

model, class_names = load_model_and_classes()

if model is None:
    st.error('Model not found. First train the model using: python train_model.py')
    st.stop()

uploaded_file = st.file_uploader('Upload leaf image', type=['jpg', 'jpeg', 'png', 'webp'])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Leaf Image', use_container_width=True)

    if st.button('Predict Disease'):
        input_array = preprocess_image(img)
        predictions = model.predict(input_array, verbose=0)[0]

        pred_idx = int(np.argmax(predictions))
        pred_class = class_names[pred_idx]
        confidence = float(predictions[pred_idx]) * 100

        st.success(f'Prediction: {format_class_name(pred_class)}')
        st.info(f'Confidence: {confidence:.2f}%')

        st.subheader('Top 3 Predictions')
        top_3 = predictions.argsort()[-3:][::-1]
        for idx in top_3:
            st.write(f'{format_class_name(class_names[int(idx)])}: {predictions[int(idx)] * 100:.2f}%')
            st.progress(float(predictions[int(idx)]))

st.markdown('---')
st.caption('Pure Deep Learning Project: CNN based plant leaf disease classification.')
