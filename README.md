# Plant Disease Detection using CNN

A pure Deep Learning project that uses a Convolutional Neural Network (CNN) to classify plant leaf images into healthy or diseased categories.

## Project Structure

```text
plant_disease_detection/
├── dataset/                 # Put your dataset here
│   ├── train/               # Optional format A
│   ├── valid/
│   └── test/
│
│   OR
│
│   ├── Apple___Apple_scab/  # Optional format B
│   ├── Apple___healthy/
│   └── Tomato___Late_blight/
│
├── models/
│   └── plant_disease_cnn.keras
├── train_model.py
├── predict.py
├── app.py
├── check_dataset.py
├── requirements.txt
└── README.md
```

## Dataset

Use PlantVillage / New Plant Diseases Dataset from Kaggle.

Supported dataset formats:

### Format A

```text
dataset/
├── train/
│   ├── Apple___Apple_scab/
│   └── Apple___healthy/
├── valid/
│   ├── Apple___Apple_scab/
│   └── Apple___healthy/
└── test/
```

### Format B

```text
dataset/
├── Apple___Apple_scab/
├── Apple___healthy/
├── Tomato___Late_blight/
└── Tomato___healthy/
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Step 1: Check dataset

```bash
python check_dataset.py
```

## Step 2: Train model

```bash
python train_model.py
```

Model will be saved to:

```text
models/plant_disease_cnn.keras
models/class_names.json
```

## Step 3: Predict one image

```bash
python predict.py --image "path/to/leaf.jpg"
```

## Step 4: Run Streamlit app

```bash
streamlit run app.py
```

## Project Explanation

This project uses a Convolutional Neural Network to classify plant leaf images into healthy or diseased categories. The CNN extracts visual features such as leaf color, spots, texture, and disease patterns, then predicts the disease class using a softmax classifier.

## Viva Line

This is a pure Deep Learning project because the model is built using CNN layers such as Conv2D, MaxPooling2D, Dense, Dropout, and Softmax. It learns features directly from plant leaf images.
