import json
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

DATASET_DIR = Path('dataset')
MODEL_DIR = Path('models')
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42


def get_datasets():
    if not DATASET_DIR.exists():
        raise FileNotFoundError('dataset folder not found. Put your dataset inside dataset/.')

    train_dir = DATASET_DIR / 'train'
    valid_dir = DATASET_DIR / 'valid'

    if train_dir.exists():
        print('✅ Using dataset/train and dataset/valid format')
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            seed=SEED,
            label_mode='categorical'
        )

        if valid_dir.exists():
            val_ds = tf.keras.utils.image_dataset_from_directory(
                valid_dir,
                image_size=IMG_SIZE,
                batch_size=BATCH_SIZE,
                seed=SEED,
                label_mode='categorical'
            )
        else:
            print('⚠️ valid folder not found. Creating validation split from train folder.')
            train_ds = tf.keras.utils.image_dataset_from_directory(
                train_dir,
                validation_split=0.2,
                subset='training',
                image_size=IMG_SIZE,
                batch_size=BATCH_SIZE,
                seed=SEED,
                label_mode='categorical'
            )
            val_ds = tf.keras.utils.image_dataset_from_directory(
                train_dir,
                validation_split=0.2,
                subset='validation',
                image_size=IMG_SIZE,
                batch_size=BATCH_SIZE,
                seed=SEED,
                label_mode='categorical'
            )
    else:
        print('✅ Using class folders directly inside dataset/ format')
        train_ds = tf.keras.utils.image_dataset_from_directory(
            DATASET_DIR,
            validation_split=0.2,
            subset='training',
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            seed=SEED,
            label_mode='categorical'
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            DATASET_DIR,
            validation_split=0.2,
            subset='validation',
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            seed=SEED,
            label_mode='categorical'
        )

    class_names = train_ds.class_names
    return train_ds, val_ds, class_names


def build_cnn(num_classes: int):
    model = models.Sequential([
        layers.Input(shape=(224, 224, 3)),
        layers.Rescaling(1.0 / 255),

        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D(),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def plot_history(history):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(MODEL_DIR / 'accuracy_plot.png', dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(MODEL_DIR / 'loss_plot.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    train_ds, val_ds, class_names = get_datasets()

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    print(f'\n🌿 Classes found: {len(class_names)}')
    for i, name in enumerate(class_names):
        print(f'{i}: {name}')

    with open(MODEL_DIR / 'class_names.json', 'w', encoding='utf-8') as f:
        json.dump(class_names, f, indent=4)

    model = build_cnn(num_classes=len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=4,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / 'plant_disease_cnn.keras',
            monitor='val_accuracy',
            save_best_only=True
        )
    ]

    print('\n🚀 Training started...')
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    model.save(MODEL_DIR / 'plant_disease_cnn.keras')
    plot_history(history)

    print('\n✅ Training complete!')
    print('✅ Model saved to models/plant_disease_cnn.keras')
    print('✅ Class names saved to models/class_names.json')
    print('✅ Accuracy/Loss plots saved inside models/')


if __name__ == '__main__':
    main()
