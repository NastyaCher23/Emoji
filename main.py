import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import image_dataset_from_directory

# ================== ПОДГОТОВКА ДАННЫХ ==================
IMG_SIZE = 48
BATCH_SIZE = 64
DATA_DIR = "data/fer2013"

print("🔍 Загрузка данных...")

train_ds = image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"),
    image_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

test_ds = image_dataset_from_directory(
    os.path.join(DATA_DIR, "test"),
    image_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

class_names = train_ds.class_names
print("✅ Классы:", class_names)

normalization_layer = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ================== СОЗДАНИЕ МОДЕЛИ ==================
print("\n🧠 Создание модели...")

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ================== ОБУЧЕНИЕ МОДЕЛИ ==================
print("\n🚀 Обучение модели...")

history = model.fit(train_ds, epochs=5, validation_data=test_ds)  # Для теста 5 эпох

model.save("emotion_model.h5")
print("✅ Модель сохранена как 'emotion_model.h5'")

# ================== ОЦЕНКА МОДЕЛИ НА ТЕСТОВОМ НАБОРЕ ==================
print("\n📊 Оценка модели на тестовом наборе...")
loss, accuracy = model.evaluate(test_ds, verbose=0)
print(f"✅ Точность на тесте: {accuracy:.2%}")
print(f"✅ Потери на тесте: {loss:.4f}")

# ================== ТЕСТ НА СЛУЧАЙНОМ ИЗОБРАЖЕНИИ ИЗ ДАТАСЕТА ==================
print("\n🖼️ Тест на случайном изображении из тестового набора...")

import random

# Выбери случайную папку эмоции
emotion_folder = random.choice(class_names)
image_path = os.path.join(DATA_DIR, "test", emotion_folder, os.listdir(os.path.join(DATA_DIR, "test", emotion_folder))[0])

# Загрузи и обработай изображение
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    print("❌ Не удалось загрузить изображение.")
else:
    img_resized = cv2.resize(img, (48, 48))
    img_input = img_resized.astype('float32') / 255.0
    img_input = np.expand_dims(img_input, axis=-1)
    img_input = np.expand_dims(img_input, axis=0)

    # Предсказание
    pred = model.predict(img_input, verbose=0)
    predicted_emotion = class_names[np.argmax(pred)]
    confidence = np.max(pred)

    print(f"🔹 Изображение: {image_path}")
    print(f"🔹 Истинная эмоция: {emotion_folder}")
    print(f"🔹 Предсказанная эмоция: {predicted_emotion} ({confidence:.2%})")

    # Показ изображения с предсказанием
    cv2.imshow("Test Image", cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    cv2.waitKey(0)
    cv2.destroyAllWindows()