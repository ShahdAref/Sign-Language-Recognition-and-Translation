import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# مسار بيانات ASL (تأكد أنه صحيح)
DATASET_PATH = "dataset/asl_alphabet_train"

def load_data():
    images, labels = [], []
    categories = sorted(os.listdir(DATASET_PATH))

    for category in categories:
        category_path = os.path.join(DATASET_PATH, category)
        for img_name in os.listdir(category_path):
            img_path = os.path.join(category_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (64, 64))
            images.append(img)
            labels.append(categories.index(category))

    images = np.array(images).reshape(-1, 64, 64, 1) / 255.0
    labels = to_categorical(np.array(labels), num_classes=len(categories))

    return train_test_split(images, labels, test_size=0.2, random_state=42), categories

def build_model(num_classes):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(64,64,1)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

if __name__ == "__main__":
    (X_train, X_test, y_train, y_test), categories = load_data()
    print(f"✅ بيانات جاهزة: {len(X_train)} تدريب, {len(X_test)} اختبار")
    model = build_model(len(categories))

    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=64,
        validation_data=(X_test, y_test)
    )

    # حفظ النموذج بعد التدريب
    model.save("asl_model_trained.h5")
    print("✅ تم حفظ النموذج باسم asl_model_trained.h5")

    # رسم دقة التدريب والتحقق
    import matplotlib.pyplot as plt

    plt.plot(history.history['accuracy'], label='دقة التدريب')
    plt.plot(history.history['val_accuracy'], label='دقة التحقق')
    plt.xlabel('العصور (Epochs)')
    plt.ylabel('الدقة')
    plt.legend()
    plt.show()

    # رسم خسارة التدريب والتحقق
    plt.plot(history.history['loss'], label='خسارة التدريب')
    plt.plot(history.history['val_loss'], label='خسارة التحقق')
    plt.xlabel('العصور (Epochs)')
    plt.ylabel('الخسارة')
    plt.legend()
    plt.show()
