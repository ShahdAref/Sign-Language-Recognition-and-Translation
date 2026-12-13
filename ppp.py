import cv2
import numpy as np
import pyttsx3
from tensorflow.keras.models import load_model

# تحميل النموذج
import os

model_path = os.path.join(os.path.dirname(__file__), "model", "asl_model.h5")
model = load_model(model_path)
# الأصناف
classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["space", "nothing", "del", "hello", "thanks", "iloveyou"]

# تهيئة محرك الصوت
engine = pyttsx3.init()

# المتغيرات
sentence = ""
current_letter = ""

# دالة التنبؤ
def predict_letter(img):
    roi = cv2.resize(img, (64, 64))
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi = np.expand_dims(roi, axis=-1) / 255.0
    roi = np.expand_dims(roi, axis=0)

    prediction = model.predict(roi)[0]
    class_index = np.argmax(prediction)
    confidence = prediction[class_index]

    if class_index < len(classes):
        return classes[class_index], confidence
    else:
        return "?", 0.0

# التعامل مع الضغط على الأزرار
def mouse_click(event, x, y, flags, param):
    global sentence, current_letter
    if event == cv2.EVENT_LBUTTONDOWN:
        if 10 <= x <= 150 and 480 <= y <= 520:  # زر Add Letter
            if current_letter != "":
                if current_letter == "space":
                    sentence += "space "
                elif current_letter == "del":
                    sentence += "del "
                elif current_letter in ["hello", "thanks", "iloveyou", "nothing"]:
                    sentence += current_letter + " "
                else:
                    sentence += current_letter
                engine.say(current_letter)
                engine.runAndWait()

        elif 160 <= x <= 300 and 480 <= y <= 520:  # زر Space
            sentence += " "

        elif 310 <= x <= 450 and 480 <= y <= 520:  # زر Delete حرف
            sentence = sentence[:-1]

        elif 460 <= x <= 600 and 480 <= y <= 520:  # زر Clear Word كلمة
            sentence = sentence.rsplit(' ', 1)[0]

        elif 610 <= x <= 750 and 480 <= y <= 520:  # زر Read
            if sentence.strip():
                engine.say(sentence.strip())
                engine.runAndWait()

        elif 760 <= x <= 960 and 480 <= y <= 520:  # زر Delete Sentence
            sentence = ""
        print(f"Clicked at: ({x}, {y})")
# تشغيل الكاميرا
cap = cv2.VideoCapture(0)
cv2.namedWindow("Sign Language Recognition")
cv2.setMouseCallback("Sign Language Recognition", mouse_click)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # زيادة حجم الفريم للعرض والأسفل
    frame = cv2.copyMakeBorder(frame, 0, 150 , 100, 250, cv2.BORDER_CONSTANT, value=(0, 0, 0))

    # تحديد مربع المنطقة
    x, y, w, h = 100, 100, 300, 300
    roi = frame[y:y + h, x:x + w]

    # عرض نافذة ROI
    roi_display = cv2.resize(roi, (300, 300))
    cv2.imshow("ROI - Region of Interest", roi_display)

    # التنبؤ
    letter, conf = predict_letter(roi)
    current_letter = letter if conf > 0.85 else ""

    # عرض الحرف والتوقع
    cv2.putText(frame, f"{letter} ({conf:.2f})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

    # عرض الجملة النصية
    cv2.rectangle(frame, (10, 10), (950, 60), (50, 50, 50), -1)
    cv2.putText(frame, "Text: " + sentence, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # رسم الأزرار
    buttons = [
        ("Add Letter", (10, 480, 150, 520)),
        ("Space", (160, 480, 300, 520)),
        ("Delete", (310, 480, 450, 520)),
        ("Clear Word", (460, 480, 600, 520)),
        ("Read", (610, 480, 750, 520)),
        ("Delete Sentence", (760, 480, 960, 520)),
    ]

    for text, (x1, y1, x2, y2) in buttons:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (220, 220, 220), -1)
        cv2.putText(frame, text, (x1 + 5, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # إظهار النافذة الرئيسية
    cv2.imshow("Sign Language Recognition", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
