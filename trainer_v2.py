import cv2
import os
import numpy as np

# 初始化
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()

cap = cv2.VideoCapture(0)
samples, ids = [], []
count = 0

print("--- 开始录入优化 ---")
print("请缓慢转动头部：上下、左右、斜侧，并保持表情自然")

while count < 100:  # 增加样本量到100张
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 关键优化：直方图均衡化，解决光线忽明忽暗的问题
    gray = cv2.equalizeHist(gray)

    faces = face_cascade.detectMultiScale(gray, 1.1, 8, minSize=(100, 100))

    for (x, y, w, h) in faces:
        count += 1
        # 统一尺寸，有助于特征提取
        face_roi = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
        samples.append(face_roi)
        ids.append(1)

        # 实时反馈录入进度
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, f"Progress: {count}%", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    cv2.imshow('Training Data Collection', frame)
    if cv2.waitKey(100) & 0xFF == ord('q'): break  # 每100ms采集一次，增加多样性

print("\n正在生成高精度模型...")
recognizer.train(samples, np.array(ids))
recognizer.write('trainer_v2.yml')
print("优化模型已保存：trainer_v2.yml")
cap.release()
cv2.destroyAllWindows()