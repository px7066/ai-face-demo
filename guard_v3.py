import cv2
import numpy as np
import os

# 加载 DNN 人脸检测模型 (比 Haar 准确得多)
model_path = "res10_300x300_ssd_iter_140000.caffemodel"
config_path = "deploy.prototxt"
net = cv2.dnn.readNetFromCaffe(config_path, model_path)

# 加载 LBPH 识别器
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer_v2.yml')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break
    h, w = frame.shape[:2]

    # --- 步骤 1: 使用 DNN 进行高精度人脸检测 ---
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    for i in range(0, detections.shape[2]):
        confidence_detect = detections[0, 0, i, 2]

        # 过滤掉低于 0.7 置信度的“疑似人脸”（解决物品识别错误）
        if confidence_detect > 0.7:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x, y, x2, y2) = box.astype("int")

            # 边界检查
            x, y = max(0, x), max(0, y)
            x2, y2 = min(w, x2), min(h, y2)

            # --- 步骤 2: 身份识别 ---
            face_roi = cv2.cvtColor(frame[y:y2, x:x2], cv2.COLOR_BGR2GRAY)
            face_roi = cv2.equalizeHist(cv2.resize(face_roi, (200, 200)))

            id_num, confidence_id = recognizer.predict(face_roi)

            # 判定：半张脸通常会导致 confidence_id 变大 (比如 > 80)
            if confidence_id < 65:  # 此处阈值需根据实际测试微调
                label = f"Owner: {int(confidence_id)}"
                color = (0, 255, 0)
            else:
                label = "Intruder!"
                color = (0, 0, 255)
                # 执行你的抓拍与弹窗逻辑...

            cv2.rectangle(frame, (x, y), (x2, y2), color, 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imshow('Cyber Guard V3', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()