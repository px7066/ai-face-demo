import cv2
import os
import webbrowser
import time
from datetime import datetime

# --- 配置 ---
THRESHOLD = 65  # 判定阈值，可根据控制台输出微调
VOTE_WINDOW = 10  # 判定窗口：连续10帧
html_path = "file://" + os.path.abspath("warning.html")
SAVE_DIR = "evidence_captures"

if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)

# 加载模型
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer_v2.yml')
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
last_trigger_time = 0
detection_history = []  # 存储最近几帧的判定结果

while True:
    ret, frame = cap.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # 识别时也必须进行同样的均衡化处理

    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    current_frame_status = "NONE"  # NONE, OWNER, INTRUDER

    for (x, y, w, h) in faces:
        id_num, confidence = recognizer.predict(gray[y:y + h, x:x + w])

        # 输出 confidence 方便你调试寻找最佳阈值
        # print(f"ID: {id_num}, Conf: {confidence}")

        if id_num == 1 and confidence < THRESHOLD:
            current_frame_status = "OWNER"
            color = (0, 255, 0)
        else:
            current_frame_status = "INTRUDER"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # --- 核心优化：投票逻辑 ---
    if current_frame_status != "NONE":
        detection_history.append(current_frame_status)
        if len(detection_history) > VOTE_WINDOW:
            detection_history.pop(0)

    # 如果最近窗口内，入侵者比例超过 70%，且满足冷却时间，则报警
    intruder_count = detection_history.count("INTRUDER")
    if intruder_count > (VOTE_WINDOW * 0.7):
        curr_ts = time.time()
        if curr_ts - last_trigger_time > 15:  # 15秒内不重复报警
            # 1. 抓拍
            fname = os.path.join(SAVE_DIR, f"ALERT_{datetime.now().strftime('%H%M%S')}.jpg")
            cv2.imwrite(fname, frame)
            # 2. 弹窗
            webbrowser.open(html_path)
            last_trigger_time = curr_ts
            detection_history = []  # 清空历史，重新判定

    cv2.imshow('Cyber Guardian V2', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()