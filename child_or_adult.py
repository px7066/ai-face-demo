import cv2
from ultralytics import YOLO
from deepface import DeepFace
import os

# 加载 YOLOv8 模型
model = YOLO('yolov8n.pt')


def identify_person_type(frame, box_coords):
    x1, y1, x2, y2 = box_coords
    # 裁剪出人的区域（尽可能包含头部）
    face_img = frame[max(0, y1):min(y2, frame.shape[0]),
    max(0, x1):min(x2, frame.shape[1])]

    try:
        # 使用 DeepFace 分析年龄
        # enforce_detection=False 是为了防止没抓拍到正脸时程序崩溃
        analysis = DeepFace.analyze(face_img, actions=['age'], enforce_detection=False)
        # DeepFace 返回的是一个列表（因为可能有张脸）
        estimated_age = analysis[0]['age']
        return estimated_age
    except Exception as e:
        return None


# --- 主循环部分 ---
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    results = model(frame, stream=True, verbose=False)

    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:  # 检测到人
                coords = map(int, box.xyxy[0])
                x1, y1, x2, y2 = list(coords)

                # 调用年龄识别
                age = identify_person_type(frame, (x1, y1, x2, y2))

                if age is not None:
                    label = "Child" if age < 18 else "Adult"
                    color = (0, 255, 255) if age < 18 else (255, 255, 0)

                    # 绘制结果
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} (~{age}s)", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow('Age-Aware Monitor', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()