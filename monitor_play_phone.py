import cv2
from ultralytics import YOLO
import time
import os


def start_advanced_monitoring():
    model = YOLO('yolov8n.pt')
    evidence_path = "video_evidence"
    if not os.path.exists(evidence_path): os.makedirs(evidence_path)

    cap = cv2.VideoCapture(0)
    fps, width, height = 20, int(cap.get(3)), int(cap.get(4))

    recording = False
    out = None
    video_duration = 5  # 缓冲时间
    record_end_time = 0

    print("监控已启动：【人+手机】同时在场模式...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        results = model(frame, stream=True, verbose=False)

        person_present = False
        phone_present = False
        annotated_frame = frame.copy()

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = box.conf[0]

                if conf > 0.5:
                    # 获取坐标
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    # 检测到人
                    if cls_id == 0:
                        person_present = True
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)  # 蓝色框标人
                        cv2.putText(annotated_frame, "Person", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (255, 0, 0), 2)

                    # 检测到手机
                    if cls_id == 67:
                        phone_present = True
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)  # 红色框标手机
                        cv2.putText(annotated_frame, "Phone", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255),
                                    2)

        # 核心判断：必须人+手机都在
        is_violating = person_present and phone_present

        current_time = time.time()

        if is_violating:
            if not recording:
                recording = True
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(evidence_path, f"evidence_{timestamp}.mp4")
                out = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
                print(f"🔴 抓拍中：检测到人正在使用手机")

            # 只要两者都在，就持续续期
            record_end_time = current_time + video_duration

        if recording:
            out.write(annotated_frame)

            # 停止录制逻辑：只要人走了，或者手机放下了，video_duration 秒后自动断开
            if current_time >= record_end_time:
                # 最后的二次确认逻辑：如果当前没有同时检测到人+机
                if not is_violating:
                    recording = False
                    out.release()
                    print("⚪ 危机解除（人已离开或手机已放下），录制结束。")

        # 实时显示（带两种颜色的框）
        cv2.imshow('Person + Phone Detection', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    if out: out.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_advanced_monitoring()