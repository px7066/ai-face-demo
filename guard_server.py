import cv2
import asyncio
import websockets
import json
import threading

# --- 核心配置 ---
# 确保你之前生成的模型文件路径正确
MODEL_PATH = 'trainer_v2.yml'
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# 全局状态
current_status = "SAFE"


async def status_provider(websocket):
    """WebSocket 处理函数：实时推送状态"""
    global current_status
    try:
        while True:
            await websocket.send(json.dumps({"status": current_status}))
            await asyncio.sleep(0.05)  # 20fps 的推送速度，非常丝滑
    except websockets.exceptions.ConnectionClosed:
        pass


def camera_worker():
    """摄像头识别线程：独立运行，不阻塞网络"""
    global current_status
    cap = cv2.VideoCapture(0)

    # 滑动窗口机制：连续 5 帧判定为入侵才切换状态，避免 Low 感的闪烁
    buffer = []

    while True:
        ret, frame = cap.read()
        if not ret: break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        frame_result = "SAFE"
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                id_num, confidence = recognizer.predict(gray[y:y + h, x:x + w])
                # 根据你之前的反馈，调整阈值（通常 60 左右）
                if not (id_num == 1 and confidence < 60):
                    frame_result = "ALERT"
                    break
        else:
            # 没人脸也视为安全（或者你可以改成没人就 ALERT）
            frame_result = "SAFE"

        # 平滑处理逻辑
        buffer.append(frame_result)
        if len(buffer) > 5: buffer.pop(0)

        # 只有当最近 5 帧里入侵次数占多数，才触发咆哮
        current_status = "ALERT" if buffer.count("ALERT") > 3 else "SAFE"

        # 预览窗（正式运行时可删掉）
        color = (0, 0, 255) if current_status == "ALERT" else (0, 255, 0)
        cv2.putText(frame, f"STATUS: {current_status}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imshow('Face Logic Monitor', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break


async def main():
    """主异步入口：修复 RuntimeError 的核心"""
    # 启动摄像头线程
    threading.Thread(target=camera_worker, daemon=True).start()

    # 启动 WebSocket Server
    async with websockets.serve(status_provider, "localhost", 8765):
        print("🚀 高级猫咪后端已就绪: ws://localhost:8765")
        await asyncio.Future()  # 保持运行


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass