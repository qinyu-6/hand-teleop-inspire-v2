import cv2
from camera_tracker import CameraTracker

tracker = CameraTracker(camera_id=2)
if not tracker.cap.isOpened():
    print("ERROR: 无法打开 /dev/video2，换 camera_id=3 或 0 再试")
    raise SystemExit(1)

print("按 q 退出")
try:
    while True:
        if not tracker.update():
            print("读帧失败")
            break
        frame = tracker.get_annotated_frame()
        if frame is None:
            break
        lm = tracker.get_landmarks_mediapipe()
        if lm is not None:
            pinch = tracker.get_pinch_distance()
            cv2.putText(frame, f"pinch={pinch:.3f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Astra Pro Hand Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    tracker.release()
