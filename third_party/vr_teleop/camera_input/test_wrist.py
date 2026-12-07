import cv2
import numpy as np
from camera_tracker import CameraTracker


tracker = CameraTracker(camera_id=2)
if not tracker.cap.isOpened():
    print("ERROR: 无法打开 /dev/video2")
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

        pos, quat = tracker.get_wrist_pose()
        if pos is not None:
            text = f"pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})"
            cv2.putText(frame, text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            lm = tracker.get_landmarks_mediapipe()
            h, w = frame.shape[:2]
            cx, cy = int(lm[0, 0] * w), int(lm[0, 1] * h)
            cv2.drawMarker(frame, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

        cv2.imshow("Wrist Pose", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    tracker.release()