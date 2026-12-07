"""
摄像头手部追踪适配器，模拟 vr_teleop 的 VR 输入格式。
输出与 udp_socket / avp_input 对齐的接口：
  - get_wrist_pose(side) -> (position, quaternion)
  - get_landmarks_mediapipe(side) -> (21,3)
  - get_pinch_distance(side) -> float
"""

import collections
import cv2
import mediapipe as mp
import numpy as np


class CameraTracker:
    def __init__(self, camera_id=0, width=640, height=480):
        self.cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.mp_draw = mp.solutions.drawing_utils

        self._latest_landmarks = None
        self._latest_handedness = None
        self._last_frame = None

        # 手腕位置平滑缓存
        self._pos_history = collections.deque(maxlen=5)

        self._read_frame()

    def _read_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return False
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        if results.multi_hand_landmarks:
            self._latest_landmarks = results.multi_hand_landmarks[0]
            self._latest_handedness = results.multi_handedness[0]
        else:
            self._latest_landmarks = None
        self._last_frame = frame
        return True

    def update(self):
        """每帧调用一次，驱动摄像头采集与检测。"""
        return self._read_frame()

    def get_landmarks_mediapipe(self, side="right"):
        """返回 (21,3) 的归一化关键点，格式与 MediaPipe 一致。"""
        if self._latest_landmarks is None:
            return None
        lm = self._latest_landmarks.landmark
        return np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)

    def get_pinch_distance(self, side="right"):
        """拇指尖(4)与食指尖(8)的归一化距离，用于夹爪开合。"""
        pts = self.get_landmarks_mediapipe(side)
        if pts is None:
            return 0.0
        thumb_tip = pts[4, :2]
        index_tip = pts[8, :2]
        return float(np.linalg.norm(thumb_tip - index_tip))

    def get_wrist_pose(self, side="right"):
        """
        返回 (position, quaternion)。
        position: 米制，粗略映射到机器人工作空间。
        quaternion: 占位单位四元数，姿态后续再做。
        """
        pts = self.get_landmarks_mediapipe(side)
        if pts is None:
            return None, None

        wrist = pts[0]

        SCALE_XY = 0.6
        SCALE_Z = 0.3
        pos = np.array([
            (wrist[2] - 0.0) * SCALE_Z,      # x: 深度方向（后续用 Astra 深度替换）
            (wrist[0] - 0.5) * SCALE_XY,     # y: 图像左右
            -(wrist[1] - 0.5) * SCALE_XY,    # z: 图像上下，取负让“手向上=z 增大”
        ], dtype=np.float32)

        # 最近 5 帧均值平滑
        self._pos_history.append(pos)
        smooth_pos = np.mean(np.stack(self._pos_history), axis=0)

        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return smooth_pos, quat

    def get_annotated_frame(self):
        """返回带关键点标注的图像，供 cv2.imshow 调试。"""
        frame = self._last_frame.copy() if self._last_frame is not None else None
        if frame is not None and self._latest_landmarks is not None:
            self.mp_draw.draw_landmarks(
                frame, self._latest_landmarks, self.mp_hands.HAND_CONNECTIONS
            )
        return frame

    def release(self):
        self.cap.release()
        self.hands.close()
        cv2.destroyAllWindows()