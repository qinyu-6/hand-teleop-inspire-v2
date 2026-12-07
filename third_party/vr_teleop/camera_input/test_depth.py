"""
Astra Pro 深度采样测试：在彩色图上检测手腕，读取该像素对应的深度值。
"""

import cv2
import numpy as np
import mediapipe as mp
from pyorbbecsdk import Pipeline, Config, OBSensorType, OBFormat, OBAlignMode


def frame_to_bgr(color_frame):
    """将 SDK 彩色帧转成 OpenCV BGR 图像。"""
    width = color_frame.get_width()
    height = color_frame.get_height()
    data = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
    # Astra Pro 彩色流常见格式为 RGB 或 MJPG/YUYV，这里按 RGB 处理
    fmt = color_frame.get_format()
    if fmt == OBFormat.RGB:
        img = data.reshape((height, width, 3))
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif fmt == OBFormat.MJPG:
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    else:
        # 其他格式先返回 None，打印格式供排查
        print(f"Unsupported color format: {fmt}")
        return None


def main():
    # 1. 初始化 SDK 和 MediaPipe
    pipeline = Pipeline()
    config = Config()

    # 获取默认彩色流配置
    color_profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    color_profile = color_profiles.get_default_video_stream_profile()
    config.enable_stream(color_profile)

    # 获取默认深度流配置
    depth_profiles = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    depth_profile = depth_profiles.get_default_video_stream_profile()
    config.enable_stream(depth_profile)

    # 软件对齐：深度对齐到彩色
    config.set_align_mode(OBAlignMode.ALIGN_D2C_SW)
    pipeline.start(config)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    mp_draw = mp.solutions.drawing_utils

    print("按 q 退出")

    try:
        while True:
            frames = pipeline.wait_for_frames(1000)
            if frames is None:
                continue

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if color_frame is None or depth_frame is None:
                continue

            color_img = frame_to_bgr(color_frame)
            if color_img is None:
                continue

            # 2. 深度数据转 numpy（单位：毫米）
            depth_w = depth_frame.get_width()
            depth_h = depth_frame.get_height()
            depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
            depth_data = depth_data.reshape((depth_h, depth_w))
            scale = depth_frame.get_depth_scale()
            depth_mm = depth_data.astype(np.float32) * scale

            # 3. MediaPipe 检测手腕
            rgb = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(color_img, lm, mp_hands.HAND_CONNECTIONS)

                h, w = color_img.shape[:2]
                wrist = lm.landmark[0]
                cx = int(wrist.x * w)
                cy = int(wrist.y * h)

                # 4. 在对齐后的深度图上采样
                if 0 <= cx < depth_w and 0 <= cy < depth_h:
                    z_mm = float(depth_mm[cy, cx])
                    if z_mm > 0:
                        cv2.circle(color_img, (cx, cy), 12, (0, 0, 255), 2)
                        cv2.putText(
                            color_img,
                            f"WRIST  {z_mm/1000.0:.3f} m",
                            (cx + 15, cy),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2,
                        )
                        print(f"wrist pixel=({cx},{cy})  depth={z_mm/1000.0:.3f} m")
                    else:
                        cv2.putText(color_img, "WRIST  no depth", (cx + 15, cy),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("Astra Depth Sample", color_img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        pipeline.stop()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()