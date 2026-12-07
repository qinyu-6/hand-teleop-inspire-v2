"""
摄像头输入适配器：带预热缓冲与首帧延迟标定功能
含：五指可视化 + 4/20 对调校正 + 按手指阈值 EMA 状态 + TipDiag + middle TIP 向掌心推（实验）
"""
from collections import deque
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from openni import openni2
import time

REDIST_PATH = str(Path(__file__).resolve().parent / "OpenNI-Linux-x64-2.3" / "Redist")
COLOR_DEVICE = 2 

Y_OFFSET = 0
SAMPLE_RADIUS = 3
Z_HISTORY_LEN = 10
MIN_VALID_Z_MM = 500
MAX_VALID_Z_MM = 1400
MAX_JUMP_MM = 500
UNLOCK_FRAMES = 8
FAR_Z_MAX_MM = 2500.0

SCALE_XY = 3.0    
DEPTH_SCALE = 1.5 
SHOW_DEBUG_VIEW = True

FINGER_CHAINS = {
    "thumb":  (1, 2, 3, 4),
    "index":  (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring":   (13, 14, 15, 16),
    "pinky":  (17, 18, 19, 20),
}

LEN_EMA_ALPHA = 0.25

LEN_CURLED_TH = {
    "thumb":  0.75,
    "index":  0.80,
    "middle": 0.78,
    "ring":   0.68,
    "pinky":  0.72,
}
LEN_STRAIGHT_TH = {
    "thumb":  0.90,
    "index":  0.90,
    "middle": 0.90,
    "ring":   0.85,
    "pinky":  0.85,
}

# ---- TIP 向掌心推（实验，只对 middle） ----
PUSH_MIN_D_PALM = 40.0   # 指尖到掌心像素距离超过此值才推
PUSH_FRACTION = 0.4      # 每帧向掌心靠近 40%


class CameraInputAdapter:
    def __init__(self, camera_id=COLOR_DEVICE):
        openni2.initialize(REDIST_PATH)
        
        self._dev = openni2.Device.open_any()
        self._depth_stream = self._dev.create_depth_stream()
        self._depth_stream.start()
        
        if self._dev.is_image_registration_mode_supported(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR):
            self._dev.set_image_registration_mode(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR)

        self._cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False, 
            max_num_hands=1,
            model_complexity=0, 
            min_detection_confidence=0.5, 
            min_tracking_confidence=0.5,
        )
        self._mp_draw = mp.solutions.drawing_utils

        self._z_history = deque(maxlen=Z_HISTORY_LEN)
        self._pending_vals = deque(maxlen=UNLOCK_FRAMES)
        self._last_smoothed_z = 0.0
        self._anchor_z_mm = 0.0
        self._anchor_hand_size = 0.0

        self._latest_landmarks_21x3 = None
        self._latest_wrist_pos_m = None
        self._latest_pinch = None
        
        self._initial_depth = None
        self._initial_wrist_x = None
        self._initial_wrist_y = None

        self._warmup_frames = 30
        self._warmup_count = 0
        self._calib_start_time = None
        self._calib_lengths = []
        
        self._base_lengths = None
        self._base_chain_segs = None
        self._frame_count = 0
        self._last_fps_time = time.time()

        self._latest_index_flexion = 0.0

        self._len_ema = {n: None for n in FINGER_CHAINS}
        self._len_state = {n: 1 for n in FINGER_CHAINS}

    def _sample_depth_median(self, depth_mm, cx, cy, radius=SAMPLE_RADIUS):
        h, w = depth_mm.shape
        x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
        patch = depth_mm[y0:y1, x0:x1]
        valid = patch[patch > 0]
        if valid.size == 0: return 0.0
        return float(np.median(valid))

    def _sample_multi_point(self, depth_mm, points):
        vals = []
        h, w = depth_mm.shape
        for (px, py) in points:
            if not (0 <= px < w and 0 <= py < h): continue
            v = self._sample_depth_median(depth_mm, px, py)
            if MIN_VALID_Z_MM <= v <= MAX_VALID_Z_MM:
                vals.append(v)
        if not vals: return 0.0
        return float(np.median(vals))

    @staticmethod
    def _px_dist(a, b, w, h):
        d = (a - b) * np.array([w, h])
        return float(np.linalg.norm(d))

    @staticmethod
    def _chain_segs(lm, chain):
        pts = lm[list(chain), :2]
        return tuple(float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(chain) - 1))

    @staticmethod
    def _chain_total(lm, chain):
        return float(sum(CameraInputAdapter._chain_segs(lm, chain)))

    def _swap_thumb_pinky_if_needed(self, lm, w, h):
        tip_thumb = lm[4, :2]
        ip_thumb  = lm[3, :2]
        tip_pinky = lm[20, :2]
        dip_pinky = lm[19, :2]

        d_4_3   = self._px_dist(tip_thumb, ip_thumb, w, h)
        d_4_19  = self._px_dist(tip_thumb, dip_pinky, w, h)
        d_20_19 = self._px_dist(tip_pinky, dip_pinky, w, h)
        d_20_3  = self._px_dist(tip_pinky, ip_thumb, w, h)

        swapped = (d_4_19 < d_4_3) and (d_20_3 < d_20_19)
        if swapped:
            lm[[4, 20]] = lm[[20, 4]]
        return swapped

    @staticmethod
    def _finger_flexion(lm, chain):
        pts = lm[list(chain), :2]
        segs = np.diff(pts, axis=0)
        angles = []
        for i in range(len(segs) - 1):
            a, b = segs[i], segs[i + 1]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na < 1e-6 or nb < 1e-6:
                angles.append(0.0); continue
            c = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
            angles.append(float(np.arccos(c)))
        return float(np.mean(angles)) / np.pi

    def _update_len_states(self, lm):
        if self._base_chain_segs is None:
            return None, None
        for name, chain in FINGER_CHAINS.items():
            cur = self._chain_total(lm, chain)
            base = sum(self._base_chain_segs[name])
            ratio = cur / max(base, 1e-6)

            prev = self._len_ema[name]
            ema = ratio if prev is None else (LEN_EMA_ALPHA * ratio + (1 - LEN_EMA_ALPHA) * prev)
            self._len_ema[name] = ema

            if ema < LEN_CURLED_TH[name]:
                self._len_state[name] = 0
            elif ema > LEN_STRAIGHT_TH[name]:
                self._len_state[name] = 1
        return dict(self._len_ema), dict(self._len_state)

    def poll(self) -> bool:
        ret, color = self._cap.read()
        if not ret: return False
        dframe = self._depth_stream.read_frame()
        depth = np.frombuffer(dframe.get_buffer_as_uint16(), dtype=np.uint16)
        depth = depth.reshape((dframe.height, dframe.width)).astype(np.float32)

        if SHOW_DEBUG_VIEW: vis = color.copy()

        if self._warmup_count < self._warmup_frames:
            self._warmup_count += 1
            if SHOW_DEBUG_VIEW:
                cv2.putText(vis, f"System Warming Up... ({self._warmup_count}/{self._warmup_frames})", 
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("Camera Input", vis)
                cv2.waitKey(1)
            return False

        rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        if not results.multi_hand_landmarks:
            self._latest_wrist_pos_m = None
            if SHOW_DEBUG_VIEW:
                cv2.putText(vis, "NO HAND", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("Camera Input", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'): raise KeyboardInterrupt
            return False

        lm = results.multi_hand_landmarks[0]
        h, w = color.shape[:2]
        
        raw_landmarks = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)

        tip_indices = [4, 8, 12, 16, 20]
        
        if self._base_lengths is None:
            if self._calib_start_time is None:
                self._calib_start_time = time.time()
            elapsed = time.time() - self._calib_start_time
            
            if SHOW_DEBUG_VIEW:
                for idx in tip_indices:
                    p = lm.landmark[idx]
                    cv2.circle(vis, (int(p.x * w), int(p.y * h)), 5, (255, 0, 0), -1)
                cv2.putText(vis, f"PLEASE OPEN PALM! Calibrating: {max(0, 2.0 - elapsed):.1f}s", 
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            if elapsed < 2.0:
                current_lengths = [np.linalg.norm(raw_landmarks[idx, :2] - raw_landmarks[0, :2]) for idx in tip_indices]
                self._calib_lengths.append(current_lengths)
            else:
                if len(self._calib_lengths) > 0:
                    self._base_lengths = np.percentile(np.array(self._calib_lengths), 90, axis=0)
                    self._base_chain_segs = {}
                    for name, chain in FINGER_CHAINS.items():
                        self._base_chain_segs[name] = self._chain_segs(raw_landmarks, chain)

                    print("[Calibration Success] Base total lengths (thumb/index/middle/ring/pinky):")
                    print(f"  {self._base_lengths}")
                    print("[Calibration Success] Base chain segs per finger (seg1,seg2,seg3):")
                    for name, segs in self._base_chain_segs.items():
                        print(f"  {name}: {tuple(round(s, 1) for s in segs)}")
                else:
                    self._calib_start_time = None
            
            if SHOW_DEBUG_VIEW:
                cv2.imshow("Camera Input", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'): raise KeyboardInterrupt
            return False

        swapped = self._swap_thumb_pinky_if_needed(raw_landmarks, w, h)

        ema_dict, state_dict = self._update_len_states(raw_landmarks)

        if ema_dict is not None:
            if self._frame_count % 5 == 0:
                print("[StateDiag] " + "  ".join(
                    f"{n[:3]}:ema={ema_dict[n]:.2f},st={state_dict[n]}"
                    for n in ("thumb", "index", "middle", "ring", "pinky")
                ))
            if SHOW_DEBUG_VIEW:
                txt1 = (f"ema: T={ema_dict['thumb']:.2f} I={ema_dict['index']:.2f} "
                        f"M={ema_dict['middle']:.2f} R={ema_dict['ring']:.2f} P={ema_dict['pinky']:.2f}")
                txt2 = (f"st : T={ema_dict['thumb']:.0f} I={state_dict['index']} "
                        f"M={state_dict['middle']} R={state_dict['ring']} P={state_dict['pinky']}")
                cv2.putText(vis, txt1, (10, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                cv2.putText(vis, txt2, (10, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

            # ---- TipDiag：st=0 的指尖到腕/掌的像素距离 ----
            for name, tip_idx in [("index", 8), ("middle", 12), ("ring", 16), ("pinky", 20)]:
                if state_dict[name] == 0:
                    d_wrist = float(np.linalg.norm((raw_landmarks[tip_idx, :2] - raw_landmarks[0, :2]) * np.array([w, h])))
                    d_palm  = float(np.linalg.norm((raw_landmarks[tip_idx, :2] - raw_landmarks[9, :2]) * np.array([w, h])))
                    print(f"[TipDiag] {name}: st=0 d_wrist={d_wrist:.0f} d_palm={d_palm:.0f}")

        # ---- 实验：只对 middle 的 TIP 向掌心推 ----
        if state_dict is not None and state_dict["middle"] == 0:
            palm_pt = raw_landmarks[9, :2].copy()
            tip = raw_landmarks[12, :2]
            d_palm = float(np.linalg.norm((tip - palm_pt) * np.array([w, h])))
            if d_palm > PUSH_MIN_D_PALM:
                raw_landmarks[12, :2] = tip + (palm_pt - tip) * PUSH_FRACTION

        if SHOW_DEBUG_VIEW:
            tx, ty = int(raw_landmarks[4, 0] * w), int(raw_landmarks[4, 1] * h)
            cv2.circle(vis, (tx, ty), 8, (0, 255, 0), 2)
            cv2.putText(vis, "T", (tx + 8, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            px, py = int(raw_landmarks[20, 0] * w), int(raw_landmarks[20, 1] * h)
            cv2.circle(vis, (px, py), 8, (255, 255, 0), 2)
            cv2.putText(vis, "P", (px + 8, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            ix, iy = int(raw_landmarks[8, 0] * w), int(raw_landmarks[8, 1] * h)
            cv2.circle(vis, (ix, iy), 8, (0, 255, 255), 2)
            cv2.putText(vis, "I", (ix + 8, iy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            # middle TIP 用红点标出（推之后的位置）
            mx, my = int(raw_landmarks[12, 0] * w), int(raw_landmarks[12, 1] * h)
            cv2.circle(vis, (mx, my), 6, (0, 0, 255), -1)
            cv2.putText(vis, "M", (mx + 6, my), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            d_4_20 = float(np.linalg.norm((raw_landmarks[4, :2] - raw_landmarks[20, :2]) * np.array([w, h])))
            fx_idx = self._finger_flexion(raw_landmarks, (5, 6, 7, 8))
            tag = "SWAPPED" if swapped else ""
            diag_color = (0, 0, 255) if swapped else (0, 255, 255)
            cv2.putText(vis, f"d(4,20)={d_4_20:.0f}px {tag}  fx_idx={fx_idx:.2f}", (10, 84),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, diag_color, 1)

        for i, idx in enumerate(tip_indices):
            current_len = np.linalg.norm(raw_landmarks[idx, :2] - raw_landmarks[0, :2])
            base_len = self._base_lengths[i]
            ratio_thresh = 0.45 if idx == 4 else 0.6
            if current_len < base_len * ratio_thresh:
                direction = raw_landmarks[idx, :2] - raw_landmarks[0, :2]
                if np.linalg.norm(direction) > 1e-5:
                    new_pos = raw_landmarks[0, :2] + direction * 0.3
                    raw_landmarks[idx, 0] = new_pos[0]
                    raw_landmarks[idx, 1] = new_pos[1]
                    if SHOW_DEBUG_VIEW:
                        cv2.circle(vis, (int(new_pos[0]*w), int(new_pos[1]*h)), 5, (0, 0, 255), -1)

        self._latest_index_flexion = self._finger_flexion(raw_landmarks, (5, 6, 7, 8))
        self._latest_landmarks_21x3 = raw_landmarks

        thumb_tip = self._latest_landmarks_21x3[4, :2]
        index_tip = self._latest_landmarks_21x3[8, :2]
        self._latest_pinch = float(np.linalg.norm(thumb_tip - index_tip))

        idx_list = [0, 1, 5, 9, 13, 17]
        points = []
        for idx in idx_list:
            p = self._latest_landmarks_21x3[idx]
            points.append((int(p[0] * w), int(p[1] * h) + Y_OFFSET))

        wrist = self._latest_landmarks_21x3[0]
        cx, cy = int(wrist[0] * w), int(wrist[1] * h)
        
        mid_mcp = self._latest_landmarks_21x3[9]
        hx, hy = int(mid_mcp[0] * w), int(mid_mcp[1] * h)
        hand_size_px = float(np.hypot(hx - cx, hy - cy))

        z_mm = self._sample_multi_point(depth, points)

        if MIN_VALID_Z_MM <= z_mm <= MAX_VALID_Z_MM:
            self._anchor_z_mm = z_mm
            self._anchor_hand_size = hand_size_px
            prev = self._last_smoothed_z * 1000.0 if self._last_smoothed_z > 0 else z_mm
            if abs(z_mm - prev) < MAX_JUMP_MM:
                self._z_history.append(z_mm)
                self._pending_vals.clear()
            else:
                self._pending_vals.append(z_mm)
                if len(self._pending_vals) == UNLOCK_FRAMES:
                    spread = max(self._pending_vals) - min(self._pending_vals)
                    if spread < MAX_JUMP_MM:
                        self._z_history.clear()
                        self._z_history.extend(self._pending_vals)
                        self._pending_vals.clear()
        else:
            if self._anchor_z_mm > 0 and self._anchor_hand_size > 0 and hand_size_px > 0:
                ratio = self._anchor_hand_size / hand_size_px
                z_far = min(self._anchor_z_mm * ratio, FAR_Z_MAX_MM)
                if z_far >= MAX_VALID_Z_MM:
                    self._z_history.append(z_far)

        if len(self._z_history) > 0:
            self._last_smoothed_z = float(np.median(self._z_history)) / 1000.0

        if self._last_smoothed_z <= 0:
            self._latest_wrist_pos_m = None
            return False

        if self._initial_depth is None:
            self._initial_depth = self._last_smoothed_z
            self._initial_wrist_x = wrist[0]
            self._initial_wrist_y = wrist[1]

        delta_z = self._last_smoothed_z - self._initial_depth
        x_m = -delta_z * DEPTH_SCALE      
        y_m = (wrist[0] - self._initial_wrist_x) * SCALE_XY  
        z_m = -(wrist[1] - self._initial_wrist_y) * SCALE_XY  

        self._latest_wrist_pos_m = np.array([x_m, y_m, z_m], dtype=np.float64)

        self._frame_count += 1
        if time.time() - self._last_fps_time > 1.0:
            print(f"[Camera FPS] {self._frame_count}")
            self._frame_count = 0
            self._last_fps_time = time.time()

        if SHOW_DEBUG_VIEW:
            self._mp_draw.draw_landmarks(vis, lm, self._mp_hands.HAND_CONNECTIONS)
            cv2.putText(vis, f"delta_pos=({x_m:.2f},{y_m:.2f},{z_m:.2f})", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.imshow("Camera Input", vis)
            if cv2.waitKey(1) & 0xFF == ord('q'): raise KeyboardInterrupt
        return True

    def get_wrist_pose(self, side="right"):
        if self._latest_wrist_pos_m is None: return None
        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return self._latest_wrist_pos_m.copy(), quat

    def get_landmarks_mediapipe(self, side="right"):
        return self._latest_landmarks_21x3

    def get_pinch_distance(self, side="right"):
        return self._latest_pinch

    def get_index_flexion(self, side="right"):
        return self._latest_index_flexion

    def get_finger_states(self, side="right"):
        return dict(self._len_state)

    def stop(self):
        self._cap.release()
        self._depth_stream.stop()
        openni2.unload()
        self._hands.close()
        cv2.destroyAllWindows()