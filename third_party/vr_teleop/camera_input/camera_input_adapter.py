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


def find_astra_camera_id(default: int = COLOR_DEVICE) -> int:
    """Resolve the V4L2 index of Orbbec Astra Pro RGB camera, preferring capture node index==0."""
    v4l_root = Path("/sys/class/video4linux")
    if not v4l_root.is_dir():
        return default
    fallback = None
    candidates = sorted(
        v4l_root.glob("video*"),
        key=lambda p: int(p.name[5:]) if p.name[5:].isdigit() else 9999,
    )
    for node in candidates:
        suffix = node.name[5:]
        if not suffix.isdigit():
            continue
        idx_num = int(suffix)
        try:
            name = (node / "name").read_text(encoding="utf-8", errors="ignore").strip().lower()
        except OSError:
            continue
        if "astra" not in name and "orbbec" not in name:
            continue
        try:
            dev_index = (node / "index").read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            dev_index = "0"
        if dev_index == "0":
            return idx_num
        if fallback is None:
            fallback = idx_num
    return default if fallback is None else fallback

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
    "thumb":  0.85,
    "index":  0.78,
    "middle": 0.78,
    "ring":   0.75,
    "pinky":  0.75,
}
LEN_STRAIGHT_TH = {
    "thumb":  0.92,
    "index":  0.88,
    "middle": 0.88,
    "ring":   0.86,
    "pinky":  0.86,
}

_TIP_INDICES = (4, 8, 12, 16, 20)
_FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")
_BEND_CHAINS = {
    "thumb":  (0, 1, 2, 3, 4),
    "index":  (0, 5, 6, 7, 8),
    "middle": (0, 9, 10, 11, 12),
    "ring":   (0, 13, 14, 15, 16),
    "pinky":  (0, 17, 18, 19, 20),
}
_BEND_EMA_ALPHA = 0.35
_WORLD_EMA_ALPHA = 0.55

# Per-finger open-extension guard plateaus: ring/pinky allow slight tendon-coupling dip.
_EXT_BEND_PLATEAU = {
    "thumb":  0.22,
    "index":  0.25,
    "middle": 0.22,
    "ring":   0.38,
    "pinky":  0.38,
}
_EXT_BEND_SPAN = {
    "thumb":  0.50,
    "index":  0.55,
    "middle": 0.48,
    "ring":   0.50,
    "pinky":  0.50,
}
_EXT_LEN_RANGE = {
    "thumb":  (0.84, 0.95),
    "index":  (0.82, 0.94),
    "middle": (0.84, 0.94),
    "ring":   (0.76, 0.87),
    "pinky":  (0.78, 0.89),
}


class CameraInputAdapter:
    def __init__(self, camera_id=None):
        openni2.initialize(REDIST_PATH)
        
        self._dev = openni2.Device.open_any()
        self._depth_stream = self._dev.create_depth_stream()
        self._depth_stream.start()
        
        if self._dev.is_image_registration_mode_supported(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR):
            self._dev.set_image_registration_mode(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR)

        if camera_id is None:
            camera_id = find_astra_camera_id()
        print(f"[Camera] Opening V4L2 device /dev/video{camera_id}")
        self._cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False, 
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.5, 
            min_tracking_confidence=0.7,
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
        self._calib_bends = []

        self._base_lengths = None
        self._base_bends = None
        self._world_scale = 1.0
        self._world_ema = None
        self._base_chain_segs = None
        self._frame_count = 0
        self._last_fps_time = time.time()

        self._latest_index_flexion = 0.0

        self._len_ema = {n: None for n in FINGER_CHAINS}
        self._bend_ema = {n: None for n in FINGER_CHAINS}
        self._len_state = {n: 1 for n in FINGER_CHAINS}
        self._ext_alphas = {n: None for n in FINGER_CHAINS}
        self._out_len_state = dict(self._len_state)
        self._out_ext_alphas = {n: 0.0 for n in FINGER_CHAINS}
        self._smooth_out_alphas = None
        self._single4_latch = False
        self._s4_lp_ema = None
        self._s4_frac_ema = None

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

        # Do not swap when both thumb and pinky are curled close together under the palm.
        if self._px_dist(tip_thumb, tip_pinky, w, h) <= 45.0:
            return False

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

    @staticmethod
    def _finger_bend_3d(world_landmarks, chain_with_wrist):
        pts = world_landmarks[list(chain_with_wrist)]
        segs = np.diff(pts, axis=0)
        total = 0.0
        for j in range(len(segs) - 1):
            a, b = segs[j], segs[j + 1]
            na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            if na < 1e-6 or nb < 1e-6:
                continue
            cos_val = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
            total += float(np.arccos(cos_val))
        return total

    @staticmethod
    def _finger_only_bend_3d(world_landmarks, chain4):
        """Sum PIP+DIP 3D bend angles (excludes wrist->MCP knuckle angle that shifts in dorsal view)."""
        return CameraInputAdapter._finger_bend_3d(world_landmarks, chain4)

    @staticmethod
    def _straight_ratio_3d(world_landmarks, chain4):
        """3D chord-to-arc ratio ||tip - mcp|| / sum(||seg||), invariant to palm vs dorsal flip."""
        pts = world_landmarks[list(chain4)]
        chain_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        return float(np.linalg.norm(pts[-1] - pts[0])) / max(chain_len, 1e-6)

    def _swapped_ring_alpha(self, ema_dict, bend_plateau: float = 0.52):
        """Evaluate ring alpha when MediaPipe tracks ring onto the longer middle channel."""
        ex_bend_m = (
            max(0.0, self._bend_ema["middle"] - self._base_bends["middle"])
            if self._base_bends is not None and self._bend_ema["middle"] is not None
            else 0.0
        )
        sw_len = float(np.clip((ema_dict["middle"] - 0.79) / (0.88 - 0.79), 0.0, 1.0))
        sw_bend = float(np.clip(1.0 - (ex_bend_m - bend_plateau) / 0.42, 0.0, 1.0))
        return sw_len * sw_bend

    def _update_len_states(self, world_landmarks):
        if self._base_lengths is None:
            return None, None
        for i, name in enumerate(_FINGER_ORDER):
            tip_idx = _TIP_INDICES[i]
            cur = float(np.linalg.norm(world_landmarks[tip_idx] - world_landmarks[0]))
            base = float(self._base_lengths[i])
            ratio = cur / max(base, 1e-6)

            prev = self._len_ema[name]
            ema = ratio if prev is None else (LEN_EMA_ALPHA * ratio + (1 - LEN_EMA_ALPHA) * prev)
            self._len_ema[name] = ema

            if ema < LEN_CURLED_TH[name]:
                self._len_state[name] = 0
            elif ema > (0.91 if name == "middle" and self._len_state["index"] == 0 else LEN_STRAIGHT_TH[name]):
                self._len_state[name] = 1

            bend = self._finger_bend_3d(world_landmarks, _BEND_CHAINS[name])
            prev_b = self._bend_ema[name]
            bend_ema = bend if prev_b is None else (_BEND_EMA_ALPHA * bend + (1.0 - _BEND_EMA_ALPHA) * prev_b)
            self._bend_ema[name] = bend_ema

            if self._base_bends is not None:
                ex_bend = max(0.0, bend_ema - self._base_bends[name])
                plateau = _EXT_BEND_PLATEAU[name]
                span = _EXT_BEND_SPAN[name]
                len_lo, len_hi = _EXT_LEN_RANGE[name]
                s_bend = float(np.clip(1.0 - (ex_bend - plateau) / span, 0.0, 1.0))
                s_len = float(np.clip((ema - len_lo) / (len_hi - len_lo), 0.0, 1.0))
                raw_alpha = s_bend * s_len
                if name == "middle" and self._len_state["index"] == 0 and self._len_state["middle"] == 0:
                    raw_alpha *= 0.25
                prev_a = self._ext_alphas.get(name)
                self._ext_alphas[name] = raw_alpha if prev_a is None else (0.5 * raw_alpha + 0.5 * prev_a)
            else:
                self._ext_alphas[name] = 0.0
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
            self._world_ema = None
            self._smooth_out_alphas = None
            self._single4_latch = False
            self._s4_lp_ema = None
            self._s4_frac_ema = None
            if SHOW_DEBUG_VIEW:
                cv2.putText(vis, "NO HAND", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("Camera Input", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'): raise KeyboardInterrupt
            return False

        lm = results.multi_hand_landmarks[0]
        h, w = color.shape[:2]

        raw_landmarks = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
        if results.multi_hand_world_landmarks:
            wlm = results.multi_hand_world_landmarks[0]
            world_landmarks = np.array([[p.x, p.y, p.z] for p in wlm.landmark], dtype=np.float32)
        else:
            world_landmarks = raw_landmarks.copy()

        tip_indices = list(_TIP_INDICES)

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
                current_lengths = [float(np.linalg.norm(world_landmarks[idx] - world_landmarks[0])) for idx in tip_indices]
                current_bends = [self._finger_bend_3d(world_landmarks, _BEND_CHAINS[n]) for n in _FINGER_ORDER]
                self._calib_lengths.append(current_lengths)
                self._calib_bends.append(current_bends)
            else:
                if len(self._calib_lengths) > 0:
                    self._base_lengths = np.percentile(np.array(self._calib_lengths), 90, axis=0)
                    bends_p25 = np.percentile(np.array(self._calib_bends), 25, axis=0)
                    self._base_bends = {n: float(bends_p25[i]) for i, n in enumerate(_FINGER_ORDER)}
                    self._world_scale = float(np.clip(0.170 / max(float(self._base_lengths[2]), 1e-4), 0.90, 1.35))
                    print("[Calibration Success] Base 3D wrist->tip lengths (m):", np.round(self._base_lengths, 4),
                          f"scale={self._world_scale:.2f}")
                    print("[Calibration Success] Base 3D open bends (rad):",
                          {n: round(self._base_bends[n], 2) for n in _FINGER_ORDER})
                else:
                    self._calib_start_time = None

            if SHOW_DEBUG_VIEW:
                cv2.imshow("Camera Input", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'): raise KeyboardInterrupt
            return False

        swapped = self._swap_thumb_pinky_if_needed(raw_landmarks, w, h)
        if swapped:
            world_landmarks[[4, 20]] = world_landmarks[[20, 4]]

        if self._world_ema is None:
            self._world_ema = world_landmarks.copy()
        else:
            self._world_ema = _WORLD_EMA_ALPHA * world_landmarks + (1.0 - _WORLD_EMA_ALPHA) * self._world_ema
        world_landmarks = self._world_ema.copy()

        ema_dict, state_dict = self._update_len_states(world_landmarks)
        out_state = dict(state_dict) if state_dict is not None else dict(self._len_state)
        out_alphas = {n: (0.0 if v is None else float(v)) for n, v in self._ext_alphas.items()}

        if ema_dict is not None and state_dict is not None:
            palm2d = max(float(np.linalg.norm(raw_landmarks[9, :2] - raw_landmarks[0, :2])), 1e-4)
            lat_vec = raw_landmarks[17, :2] - raw_landmarks[5, :2]
            lat_span = float(np.linalg.norm(lat_vec))
            if lat_span >= 1e-5:
                lat_u = lat_vec / lat_span
                lat_proj = float(np.dot(raw_landmarks[12, :2] - raw_landmarks[9, :2], lat_u)) / palm2d
                tip12_frac = float(np.dot(raw_landmarks[12, :2] - raw_landmarks[5, :2], lat_u)) / lat_span
            else:
                lat_proj, tip12_frac = 0.0, 0.0
            d12_16 = float(np.linalg.norm(raw_landmarks[12, :2] - raw_landmarks[16, :2])) / palm2d
            ex_bend_m = (
                max(0.0, self._bend_ema["middle"] - self._base_bends["middle"])
                if self._base_bends is not None and self._bend_ema["middle"] is not None
                else 0.0
            )
            ex_bend_r = (
                max(0.0, self._bend_ema["ring"] - self._base_bends["ring"])
                if self._base_bends is not None and self._bend_ema["ring"] is not None
                else 0.0
            )

            # Targeted 4,5 (ring+pinky) disambiguation when index is curled and pinky is extended:
            # 1) [0,1,0,1] occurs when dorsal occlusion shifts ring(13..16) onto middle(9..12).
            # 2) [0,1,1,1] occurs when 4,5 leaks extension onto middle (<0.96 or middle pulled toward ring while index is curled).
            # Keep self._len_state / self._ext_alphas unswapped so frame-to-frame EMAs do not ping-pong to 0.5.
            if out_state["index"] == 0 and out_state["pinky"] == 1:
                if out_state["middle"] == 1 and out_state["ring"] == 0:
                    world_landmarks[[9, 10, 11, 12, 13, 14, 15, 16]] = world_landmarks[
                        [13, 14, 15, 16, 9, 10, 11, 12]
                    ]
                    out_state["middle"], out_state["ring"] = 0, 1
                    out_alphas["middle"], out_alphas["ring"] = (
                        out_alphas["ring"],
                        out_alphas["middle"],
                    )
                    out_alphas["ring"] = max(out_alphas["ring"], self._swapped_ring_alpha(ema_dict, bend_plateau=0.35))
                elif out_state["middle"] == 1 and out_state["ring"] == 1 and (
                    ema_dict["middle"] < 0.96
                    or (
                        ema_dict["index"] < 0.68
                        and (lat_proj >= -0.02 or d12_16 < 0.14 or ex_bend_m >= 0.35)
                    )
                ):
                    out_alphas["middle"] = 0.0
                    out_state["middle"] = 0

            # Targeted single-4 (ring only) disambiguation & straightening with Schmitt-trigger hysteresis:
            # Dorsal tracking can shift an isolated extended ring onto middle ([0,1,0,0]) with positive
            # knuckle-axis tip12 offset / fraction, or leave ring slightly below 0.86 due to tendon pull.
            # Latch prevents 3 <-> 4 flicker when head-on lateral projection fluctuates near 0.
            prev_lp = getattr(self, "_s4_lp_ema", None)
            prev_fr = getattr(self, "_s4_frac_ema", None)
            lp_ema = lat_proj if prev_lp is None else (0.5 * lat_proj + 0.5 * prev_lp)
            fr_ema = tip12_frac if prev_fr is None else (0.5 * tip12_frac + 0.5 * prev_fr)
            self._s4_lp_ema = lp_ema
            self._s4_frac_ema = fr_ema

            s4_latch = getattr(self, "_single4_latch", False)
            if out_state["index"] == 1 or out_state["pinky"] == 1 or ema_dict["index"] >= 0.72 or ema_dict["pinky"] >= 0.74:
                s4_latch = False
            elif out_state["middle"] == 0 and out_state["ring"] == 0 and ema_dict["middle"] < 0.80 and ema_dict["ring"] < 0.74:
                s4_latch = False
            elif s4_latch and lp_ema < -0.05 and fr_ema < 0.30:
                s4_latch = False

            if (
                out_state["index"] == 0
                and out_state["ring"] == 0
                and out_state["pinky"] == 0
                and ema_dict["index"] < 0.68
                and ema_dict["pinky"] < 0.72
                and (out_state["middle"] == 1 or (ema_dict["middle"] >= (0.82 if s4_latch else 0.86) and ex_bend_m <= 0.62))
            ):
                enter_4 = (
                    (ema_dict["ring"] >= 0.45 and lat_proj >= 0.03)
                    or (ema_dict["ring"] >= 0.45 and lp_ema >= 0.015 and fr_ema >= 0.36)
                    or (ema_dict["ring"] >= 0.45 and lat_proj >= -0.01 and tip12_frac >= 0.38 and fr_ema >= 0.36)
                )
                if s4_latch or enter_4:
                    s4_latch = True
                    world_landmarks[[9, 10, 11, 12, 13, 14, 15, 16]] = world_landmarks[
                        [13, 14, 15, 16, 9, 10, 11, 12]
                    ]
                    out_state["middle"], out_state["ring"] = 0, 1
                    out_alphas["middle"], out_alphas["ring"] = (
                        out_alphas["ring"],
                        out_alphas["middle"],
                    )
                    out_alphas["ring"] = max(out_alphas["ring"], self._swapped_ring_alpha(ema_dict, bend_plateau=0.56))
            elif (
                out_state["index"] == 0
                and out_state["middle"] == 0
                and out_state["pinky"] == 0
                and ema_dict["index"] < 0.68
                and ema_dict["middle"] < 0.72
                and ema_dict["pinky"] < 0.72
                and (out_state["ring"] == 1 or ema_dict["ring"] >= 0.80)
            ):
                s4_latch = True
                out_state["ring"] = 1
                lone_len = float(np.clip((ema_dict["ring"] - 0.75) / (0.82 - 0.75), 0.0, 1.0))
                lone_bend = float(np.clip(1.0 - (ex_bend_r - 0.82) / 0.38, 0.0, 1.0))
                out_alphas["ring"] = max(out_alphas["ring"], lone_len * lone_bend)

            self._single4_latch = s4_latch

            # Confirmed middle straightening for lone 3 (0,1,0,0) and 3,4 (0,1,1,0):
            # Only triggers when middle is already confirmed extended (st==1), avoiding curled 3,4 false triggers.
            if (
                not s4_latch
                and out_state["index"] == 0
                and out_state["middle"] == 1
                and out_state["pinky"] == 0
                and ema_dict["index"] < 0.70
                and ema_dict["pinky"] < 0.72
                and (out_state["ring"] == 1 or ema_dict["ring"] < 0.72)
            ):
                lone3_len = float(np.clip((ema_dict["middle"] - 0.86) / (0.915 - 0.86), 0.0, 1.0))
                lone3_bend = float(np.clip(1.0 - (ex_bend_m - 0.52) / 0.35, 0.0, 1.0))
                out_alphas["middle"] = max(out_alphas["middle"], lone3_len * lone3_bend)

            # Neighbor-coupled ring straightening for 4,5 (middle curled) and 2,3,4 / 3,4 (pinky curled):
            # A curled neighbor pulls ring slightly forward (ema ~0.79-0.86, ex_bend ~0.35-0.75 rad).
            if (
                out_state["ring"] == 0
                and (
                    (out_state["middle"] == 1 and out_state["pinky"] == 0 and ema_dict["ring"] >= 0.81 and ex_bend_r <= 0.50)
                    or (
                        out_state["index"] == 0
                        and out_state["middle"] == 0
                        and out_state["pinky"] == 1
                        and out_alphas["pinky"] >= 0.65
                        and ema_dict["ring"] >= 0.80
                        and ex_bend_r <= 0.50
                    )
                )
            ):
                out_state["ring"] = 1

            if out_state["ring"] == 1 and out_state["middle"] != out_state["pinky"]:
                coupled_len = float(np.clip((ema_dict["ring"] - 0.75) / (0.82 - 0.75), 0.0, 1.0))
                coupled_bend = float(np.clip(1.0 - (ex_bend_r - 0.72) / 0.32, 0.0, 1.0))
                out_alphas["ring"] = max(out_alphas["ring"], coupled_len * coupled_bend)

            # Dorsal / cross-orientation 4-finger & 5-finger (12345) full-extension guard:
            # Flipping from palm calibration to dorsal open shifts wrist->tip (~0.78-0.88) and
            # knuckle angle, keeping raw alphas for 2,3,4 low even when all fingers are straight.
            sr3 = {n: self._straight_ratio_3d(world_landmarks, FINGER_CHAINS[n]) for n in _FINGER_ORDER}
            fb = {n: self._finger_only_bend_3d(world_landmarks, FINGER_CHAINS[n]) for n in _FINGER_ORDER}
            if all(
                sr3[n] >= 0.905 and fb[n] <= 1.02 and ema_dict[n] >= 0.77
                for n in ("index", "middle", "ring", "pinky")
            ):
                thumb_straight = sr3["thumb"] >= 0.92 and fb["thumb"] <= 0.95 and ema_dict["thumb"] >= 0.80
                targets = _FINGER_ORDER if thumb_straight else ("index", "middle", "ring", "pinky")
                for n in targets:
                    out_state[n] = 1
                    a_sr = float(np.clip((sr3[n] - 0.89) / (0.935 - 0.89), 0.0, 1.0))
                    a_fb = float(np.clip(1.0 - (fb[n] - 0.90) / 0.35, 0.0, 1.0))
                    a_ln = float(np.clip((ema_dict[n] - 0.74) / (0.785 - 0.74), 0.0, 1.0))
                    out_alphas[n] = max(out_alphas[n], a_sr * a_fb * a_ln)

            state_dict = out_state

        smooth_prev = getattr(self, "_smooth_out_alphas", None)
        if ema_dict is not None:
            if smooth_prev is None:
                smooth_out = dict(out_alphas)
            else:
                smooth_out = {}
                for n in _FINGER_ORDER:
                    tgt = float(out_alphas[n])
                    prev = float(smooth_prev[n])
                    k = 0.40 if tgt >= prev else (0.58 if out_state[n] == 0 and tgt < 0.1 else 0.45)
                    smooth_out[n] = k * tgt + (1.0 - k) * prev
            self._smooth_out_alphas = smooth_out
            out_alphas = dict(smooth_out)

        self._out_len_state = out_state
        self._out_ext_alphas = out_alphas

        if ema_dict is not None:
            if self._frame_count % 5 == 0:
                print("[StateDiag] " + "  ".join(
                    f"{n[:3]}:ema={ema_dict[n]:.2f},st={state_dict[n]}"
                    for n in _FINGER_ORDER
                ))
            if SHOW_DEBUG_VIEW:
                txt1 = (f"ema: T={ema_dict['thumb']:.2f} I={ema_dict['index']:.2f} "
                        f"M={ema_dict['middle']:.2f} R={ema_dict['ring']:.2f} P={ema_dict['pinky']:.2f}")
                txt2 = (f"st : T={state_dict['thumb']} I={state_dict['index']} "
                        f"M={state_dict['middle']} R={state_dict['ring']} P={state_dict['pinky']}")
                cv2.putText(vis, txt1, (10, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                cv2.putText(vis, txt2, (10, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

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

            mx, my = int(raw_landmarks[12, 0] * w), int(raw_landmarks[12, 1] * h)
            cv2.circle(vis, (mx, my), 6, (0, 0, 255), -1)
            cv2.putText(vis, "M", (mx + 6, my), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            d_4_20 = float(np.linalg.norm((raw_landmarks[4, :2] - raw_landmarks[20, :2]) * np.array([w, h])))
            fx_idx = self._finger_flexion(raw_landmarks, (5, 6, 7, 8))
            tag = "SWAPPED" if swapped else ""
            diag_color = (0, 0, 255) if swapped else (0, 255, 255)
            cv2.putText(vis, f"d(4,20)={d_4_20:.0f}px {tag}  fx_idx={fx_idx:.2f}", (10, 84),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, diag_color, 1)

        self._latest_index_flexion = self._finger_flexion(raw_landmarks, (5, 6, 7, 8))
        self._latest_landmarks_21x3 = world_landmarks * self._world_scale

        self._latest_pinch = float(np.linalg.norm(world_landmarks[4] - world_landmarks[8]))

        idx_list = [0, 1, 5, 9, 13, 17]
        points = []
        for idx in idx_list:
            p = raw_landmarks[idx]
            points.append((int(p[0] * w), int(p[1] * h) + Y_OFFSET))

        wrist = raw_landmarks[0]
        cx, cy = int(wrist[0] * w), int(wrist[1] * h)

        mid_mcp = raw_landmarks[9]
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
            status_text = "depth=N/A (hand only)"
            status_color = (0, 200, 255)
        else:
            if self._initial_depth is None:
                self._initial_depth = self._last_smoothed_z
                self._initial_wrist_x = wrist[0]
                self._initial_wrist_y = wrist[1]

            delta_z = self._last_smoothed_z - self._initial_depth
            x_m = -delta_z * DEPTH_SCALE
            y_m = (wrist[0] - self._initial_wrist_x) * SCALE_XY
            z_m = -(wrist[1] - self._initial_wrist_y) * SCALE_XY

            self._latest_wrist_pos_m = np.array([x_m, y_m, z_m], dtype=np.float64)
            status_text = f"delta_pos=({x_m:.2f},{y_m:.2f},{z_m:.2f})"
            status_color = (0, 255, 0)

        self._frame_count += 1
        if time.time() - self._last_fps_time > 1.0:
            print(f"[Camera FPS] {self._frame_count}")
            self._frame_count = 0
            self._last_fps_time = time.time()

        if SHOW_DEBUG_VIEW:
            self._mp_draw.draw_landmarks(vis, lm, self._mp_hands.HAND_CONNECTIONS)
            cv2.putText(vis, status_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)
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
        return dict(getattr(self, "_out_len_state", self._len_state))

    def get_finger_extension_alphas(self, side="right"):
        raw = getattr(self, "_out_ext_alphas", self._ext_alphas)
        return {k: (0.0 if v is None else float(v)) for k, v in raw.items()}

    def stop(self):
        self._cap.release()
        self._depth_stream.stop()
        openni2.unload()
        self._hands.close()
        cv2.destroyAllWindows()