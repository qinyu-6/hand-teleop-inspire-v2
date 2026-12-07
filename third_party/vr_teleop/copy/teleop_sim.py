"""Teleoperate a simulated robot arm via VR hand tracking (MuJoCo).

Supports multiple robot configurations via --robot:
  piper          Piper single-arm with pinch gripper
  kinova_gripper Kinova Gen3 + Robotiq 2F-85 gripper
  kinova_wuji    Kinova Gen3 + Wuji dexterous hand (20 DOF)
  rm65           Realman RM65 6-DOF arm (no end-effector)
  rm65_inspire   Realman RM65 + Inspire dexterous hand
  rm65_inspire_dual Dual RM65 + dual Inspire hands (bimanual)
  dexforce       DexForce dual-arm + dual-hand humanoid (bimanual)
  aloha          Aloha bimanual (dual 6-DOF arms + grippers)

Input sources (--input-source):
  quest3         Meta Quest 3 via UDP (default)
  avp            Apple Vision Pro via avp_stream / Tracking Streamer

Examples:
    python example/teleop_sim.py --robot piper --port 9000
    python example/teleop_sim.py --robot kinova_gripper
    python example/teleop_sim.py --robot kinova_gripper --input-source avp --avp-ip 192.168.1.100
    python example/teleop_sim.py --robot kinova_wuji --hand-config path/to/config.yaml
    python example/teleop_sim.py --robot rm65_inspire_dual --input-source pico4
    python example/teleop_sim.py --robot dexforce --input-source pico4
    python example/teleop_sim.py --robot aloha --position-scale 3.0
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "third_party" / "AnyDexRetarget"))

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import viewer

from util.ik import solve_pose_ik
from util.ik import solve_body_pose_ik
from util.quaternion import (
    matrix_to_quaternion,
    transform_vr_to_robot_pose,
)
from util.udp_socket import (
    clamp_pinch_ratio,
    make_socket,
    recv_latest_packet,
    parse_left_landmarks,
    parse_left_wrist_pose,
    parse_right_landmarks,
    parse_right_wrist_pose,
    pinch_distance_from_landmarks,
)
from util.wrist_tracker import WristTracker
from util.hand_retarget import (
    HandRetargeter,
    default_inspire_config_path,
    default_linker_l20_config_path,
    default_pico4_config_path,
)

# ---------------------------------------------------------------------------
# Scene / config paths
# ---------------------------------------------------------------------------

_SCENE_DIR = Path(__file__).resolve().parent / "scene"
_ALOHA_SCENE = _SCENE_DIR / "aloha" / "scene.xml"
_DEXFORCE_SCENE = _SCENE_DIR / "scene_dexforce.xml"
_DEXFORCE_HAND_TYPE = "linker_l20"
_DEXFORCE_LEFT_ARM_HOME_QPOS = np.array(
    [0.0, -0.6, 0.0, -1.57, 0.0, -0.4, 0.0],
    dtype=np.float64,
)
_DEXFORCE_RIGHT_ARM_HOME_QPOS = np.array(
    [0.0, 0.6, 0.0, 1.57, 0.0, 0.4, 0.0],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# Robot configurations
# ---------------------------------------------------------------------------

ROBOT_CONFIGS = {
    "piper": {
        "scene_xml": str(_SCENE_DIR / "scene_piper.xml"),
        "site_name": "piper_ee_site",
        "site_fallback": "ee_site",
        "base_body_name": "piper_base_link",
        "base_body_fallback": "base_link",
        "home_qpos": np.array([0.0, 0.9, -0.9, 0.0, 0.4, 0.0, 0.0], dtype=np.float64),
        "position_scale": 1.5,
        "hand_type": "gripper",
        "negate_rot_xy": False,
        "skip_tail_joints": 0,
        "gripper_actuator_name": "piper_gripper",
        "gripper_actuator_fallback": "gripper",
        "gripper_joint_names": ["piper_joint7", "piper_joint8", "joint7", "joint8"],
        "pinch_max_distance": 0.1,
        "gripper_max": 0.035,
        "bimanual": False,
    },
    "kinova_gripper": {
        "scene_xml": str(_SCENE_DIR / "scene_kinova_gen3.xml"),
        "site_name": "kinova_ee_site",
        "site_fallback": None,
        "base_body_name": "base_link",
        "base_body_fallback": None,
        "home_qpos": np.array(
            [0.0, 0.26179939, 3.14159265, -2.26892803, 0.0, 0.95993109, 1.57079633],
            dtype=np.float64,
        ),
        "position_scale": 1.5,
        "hand_type": "gripper",
        "negate_rot_xy": True,
        "skip_tail_joints": 0,
        "gripper_actuator_name": "fingers_actuator",
        "gripper_actuator_fallback": None,
        "gripper_joint_names": [],
        "pinch_max_distance": 0.1,
        "gripper_max": 0.8,
        "bimanual": False,
    },
    "kinova_wuji": {
        "scene_xml": str(_SCENE_DIR / "scene_kinova_gen3_wuji.xml"),
        "site_name": "kinova_ee_site",
        "site_fallback": None,
        "base_body_name": "base_link",
        "base_body_fallback": None,
        "home_qpos": np.array(
            [0.0, 0.26179939, 3.14159265, -2.26892803, 0.0, 0.95993109, 1.57079633],
            dtype=np.float64,
        ),
        "position_scale": 1.5,
        "hand_type": "wuji",
        "negate_rot_xy": True,
        "skip_tail_joints": 0,
        "num_arm_actuators": 7,
        "num_hand_actuators": 20,
        "bimanual": False,
    },
    "rm65": {
        "scene_xml": str(_SCENE_DIR / "scene_rm65.xml"),
        "site_name": "rm65_ee_site",
        "site_fallback": None,
        "base_body_name": "base_link",
        "base_body_fallback": None,
        "home_qpos": np.array(
            [0.0, -0.522, -1.81, 0.0099, 0.782, 0.0],
            dtype=np.float64,
        ),
        "position_scale": 1.5,
        "hand_type": "gripper",
        "negate_rot_xy": True,
        "skip_tail_joints": 0,
        "gripper_actuator_name": "fingers_actuator",
        "gripper_actuator_fallback": None,
        "gripper_joint_names": [],
        "pinch_max_distance": 0.1,
        "gripper_max": 0.82,
        "pinch_inverted": True,
        "bimanual": False,
    },
    "rm65_inspire": {
        "scene_xml": str(_SCENE_DIR / "scene_rm65_inspire.xml"),
        "site_name": "rm65_ee_site",
        "site_fallback": None,
        "base_body_name": "base_link",
        "base_body_fallback": None,
        "home_qpos": np.array(
            [0.0, -0.522, -1.81, 0.0099, 0.782, 0.0],
            dtype=np.float64,
        ),
        "position_scale": 1.5,
        "hand_type": "inspire",
        "negate_rot_xy": True,
        "skip_tail_joints": 0,
        "num_arm_actuators": 6,
        "num_hand_actuators": 12,
        "hand_qpos_mapping": [8, 9, 10, 11, 0, 1, 2, 3, 6, 7, 4, 5],
        "bimanual": False,
    },
    "rm65_inspire_dual": {
        "scene_xml": str(_SCENE_DIR / "scene_rm65_inspire_dual.xml"),
        "site_name_template": "{side}/rm65_ee_site",
        "base_body_template": "{side}/base_link",
        "home_qpos_per_arm": np.array(
            [0.0, -0.522, -1.81, 0.0099, 0.782, 0.0],
            dtype=np.float64,
        ),
        "position_scale": 1.5,
        "hand_type": "inspire",
        "negate_rot_xy": True,
        "num_arm_actuators_per_side": 6,
        "num_hand_actuators_per_side": 12,
        "hand_qpos_mapping": [8, 9, 10, 11, 0, 1, 2, 3, 6, 7, 4, 5],
        "bimanual": True,
        "dual_kind": "rm65_inspire",
    },
    "dexforce": {
        "scene_xml": str(_DEXFORCE_SCENE),
        "position_scale": 3.0,
        "bimanual": True,
        "dexforce": True,
        "dexforce_hand_type": _DEXFORCE_HAND_TYPE,
    },
    "aloha": {
        "scene_xml": str(_ALOHA_SCENE),
        "position_scale": 3.0,
        "bimanual": True,
    },
}

# ---------------------------------------------------------------------------
# Gripper helpers
# ---------------------------------------------------------------------------


def _pinch_to_gripper(
    pinch_distance: float, pinch_max: float, gripper_max: float, inverted: bool = False
) -> float:
    """Map pinch distance to gripper control value.

    ``inverted=False``: ctrl = gripper_max when pinched, 0 when open
    (normally-open grippers like Robotiq 2F-85).
    ``inverted=True``: reverse for normally-closed grippers like EG2-4C2.
    """
    ratio = clamp_pinch_ratio(pinch_distance, pinch_max)
    return gripper_max * ratio if inverted else gripper_max * (1.0 - ratio)


def _resolve_hand_config(args: argparse.Namespace, hand_type: str, side: str = "right") -> str | None:
    if args.hand_config:
        return args.hand_config
    if args.input_source == "pico4" and hand_type in ("wuji", "inspire", "linker_l20"):
        return str(default_pico4_config_path(hand_type, side=side))
    if hand_type == "inspire":
        return str(default_inspire_config_path())
    if hand_type == "linker_l20":
        return str(default_linker_l20_config_path(args.input_source, side=side))
    return None


# ---------------------------------------------------------------------------
# Aloha bimanual ArmController (kept from original teleop_bimanual.py)
# ---------------------------------------------------------------------------


def _wrist_pose_is_finite(wrist_pose) -> bool:
    return all(
        isinstance(v, (int, float)) and not np.isnan(v) and not np.isinf(v)
        for v in wrist_pose
    )


class ArmController:
    """Per-arm controller for bimanual teleop (Aloha)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ik_data: mujoco.MjData,
        side: str,
        args: argparse.Namespace,
    ):
        self.model = model
        self.data = data
        self.ik_data = ik_data
        self.side = side
        self.args = args

        site_name = f"{side}/gripper"
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id == -1:
            raise ValueError(f"Site '{site_name}' not found.")

        gripper_actuator_name = f"{side}/gripper"
        self.gripper_actuator_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, gripper_actuator_name
        )

        self.arm_joint_ids = []
        self.arm_dof_indices = []
        for jid in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if not name:
                continue
            if name.startswith(f"{side}/") and "finger" not in name:
                self.arm_joint_ids.append(jid)
                self.arm_dof_indices.append(model.jnt_qposadr[jid])

        home_qpos_default = [0.0, -0.96, 1.16, 0.0, -0.3, 0.0]
        self.arm_home_qpos = np.array(home_qpos_default, dtype=np.float64)
        self.arm_dof_indices = np.array(self.arm_dof_indices, dtype=int)

        if len(self.arm_home_qpos) != len(self.arm_dof_indices):
            print(
                f"Warning: Home qpos size {len(self.arm_home_qpos)} != "
                f"DoF indices {len(self.arm_dof_indices)} for {side} arm. "
                "Regularization disabled."
            )
            self.arm_home_qpos = None

        initial_site_pos = data.site_xpos[self.site_id].copy()
        initial_site_quat = matrix_to_quaternion(
            data.site_xmat[self.site_id].reshape(3, 3).copy()
        )
        base_body_name = f"{side}/base_link"
        base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
        base_xmat = None
        if base_body_id != -1:
            base_xmat = data.xmat[base_body_id].reshape(3, 3).copy()

        self.tracker = WristTracker(
            initial_site_pos,
            initial_site_quat,
            position_scale=args.position_scale,
            ema_alpha=args.ema_alpha,
            negate_rot_xy=False,
            base_xmat=base_xmat,
        )
        self.latest_gripper_cmd = None

    # -- pose state shims (keep existing call sites untouched) --------------

    @property
    def target_position(self):
        return self.tracker.target_position

    @property
    def target_quaternion(self):
        return self.tracker.target_quaternion

    @property
    def latest_residual(self):
        return self.tracker.residual

    @property
    def latest_euler_residual(self):
        return self.tracker.euler_residual

    # -- input decoupled from pose math -------------------------------------

    def update_from_pose(self, robot_position, robot_quaternion) -> None:
        self.tracker.update(robot_position, robot_quaternion)

    def update_gripper_from_pinch(self, pinch_distance) -> None:
        if self.gripper_actuator_id == -1 or pinch_distance is None:
            return
        self.latest_gripper_cmd = pinch_to_gripper(pinch_distance)

    def update(self, packet_msg: str) -> None:
        """Quest 3 path: decode UDP message, then update pose / gripper."""
        if self.side == "right":
            wrist_pose = parse_right_wrist_pose(packet_msg)
            landmarks = parse_right_landmarks(packet_msg)
        else:
            wrist_pose = parse_left_wrist_pose(packet_msg)
            landmarks = parse_left_landmarks(packet_msg)

        if landmarks is not None:
            self.update_gripper_from_pinch(pinch_distance_from_landmarks(landmarks))

        if wrist_pose is not None and _wrist_pose_is_finite(wrist_pose):
            wrist_position = (wrist_pose[0], wrist_pose[1], wrist_pose[2])
            wrist_quaternion = (wrist_pose[3], wrist_pose[4], wrist_pose[5], wrist_pose[6])
            robot_position, robot_quaternion = transform_vr_to_robot_pose(
                wrist_position, wrist_quaternion
            )
            self.update_from_pose(robot_position, robot_quaternion)

    def step_ik(self):
        return solve_pose_ik(
            self.model,
            self.ik_data,
            self.site_id,
            self.target_position,
            self.target_quaternion,
            self.data.qpos[: self.model.nq],
            rot_weight=self.args.rot_weight,
            damping=self.args.ik_damping,
            current_q_weight=self.args.ik_current_weight,
            dof_indices=self.arm_dof_indices,
            home_qpos=self.arm_home_qpos,
        )

    def apply_control(self, q_sol: np.ndarray):
        if self.model.nu:
            for act_id in range(self.model.nu):
                joint_id = self.model.actuator_trnid[act_id, 0]
                if joint_id < 0:
                    continue
                if joint_id in self.arm_joint_ids:
                    qadr = self.model.jnt_qposadr[joint_id]
                    if qadr < q_sol.shape[0]:
                        self.data.ctrl[act_id] = q_sol[qadr]
            if self.latest_gripper_cmd is not None and self.gripper_actuator_id != -1:
                self.data.ctrl[self.gripper_actuator_id] = self.latest_gripper_cmd


class DexForceArmController:
    """Per-arm controller for DexForce bimanual teleop."""

    _ARM_JOINT_SUFFIXES = [f"J{i}" for i in range(1, 8)]
    _HAND_JOINT_SUFFIXES = [
        "T_CMC_ROLL",
        "T_CMC_YAW",
        "T_CMC_PITCH",
        "T_MCP",
        "T_IP",
        "IF_MCP_ROLL",
        "IF_MCP_PITCH",
        "IF_PIP",
        "IF_DIP",
        "MF_MCP_ROLL",
        "MF_MCP_PITCH",
        "MF_PIP",
        "MF_DIP",
        "RF_MCP_ROLL",
        "RF_MCP_PITCH",
        "RF_PIP",
        "RF_DIP",
        "LF_MCP_ROLL",
        "LF_MCP_PITCH",
        "LF_PIP",
        "LF_DIP",
    ]

    # qpos_mapping: retarget URDF joint order -> MuJoCo joint order, keyed by hand type
    _HAND_QPOS_MAPPING = {
        "linker_l20": [16, 17, 18, 19, 20, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7],
    }

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ik_data: mujoco.MjData,
        side: str,
        args: argparse.Namespace,
        *,
        hand_config: str | None = None,
        hand_type: str = "linker_l20",
        home_qpos: np.ndarray | None = None,
    ):
        self.model = model
        self.data = data
        self.ik_data = ik_data
        self.side = side
        self.args = args

        prefix = side.upper()
        self.ee_body_name = f"{side}_j7"
        self.ee_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.ee_body_name)
        if self.ee_body_id == -1:
            raise ValueError(f"Body '{self.ee_body_name}' not found.")

        self.arm_joint_ids = []
        self.arm_dof_indices = []
        for suffix in self._ARM_JOINT_SUFFIXES:
            jname = f"{prefix}_{suffix}"
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid == -1:
                raise ValueError(f"Joint '{jname}' not found.")
            self.arm_joint_ids.append(jid)
            self.arm_dof_indices.append(model.jnt_qposadr[jid])
        self.arm_dof_indices = np.array(self.arm_dof_indices, dtype=int)
        self.arm_home_qpos = (
            np.array(home_qpos, dtype=np.float64)
            if home_qpos is not None
            else np.zeros(len(self.arm_dof_indices), dtype=np.float64)
        )
        if self.arm_home_qpos.shape[0] != len(self.arm_dof_indices):
            raise ValueError(
                f"DexForce {side} home qpos size {self.arm_home_qpos.shape[0]} "
                f"!= arm DoF count {len(self.arm_dof_indices)}."
            )

        self.hand_joint_ids = []
        self.hand_dof_indices = []
        self.hand_joint_names = []
        for suffix in self._HAND_JOINT_SUFFIXES:
            jname = f"{prefix}_{suffix}"
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid != -1:
                self.hand_joint_ids.append(jid)
                self.hand_dof_indices.append(model.jnt_qposadr[jid])
                self.hand_joint_names.append(jname)
        self.hand_dof_indices = np.array(self.hand_dof_indices, dtype=int)

        # Build actuator indices for arm and hand (for ctrl-based control)
        self.arm_actuator_ids = []
        for suffix in self._ARM_JOINT_SUFFIXES:
            aname = f"{prefix}_J{suffix[1:]}"  # e.g. LEFT_J1
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid != -1:
                self.arm_actuator_ids.append(aid)
        self.hand_actuator_ids = []
        for suffix in self._HAND_JOINT_SUFFIXES:
            aname = f"{prefix}_{suffix}"
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid != -1:
                self.hand_actuator_ids.append(aid)

        self.hand_retargeter = None
        if hand_config:
            self.hand_retargeter = HandRetargeter(hand_config, side)
        self.hand_qpos_mapping = self._HAND_QPOS_MAPPING.get(hand_type)

        initial_body_pos = data.xpos[self.ee_body_id].copy()
        initial_body_quat = matrix_to_quaternion(
            data.xmat[self.ee_body_id].reshape(3, 3).copy()
        )
        base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        base_xmat = None
        if base_body_id != -1:
            base_xmat = data.xmat[base_body_id].reshape(3, 3).copy()

        self.tracker = WristTracker(
            initial_body_pos,
            initial_body_quat,
            position_scale=args.position_scale,
            ema_alpha=args.ema_alpha,
            negate_rot_xy=False,
            base_xmat=base_xmat,
        )
        self.latest_hand_qpos = None

    @property
    def target_position(self):
        return self.tracker.target_position

    @property
    def target_quaternion(self):
        return self.tracker.target_quaternion

    @property
    def latest_residual(self):
        return self.tracker.residual

    @property
    def latest_euler_residual(self):
        return self.tracker.euler_residual

    def update_from_pose(self, robot_position, robot_quaternion) -> None:
        self.tracker.update(robot_position, robot_quaternion)

    def update_hand_from_mediapipe(self, mediapipe_pts: np.ndarray | None) -> None:
        if mediapipe_pts is None or self.hand_retargeter is None or not self.hand_retargeter.available:
            return
        result = self.hand_retargeter.retarget_mediapipe(mediapipe_pts)
        if result is not None:
            self.latest_hand_qpos = result

    def step_ik(self) -> np.ndarray:
        return solve_body_pose_ik(
            self.model,
            self.ik_data,
            self.ee_body_id,
            self.target_position,
            self.target_quaternion,
            self.data.qpos[: self.model.nq],
            rot_weight=self.args.rot_weight,
            damping=self.args.ik_damping,
            current_q_weight=self.args.ik_current_weight,
            dof_indices=self.arm_dof_indices,
            home_qpos=self.arm_home_qpos,
        )

    def apply_qpos(self, q_sol: np.ndarray):
        for joint_id in self.arm_joint_ids:
            qadr = self.model.jnt_qposadr[joint_id]
            if qadr < q_sol.shape[0]:
                self.data.qpos[qadr] = q_sol[qadr]

        if self.latest_hand_qpos is not None:
            mapped = self.latest_hand_qpos[self.hand_qpos_mapping] if self.hand_qpos_mapping is not None else self.latest_hand_qpos
            if len(self.hand_dof_indices) == len(mapped):
                for qadr, value in zip(self.hand_dof_indices, mapped):
                    self.data.qpos[qadr] = value


# ---------------------------------------------------------------------------
# Initial pose helpers
# ---------------------------------------------------------------------------

#在仿真开始的第 0 秒，直接把机械臂“摆”到一个安全的初始姿态，并让物理引擎刷新状态
#1. 通用单臂初始化 (_apply_initial_pose_single)
#适用对象：Piper、Kinova（夹爪版）、RM65适用对象：Piper、Kinova（夹爪版）、RM65
def _apply_initial_pose_single(model: mujoco.MjModel, data: mujoco.MjData, home_qpos: np.ndarray) -> None:
    n = min(model.nq, home_qpos.shape[0])# 防止数组越界
    data.qpos[:n] = home_qpos[:n]# 把配置里的初始角度赋给物理位置 (qpos)
    n_ctrl = min(model.nu, n)# 防止电机数组越界
    if n_ctrl:
        data.ctrl[:n_ctrl] = home_qpos[:n_ctrl]# 把初始角度同时赋给电机指令 (ctrl)
    mujoco.mj_forward(model, data)# 告诉引擎：“坐标改了，赶紧重新算一下正运动学！”

#Kinova 灵巧手特供版 (_apply_initial_pose_kinova_wuji) 适用对象：Kinova Gen3 + Wuji 灵巧手
def _apply_initial_pose_kinova_wuji(model: mujoco.MjModel, data: mujoco.MjData, home_qpos: np.ndarray, num_arm_actuators: int) -> None:
    n = min(model.nq, home_qpos.shape[0])
    data.qpos[:n] = home_qpos[:n]
    n_ctrl = min(num_arm_actuators, model.nu)# 只给前 7 个机械臂电机写指令
    if n_ctrl:
        data.ctrl[:n_ctrl] = home_qpos[:n_ctrl]
    mujoco.mj_forward(model, data)

#Aloha 双臂特供版 (_apply_initial_pose_aloha) 适用对象：Aloha 双臂机器人它通过精确的名字匹配（left/waist、right/shoulder），
# 把数据安全地塞给对应的关节。最后同样调用 mj_forward 刷新
def _apply_initial_pose_aloha(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    left_qpos = [0.0, -0.96, 1.16, 0.0, -0.3, 0.0]
    right_qpos = [0.0, -0.96, 1.16, 0.0, -0.3, 0.0]
    for i, name in enumerate(
        ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
    ):
        lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"left/{name}")# 找左臂的腰、肩、肘
        rid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"right/{name}")# 找右臂的
        if lid != -1:
            data.qpos[model.jnt_qposadr[lid]] = left_qpos[i]
        if rid != -1:
            data.qpos[model.jnt_qposadr[rid]] = right_qpos[i]
    mujoco.mj_forward(model, data)

#DexForce 人形机器人版 (_apply_initial_pose_dexforce)、适用对象：DexForce 双臂人形机器人这是 MuJoCo 官方推荐的高级姿势
def _apply_initial_pose_dexforce(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)


# ---------------------------------------------------------------------------
# Single-arm simulation loop
# ---------------------------------------------------------------------------

#1、加载模型与初始姿态
#对实物的意义：ik_data 是专门给 IK 求解器用的“影子数据”，避免污染真实的物理状态。对于 rm65_inspire，hand_type 是 "inspire"，
# 所以会走 _apply_initial_pose_single，把 6 个关节的初始角度（home_qpos）塞进去。
# 实物开机时，睿尔曼的机械臂也会先自动运行到一个初始 Pose，这个代码就是在仿真里复现这个动作
def _run_single_arm(config: dict, args: argparse.Namespace) -> None:
    xml_path = Path(args.scene).expanduser().resolve()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)

    home_qpos = config["home_qpos"]
    hand_type = config.get("hand_type")

    # Apply initial pose
    if hand_type == "wuji":
        _apply_initial_pose_kinova_wuji(model, data, home_qpos, config.get("num_arm_actuators", 7))
    else:
        _apply_initial_pose_single(model, data, home_qpos)

    # Find EE site
    #2. 寻找末端控制点与夹爪电机 ,site_name（rm65_ee_site）是仿真的虚拟点。实物上，这个点就是 Inspire 灵巧手的掌心。IK 算法通过它来确定手要伸向哪里
    site_name = args.site or config["site_name"]
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id == -1 and config.get("site_fallback"):
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config["site_fallback"])
    if site_id == -1:
        raise ValueError(f"Site '{site_name}' not found in model.")

    # Find gripper actuator (for gripper-type robots)
    #gripper_actuator_id 查找逻辑只对普通夹爪有效。
    #如果你用的是 Inspire 灵巧手，这块会跳过（因为 hand_type == "gripper" 为假）。实物灵巧手的控制，是在后面单独用串口协议（InspireSerialController）发送的
    gripper_actuator_id = -1
    gripper_joint_ids = []
    if hand_type == "gripper":
        gripper_actuator_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, config["gripper_actuator_name"]
        )
        if gripper_actuator_id == -1 and config.get("gripper_actuator_fallback"):
            gripper_actuator_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_ACTUATOR, config["gripper_actuator_fallback"]
            )
        for jname in config.get("gripper_joint_names", []):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid != -1:
                gripper_joint_ids.append(jid)

    # Load retargeter for wuji or inspire hand 3. 加载灵巧手重定向器
    #HandRetargeter 就是把你的 21 个手部关键点，转换成 12 个灵巧手电机的角度。实物仿真共用这个重定向器，算法算完之后，仿真直接塞给 data.ctrl，实物则通过串口发给电机
    hand_retargeter = None
    if hand_type == "wuji":
        hand_retargeter = HandRetargeter(_resolve_hand_config(args, hand_type), args.hand_side)
    elif hand_type == "inspire":
        hand_retargeter = HandRetargeter(_resolve_hand_config(args, hand_type), args.hand_side)

    # Initial EE state ,4. 初始化位姿与底座坐标系
    #这是残差追踪的核心基础。第一帧，我们锁定了末端执行器的初始位置（initial_site_pos），并获得了机械臂底座在空间中的旋转矩阵（base_xmat）。
    #当你控制实物机械臂时，这个 base_xmat 用来把你摄像头/VR 的坐标系，对齐到实验室桌子上那台 RM65 的实际朝向
    mujoco.mj_forward(model, data)
    initial_site_pos = data.site_xpos[site_id].copy()
    initial_site_quat = matrix_to_quaternion(
        data.site_xmat[site_id].reshape(3, 3).copy()
    )

    # Base body transform
    #第一块：底座坐标系对齐（Base body transform）在 MuJoCo 里，每个刚体都有一个 3×3 的旋转矩阵（xmat）。这段代码提取了机械臂底座（base_link）的旋转矩阵
    #实物对标：这就好比你在实验室把 RM65 的底座拧在桌面上。如果底座安装的方向稍微偏了 15°，这个 base_xmat 就会记录下这个偏差。
    #稍后 WristTracker 会利用这个矩阵，把来自摄像头/VR 的位移，自动转换到你桌子上的真实朝向，确保你往前推，机械臂也是真的往桌子深处走
    base_body_name = config.get("base_body_name", "base_link")
    base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
    if base_body_id == -1 and config.get("base_body_fallback"):
        base_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, config["base_body_fallback"]
        )
    base_xmat = None
    if base_body_id != -1:
        base_xmat = data.xmat[base_body_id].reshape(3, 3).copy()

    # Input source
    #第二块：输入源初始化（Input source）根据你命令行给的参数，分别初始化 Apple Vision Pro、Pico 4 或 Quest 3（UDP Socket）
    sock = None
    avp_input = None
    pico4_input = None
    if args.input_source == "avp":
        from util.avp_input import AVPInput
        avp_input = AVPInput(ip=args.avp_ip)
        print(f"  Input: Apple Vision Pro ({args.avp_ip})")
    elif args.input_source == "pico4":
        from util.pico4_input import Pico4
        pico4_input = Pico4(
            mode=args.pico4_mode,
            relay_host=args.pico4_relay_host,
            relay_port=args.pico4_relay_port,
            port=args.pico4_port,
            broadcast_port=args.pico4_broadcast_port,
        )
        print(f"  Input: Pico 4 ({args.pico4_mode})")
    else:
        sock = make_socket(args.port)
        print(f"  Input: Quest 3 (UDP port {args.port})")

    # Wrist tracker 5. 初始化滤波器
    #WristTracker 负责第一帧锁定，之后计算相对位移。position_scale 控制手部移动幅度与机械臂移动幅度的比例。
    #实物上要特别注意：缩放比例太大会导致机械臂撞到桌子，太小了你伸手够不到远处的东西
    tracker = WristTracker(
        initial_site_pos,
        initial_site_quat,
        position_scale=args.position_scale,
        ema_alpha=args.ema_alpha,
        negate_rot_xy=config.get("negate_rot_xy", False) if args.input_source == "quest3" else False,
        base_xmat=base_xmat,
    )

    # State variables
    #第三块：状态变量与视口启动（State variables & Viewer）q_sol：这是最核心的变量。它缓存了上一帧的关节角度，用于给 IK 求解器提供初值，并用它做“防跳变”检测
    #num_arm_actuators 和 num_hand_actuators：这两个值是从配置字典里取的。对 rm65_inspire 来说，就是 6 和 12，用于后续向 data.ctrl 数组里分段写入数据
    last_log_time = time.time()
    latest_gripper_cmd = None
    latest_hand_qpos = None
    q_sol = data.qpos[:model.nq].copy()  # 初始化为当前关节角，避免未定义

    num_arm_actuators = config.get("num_arm_actuators", model.nu)
    num_hand_actuators = config.get("num_hand_actuators", 0)

    #viewer.launch_passive 是 MuJoCo 提供的一个非阻塞视口，它允许主循环一边算物理，一边实时画图。接下来的 4 行，把摄像机自动调整到能看到机械臂全景的最佳角度和距离
    #实物控制（teleop_real.py）里没有这一段，因为实物不需要画图，也没有 MuJoCo 物理引擎。实物主要靠终端打印和观察真实机械臂动作
    with viewer.launch_passive(model, data) as vis:
        vis.cam.azimuth = model.vis.global_.azimuth
        vis.cam.elevation = model.vis.global_.elevation
        vis.cam.distance = model.stat.extent * 1.5
        vis.cam.lookat[:] = model.stat.center
        #进入死循环，loop_start 记录每帧开始的时间。这是为了在循环末尾计算“这一帧跑得快不快”，然后通过 time.sleep() 把频率限制在 model.opt.timestep（比如 500Hz），
        # 既保证实时性，又避免 CPU 占用 100%。实物控制代码在 _run_rm65_teleop 里也有类似的一行，但它是固定 20ms（50Hz）周期
        while vis.is_running():
            loop_start = time.time()

            # --- Receive input data ---
            #6. 主循环：接收 VR 数据
            #这部分就是输入数据的接收。你实验室如果没有 VR，你需要做的是：
            # 把我们在 camera_input_adapter.py 里写的 CameraInputAdapter 放进来，然后替换掉这里的 avp / pico / quest3 分支
            if avp_input is not None:
                # --- Apple Vision Pro path ---
                if avp_input.poll(): # 检查设备是否有新数据进来
                    # Hand retargeting (wuji / inspire)1. 处理灵巧手（Wuji / Inspire）
                    if hand_type in ("wuji", "inspire") and hand_retargeter is not None and hand_retargeter.available:
                        mediapipe_pts = avp_input.get_landmarks_mediapipe("right")# 拿 21 个手部节点
                        if mediapipe_pts is not None:
                            result = hand_retargeter.retarget_mediapipe(mediapipe_pts)# 重定向映射
                            if result is not None:
                                latest_hand_qpos = result# 存下 12 或 20 个关节角度

                    # Gripper from pinch distance 2. 处理普通夹爪（如 Kinova Gripper）
                    #实物对标：如果是 Piper 或带夹爪的 RM65，这就是开合指令
                    if hand_type == "gripper" and gripper_actuator_id != -1:
                        pinch_distance = avp_input.get_pinch_distance("right")
                        if pinch_distance is not None:
                            latest_gripper_cmd = _pinch_to_gripper(
                                pinch_distance,
                                config["pinch_max_distance"],
                                config["gripper_max"],
                                inverted=config.get("pinch_inverted", False),
                            )

                    # Arm: wrist pose 3. 处理手腕位姿（机械臂控制的核心）
                    #把 AVP 给出的空间坐标 (x,y,z) 和四元数喂给 tracker。tracker 内部会用我们之前讲的“相对位移+平滑滤波”算出机械臂真正该去的位置
                    wrist = avp_input.get_wrist_pose("right")
                    if wrist is not None:
                        robot_position, robot_quaternion = wrist
                        tracker.update(robot_position, robot_quaternion)
            elif pico4_input is not None:
                # --- Pico 4 path ---
                # Hand retargeting (wuji / inspire)
                if hand_type in ("wuji", "inspire") and hand_retargeter is not None and hand_retargeter.available:
                    mediapipe_pts = pico4_input.get_landmarks_mediapipe("right")
                    if mediapipe_pts is not None:
                        result = hand_retargeter.retarget_mediapipe(mediapipe_pts)
                        if result is not None:
                            latest_hand_qpos = result

                # Gripper from pinch distance
                if hand_type == "gripper" and gripper_actuator_id != -1:
                    pinch_distance = pico4_input.get_pinch_distance("right")
                    if pinch_distance is not None:
                        latest_gripper_cmd = _pinch_to_gripper(
                            pinch_distance,
                            config["pinch_max_distance"],
                            config["gripper_max"],
                            inverted=config.get("pinch_inverted", False),
                        )

                # Arm: wrist pose
                wrist = pico4_input.get_wrist_pose("right")
                if wrist is not None:
                    robot_position, robot_quaternion = wrist
                    tracker.update(robot_position, robot_quaternion)
            else:
                # --- Quest 3 path (unchanged) ---Quest 3 路径（else 分支）如果你没有 Vision Pro，也没有 Pico，走的就是这个最原始的分支
                #Quest 3 发来的是纯文本字符串。代码必须用 parse_right_wrist_pose 把里面的数字切出来
                #注意这一句 transform_vr_to_robot_pose(...)。因为 Quest 3 的坐标系（Y向上）和机器人的坐标系（Z向上）不一样，必须经过这个函数转换，否则机械臂会倒立
               #1. 接收 UDP 数据包 VR 头显一秒钟可能发来上百个数据包。为了防止程序卡顿，这个函数会清空网络缓冲区，只拿最新的那一帧
                packet = recv_latest_packet(sock)
                #decode：网络传过来的是二进制（bytes），这里把它转成普通文本字符串（比如 "right wrist: 1.0, 2.0, ... \n right landmarks: ..."）
                if packet is not None:
                    message = packet.decode("utf-8", errors="ignore")

                    # Hand retargeting from landmarks (wuji / inspire)2. 解析手指关节（给灵巧手用）
                    #parse_right_landmarks：去那串字符串里找 "right landmarks:"，把后面跟着的 63 个数字（21 个关节 × 3 个坐标）提取出来
                    #hand_retargeter.retarget()调用数学算法.把人的21个关节角度，映射成灵巧手的 12 或 20 个电机角度,最后存进 latest_hand_qpos 里
                    if hand_type in ("wuji", "inspire") and hand_retargeter is not None:
                        landmarks = parse_right_landmarks(message)
                        if landmarks is not None:
                            result = hand_retargeter.retarget(landmarks)
                            if result is not None:
                                latest_hand_qpos = result

                    # Gripper from landmarks (gripper type)3. 解析捏合距离（给普通夹爪用)
                    #同样提取 21 个关节点。pinch_distance_from_landmarks：直接算第 4 号点（拇指尖）和第 8 号点（食指尖）的直线距离。
                    #用 _pinch_to_gripper 转成夹爪电机的 0~0.8 开合度
                    if hand_type == "gripper" and gripper_actuator_id != -1:
                        landmarks = parse_right_landmarks(message)
                        if landmarks is not None:
                            pinch_distance = pinch_distance_from_landmarks(landmarks)
                            if pinch_distance is not None:
                                latest_gripper_cmd = _pinch_to_gripper(
                                    pinch_distance,
                                    config["pinch_max_distance"],
                                    config["gripper_max"],
                                    inverted=config.get("pinch_inverted", False),
                                )

                    # Arm: wrist pose residuals   4. 解析手腕位姿（最核心的机械臂控制
                    #去字符串里找 "right wrist:"，把后面 7 个数字拿出来。前 3 个是 XYZ 坐标，后 4 个是四元数（描述手腕转动
                    #VR 头显的空间坐标系是：X 向右，Y 向上，Z 向后。机械臂（如 Kinova/RM65）的底座坐标系是：X 向前，Y 向左，Z 向上
                    wrist_pose = parse_right_wrist_pose(message)
                    if wrist_pose is not None:
                        wrist_position = (wrist_pose[0], wrist_pose[1], wrist_pose[2])
                        wrist_quaternion = (
                            wrist_pose[3], wrist_pose[4], wrist_pose[5], wrist_pose[6]
                        )
            #transform_vr_to_robot_pose 就是做了一个三维空间的旋转矩阵乘法，把 VR 的数据掰到机器人的坐标系里。不经过这一步，你手往上抬，机械臂就会往桌子底下钻
                        robot_position, robot_quaternion = transform_vr_to_robot_pose(
                            wrist_position, wrist_quaternion
                        )
                        tracker.update(robot_position, robot_quaternion)

            # --- Logging ---  1. 日志打印（仿真实物通用）
            #含义：每 1 秒在终端打印一次残差。残差就是你手相对初始位置移动了多少
            #如果你手没动但残差乱跳，说明你的摄像头/VR 输入有噪声；如果残差正常但机械臂没动，说明后面的 IK 或通讯协议出了问题
            now = time.time()
            if (
                tracker.residual is not None
                and tracker.euler_residual is not None
                and now - last_log_time > 1.0
            ):
                print(
                    f"Wrist residual (xyz): {tracker.residual.tolist()} "
                    f"euler: {list(tracker.euler_residual)}"
                )
                last_log_time = now

            # --- IK for arm ---   2. 逆运动学求解（仿真实物通用，但实物调用方式不同）
            # 代码使用 solve_pose_ik 将目标位置 target_position 转换成了 6 个关节的目标角度 q_sol_new
            if tracker.initialized:
                q_sol_new = solve_pose_ik(
                    model,
                    ik_data,
                    site_id,
                    tracker.target_position,
                    tracker.target_quaternion,
                    data.qpos[: model.nq],
                    rot_weight=args.rot_weight,
                    damping=args.ik_damping,
                    current_q_weight=args.ik_current_weight,
                    home_qpos=home_qpos,
                    skip_tail_joints=config.get("skip_tail_joints", 0),
                )
                # 丢弃跳变解：任意关节变化超过 30° 则保持上一帧
                if np.max(np.abs(np.rad2deg(q_sol_new[:6] - q_sol[:6]))) < 30.0:
                    q_sol = q_sol_new

            # --- Apply arm controls --- 3. 控制指令下发给末端执行器
            if tracker.initialized:
                if hand_type in ("wuji", "inspire"):
                    # Write arm ctrl (indices 0..num_arm-1)  这是把 IK 算出来的 6 个手臂角度塞进 data.ctrl 的前 6 个位置
                    for i in range(num_arm_actuators):
                        joint_id = model.actuator_trnid[i, 0]
                        qadr = model.jnt_qposadr[joint_id]
                        data.ctrl[i] = q_sol[qadr]
                    # Write hand ctrl (indices num_arm..num_arm+num_hand-1)  这是把重定向算法算出来的 12 个手指角度塞进 data.ctrl 的后 12 个位置
                    if latest_hand_qpos is not None:
                        hand_qpos_mapping = config.get("hand_qpos_mapping")
                        #latest_hand_qpos 是重定向算法（AnyDexRetarget）算出来的 12 个关节角度。但它的排列顺序是按照 URDF 标准模型排的（比如：食指、中指、无名指、小指、拇指
                        #为什么要用 [hand_qpos_mapping] 洗牌？ 因为在 MuJoCo 的 XML 场景里，或者在你真实的因时灵巧手电机排线里，物理电机的顺序和算法输出的顺序完全不一样
                        mapped = latest_hand_qpos[hand_qpos_mapping] if hand_qpos_mapping else latest_hand_qpos
                        #把洗好牌的角度，写进 MuJoCo 的控制数组
                        data.ctrl[num_arm_actuators : num_arm_actuators + num_hand_actuators] = (
                            mapped[:num_hand_actuators]
                        )
                else:
                    # Piper / Kinova gripper: skip gripper joints in IK output
                    if model.nu:
                        ctrl = data.ctrl.copy()
                        for act_id in range(model.nu):
                            if model.actuator_trntype[act_id] != 0:  # mjTRN_JOINT = 0
                                continue
                            joint_id = model.actuator_trnid[act_id, 0]
                            if joint_id < 0 or joint_id in gripper_joint_ids:
                                continue
                            qadr = model.jnt_qposadr[joint_id]
                            if qadr < q_sol.shape[0]:
                                ctrl[act_id] = q_sol[qadr]
                        data.ctrl[:] = ctrl
                    if latest_gripper_cmd is not None and gripper_actuator_id != -1:
                        data.ctrl[gripper_actuator_id] = latest_gripper_cmd

            # --- Step simulation --- 5、推进物理引擎与限制帧率
            #mj_step 让物理引擎按毫秒级向前推进，vis.sync 把画面刷新到屏幕。最后的 sleep 保证仿真运行在设定的物理时间步长（比如 500Hz），防止 CPU 跑满
            #对实物的意义：实物控制（teleop_real.py）里没有 mj_step 和 vis.sync。
            # 它会换成睿尔曼的 SDK 发包：arm.rm_movej_canfd(q_deg, follow=True)，然后通过 time.sleep(0.02) 实现 50Hz 的伺服控制频率
            mujoco.mj_step(model, data)
            vis.sync()

            sleep_time = model.opt.timestep - (time.time() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)


# ---------------------------------------------------------------------------
# Aloha bimanual simulation loop
# ---------------------------------------------------------------------------


def _run_bimanual(config: dict, args: argparse.Namespace) -> None:
    xml_path = Path(args.scene).expanduser().resolve()
    print(f"Loading scene from: {xml_path}")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    model.opt.timestep = 0.004
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)

    _apply_initial_pose_aloha(model, data)

    left_arm = ArmController(model, data, ik_data, "left", args)
    right_arm = ArmController(model, data, ik_data, "right", args)

    # Input source
    sock = None
    avp_input = None
    pico4_input = None
    if args.input_source == "avp":
        from util.avp_input import AVPInput
        avp_input = AVPInput(ip=args.avp_ip)
        print(f"  Input: Apple Vision Pro ({args.avp_ip})")
    elif args.input_source == "pico4":
        from util.pico4_input import Pico4
        pico4_input = Pico4(
            mode=args.pico4_mode,
            relay_host=args.pico4_relay_host,
            relay_port=args.pico4_relay_port,
            port=args.pico4_port,
            broadcast_port=args.pico4_broadcast_port,
        )
        print(f"  Input: Pico 4 ({args.pico4_mode})")
    else:
        sock = make_socket(args.port)
        print(f"  Input: Quest 3 (UDP port {args.port})")

    last_log_time = time.time()

    with viewer.launch_passive(model, data) as vis:
        while vis.is_running():
            if avp_input is not None:
                # --- Apple Vision Pro path ---
                if avp_input.poll():
                    for arm, side in ((left_arm, "left"), (right_arm, "right")):
                        arm.update_gripper_from_pinch(avp_input.get_pinch_distance(side))
                        wrist = avp_input.get_wrist_pose(side)
                        if wrist is not None:
                            arm.update_from_pose(*wrist)
            elif pico4_input is not None:
                # --- Pico 4 path ---
                for arm, side in ((left_arm, "left"), (right_arm, "right")):
                    arm.update_gripper_from_pinch(pico4_input.get_pinch_distance(side))
                    wrist = pico4_input.get_wrist_pose(side)
                    if wrist is not None:
                        arm.update_from_pose(*wrist)
            else:
                # --- Quest 3 path (unchanged) ---
                try:
                    sock_data, _ = sock.recvfrom(4096)
                    message = sock_data.decode("utf-8", errors="ignore")
                    left_arm.update(message)
                    right_arm.update(message)
                except BlockingIOError:
                    pass

            q_left = left_arm.step_ik()
            q_right = right_arm.step_ik()
            left_arm.apply_control(q_left)
            right_arm.apply_control(q_right)

            mujoco.mj_step(model, data)
            vis.sync()

            now = time.time()
            if now - last_log_time > 1.0:
                print(f"L resid: {left_arm.latest_residual} R resid: {right_arm.latest_residual}")
                last_log_time = now

            time.sleep(0.0001)


def _run_dexforce_bimanual(config: dict, args: argparse.Namespace) -> None:
    if args.scene is None:
        xml_path = Path(config["scene_xml"]).expanduser().resolve()
    else:
        xml_path = Path(args.scene).expanduser().resolve()
    print(f"Loading scene from: {xml_path}")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)

    _apply_initial_pose_dexforce(model, data)

    dexforce_hand_type = config.get("dexforce_hand_type", "linker_l20")
    left_hand_config = _resolve_hand_config(args, dexforce_hand_type, side="left")
    right_hand_config = _resolve_hand_config(args, dexforce_hand_type, side="right")

    left_arm = DexForceArmController(
        model,
        data,
        ik_data,
        "left",
        args,
        hand_config=left_hand_config,
        hand_type=dexforce_hand_type,
        home_qpos=_DEXFORCE_LEFT_ARM_HOME_QPOS,
    )
    right_arm = DexForceArmController(
        model,
        data,
        ik_data,
        "right",
        args,
        hand_config=right_hand_config,
        hand_type=dexforce_hand_type,
        home_qpos=_DEXFORCE_RIGHT_ARM_HOME_QPOS,
    )

    sock = None
    avp_input = None
    pico4_input = None
    if args.input_source == "avp":
        from util.avp_input import AVPInput

        avp_input = AVPInput(ip=args.avp_ip)
        print(f"  Input: Apple Vision Pro ({args.avp_ip})")
    elif args.input_source == "pico4":
        from util.pico4_input import Pico4

        pico4_input = Pico4(
            mode=args.pico4_mode,
            relay_host=args.pico4_relay_host,
            relay_port=args.pico4_relay_port,
            port=args.pico4_port,
            broadcast_port=args.pico4_broadcast_port,
        )
        print(f"  Input: Pico 4 ({args.pico4_mode})")
    else:
        sock = make_socket(args.port)
        print(f"  Input: Quest 3 (UDP port {args.port})")

    # 躯干/颈部关节索引
    _torso_joints = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in ("ANKLE", "KNEE", "BUTTOCK", "WAIST", "NECK1", "NECK2")
    }
    _head_zero_q = [None]  # 用列表包装，loop 内可赋值
    _head_zero_y = [None]  # HMD 初始高度（Pico Y 轴）

    last_log_time = time.time()

    with viewer.launch_passive(model, data) as vis:
        vis.cam.azimuth = model.vis.global_.azimuth
        vis.cam.elevation = model.vis.global_.elevation
        vis.cam.distance = model.stat.extent * 1.5
        vis.cam.lookat[:] = model.stat.center

        while vis.is_running():
            loop_start = time.time()

            if avp_input is not None:
                if avp_input.poll():
                    for arm, side in ((left_arm, "left"), (right_arm, "right")):
                        arm.update_hand_from_mediapipe(avp_input.get_landmarks_mediapipe(side))
                        wrist = avp_input.get_wrist_pose(side)
                        if wrist is not None:
                            arm.update_from_pose(*wrist)
            elif pico4_input is not None:
                for arm, side in ((left_arm, "left"), (right_arm, "right")):
                    arm.update_hand_from_mediapipe(pico4_input.get_landmarks_mediapipe(side))
                    wrist = pico4_input.get_wrist_pose(side)
                    if wrist is not None:
                        arm.update_from_pose(*wrist)
                # Head pose → 躯干/颈部
                head_raw = pico4_input.get_head_pose()
                if head_raw is not None:
                    qx, qy, qz, qw = head_raw[3], head_raw[4], head_raw[5], head_raw[6]
                    q_cur = np.array([qw, qx, qy, qz])  # [w,x,y,z]
                    head_y = float(head_raw[1])  # Pico Y 轴 = 高度（向上为正）
                    if _head_zero_q[0] is None:
                        _head_zero_q[0] = q_cur.copy()
                        _head_zero_y[0] = head_y
                    # q_cal = q_cur * q_zero^(-1)，得到相对初始姿态的旋转
                    q0 = _head_zero_q[0]
                    q_zero_inv = np.array([q0[0], -q0[1], -q0[2], -q0[3]])
                    def _qmul(a, b):
                        w = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3]
                        x = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2]
                        y = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1]
                        z = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0]
                        n = np.sqrt(w*w+x*x+y*y+z*z)
                        return np.array([w,x,y,z]) / n if n > 1e-8 else np.array([1.,0,0,0])
                    q = _qmul(q_cur, q_zero_inv)
                    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
                    # Pico OpenXR: X右 Y上 Z后
                    # yaw:  绕 Y 轴，左转为正
                    yaw   =  np.arctan2(2*(qy*qw + qx*qz), 1 - 2*(qx*qx + qy*qy))
                    # pitch: 绕 X 轴，低头为负（Pico），取反使低头为正（和机器人一致）
                    pitch =  np.arctan2(2*(qx*qw - qy*qz), 1 - 2*(qx*qx + qz*qz))
                    # 高度：HMD Y 轴相对初始值的变化（站起为正，蹲下为负）
                    dy = float(np.clip((_head_zero_y[0] - head_y), -0.3, 0.3))
                    t = dy / 0.3  # -1~1，蹲下为正
                    def _clamp_joint(jname, val):
                        jid = _torso_joints[jname]
                        lo, hi = model.jnt_range[jid]
                        data.qpos[model.jnt_qposadr[jid]] = float(np.clip(val, lo, hi))
                    # 高度控制: ANKLE + KNEE 联动（参考官方实现）
                    _clamp_joint("ANKLE",  0.6 + t * 0.6)
                    _clamp_joint("KNEE",  -1.2 + t * (-0.8))
                    # 躯干俯仰: pitch → BUTTOCK（参考官方 x_rot → joint3）
                    _clamp_joint("BUTTOCK", 0.6 - pitch * 0.5)
                    # 腰部偏航
                    _clamp_joint("WAIST", yaw)
                    # 颈部
                    _clamp_joint("NECK1", yaw)
                    _clamp_joint("NECK2", pitch)  # 低头为正
            else:
                try:
                    sock_data, _ = sock.recvfrom(4096)
                    message = sock_data.decode("utf-8", errors="ignore")
                    for arm, side in ((left_arm, "left"), (right_arm, "right")):
                        if arm.hand_retargeter is not None:
                            landmarks = (
                                parse_left_landmarks(message)
                                if side == "left"
                                else parse_right_landmarks(message)
                            )
                            if landmarks is not None:
                                result = arm.hand_retargeter.retarget(landmarks)
                                if result is not None:
                                    arm.latest_hand_qpos = result
                        wrist_pose = (
                            parse_left_wrist_pose(message)
                            if side == "left"
                            else parse_right_wrist_pose(message)
                        )
                        if wrist_pose is not None:
                            wrist_position = (wrist_pose[0], wrist_pose[1], wrist_pose[2])
                            wrist_quaternion = (
                                wrist_pose[3],
                                wrist_pose[4],
                                wrist_pose[5],
                                wrist_pose[6],
                            )
                            robot_position, robot_quaternion = transform_vr_to_robot_pose(
                                wrist_position, wrist_quaternion
                            )
                            arm.update_from_pose(robot_position, robot_quaternion)
                except BlockingIOError:
                    pass

            q_left = left_arm.step_ik()
            q_right = right_arm.step_ik()
            left_arm.apply_qpos(q_left)
            right_arm.apply_qpos(q_right)
            mujoco.mj_forward(model, data)
            vis.sync()

            now = time.time()
            if now - last_log_time > 1.0:
                print(
                    f"L resid: {left_arm.latest_residual} "
                    f"R resid: {right_arm.latest_residual}"
                )
                last_log_time = now

            sleep_time = model.opt.timestep - (time.time() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)


# ---------------------------------------------------------------------------
# RM65 + Inspire bimanual controller and simulation loop
# ---------------------------------------------------------------------------

#灵巧手电机（针对 Inspire 12 轴）
_INSPIRE_FINGER_ACTUATORS = (
    "thumb_proximal_yaw",
    "thumb_proximal_pitch",
    "thumb_intermediate",
    "thumb_distal",
    "index_proximal",
    "index_intermediate",
    "middle_proximal",
    "middle_intermediate",
    "ring_proximal",
    "ring_intermediate",
    "pinky_proximal",
    "pinky_intermediate",
)


class SimRM65InspireArm:
    """Per-arm controller for bimanual RM65 + Inspire teleop (sim only)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ik_data: mujoco.MjData,
        side: str,
        config: dict,
        args: argparse.Namespace,
    ):
        self.model = model
        self.data = data
        self.ik_data = ik_data
        self.side = side
        self.config = config
        self.args = args
        #1. 精准定位模型里的“左右”手（模板化寻址）
        site_name = config["site_name_template"].format(side=side)
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id == -1:
            raise ValueError(f"Site '{site_name}' not found in model.")

        base_name = config["base_body_template"].format(side=side)
        self.base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_name)
        base_xmat = None
        if self.base_body_id != -1:
            base_xmat = data.xmat[self.base_body_id].reshape(3, 3).copy()
        #2. 自动提取手臂电机（num_arm_actuators_per_side）遍历找到 right/joint_1 到 joint_6 的关节和电机
        #arm_qadrs 和 arm_actuator_indices 分别记录了这 6 个关节在物理状态数组（qpos）和电机控制数组（ctrl）里的绝对索引。后面下发指令时，直接往这两个索引里填数字
        num_arm = config["num_arm_actuators_per_side"]
        self.arm_joint_ids: list[int] = []
        arm_qadrs: list[int] = []
        self.arm_actuator_indices: list[int] = []
        for i in range(1, num_arm + 1):
            jname = f"{side}/joint_{i}"
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid == -1:
                raise ValueError(f"Joint '{jname}' not found in model.")
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jname)
            if aid == -1:
                raise ValueError(f"Actuator '{jname}' not found in model.")
            self.arm_joint_ids.append(jid)
            arm_qadrs.append(model.jnt_qposadr[jid])
            self.arm_actuator_indices.append(aid)
        self.arm_dof_indices = np.array(arm_qadrs, dtype=int)

        self.hand_actuator_indices: list[int] = []
        #提取灵巧手电机（针对 Inspire 12 轴)全局变量里写死了 Inspire 手的 12 个独立（或耦合）关节名字。代码再次通过拼接前缀 side/，把属于这只手的 12 个手指电机全部找出来
        #在仿真里，手指靠这 12 个电机驱动；在实物里，这 12 个角度最终会变成串口协议里的 6 个独立通道指令
        for fname in _INSPIRE_FINGER_ACTUATORS:
            aname = f"{side}/{fname}"
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid == -1:
                raise ValueError(f"Actuator '{aname}' not found in model.")
            self.hand_actuator_indices.append(aid)
        #4. 初始化追踪器与重定向器
        initial_site_pos = data.site_xpos[self.site_id].copy()
        initial_site_quat = matrix_to_quaternion(
            data.site_xmat[self.site_id].reshape(3, 3).copy()
        )
        self.tracker = WristTracker(
            initial_site_pos,
            initial_site_quat,
            position_scale=args.position_scale,
            ema_alpha=args.ema_alpha,
            negate_rot_xy=(
                config.get("negate_rot_xy", False)
                if args.input_source != "avp"
                else False
            ),
            base_xmat=base_xmat,
        )
        #加载 Inspire 的 YAML 配置文件（里面定义了人手 21 个点怎么映射到灵巧手）。这个 self.retargeter 会在主循环里，把你的手部动作转换成灵巧手的 12 个角度
        inspire_cfg = _resolve_hand_config(args, "inspire", side=side)
        self.retargeter = HandRetargeter(inspire_cfg, side)
        #初始化了三样东西：机械臂的安全起始角度、用于 IK 防跳变的缓存数组、以及存手部角度的空变量
        self.arm_home_qpos = np.asarray(
            config["home_qpos_per_arm"], dtype=np.float64
        ).copy()
        self.q_sol = data.qpos[: model.nq].copy()
        self.latest_hand_qpos: np.ndarray | None = None

    # -- AVP path -----------------------------------------------------------

    def update_avp(self, avp_input) -> None:
        if self.retargeter.available:
            mp = avp_input.get_landmarks_mediapipe(self.side)
            if mp is not None:
                result = self.retargeter.retarget_mediapipe(mp)
                if result is not None:
                    self.latest_hand_qpos = result

        wrist = avp_input.get_wrist_pose(self.side)
        if wrist is not None:
            robot_position, robot_quaternion = wrist
            self.tracker.update(robot_position, robot_quaternion)

    # -- Pico4 path ---------------------------------------------------------

    def update_pico4(self, pico4_input) -> None:
        if self.retargeter.available:
            mp = pico4_input.get_landmarks_mediapipe(self.side)
            if mp is not None:
                result = self.retargeter.retarget_mediapipe(mp)
                if result is not None:
                    self.latest_hand_qpos = result

        wrist = pico4_input.get_wrist_pose(self.side)
        if wrist is not None:
            robot_position, robot_quaternion = wrist
            self.tracker.update(robot_position, robot_quaternion)

    # -- Quest3 path --------------------------------------------------------
    #Quest 3 收到的是最原始的 UDP 字符串，所以需要用 parse_xxx 手动切片  Quest 3 的节点是 63 维原始格式，所以要用 retarget()，而不是 retarget_mediapipe()
    #Quest 3 的坐标系是 Y 轴向上，而机器人的坐标系是 Z 轴向上，所以必须强行经过 transform_vr_to_robot_pose
    def update_quest3(self, message: str) -> None:
        #1. 按左右手分别解析
        if self.side == "right":
            wrist_pose = parse_right_wrist_pose(message)
            landmarks = parse_right_landmarks(message)
        else:
            wrist_pose = parse_left_wrist_pose(message)
            landmarks = parse_left_landmarks(message)
        #2. 更新灵巧手（Inspire 重定向） result 是 12 个手指关节角度，存进 latest_hand_qpos
        if self.retargeter.available and landmarks is not None:
            result = self.retargeter.retarget(landmarks)
            if result is not None:
                self.latest_hand_qpos = result
        #3. 更新手腕位姿并转换坐标系（重点！）
        #tracker.update()：转换好之后，把标准位置和姿态喂给追踪器，它会计算相对位移和防抖平滑
        if wrist_pose is not None:
            wrist_position = (wrist_pose[0], wrist_pose[1], wrist_pose[2])
            wrist_quaternion = (
                wrist_pose[3],
                wrist_pose[4],
                wrist_pose[5],
                wrist_pose[6],
            )
            robot_position, robot_quaternion = transform_vr_to_robot_pose(
                wrist_position, wrist_quaternion
            )
            self.tracker.update(robot_position, robot_quaternion)

    # -- IK & control -------------------------------------------------------
    #第一部分：逆运动学解算 (step_ik)
    def step_ik(self) -> None:
        if not self.tracker.initialized:
            return
        q_new = solve_pose_ik(
            self.model,
            self.ik_data,
            self.site_id,
            self.tracker.target_position,
            self.tracker.target_quaternion,
            self.data.qpos[: self.model.nq],
            rot_weight=self.args.rot_weight,
            damping=self.args.ik_damping,
            current_q_weight=self.args.ik_current_weight,
            dof_indices=self.arm_dof_indices,# 关键：只算这 6 个手臂关节
            home_qpos=self.arm_home_qpos,
        )
        # 防跳变机制：如果任意关节变化超过 30°，则保持上一帧的解
        delta_deg = np.rad2deg(
            q_new[self.arm_dof_indices] - self.q_sol[self.arm_dof_indices]
        )
        if np.max(np.abs(delta_deg)) < 30.0:
            self.q_sol = q_new
    #第二部分：控制指令下发 (apply_control)
    #在仿真里：这 6 个手臂角度和 12 个手指角度，被写进 data.ctrl 对应的索引里
    #在实物里：这 6 个手臂角度会被转换成 CANFD 协议的 6 个关节指令，12 个手指角度会被转换成串口协议的 6 个通道指令
    def apply_control(self) -> None:
        if not self.tracker.initialized:
            return
        for act_id, qadr in zip(self.arm_actuator_indices, self.arm_dof_indices):
            self.data.ctrl[act_id] = self.q_sol[qadr]
        if self.latest_hand_qpos is not None:
            mapping = self.config.get("hand_qpos_mapping")
            mapped = (
                self.latest_hand_qpos[mapping] if mapping else self.latest_hand_qpos
            )
            for i, act_id in enumerate(self.hand_actuator_indices):
                self.data.ctrl[act_id] = mapped[i]

#第三部分：双臂主循环 (_run_rm65_inspire_dual
def _run_rm65_inspire_dual(config: dict, args: argparse.Namespace) -> None:
    xml_path = Path(args.scene).expanduser().resolve()
    print(f"Loading scene from: {xml_path}")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id != -1:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    #1. 初始化双臂控制器
    left_arm = SimRM65InspireArm(model, data, ik_data, "left", config, args)
    right_arm = SimRM65InspireArm(model, data, ik_data, "right", config, args)
    
    for arm in (left_arm, right_arm):
        for act_id, qadr in zip(arm.arm_actuator_indices, arm.arm_dof_indices):
            data.ctrl[act_id] = data.qpos[qadr]

    sock = None
    avp_input = None
    pico4_input = None
    if args.input_source == "avp":
        from util.avp_input import AVPInput

        avp_input = AVPInput(ip=args.avp_ip)
        print(f"  Input: Apple Vision Pro ({args.avp_ip})")
    elif args.input_source == "pico4":
        from util.pico4_input import Pico4

        pico4_input = Pico4(
            mode=args.pico4_mode,
            relay_host=args.pico4_relay_host,
            relay_port=args.pico4_relay_port,
            port=args.pico4_port,
            broadcast_port=args.pico4_broadcast_port,
        )
        print(f"  Input: Pico 4 ({args.pico4_mode})")
    else:
        sock = make_socket(args.port)
        print(f"  Input: Quest 3 (UDP port {args.port})")

    last_log_time = time.time()

    with viewer.launch_passive(model, data) as vis:
        vis.cam.azimuth = model.vis.global_.azimuth
        vis.cam.elevation = model.vis.global_.elevation
        vis.cam.distance = model.stat.extent * 1.5
        vis.cam.lookat[:] = model.stat.center

        while vis.is_running():
            loop_start = time.time()
            #2. 接收数据（解耦输入）无论是 AVP 还是 Pico 还是 Quest，只要有了新数据，
            # 就分别塞给左臂和右臂的控制器去更新手腕残差和手指角度。如果是接摄像头，这里就改成 right_arm.update_camera(camera_input)
            if avp_input is not None:
                if avp_input.poll():
                    if avp_input.check_dual_fist_stop():
                        print("Dual fist stop triggered — exiting.")
                        break
                    left_arm.update_avp(avp_input)
                    right_arm.update_avp(avp_input)
            elif pico4_input is not None:
                left_arm.update_pico4(pico4_input)
                right_arm.update_pico4(pico4_input)
            else:
                packet = recv_latest_packet(sock)
                if packet is not None:
                    message = packet.decode("utf-8", errors="ignore")
                    left_arm.update_quest3(message)
                    right_arm.update_quest3(message)

            now = time.time()
            if now - last_log_time > 1.0:
                print(
                    f"L resid: {left_arm.tracker.residual} "
                    f"R resid: {right_arm.tracker.residual}"
                )
                last_log_time = now
            #3. 核心三步走（计算 -> 应用 -> 物理推演）先算 IK，再写 ctrl，最后让 MuJoCo 推演物理引擎并渲染
            left_arm.step_ik()
            right_arm.step_ik()
            left_arm.apply_control()
            right_arm.apply_control()

            mujoco.mj_step(model, data)
            vis.sync()

            sleep_time = model.opt.timestep - (time.time() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)

    if sock is not None:
        sock.close()
    if pico4_input is not None:
        pico4_input.stop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    #第一步：定义所有可用的“命令行开关”（argparse)
    parser = argparse.ArgumentParser(
        description="Simulate robot teleoperation with Quest 3 hand tracking.",
    )

    #required=True：强制要求你必须在终端里选一个机器人（比如 kinova_gripper）。不选就直接报错退出
    parser.add_argument(
        "--robot",
        required=True,
        choices=list(ROBOT_CONFIGS.keys()),
        help="Robot configuration to use.",
    )
     #2. 场景与末端配置 允许你临时替换掉默认的 XML 场景文件，或者临时修改末端控制点的名字。平时不用管
    parser.add_argument(
        "--scene",
        default=None,
        help="Override scene XML path (default: per-robot default).",
    )
    parser.add_argument("--port", type=int, default=9000, help="UDP port to listen on.")
    parser.add_argument(
        "--site",
        default=None,
        help="Override end-effector site name.",
    )
    parser.add_argument(
        "--hand-config",
        default=None,
        help="Path to retargeter YAML config (kinova_wuji only).",
    )
    parser.add_argument(
        "--hand-side",
        default="right",
        choices=["left", "right"],
        help="Hand side for retargeting (kinova_wuji only).",
    )
    #3. 手部与平滑调参 注意 --position-scale 的默认值是 None。这是故意的，
    # 因为每个机器人的默认缩放比例不一样（比如 Aloha 是 3.0，Kinova 是 1.5），所以它的最终值会在下面从配置字典里读取
    parser.add_argument(
        "--position-scale",
        type=float,
        default=None,
        help="Scale for wrist position residuals.",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.8,
        help="EMA smoothing factor for wrist residuals (0-1).",
    )
    parser.add_argument(
        "--rot-weight",
        type=float,
        default=1.0,
        help="Weight for orientation error in IK.",
    )
    parser.add_argument(
        "--ik-damping",
        type=float,
        default=1e-3,
        help="Damping factor for IK solver.",
    )
    parser.add_argument(
        "--ik-current-weight",
        type=float,
        default=0.1,
        help="Weight for penalizing deviation from current pose in IK.",
    )
    #4. 输入源设置 默认是 Quest 3，但允许你切换成 avp 或 pico4。后面的 --avp-ip、--pico4-port 等，都是为特定的 VR 设备预留的通讯参数
    parser.add_argument(
        "--input-source",
        default="quest3",
        choices=["quest3", "avp", "pico4"],
        help="Input device: quest3 (UDP, default), avp (Vision Pro), or pico4.",
    )
    parser.add_argument(
        "--avp-ip",
        default="192.168.1.100",
        help="Apple Vision Pro IP address (used with --input-source avp).",
    )
    parser.add_argument(
        "--pico4-mode",
        default="relay",
        choices=["relay", "direct"],
        help="Pico 4 input mode: relay daemon (default) or direct TCP server.",
    )
    parser.add_argument(
        "--pico4-port",
        type=int,
        default=63901,
        help="Pico 4 direct-mode TCP listen port.",
    )
    parser.add_argument(
        "--pico4-relay-host",
        default="127.0.0.1",
        help="Pico 4 relay daemon host.",
    )
    parser.add_argument(
        "--pico4-relay-port",
        type=int,
        default=63902,
        help="Pico 4 relay daemon port.",
    )
    parser.add_argument(
        "--pico4-broadcast-port",
        type=int,
        default=29888,
        help="Pico 4 direct-mode UDP broadcast port.",
    )
    #第二步：读取参数并填充默认配置 把你在终端敲的所有东西，变成一个 Python 对象
    #config = ROBOT_CONFIGS[args.robot]：根据你敲的 --robot kinova_gripper，把字典里的那部分参数抽出来，存进 config
    args = parser.parse_args()

    config = ROBOT_CONFIGS[args.robot]

    # Apply defaults from config if user didn't override
    #如果你在终端没指定 --scene，它就从 config 里拿默认的 XML 路径。
    # 如果你没指定 --position-scale，它就从 config 里拿该机器人专属的缩放比例（比如 Kinova 是 1.5）。
    # 如果你在终端指定了（比如 --position-scale 2.5），它就用你指定的
    if args.scene is None:
        args.scene = config["scene_xml"]
    if args.position_scale is None:
        args.position_scale = config["position_scale"]
    #第三步：核心调度器（路由分发）
    if config.get("dexforce", False):
        _run_dexforce_bimanual(config, args)
    elif config.get("dual_kind") == "rm65_inspire":
        _run_rm65_inspire_dual(config, args)#如果你选了双臂的 RM65 灵巧手（代码里有个 dual_kind 标记），进入专属双臂控制
    elif config.get("bimanual", False):
        _run_bimanual(config, args)#如果是 Aloha 这种普通双臂，进入 _run_bimanual
    else:
        _run_single_arm(config, args)#else。如果你选的是 kinova_gripper 或者 rm65_inspire（单臂），它就会进入你最熟悉的 _run_single_arm


if __name__ == "__main__":
    main()
