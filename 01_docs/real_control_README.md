# `real_control` — RM65 网口直连左手灵巧手控制模块说明

本目录用于通过 **睿尔曼 RM65 机械臂控制器网口（TCP `8080` JSON 协议）** 实时控制挂载在机械臂末端航空插头上的 **左手因时灵巧手（Inspire Hand）**。

> **核心特性**
> - **零 SDK 依赖**：纯 Python 标准库 `socket` + `json` 与 RM65 `8080` 端口通信。
> - **安全不动臂**：全程只下发灵巧手指令（`set_hand_angle` / 可选 `hand_follow_angle`、`set_hand_speed`、`set_hand_force`），**不移动机械臂任何关节**。
> - **镜像视觉遥操作**：复用上位右手摄像头识别（当前已同步 `左手仿真镜像2.0优化 / v0.2.18` 的 `CameraInputAdapter`、`HandRetargeter("right")`、`apply_extension_guard` 与 `AdaptiveQposFilter`），将右手手势实时镜像映射控制左手实物。
> - **防卡死纯 RGB 采集**：手部遥操作默认跳过 OpenNI2 USB 深度初始化，避免 Astra Pro 在 `Ctrl+C` 强退后发生 C 层 `_oniDeviceOpen` 锁死。

---

## 一、目录文件说明

| 文件 | 角色与职责 |
| :--- | :--- |
| [`rm65_hand_client.py`](./rm65_hand_client.py) | 底层通信与映射库：实现 `RM65HandClient`（TCP `8080` 换行符分隔 JSON 协议）、`RealHandAngleFilter`（低延迟速度自适应 EMA + 单通道回差防微抖）、`AsyncHandSender`（后台最新值覆盖发送线程，默认 `15 Hz`、`deadband=14`）、`retarget_qpos_to_hand_angles()`（12 维弧度 → 6 通道 `70..1000`）以及 `create_camera_adapter()`（含 `2.5s` OpenNI2 子进程超时探测与纯 RGB 降级）。 |
| [`test_hand_ethernet.py`](./test_hand_ethernet.py) | 联调诊断与通道排查工具：只读查询版本/机械臂状态/工具端电压，支持全通道或单通道微动验证顺序与开合方向。 |
| [`teleop_real_camera_hand.py`](./teleop_real_camera_hand.py) | 独立真机遥操作入口：打开摄像头识别右手手势，经重定向与平滑滤波后实时驱动左手实物，可选 `--sim` 同步开启左手 MuJoCo 预览或 `--dry-run` 离线调试。 |
| [`../example/teleop_sim_camera.py`](../example/teleop_sim_camera.py) | 仿真/真机一体化主入口：传入 `--hand-side left --rm65-ip 192.168.1.18` 时，由同一套左手镜像仿真界面同步驱动真机左手。 |

---

## 二、硬件连接与网页示教器前置检查

1. **物理与网络拓扑**
   - 电脑网口（或 Type-C 转网口）直连 RM65 控制器网口，因时左手灵巧手接入机械臂末端航空插头。
   - RM65 默认控制器 IP 与端口：`192.168.1.18:8080`。
   - 将电脑有线网卡配置到同一网段（示例网卡名 `enx00e04c680888`，请按本机实际网卡名替换）：
     ```bash
     sudo ip addr add 192.168.1.100/24 dev enx00e04c680888
     ping -c 3 192.168.1.18
     nc -zv 192.168.1.18 8080
     ```
2. **RM65 网页示教器设置（在浏览器打开 `http://192.168.1.18`）**
   - **工具端电源输出**：必须设为 **`12V`**（如处于 `0V` 则灵巧手无供电、不会动作）。
   - **配置 → 外部接口设置 → 末端(485)接口**：保持与末端灵巧手通信配置就绪（默认波特率 `115200`；若在“扩展 → 末端控制”页可直接设置手势序号/动作序列并让手指动作，说明链路已完全打通）。

---

## 三、分步联调与运行命令（`vr_teleop` 环境）

> 运行前统一使用 `vr_teleop` 环境 Python：`/home/ljl/miniconda3/envs/vr_teleop/bin/python`

### 1. 只读查询（验证 TCP 8080 与供电，不触发任何动作）
```bash
/home/ljl/miniconda3/envs/vr_teleop/bin/python \
  /home/ljl/project/hand_teleop_rejshand/third_party/vr_teleop/real_control/test_hand_ethernet.py \
  --ip 192.168.1.18 --query-only
```
正常会打印 `Version`、`State` 与 `ToolVolt`（确认工具端电压为 `12V`）。

### 2. 逐通道微动校验（确认顺序与 `1000/0` 方向）
```bash
# 依次将 0..5 通道微动至 500 再回到 1000（默认速度 350、力矩 350）
/home/ljl/miniconda3/envs/vr_teleop/bin/python \
  /home/ljl/project/hand_teleop_rejshand/third_party/vr_teleop/real_control/test_hand_ethernet.py \
  --check-channels

# 或只单独测试某一个通道（例如通道 3 = 食指）
/home/ljl/miniconda3/envs/vr_teleop/bin/python \
  /home/ljl/project/hand_teleop_rejshand/third_party/vr_teleop/real_control/test_hand_ethernet.py \
  --channel 3 --value 500 --open-val 1000
```

### 3. 启动摄像头手势实时遥操作真机左手
- **方式 A：独立真机遥操作脚本（纯真机或叠加 MuJoCo 预览）**
  ```bash
  # 仅控制真机左手（默认跳过 OpenNI2 深度，开 Palm ~2s 完成标定）
  /home/ljl/miniconda3/envs/vr_teleop/bin/python \
    /home/ljl/project/hand_teleop_rejshand/third_party/vr_teleop/real_control/teleop_real_camera_hand.py

  # 真机左手 + 同步弹出左手 MuJoCo 仿真窗口
  /home/ljl/miniconda3/envs/vr_teleop/bin/python \
    /home/ljl/project/hand_teleop_rejshand/third_party/vr_teleop/real_control/teleop_real_camera_hand.py --sim

  # 不连真机硬件的离线视觉干跑（配合 --sim 验证平滑与手势）
  /home/ljl/miniconda3/envs/vr_teleop/bin/python \
    /home/ljl/project/hand_teleop_rejshand/third_party/vr_teleop/real_control/teleop_real_camera_hand.py --dry-run --sim
  ```
- **方式 B：从主仿真脚本直接连接真机左手**
  ```bash
  /home/ljl/miniconda3/envs/vr_teleop/bin/python \
    /home/ljl/project/hand_teleop_rejshand/third_party/vr_teleop/example/teleop_sim_camera.py \
    --hand-side left --rm65-ip 192.168.1.18
  ```

> 在摄像头预览窗口按 **`q`** 或终端按 **`Ctrl+C`** 退出；程序会自动向灵巧手发送全张开复位指令并关闭 Socket 与相机。

---

## 四、`hand_angle` 6 通道映射与参数约定

### 1. 通道顺序与弧度映射（实机已验证）
`retarget_qpos_to_hand_angles()` 从 `HandRetargeter` 输出的 12 维 `qpos`（`0 rad` 伸直，`max_rad` 全弯）按以下顺序映射到 RM65 `hand_angle`（整数 `0..1000`，`-1` 表示保持该通道当前位置不动）：

| `hand_angle` 下标 | 通道名称（`INSPIRE_CHANNEL_NAMES`） | 对应 `qpos` 下标 | 最大弯曲弧度（rad） | 默认值含义（`open_is_1000=True`） |
| :---: | :--- | :---: | :---: | :--- |
| `0` | `pinky`（小指） | `4` | `1.47` | `1000`=完全张开，`0`=完全闭合 |
| `1` | `ring`（无名指） | `6` | `1.47` | `1000`=完全张开，`0`=完全闭合 |
| `2` | `middle`（中指） | `2` | `1.47` | `1000`=完全张开，`0`=完全闭合 |
| `3` | `index`（食指） | `0` | `1.47` | `1000`=完全张开，`0`=完全闭合 |
| `4` | `thumb_pitch`（大拇指弯曲） | `9` | `0.60` | `1000`=完全张开，`0`=完全闭合 |
| `5` | `thumb_yaw`（大拇指旋转） | `8` | `1.308` | `1000`=完全张开，`0`=完全闭合 |

### 2. 常用 CLI 参数说明（`teleop_real_camera_hand.py`）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--rm65-ip` / `--rm65-port` | `192.168.1.18` / `8080` | RM65 控制器 IP 与 JSON TCP 端口 |
| `--camera-id` | `None`（自动识别 Astra Pro） | OpenCV V4L2 彩色相机设备号；留空时自动按设备名匹配 Astra Pro 节点，也可手动指定如 `0` |
| `--use-depth` | `False` | 开启 OpenNI2 USB 深度流（纯控灵巧手不需要，不建议开启） |
| `--rate-hz` | `15.0` | 后台 `AsyncHandSender` 最大发包频率（Hz） |
| `--deadband` | `14` | 单通道角度变化量 `>= deadband`（反向变向需 `>= 26`）才更新该通道并触发下发，防止邻指微抖 |
| `--speed` / `--force` | `500` / `350` | 启动时调用 `set_hand_speed` / `set_hand_force` 设置灵巧手速度与力矩（`1..1000`） |
| `--min-angle` | `70` | 闭合端安全下限（`0..900`，默认映射 `70..1000`），避免直接下发 `0` 导致机械顶死或过流/堵转保护；`teleop_sim_camera.py` 对应为 `--hand-min-angle` |
| `--use-follow` | `False` | 改用 `hand_follow_angle` 协议（仅限支持该转发指令的定制 RM65 固件） |
| `--zero-is-open` | `False` | 若实际手型为 `0`=张开、`1000`=闭合，加此标志翻转方向 |
| `--sim` / `--dry-run` | `False` | `--sim` 开启左手 MuJoCo 同步预览；`--dry-run` 不连 RM65 硬件 |

---

## 五、常见问题排查

1. **连接成功且有返回值，但真机灵巧手一动不动**
   - 检查网页示教器**工具端供电是否为 `12V`**。
   - **不要随意加 `--use-follow`**：实测出厂 RM65 固件上 `hand_follow_angle` 虽会返回成功但不会透传驱动因时手，默认使用 `set_hand_angle(..., block=False)` 即可正常随动。
2. **启动时在 `openni2.Device.open_any()` 卡死**
   - `teleop_real_camera_hand.py` 默认 `use_depth=False`，不走 OpenNI2；若通过 `teleop_sim_camera.py` 运行且深度流曾被上次 `Ctrl+C` 锁住，优先加 `--no-depth`（或传 `--rm65-ip` 时已默认关闭深度并带 `2.5s` 超时自动降级）。
3. **张开与握拳方向正好相反**
   - 启动时追加 `--zero-is-open` 即可将默认 `1000=张开 / 0=闭合` 切换为 `0=张开 / 1000=闭合`。
4. **某一指（如无名指）卡在闭合位置、退出程序后也无法张开**
   - 因时手到达极限 `0` 或触发过流（`hand_state=5`）/ 堵转（`hand_state=6`）保护后会锁存停机：先在网页示教器将工具端电源 **`12V -> 0V` 等待 3 秒再切回 `12V`** 给末端断电复位；
   - 再运行 `test_hand_ethernet.py --query-only` 查看 `HandStat` / `RMPlus`，并用 `--channel 1 --value 800 --open-val 1000` 轻幅点动无名指验证；
   - 运行遥操作时日志自动保存在 `real_control/logs/hand_cmd_*.log`，且默认 `--hand-min-angle 70`（范围 `70..1000`）不会再发送到 `0`。
