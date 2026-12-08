# ReJSHand + MuJoCo Inspire Hand 遥操作项目交接文档（Session Handoff）

> 新会话启动时，请先完整阅读本文件，即可无缝接续此前全部进展与决策。

## 1. 核心原则与目录约定
- **工作目录**：`/home/ljl/project/hand_teleop_rejshand/`（Git 仓库根目录，已配置 `.gitignore`）。
- **不动外部原始工程**：`/home/ljl/project/ResJSHand/`、`/home/ljl/project/lingqiaoshou/vr_teleop-master/` 仅作原始备份，所有代码修改与调优**只在本目录内**完成。
- **双 Conda 环境严格隔离**：
  - `rejshand_train`（Python 3.10 + PyTorch 2.5.1+cu124）：仅用于 ReJSHand 模型训练、验证与推理服务。
  - `vr_teleop`（Python 3.12 + OpenCV + MediaPipe 0.10.21 + MuJoCo 4.0.0 + OpenNI2）：仅用于原遥操作系统运行、参数调优与 MuJoCo 仿真，不混装 PyTorch 训练依赖。
- **硬件信息**：NVIDIA GeForce RTX 3050 Laptop GPU（约 3.68 GiB 可用显存，固件功耗上限 35W）；USB 摄像头为 Orbbec Astra Pro（彩色 `/dev/video2` + OpenNI2 深度）。

---

## 2. 关键文件路径清单
- **ReJSHand 训练与权重**：
  - 训练源码：`third_party/ReJSHand/`（已改 `cfg.py`、`dataset.py`、`hand_net.py`、`train.py`、`evaluator.py`）
  - 数据集：`datasets/rejshand_freihand/`（`train.json` 130,240 条、`eval.json` 3,960 条，路径均已重写并校验通过）
  - MANO 纯 NumPy 参数：`third_party/ReJSHand/models/MANO_LEFT_C.pkl`、`MANO_RIGHT_C.pkl`
  - FastViT-MA36 离线预训练权重：`weights/fastvit_ma36/model.safetensors`
  - 训练日志与检查点：`third_party/ReJSHand/train_log/`
    - 体检汇总：`third_party/ReJSHand/train_log/health_summary.log`
    - 详细日志：`third_party/ReJSHand/train_log/out_dsp_2.log`
    - 权重目录：`third_party/ReJSHand/train_log/models_fastvit_ma36/`
- **原 `vr_teleop` 调优与监测工具**：
  - 主程序：`third_party/vr_teleop/example/teleop_sim_camera.py`（已内置 `--headless-monitor`）
  - 摄像头适配：`third_party/vr_teleop/camera_input/camera_input_adapter.py`（已改用本地 OpenNI Redist 路径）
  - 重定向与配置：`third_party/vr_teleop/util/hand_retarget.py`、`third_party/vr_teleop/third_party/AnyDexRetarget/example/config/adaptive/avp/avp_inspire_hand.yaml`
  - 录制与离线评测脚本：`scripts/record_hand_clip.py`、`scripts/eval_vr_teleop_clip.py`
- **ReJSHand ↔ `vr_teleop` 双环境集成桥接**：
  - 推理服务端（`rejshand_train`）：`integration/rejshand_infer_server.py`
  - 摄像头适配端（`vr_teleop`，含 MediaPipe 手框检测裁剪）：`integration/rejshand_camera_adapter.py`
  - 集成遥操作入口（`vr_teleop`）：`integration/teleop_sim_rejshand.py`

---

## 3. Git 版本历史（截止当前）
- `05d2d8a` `v0`: baseline（ReJSHand 训练基础与原始 `vr_teleop`）
- `6b20d59` `v0.1`: 添加 `scripts/record_hand_clip.py` 与 `scripts/eval_vr_teleop_clip.py`
- `aa8a7cb` `v0.2`: `camera_input_adapter.py` 本地 OpenNI 路径 + `teleop_sim_camera.py --headless-monitor`
- `9e28366` `v0.2.1`: 无头监测视角跟踪 `palm` body
- `306d11a` `v0.3.1`: `batch_size=8` + `set_per_process_memory_fraction(0.90)`
- `1f614f4` `v0.3.2`: 切换 `torch.bfloat16`（解决第 60 轮 FP16 NaN 溢出）+ NaN 跳过保护
- `457e202` `v0.3.3`: 将 `BASE_LR` 从 `5e-4` 调至 `1e-4`（解决第 68 轮起梯度发散）
- `bc8d223` `v0.4`: 在 `train.py` 加入自检看门狗（NaN 熔断、存盘前体检、`best` 备份、Loss 发散停机、每 10 轮 320 样本快速验证）

---

## 4. 当前精确进度（已暂停训练，显存已释放）
### A. ReJSHand 模型训练进度
- **当前状态**：已安全暂停，无后台训练进程。
- **最新干净断点**：`latest` 为 **Epoch 78**（`has_nan=False`）；`best` 为 **Epoch 66**（`avg_loss=0.5153`，`has_nan=False`）；另有 `epoch_5` ~ `epoch_75` 定期存档。
- **收敛与验证数据**：
  - `epoch_30`（全量 3,960 样本）：`PA-MPJPE = 15.08 mm`，`MPJPE = 33.15 mm`，`PA-MPVPE = 15.71 mm`，`2D AUC = 0.5081`
  - `epoch_60`（全量 3,960 样本）：`PA-MPJPE = 12.26 mm`，`MPJPE = 26.95 mm`，`PA-MPVPE = 12.67 mm`，`2D AUC = 0.5821`
  - `epoch_70`（320 样本抽测）：`PA-MPJPE = 10.54 mm`，`MPJPE = 21.41 mm`，`PA-MPVPE = 10.82 mm`，`2D AUC = 0.6784`
  - 第 64~78 轮全程 `nan_skips=0`、`bad_epochs=0`，`avg_loss` 稳在 `0.515 ~ 0.541`。
- **继续训练命令**：`cd third_party/ReJSHand && python train.py --resume`（`rejshand_train` 环境，已内置自检看门狗）。

### B. `vr_teleop`（MediaPipe）待排查/调优已知问题
此前通过单指实测与代码检查已发现两处 bug（**尚未修改，留待下一阶段对比调优并逐版提交 Git**）：
1. `HandRetargeter` 12 维输出顺序实测为：`index(0:2), middle(2:4), pinky(4:6), ring(6:8), thumb(8:12)`。`teleop_sim_camera.py` 中的 `hand_qpos_mapping`（`[8,9,10,11, 0,1,2,3, 6,7, 4,5]`）正确，但 `FINGER_QPOS_SLICES` 把 `ring` 和 `pinky` 写反了，导致 `[GateDiag]` 诊断通道错位。
2. `teleop_sim_camera.py` 中 `data.qpos[:6] = home_qpos` 未同步写入 `data.ctrl[:6]`，导致仿真启动后机械臂会脱离初始位姿。

---

## 5. 下一步可选操作
1. **继续 ReJSHand 训练**：从 `latest`（Epoch 78）继续 `--resume`（例如跑到 100 轮触发 `lr/10` 衰减后再做全量 `evaluator.py --epoch latest` 评估）。
2. **用当前 `epoch_78`（`latest`）做全量评估与实机联调**：运行 `evaluator.py --epoch latest`，并用 `integration/rejshand_infer_server.py` + `integration/teleop_sim_rejshand.py` 测摄像头实时效果。
3. **调优原版 `vr_teleop`（MediaPipe）**：用 `scripts/record_hand_clip.py` 录制 12 秒标准动作（或 `--headless-monitor`），逐轮优化并按版本提交 Git。
