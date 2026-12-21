# RM65 + Inspire Hand 摄像头视觉遥操作（完整历史归档发布包）

本仓库由 `/home/ljl/project/hand_teleop_rejshand` 整理转换生成，**完整保留全部 36 个历史提交与 12 个里程碑标签**（`v0` → `v0.2.20`、`基本优化完成版`、`基本调优完成2`、`左手仿真版本`、`左手仿真镜像2.0优化`、`实物基本跑通版本1`、`做了第一版滤波`），并补充了分类目录与精简运行时依赖（约 `16M`）。

推送到 GitHub 后，在新电脑上只需重建一次 `vr_teleop` 环境并运行一次初始化脚本，即可：
1. **开箱运行最新 `v0.2.20` 版**：右/左手 MuJoCo 镜像仿真、RM65 网口直连左手实物控制与离线评测脚本；
2. **随时 `git checkout` 回退并运行任意历史标签/版本**（运行时模型与 OpenNI2 Redist 不会被 Git 删除）。

---

## 一、分类目录结构

```text
.
├── README.md                                  # 本说明文档
├── .gitignore                                 # 保留模型/OpenNI 运行目录忽略规则，放行 03_runtime_assets/
├── 01_docs/                                   # 【文档分类】新电脑复刻指南、全版本清单、仿真与真机联调文档
│   ├── 新电脑复刻与GitHub迁移完整指南.md       # 双仓库 GitHub 上传与新电脑从零复刻全指南
│   ├── 版本清单与回退指南.md                   # 全部 36+1 个提交与所有标签对照表及回退指令
│   ├── PROJECT_HANDOFF.md                     # 项目交接与环境约定
│   ├── vr_teleop_README.md                    # 上游 vr_teleop README
│   ├── 仿真摄像头项目说明.md                   # v0 → v0.2.20 视觉/仿真/真机调优全记录
│   └── real_control_README.md                 # RM65 网口 + 左手灵巧手硬件联调指南
├── 02_environment/                            # 【环境分类】Conda / pip / uv 清单与一键初始化脚本
│   ├── environment_vr_teleop.yml              # Conda 环境清单（已移除本机 prefix 与绝对路径绑定）
│   ├── requirements_vr_teleop.txt             # pip 精确版本清单
│   ├── setup_runtime.sh                       # 一键部署 03_runtime_assets/ 并安装 AnyDexRetarget
│   └── pyproject.toml / uv.lock / .python-version
├── 03_runtime_assets/                         # 【运行资产分类】约 16M 最小运行时依赖
│   ├── OpenNI-Linux-x64-2.3/Redist/           # Astra Pro OpenNI2 动态库与驱动
│   ├── AnyDexRetarget/                        # 手部重定向源码、配置与 assets/inspire_hand/
│   ├── rm_models/RM65/urdf/RM65-6F/meshes/    # RM65 机械臂 7 个 STL 模型
│   └── scene/                                 # MuJoCo scene XMLs 与 rm65_inspire_dual_assets/
└── [项目根目录]                                # third_party/vr_teleop/、scripts/、integration/ 等
                                               # 保留原路径结构以 100% 兼容全部 36 个历史版本回退
```

---

## 二、在新电脑上从零配置并运行（3 步）

```bash
# 1. 克隆完整仓库（含全部分支与标签）
git clone <你的GitHub仓库地址> hand_teleop_rejshand
cd hand_teleop_rejshand

# 2. 重建 vr_teleop Conda 环境
conda env create -f 02_environment/environment_vr_teleop.yml
conda activate vr_teleop

# 3. 部署运行时模型与 OpenNI2 Redist，并安装本地 AnyDexRetarget
bash 02_environment/setup_runtime.sh
```

---

## 三、常用运行命令

### 1. 纯仿真遥操作（MuJoCo）

```bash
# 左手镜像仿真（右手对摄像头，MuJoCo 镜像显示左手）
python third_party/vr_teleop/example/teleop_sim_camera.py --hand-side left

# 右手原始仿真
python third_party/vr_teleop/example/teleop_sim_camera.py --hand-side right

# 无深度或普通 USB 摄像头模式
python third_party/vr_teleop/example/teleop_sim_camera.py --hand-side left --no-depth
```

### 2. RM65 网口直连左手实物控制

确保有线网卡已配同网段 IP（示例 `192.168.1.100/24` ↔ `192.168.1.18:8080`），且 RM65 网页示教器已开启 **工具端电源 `12V`**（详参 [`01_docs/real_control_README.md`](./01_docs/real_control_README.md)）：

```bash
# 只读查询通信与电压（不触发动作）
python third_party/vr_teleop/real_control/test_hand_ethernet.py --ip 192.168.1.18 --query-only

# 左手仿真 + 真机同步遥操作
python third_party/vr_teleop/example/teleop_sim_camera.py --hand-side left --rm65-ip 192.168.1.18

# 独立真机遥操作入口（不开仿真窗）
python third_party/vr_teleop/real_control/teleop_real_camera_hand.py --ip 192.168.1.18
```

### 3. 录制与离线评测脚本

```bash
python scripts/record_hand_clip.py
python scripts/record_live_teleop.py
python scripts/eval_vr_teleop_clip.py --clip-dir ./outputs/recorded_clip --out-dir ./outputs/eval_vis
```

---

## 四、回退任意历史版本

```bash
# 查看全部标签与提交
git tag -l -n1
git log --oneline --decorate

# 切换到任意历史里程碑（支持中文标签、v0.2.x 标签或 commit hash）
git checkout v0.2.13             # 基本调优完成2
git checkout 左手仿真镜像2.0优化    # v0.2.18
git checkout 实物基本跑通版本1      # v0.2.19
git checkout orig/master         # 原未打包前的 v0.2.20 / 做了第一版滤波

# 切回最新归档发布版
git checkout master
```

详细版本表与新电脑复刻步骤见 [`01_docs/版本清单与回退指南.md`](./01_docs/%E7%89%88%E6%9C%AC%E6%B8%85%E5%8D%95%E4%B8%8E%E5%9B%9E%E9%80%80%E6%8C%87%E5%8D%97.md) 与 [`01_docs/新电脑复刻与GitHub迁移完整指南.md`](./01_docs/%E6%96%B0%E7%94%B5%E8%84%91%E5%A4%8D%E5%88%BB%E4%B8%8EGitHub%E8%BF%81%E7%A7%BB%E5%AE%8C%E6%95%B4%E6%8C%87%E5%8D%97.md)。
