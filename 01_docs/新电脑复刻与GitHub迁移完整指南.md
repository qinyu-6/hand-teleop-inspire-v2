# 双仓库 GitHub 上传与新电脑完整复刻指南

本指南同时适用于你手上的 **两个完全自带历史版本的 GitHub 发布仓库**：
1. **仓库 1（新版 · 主力开发版）**：`/home/ljl/project/hand_teleop_rejshand/third_party/vr_teleop/github_release`
   - 完整保留 `v0` → `v0.2.20` 的 **36 个历史提交 + 12 个里程碑标签**（含 `基本优化完成版`、`基本调优完成2`、`左手仿真版本`、`左手仿真镜像2.0优化`、`实物基本跑通版本1`、`做了第一版滤波`），外加顶部归档发布提交（`release/github-ready`）与约 `16M` 运行资产包。
2. **仓库 2（原始参考版 · 完整实验历史）**：`/home/ljl/project/lingqiaoshou/vr_teleop-master/github_release`
   - 完整保留早期探索阶段的 **29 个历史提交 + 12 个分支**（`good/idxfix-diag`、`good/tip-push-3f`、`good/middle-push`、`diag/*`、`backup/before-rollback` 等），外加归档发布提交（`release/github-ready`）与约 `16M` 运行资产包。

---

## 第一部分：从当前电脑直接推送到 GitHub

> 建议在 GitHub 上分别创建两个仓库，例如：`hand-teleop-inspire-v2`（仓库 1）和 `vr-teleop-legacy-history`（仓库 2）。两个目录都已经是**打包干净的完整 Git 仓库**，直接关联远程并推送全部分支和标签即可：

### 1. 推送仓库 1（新版，保留全部历史提交 + 全部里程碑标签）

```bash
cd /home/ljl/project/hand_teleop_rejshand/third_party/vr_teleop/github_release
git remote add origin <你的仓库1 GitHub SSH 或 HTTPS 地址>
git push -u origin --all
git push origin --tags
```

### 2. 推送仓库 2（原始历史版，保留全部 12 分支 + 标签）

```bash
cd /home/ljl/project/lingqiaoshou/vr_teleop-master/github_release
git remote add origin <你的仓库2 GitHub SSH 或 HTTPS 地址>
git push -u origin --all
git push origin --tags
```

---

## 第二部分：在新电脑上从零复刻（Ubuntu 22.04 x86_64）

### 步骤 1：安装基础系统工具与 Conda

```bash
sudo apt update
sudo apt install -y git curl wget libusb-1.0-0 libgl1-mesa-glx libglib2.0-0 net-tools

# 若新电脑未安装 Miniconda：
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda3"
"$HOME/miniconda3/bin/conda" init bash
source ~/.bashrc
```

### 步骤 2：拉取并复刻【仓库 1（新版）】

```bash
# 1. 克隆完整历史仓库
git clone <你的仓库1 GitHub 地址> hand_teleop_rejshand
cd hand_teleop_rejshand

# 2. 重建 vr_teleop Python 3.12 Conda 环境
conda env create -f 02_environment/environment_vr_teleop.yml
conda activate vr_teleop

# 3. 部署运行时模型/场景/OpenNI2 Redist，并安装仓内 AnyDexRetarget
bash 02_environment/setup_runtime.sh
```

#### 运行与回退仓库 1 任意版本：

```bash
# (A) 左手镜像仿真（右手对着摄像头，MuJoCo 镜像显示左手）
python third_party/vr_teleop/example/teleop_sim_camera.py --hand-side left

# (B) 原右手 MuJoCo 仿真（加 --no-depth 可不依赖 OpenNI2 深度）
python third_party/vr_teleop/example/teleop_sim_camera.py --hand-side right

# (C) 录制片段 / 同屏录制 / 离线评测
python scripts/record_hand_clip.py
python scripts/record_live_teleop.py
python scripts/eval_vr_teleop_clip.py --clip-dir ./outputs/recorded_clip --out-dir ./outputs/eval_vis

# (D) 随时切换/回退任意里程碑标签（运行时资产会保留在忽略目录，不会被 Git 删掉）
git checkout v0.2.13             # 基本调优完成2
git checkout 左手仿真镜像2.0优化    # v0.2.18
git checkout 实物基本跑通版本1      # v0.2.19
git checkout orig/master         # 原未打包前的 v0.2.20
git checkout master              # 回到最新归档发布版
```

#### 新电脑连接 RM65 + 左手因时灵巧手实物步骤（仓库 1）：

1. 网线连接电脑网口（或 Type-C 转网口）与 RM65 控制器，给有线网卡配置同网段 IP：
   ```bash
   sudo ip addr add 192.168.1.100/24 dev <你的有线网卡名>
   ping -c 3 192.168.1.18
   nc -zv 192.168.1.18 8080
   ```
2. 浏览器打开 RM65 网页示教器 `http://192.168.1.18`，确保 **扩展 -> 末端控制 -> 工具端电源输出 = `12V`**。
3. 执行只读查询与真机控制：
   ```bash
   python third_party/vr_teleop/real_control/test_hand_ethernet.py --ip 192.168.1.18 --query-only
   python third_party/vr_teleop/example/teleop_sim_camera.py --hand-side left --rm65-ip 192.168.1.18
   python third_party/vr_teleop/real_control/teleop_real_camera_hand.py --ip 192.168.1.18
   ```

---

### 步骤 3：拉取并复刻【仓库 2（原始历史版）】

```bash
# 1. 克隆完整历史仓库（含全部分支和标签）
git clone <你的仓库2 GitHub 地址> vr_teleop_master_legacy
cd vr_teleop_master_legacy

# 2. 若前面还没建过 vr_teleop 环境，可先运行：
# conda env create -f 02_environment/environment_vr_teleop.yml
conda activate vr_teleop

# 3. 部署运行时资产并安装 AnyDexRetarget
bash 02_environment/setup_runtime.sh
```

> 若两个仓库在同一台新电脑切换调试，切到哪个仓库后运行一次 `bash 02_environment/setup_runtime.sh`（或 `pip install --no-deps -e`）即可把当前激活环境中的 `anydexretarget` 指向当前仓库。

#### 运行与回退仓库 2 任意历史版本：

```bash
# 运行最新归档版 master
python example/teleop_sim_camera.py

# 查看全部 12 个分支与所有提交
git log --graph --oneline --decorate --all

# 回退/切换到任意历史分支或提交
git checkout good/idxfix-diag
git checkout orig/master
git checkout 953f4e8

# 若在历史旧提交中使用 Astra Pro 深度流（旧提交曾写死 /home/ljl/project/lingqiaoshou/vr_teleop-master 路径）：
sudo mkdir -p /home/ljl/project/lingqiaoshou
ln -s "$(pwd)" /home/ljl/project/lingqiaoshou/vr_teleop-master

# 用完切回 master
git checkout master
```

---

## 第三部分：新电脑常见硬件/环境排错速查

1. **Astra Pro 摄像头权限 / OpenNI2 卡死**：
   - 将当前用户加入 `video` 和 `plugdev` 组并注销重登：`sudo usermod -aG video,plugdev "$USER"`；
   - 若 `Ctrl+C` 强退后 OpenNI2 锁死，重新插拔一次 Astra Pro USB 线，或在仓库 1 中加 `--no-depth`。
2. **摄像头设备号不同（`--camera-id`）**：
   - 用 `ls /dev/video*` 或 `v4l2-ctl --list-devices` 查看设备号后通过 `--camera-id <编号>` 指定。
3. **无图形界面离线评测报错 OpenGL / GLFW**：
   - 加环境变量 `MUJOCO_GL=egl`。

---

## 第四部分：各仓库历史版本详细清单文档位置

- **仓库 1（新版，36+1 提交 / 12+2 标签）**：[`版本清单与回退指南.md`](./版本清单与回退指南.md)
- **仓库 2（原始版，30+1 提交 / 12 分支）**：[`历史版本与回退指南.md`](./历史版本与回退指南.md)
