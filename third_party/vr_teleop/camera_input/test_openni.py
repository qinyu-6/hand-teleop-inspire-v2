"""
OpenNI2 + Astra Pro 深度流最小测试。
在 VS Code 里直接运行此文件。
"""

import os
from pathlib import Path
from openni import openni2

# OpenNI2 SDK 的 Redist 路径（自动定位到本地 camera_input/OpenNI-Linux-x64-2.3/Redist）
REDIST_PATH = str(Path(__file__).resolve().parent / "OpenNI-Linux-x64-2.3" / "Redist")

def main():
    if not os.path.isdir(REDIST_PATH):
        print(f"ERROR: Redist 路径不存在: {REDIST_PATH}")
        return

    openni2.initialize(REDIST_PATH)
    print("OpenNI2 initialized.")

    try:
        dev = openni2.Device.open_any()
        print("Device info:", dev.get_device_info())

        depth_stream = dev.create_depth_stream()
        depth_stream.start()
        print("Depth stream started.")

        frame = depth_stream.read_frame()
        print("Depth frame shape:", frame.height, frame.width)

        depth_stream.stop()
    finally:
        openni2.unload()
        print("OpenNI2 unloaded.")


if __name__ == "__main__":
    main()