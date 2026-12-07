import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera_input_adapter import CameraInputAdapter

adapter = CameraInputAdapter()
print("按 q 退出（先点一下 Camera Input 窗口）")
try:
    while True:
        adapter.poll()
        time.sleep(0.01)
except KeyboardInterrupt:
    print("中断")
finally:
    adapter.stop()
    print("已释放")