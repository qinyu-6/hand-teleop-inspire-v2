#!/usr/bin/env python3
"""Safe diagnostic and channel-mapping test utility for Inspire Hand on RM65 Ethernet (port 8080)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rm65_hand_client import INSPIRE_CHANNEL_NAMES, RM65HandClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Test RM65 + Inspire Hand over TCP 8080")
    parser.add_argument("--ip", default="192.168.1.18", help="RM65 controller IP")
    parser.add_argument("--port", type=int, default=8080, help="RM65 JSON TCP port")
    parser.add_argument("--query-only", action="store_true", help="Only query arm version/state/voltage")
    parser.add_argument("--speed", type=int, default=350, help="Hand speed (1..1000)")
    parser.add_argument("--force", type=int, default=350, help="Hand force (1..1000)")
    parser.add_argument(
        "--check-channels",
        action="store_true",
        help="Gently wiggle each channel (0..5) to 500 then back to 1000 one at a time",
    )
    parser.add_argument(
        "--channel",
        type=int,
        default=None,
        choices=range(6),
        help="Test only one specific channel index (0..5)",
    )
    parser.add_argument("--value", type=int, default=650, help="Target angle for single-channel test (0..1000)")
    parser.add_argument("--open-val", type=int, default=1000, help="Return/open value (1000 or 0)")
    parser.add_argument("--min-angle", type=int, default=70, help="Safety lower clamp for --value/--open-val (prevent hitting 0)")
    args = parser.parse_args()

    safe_val = max(args.value, args.min_angle) if args.open_val >= args.min_angle else args.value
    if safe_val != args.value:
        print(f"[Safety] Clamped --value {args.value} -> {safe_val} (min_angle={args.min_angle})")

    with RM65HandClient(args.ip, args.port, timeout=4.0) as client:
        print("Version :", client.get_arm_software_version())
        print("State   :", client.get_current_arm_state())
        print("ToolVolt:", client.get_tool_voltage())
        try:
            print("HandStat:", client.get_hand_state())
        except Exception as exc:
            print("HandStat err:", exc)
        try:
            print("RMPlus  :", client.get_rm_plus_state_info())
        except Exception as exc:
            print("RMPlus err:", exc)

        if args.query_only:
            return 0

        print("Speed   :", client.set_hand_speed(args.speed))
        print("Force   :", client.set_hand_force(args.force))

        if args.channel is not None:
            cmd = [-1] * 6
            cmd[args.channel] = safe_val
            print(f"Moving channel {args.channel} ({INSPIRE_CHANNEL_NAMES[args.channel]}) -> {safe_val}")
            print("Reply   :", client.set_hand_angle(cmd, block=True))
            time.sleep(1.2)
            cmd[args.channel] = args.open_val
            print(f"Returning channel {args.channel} -> {args.open_val}")
            print("Reply   :", client.set_hand_angle(cmd, block=True))
            return 0

        if args.check_channels:
            print("Setting all channels to open_val =", args.open_val)
            print("Reply   :", client.set_hand_angle([args.open_val] * 6, block=True))
            time.sleep(1.0)
            for idx, name in enumerate(INSPIRE_CHANNEL_NAMES):
                cmd = [-1] * 6
                cmd[idx] = safe_val
                print(f"\n[Channel {idx} - expected {name}] -> {safe_val}")
                print("Reply   :", client.set_hand_angle(cmd, block=True))
                time.sleep(1.2)
                cmd[idx] = args.open_val
                print(f"[Channel {idx}] -> {args.open_val}")
                print("Reply   :", client.set_hand_angle(cmd, block=True))
                time.sleep(0.8)
            return 0

        print("No motion flag specified. Pass --query-only, --channel N, or --check-channels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
