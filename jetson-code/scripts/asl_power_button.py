#!/usr/bin/env python3
"""Turn a short J14 button press into an orderly Linux poweroff (Jetson host)."""

import argparse
import glob
import logging
import os
import select
import struct
import sys

from asl_runtime import run_command

LOG = logging.getLogger("asl-button")
BUTTON_KEYS = {116, 142}  # KEY_POWER / KEY_SLEEP (depends on JetPack device tree)
EVENT = struct.Struct("@llHHi")  # Linux input_event, native aarch64 layout
EVIOCGRAB = 0x40044590


def ioctl_read(fd, number, size):
    import fcntl

    data = bytearray(size)
    fcntl.ioctl(fd, (2 << 30) | (size << 16) | (ord("E") << 8) | number, data, True)
    return data


def button_keys(bitmap):
    return {key for key in BUTTON_KEYS if bitmap[key // 8] & (1 << (key % 8))}


def input_devices():
    devices = []
    for path in sorted(glob.glob("/dev/input/event*")):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            try:
                name = bytes(ioctl_read(fd, 0x06, 256)).split(b"\0", 1)[0].decode(errors="replace")
                keys = button_keys(ioctl_read(fd, 0x21, 96))  # EVIOCGBIT(EV_KEY)
                devices.append((path, name, keys))
            finally:
                os.close(fd)
        except OSError as exc:
            LOG.warning("Cannot inspect %s: %s", path, exc)
    return devices


def choose_device(devices, requested):
    if requested != "auto":
        matches = [item for item in devices if item[0] == requested and item[2]]
    else:
        matches = [item for item in devices if item[2] and any(
            label in item[1].lower() for label in ("gpio-keys", "power button", "pmic"))]
    if len(matches) != 1:
        raise RuntimeError("Cannot identify one board power key. Run --list, then use --device /dev/input/eventN.")
    return matches[0]


class PressTracker:
    def __init__(self, initially_held=()):
        self.blocked = set(initially_held)
        self.started = {}

    def reset(self):
        self.started.clear()
        self.blocked = set(BUTTON_KEYS)

    def feed(self, key, value, timestamp):
        if key not in BUTTON_KEYS:
            return False
        if value == 1 and key not in self.blocked:
            self.started.setdefault(key, timestamp)
        elif value == 0:
            self.blocked.discard(key)
            start = self.started.pop(key, None)
            return start is not None and 0.05 <= timestamp - start <= 2.0
        return False


def listen(path, execute=False):
    import fcntl

    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        # Prevent desktop/logind handling from racing this shutdown action.
        # If another process has grabbed the input, fail instead of pretending it works.
        fcntl.ioctl(fd, EVIOCGRAB, 1)
        tracker = PressTracker(button_keys(ioctl_read(fd, 0x18, 96)))  # EVIOCGKEY
        pending = b""
        dropping = False
        LOG.info("%s on %s: briefly press and release J14 button; do not hold.",
                 "LIVE SHUTDOWN" if execute else "DRY RUN", path)
        while True:
            select.select([fd], [], [])
            try:
                chunk = os.read(fd, EVENT.size * 32)
            except BlockingIOError:
                continue
            if not chunk:
                raise RuntimeError("Button input device disconnected")
            pending += chunk
            while len(pending) >= EVENT.size:
                seconds, micros, kind, code, value = EVENT.unpack(pending[:EVENT.size])
                pending = pending[EVENT.size:]
                if kind == 0 and code == 3:  # SYN_DROPPED
                    tracker.reset()
                    dropping = True
                elif dropping:
                    if kind == 0 and code == 0:  # SYN_REPORT
                        dropping = False
                elif kind == 1 and tracker.feed(code, value, seconds + micros / 1e6):
                    LOG.info("Button press accepted")
                    if not execute:
                        LOG.info("DRY RUN: would request systemctl poweroff")
                        continue
                    if not run_command(["systemctl", "poweroff"], 15):
                        raise RuntimeError("Poweroff request failed; see logs")
                    # Keep exclusive ownership and ignore further presses until the OS stops us.
                    while True:
                        select.select([], [], [], 1)
    finally:
        os.close(fd)  # Releases the exclusive input grab too.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List devices without grabbing inputs")
    parser.add_argument("--device", default=os.environ.get("ASL_BUTTON_DEVICE", "auto"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", dest="execute", action="store_true", help="Enable real poweroff")
    mode.add_argument("--dry-run", dest="execute", action="store_false", help="Log only (default)")
    parser.set_defaults(execute=False)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    if not sys.platform.startswith("linux"):
        parser.error("Run on the Jetson host, outside Docker")
    try:
        devices = input_devices()
        if args.list:
            for path, name, keys in devices:
                print("%s  %s  POWER/SLEEP=%s" % (path, name, sorted(keys)))
            return 0
        path, name, _keys = choose_device(devices, args.device)
        LOG.info("Using %s (%s)", path, name)
        listen(path, args.execute)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError) as exc:
        LOG.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
