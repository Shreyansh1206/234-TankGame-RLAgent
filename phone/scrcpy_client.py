"""Minimal scrcpy client: low-latency video frames + multi-touch injection.

Talks directly to the scrcpy server (v5.0.1) running on the phone:
  - video socket: raw H.264 stream, decoded with PyAV on a background thread
  - control socket: INJECT_TOUCH_EVENT messages (supports multiple pointers)

Touch coordinates are given in *video frame* pixels (the server rejects events
whose declared screen size does not match the current video size).
"""

from __future__ import annotations

import os
import random
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import av
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ADB = str(ROOT / "tools/platform-tools/adb")
SERVER_JAR = str(ROOT / "tools/scrcpy/scrcpy-server")
SERVER_VERSION = "5.0.1"
DEVICE_JAR = "/data/local/tmp/scrcpy-server.jar"

# Android MotionEvent actions
ACTION_DOWN, ACTION_UP, ACTION_MOVE = 0, 1, 2
TYPE_INJECT_TOUCH_EVENT = 2


def adb(*args: str, check: bool = True, serial: str | None = None) -> str:
    pre = ["-s", serial] if serial else []
    return subprocess.run([ADB, *pre, *args], check=check, capture_output=True, text=True).stdout


class ScrcpyClient:
    def __init__(self, max_size: int = 800, max_fps: int = 60, bit_rate: int = 4_000_000,
                 port: int = 27183, serial: str | None = None):
        """serial: adb device serial (e.g. 'emulator-5554'); None = adb default / $ANDROID_SERIAL."""
        self.max_size, self.max_fps, self.bit_rate, self.port = max_size, max_fps, bit_rate, port
        self.serial = serial
        self.scid = random.randint(1, 0x7FFFFFFF)
        self._frame: np.ndarray | None = None
        self._frame_time = 0.0
        self._frame_pts = 0.0
        self._frame_count = 0
        self._cond = threading.Condition()
        self._running = False
        self._ctrl_lock = threading.Lock()
        self.width = self.height = 0

    # ------------------------------------------------------------------ setup
    def start(self, timeout: float = 10.0) -> "ScrcpyClient":
        adb("push", SERVER_JAR, DEVICE_JAR, serial=self.serial)
        name = f"scrcpy_{self.scid:08x}"
        adb("forward", f"tcp:{self.port}", f"localabstract:{name}", serial=self.serial)
        cmd = [ADB, *(["-s", self.serial] if self.serial else []), "shell", f"CLASSPATH={DEVICE_JAR}", "app_process", "/",
               "com.genymobile.scrcpy.Server", SERVER_VERSION,
               f"scid={self.scid:08x}", "log_level=warn", "tunnel_forward=true",
               "audio=false", "control=true", "video_codec=h264",
               f"max_size={self.max_size}", f"max_fps={self.max_fps}",
               f"video_bit_rate={self.bit_rate}", "stay_awake=true",
               # keep the dummy byte so we know the server is really listening;
               # frame meta gives us device-side PTS (precise capture timing)
               "send_device_meta=false", "send_frame_meta=true", "send_codec_meta=true",
               "send_dummy_byte=true"]
        self._server = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        deadline = time.time() + timeout
        while True:
            try:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=2)
                if s.recv(1) == b"\x00":  # dummy byte => server accepted
                    self.video_sock = s
                    break
                s.close()
            except OSError:
                pass
            if time.time() > deadline:
                raise TimeoutError("scrcpy server did not come up:\n" + self._server_output())
            time.sleep(0.1)
        self.video_sock.settimeout(None)
        self.ctrl_sock = socket.create_connection(("127.0.0.1", self.port))
        self.ctrl_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        self._running = True
        threading.Thread(target=self._video_loop, daemon=True).start()
        threading.Thread(target=self._drain_ctrl, daemon=True).start()
        if not self.wait_frame(timeout=timeout):
            raise TimeoutError("no video frame received:\n" + self._server_output())
        return self

    def _server_output(self) -> str:
        try:
            self._server.terminate()
            return self._server.communicate(timeout=2)[0].decode(errors="replace")
        except Exception as e:  # noqa: BLE001
            return f"<no output: {e}>"

    def stop(self):
        self._running = False
        for s in (getattr(self, "video_sock", None), getattr(self, "ctrl_sock", None)):
            try:
                s and s.close()
            except OSError:
                pass
        if getattr(self, "_server", None):
            self._server.terminate()
        adb("forward", "--remove", f"tcp:{self.port}", check=False, serial=self.serial)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ------------------------------------------------------------------ video
    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.video_sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("video socket closed")
            buf += chunk
        return bytes(buf)

    def _video_loop(self):
        codec = av.CodecContext.create("h264", "r")
        codec.flags |= av.codec.context.Flags.low_delay
        config = b""
        try:
            self._recv_exact(4)  # codec id (h264)
            while self._running:
                head = self._recv_exact(12)
                if head[0] & 0x80:  # session packet (start / rotation): width, height follow
                    continue
                pts_flags, size = struct.unpack(">QI", head)
                payload = self._recv_exact(size)
                if pts_flags & (1 << 62):  # config packet (SPS/PPS): prepend to next frame
                    config += payload
                    continue
                pts_us = pts_flags & ((1 << 62) - 1) & ~(1 << 61)
                pkt = av.Packet(config + payload)
                config = b""
                for frame in codec.decode(pkt):
                    img = frame.to_ndarray(format="bgr24")
                    with self._cond:
                        self._frame = img
                        self.height, self.width = img.shape[:2]
                        self._frame_time = time.time()
                        self._frame_pts = pts_us / 1e6
                        self._frame_count += 1
                        self._cond.notify_all()
        except (OSError, ConnectionError):
            pass
        self._running = False

    def _drain_ctrl(self):
        # device -> client messages (clipboard etc.); we just discard them
        while self._running:
            try:
                if not self.ctrl_sock.recv(4096):
                    break
            except OSError:
                break

    def wait_frame(self, after: int | None = None, timeout: float = 1.0) -> bool:
        """Block until a frame newer than `after` (a frame count) exists."""
        after = -1 if after is None else after
        with self._cond:
            return self._cond.wait_for(lambda: self._frame is not None and self._frame_count > after,
                                       timeout=timeout)

    def latest(self) -> tuple[np.ndarray | None, int, float]:
        """(frame BGR, frame index, receive timestamp) — most recent decoded frame."""
        with self._cond:
            return self._frame, self._frame_count, self._frame_time

    def latest_pts(self) -> float:
        """Device-side capture timestamp (seconds, arbitrary origin) of the latest frame."""
        with self._cond:
            return self._frame_pts

    # ------------------------------------------------------------------ touch
    def touch(self, action: int, x: float, y: float, pointer_id: int = 0):
        """x, y in video-frame pixels. pointer_id distinguishes simultaneous fingers."""
        pressure = 0xFFFF if action != ACTION_UP else 0
        msg = struct.pack(">BBqiiHHHii", TYPE_INJECT_TOUCH_EVENT, action, pointer_id,
                          int(x), int(y), self.width, self.height, pressure, 0, 0)
        with self._ctrl_lock:
            self.ctrl_sock.sendall(msg)

    def down(self, x, y, pointer_id=0):
        self.touch(ACTION_DOWN, x, y, pointer_id)

    def up(self, x, y, pointer_id=0):
        self.touch(ACTION_UP, x, y, pointer_id)

    def tap(self, x, y, hold: float = 0.1, pointer_id=0):
        self.down(x, y, pointer_id)
        time.sleep(hold)
        self.up(x, y, pointer_id)
