"""Records the overhead camera during a game, for the demo video.

A background thread asks the camera for a frame every `interval` seconds
and saves it with the caption that was current at that moment. Frames only
exist while a MuJoCo run is going. A frame that fails is skipped.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class FrameRecorder(threading.Thread):
    def __init__(self, camera, out_dir: Path, interval: float = 0.5):
        super().__init__(daemon=True)
        self.camera = camera
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.interval = interval
        self.caption = "Tic-Tac-Bot"
        self.count = 0
        self._stop = threading.Event()
        self._log = (self.out_dir / "frames.jsonl").open("w")

    def _grab(self) -> bytes:
        try:
            return self.camera.jpeg(wait_s=0)
        except TypeError:  # a Camera without the wait_s option
            return self.camera.jpeg()

    def run(self) -> None:
        start = time.time()
        while not self._stop.is_set():
            t0 = time.time()
            try:
                data = self._grab()
            except Exception:
                data = b""
            if data:
                name = f"{self.count:05d}.jpg"
                (self.out_dir / name).write_bytes(data)
                self._log.write(json.dumps({"frame": name, "t": round(t0 - start, 2),
                                            "caption": self.caption}) + "\n")
                self._log.flush()
                self.count += 1
            self._stop.wait(max(0.0, self.interval - (time.time() - t0)))

    def stop(self) -> int:
        self._stop.set()
        self.join(timeout=30)
        self._log.close()
        return self.count
