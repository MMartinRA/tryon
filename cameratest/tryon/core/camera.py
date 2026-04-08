"""
core/camera.py
──────────────
Abstracción sobre OpenCV VideoCapture.

Responsabilidades:
  - Abrir / cerrar la cámara
  - Configurar resolución y FPS
  - Exponer un iterador de frames
  - Proveer el tamaño real del frame capturado
"""

import cv2
import numpy as np
from typing import Iterator, Tuple

from tryon.config import CameraConfig


class Camera:
    """
    Wrapper sobre cv2.VideoCapture con context-manager support.

    Uso:
        with Camera(cfg.camera) as cam:
            for frame in cam:
                process(frame)
    """

    def __init__(self, config: CameraConfig):
        self.config = config
        self._cap: cv2.VideoCapture | None = None
        self.width  = config.width
        self.height = config.height

    # ─── Context manager ─────────────────────────────────────────────────────

    def open(self):
        cfg = self.config
        self._cap = cv2.VideoCapture(cfg.device_index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"No se pudo abrir la cámara con índice {cfg.device_index}."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        self._cap.set(cv2.CAP_PROP_FPS, cfg.fps)

        # Leer resolución real (puede diferir de la pedida)
        self.width  = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return self

    def close(self):
        if self._cap and self._cap.isOpened():
            self._cap.release()

    def __enter__(self):
        return self.open()

    def __exit__(self, *_):
        self.close()

    # ─── Iteración ───────────────────────────────────────────────────────────

    def __iter__(self) -> Iterator[np.ndarray]:
        """Yield frames BGR mientras la cámara esté abierta."""
        while self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            if not ret:
                break
            yield frame

    def read(self) -> Tuple[bool, np.ndarray | None]:
        """Lectura manual de un solo frame."""
        if self._cap is None:
            return False, None
        return self._cap.read()

    @property
    def size(self) -> Tuple[int, int]:
        """Devuelve (width, height) de la cámara."""
        return self.width, self.height

    def __repr__(self):
        return f"<Camera idx={self.config.device_index} {self.width}x{self.height}>"
