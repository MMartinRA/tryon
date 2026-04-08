"""
utils/helpers.py
────────────────
Utilidades pequeñas y transversales.

  - FPSCounter : mide FPS con media móvil
  - ask_glb_path : obtiene la ruta al GLB desde CLI o input interactivo
"""

import sys
import time
from collections import deque


class FPSCounter:
    """
    Mide FPS usando una ventana deslizante de N frames.

    Uso:
        fps = FPSCounter(window=30)
        fps.tick()
        print(fps.get())
    """

    def __init__(self, window: int = 30):
        self._timestamps: deque[float] = deque(maxlen=window)

    def tick(self):
        """Registra el timestamp del frame actual."""
        self._timestamps.append(time.perf_counter())

    def get(self) -> float:
        """Devuelve los FPS actuales (0 si hay menos de 2 muestras)."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


def ask_glb_path() -> str:
    """
    Obtiene la ruta al archivo GLB:
      1. Primer argumento de línea de comandos, o
      2. Input interactivo si no se pasó ninguno.
    """
    if len(sys.argv) > 1:
        return sys.argv[1].strip('"').strip("'")
    path = input("Ruta al archivo GLB: ").strip().strip('"').strip("'")
    return path
