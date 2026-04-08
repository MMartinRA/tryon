"""
pose/estimator.py
─────────────────
Traduce los landmarks de MediaPipe en un transform 3D para la prenda.

Responsabilidades:
  - Calcular centro, escala y rotación del torso
  - Aplicar suavizado exponencial para evitar jitter
  - Verificar umbral de visibilidad
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

from tryon.config import GarmentConfig, MediaPipeConfig


# ─── Índices de landmarks de MediaPipe Pose ──────────────────────────────────
LANDMARK = {
    "LEFT_SHOULDER":  11,
    "RIGHT_SHOULDER": 12,
    "LEFT_HIP":       23,
    "RIGHT_HIP":      24,
}


@dataclass
class GarmentTransform:
    """Todos los parámetros que necesita el renderer para posicionar la prenda."""
    cx:          float   # centro X en píxeles
    cy:          float   # centro Y en píxeles
    scale_x:     float   # escala horizontal normalizada (0..1 aprox)
    scale_y:     float   # escala vertical normalizada
    angle_deg:   float   # rotación en grados (eje Z)
    visibility:  float   # confianza mínima de los landmarks (0..1)


class PoseEstimator:
    """
    Calcula el GarmentTransform a partir de los pose_landmarks de MediaPipe.

    Uso:
        estimator = PoseEstimator(frame_w, frame_h, cfg.garment, cfg.mediapipe)
        transform = estimator.compute(results.pose_landmarks)
    """

    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        garment_cfg: GarmentConfig,
        mp_cfg: MediaPipeConfig,
    ):
        self.w   = frame_w
        self.h   = frame_h
        self.gcfg = garment_cfg
        self.mpcfg = mp_cfg

        # Estado del filtro de suavizado
        self._smooth: Optional[GarmentTransform] = None

    # ─── API pública ─────────────────────────────────────────────────────────

    def compute(self, pose_landmarks) -> Optional[GarmentTransform]:
        """
        Devuelve un GarmentTransform suavizado, o None si los landmarks
        no son suficientemente visibles.
        """
        raw = self._raw_transform(pose_landmarks)
        if raw is None:
            return None
        if raw.visibility < self.mpcfg.min_visibility:
            return None

        self._smooth = self._apply_smoothing(raw)
        return self._smooth

    # ─── Cálculo crudo ───────────────────────────────────────────────────────

    def _raw_transform(self, pose_landmarks) -> Optional[GarmentTransform]:
        if pose_landmarks is None:
            return None

        lm = pose_landmarks.landmark
        try:
            ls = self._px(lm, "LEFT_SHOULDER")
            rs = self._px(lm, "RIGHT_SHOULDER")
            lh = self._px(lm, "LEFT_HIP")
            rh = self._px(lm, "RIGHT_HIP")
        except (IndexError, AttributeError):
            return None

        # Centro geométrico del torso
        cx = (ls[0] + rs[0] + lh[0] + rh[0]) / 4
        cy = (ls[1] + rs[1] + lh[1] + rh[1]) / 4

        # Offset vertical configurable
        torso_h = np.linalg.norm(((ls + rs) / 2) - ((lh + rh) / 2))
        cy += torso_h * self.gcfg.vertical_offset

        # Escala proporcional al torso
        shoulder_w = np.linalg.norm(rs - ls)
        scale_x = (shoulder_w / self.w) * self.gcfg.scale_factor
        scale_y = (torso_h   / self.h) * self.gcfg.scale_factor

        # Ángulo de inclinación de hombros
        delta     = rs - ls
        angle_deg = np.degrees(np.arctan2(delta[1], delta[0]))

        # Visibilidad mínima entre los 4 puntos clave
        visibility = min(
            lm[LANDMARK["LEFT_SHOULDER"]].visibility,
            lm[LANDMARK["RIGHT_SHOULDER"]].visibility,
            lm[LANDMARK["LEFT_HIP"]].visibility,
            lm[LANDMARK["RIGHT_HIP"]].visibility,
        )

        return GarmentTransform(
            cx=cx, cy=cy,
            scale_x=scale_x, scale_y=scale_y,
            angle_deg=angle_deg,
            visibility=visibility,
        )

    # ─── Suavizado exponencial ───────────────────────────────────────────────

    def _apply_smoothing(self, raw: GarmentTransform) -> GarmentTransform:
        if self._smooth is None:
            return raw
        alpha = self.gcfg.smoothing_alpha

        def lerp(a, b):
            return a * alpha + b * (1 - alpha)

        return GarmentTransform(
            cx         = lerp(self._smooth.cx,        raw.cx),
            cy         = lerp(self._smooth.cy,        raw.cy),
            scale_x    = lerp(self._smooth.scale_x,   raw.scale_x),
            scale_y    = lerp(self._smooth.scale_y,   raw.scale_y),
            angle_deg  = lerp(self._smooth.angle_deg, raw.angle_deg),
            visibility = raw.visibility,
        )

    # ─── Helpers ─────────────────────────────────────────────────────────────

    def _px(self, lm, key: str) -> np.ndarray:
        idx = LANDMARK[key]
        return np.array([lm[idx].x * self.w, lm[idx].y * self.h])
