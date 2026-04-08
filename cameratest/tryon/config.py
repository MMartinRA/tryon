"""
config.py
─────────
Parámetros globales del proyecto TryOn.
Modificá estos valores para ajustar el comportamiento sin tocar el resto del código.
"""

from dataclasses import dataclass, field


@dataclass
class CameraConfig:
    device_index: int = 0          # índice de la cámara (0 = default)
    width: int = 1280
    height: int = 720
    fps: int = 30


@dataclass
class MediaPipeConfig:
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    model_complexity: int = 1       # 0=lite, 1=full, 2=heavy
    min_visibility: float = 0.4    # umbral mínimo para mostrar prenda


@dataclass
class GarmentConfig:
    # Factor de escala empírico sobre el ancho/alto del torso detectado
    scale_factor: float = 2.2
    # Offset vertical del centro de la prenda respecto al centro del torso
    # positivo = hacia abajo, negativo = hacia arriba (en fracción de alto torso)
    vertical_offset: float = 0.0
    # Suavizado de movimiento (0=sin suavizado, 1=completamente fijo)
    smoothing_alpha: float = 0.35


@dataclass
class RenderConfig:
    # Color de fondo del framebuffer offscreen (R, G, B, A) — 0 = transparente
    clear_color: tuple = (0.0, 0.0, 0.0, 0.0)
    # Parámetros de iluminación
    light_position: tuple = (1.0, 2.0, 2.0, 0.0)
    light_diffuse: tuple  = (1.0, 1.0, 1.0, 1.0)
    light_ambient: tuple  = (0.3, 0.3, 0.3, 1.0)


@dataclass
class AppConfig:
    camera:    CameraConfig    = field(default_factory=CameraConfig)
    mediapipe: MediaPipeConfig = field(default_factory=MediaPipeConfig)
    garment:   GarmentConfig   = field(default_factory=GarmentConfig)
    render:    RenderConfig    = field(default_factory=RenderConfig)
    window_title: str = "TryOn – 3D Garment Filter"
    show_skeleton: bool = True
    show_garment: bool  = True


# Instancia global lista para importar
cfg = AppConfig()