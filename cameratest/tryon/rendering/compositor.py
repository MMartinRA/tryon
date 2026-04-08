"""
rendering/compositor.py
────────────────────────
Mezcla el render 3D de la prenda sobre el frame BGR de la cámara.

Responsabilidades:
  - Alpha blending con el canal alpha del render
  - Escalar la opacidad según la visibilidad de los landmarks
  - Dibujar el esqueleto de MediaPipe (opcional)
  - Dibujar el HUD con atajos de teclado
"""

import cv2
import numpy as np
import mediapipe as mp



_mp_drawing  = mp.solutions.drawing_utils
_mp_holistic = mp.solutions.holistic


class Compositor:
    """
    Composita el render de la prenda y el esqueleto sobre el frame de cámara.

    Uso:
        comp = Compositor()
        output = comp.composite(frame, garment_bgra, transform)
        output = comp.draw_skeleton(output, results)
        output = comp.draw_hud(output, show_skeleton, show_garment)
    """

    # ─── Composición principal ────────────────────────────────────────────────

    @staticmethod
    def composite(
        frame_bgr: np.ndarray,
        garment_bgra: np.ndarray,
        anchors,
    ) -> np.ndarray:
        """
        Alpha-blend del render de la prenda sobre el frame.
        La opacidad se escala con la visibilidad de los landmarks.
        anchors: BodyAnchors (o cualquier objeto con .visibility float)
        """
        alpha  = garment_bgra[:, :, 3:4].astype(np.float32) / 255.0
        alpha *= anchors.visibility

        garment_rgb = garment_bgra[:, :, :3].astype(np.float32)
        frame_f     = frame_bgr.astype(np.float32)

        result = frame_f * (1.0 - alpha) + garment_rgb * alpha
        return result.astype(np.uint8)

    # ─── Esqueleto ───────────────────────────────────────────────────────────

    @staticmethod
    def draw_skeleton(frame: np.ndarray, results) -> np.ndarray:
        """Dibuja pose, manos y cara sobre el frame."""
        out = frame.copy()

        # Pose
        _mp_drawing.draw_landmarks(
            out, results.pose_landmarks,
            _mp_holistic.POSE_CONNECTIONS,
            _mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=3),
            _mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
        )
        # Mano izquierda
        _mp_drawing.draw_landmarks(
            out, results.left_hand_landmarks,
            _mp_holistic.HAND_CONNECTIONS,
            _mp_drawing.DrawingSpec(color=(121, 22, 76),  thickness=2, circle_radius=4),
            _mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2),
        )
        # Mano derecha
        _mp_drawing.draw_landmarks(
            out, results.right_hand_landmarks,
            _mp_holistic.HAND_CONNECTIONS,
            _mp_drawing.DrawingSpec(color=(80, 22, 10),  thickness=2, circle_radius=4),
            _mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2),
        )
        # Cara
        _mp_drawing.draw_landmarks(
            out, results.face_landmarks,
            _mp_holistic.FACEMESH_CONTOURS,
            _mp_drawing.DrawingSpec(color=(80, 110, 10),  thickness=1, circle_radius=1),
            _mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=1, circle_radius=1),
        )
        return out

    # ─── HUD ─────────────────────────────────────────────────────────────────

    @staticmethod
    def draw_hud(
        frame: np.ndarray,
        show_skeleton: bool,
        show_garment: bool,
        fps: float | None = None,
    ) -> np.ndarray:
        """Dibuja los atajos de teclado y (opcionalmente) el FPS."""
        out = frame.copy()
        font  = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        color = (220, 220, 220)
        shadow = (30, 30, 30)

        lines = [
            f"[d] skeleton : {'ON' if show_skeleton else 'OFF'}",
            f"[h] garment  : {'ON' if show_garment  else 'OFF'}",
            "[s] guardar captura",
            "[q] salir",
        ]
        if fps is not None:
            lines.insert(0, f"FPS: {fps:.1f}")

        for i, text in enumerate(lines):
            y = 22 + i * 22
            cv2.putText(out, text, (11, y + 1), font, scale, shadow, 1, cv2.LINE_AA)
            cv2.putText(out, text, (10, y),     font, scale, color,  1, cv2.LINE_AA)

        return out