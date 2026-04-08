"""
app.py
──────
Orquestador principal del TryOn.

Atajos:
  q → salir | s → captura PNG | d → toggle esqueleto | h → toggle prenda
"""

import cv2
import mediapipe as mp

from tryon.config import AppConfig, cfg as default_cfg
from tryon.core.camera import Camera
from tryon.core.garment import GarmentMesh
from tryon.pose.estimator import PoseEstimator
from tryon.rendering.garment_renderer import GarmentRenderer
from tryon.rendering.compositor import Compositor
from tryon.utils.helpers import FPSCounter, ask_glb_path


class TryOnApp:
    def __init__(self, glb_path: str, config: AppConfig | None = None):
        self.cfg  = config or default_cfg
        self.glb_path = glb_path
        self.show_skeleton = self.cfg.show_skeleton
        self.show_garment  = self.cfg.show_garment

    def run(self):
        print(f"[TryOn] Cargando modelo: {self.glb_path}")
        garment = GarmentMesh(self.glb_path)
        print(f"[TryOn] {garment}")

        mp_holistic = mp.solutions.holistic
        fps_counter = FPSCounter(window=30)
        compositor  = Compositor()
        capture_idx = 0

        with Camera(self.cfg.camera) as cam:
            w, h = cam.size
            print(f"[TryOn] Cámara: {w}x{h}")

            renderer  = GarmentRenderer(w, h, self.cfg.render)
            estimator = PoseEstimator(w, h, self.cfg.garment, self.cfg.mediapipe)

            mp_cfg = self.cfg.mediapipe
            with mp_holistic.Holistic(
                min_detection_confidence = mp_cfg.min_detection_confidence,
                min_tracking_confidence  = mp_cfg.min_tracking_confidence,
                model_complexity         = mp_cfg.model_complexity,
            ) as holistic:

                print("[TryOn] Iniciando. Teclas: q salir | s captura | d skeleton | h prenda")

                for frame in cam:
                    fps_counter.tick()

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    results = holistic.process(rgb)
                    rgb.flags.writeable = True
                    output = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                    # ── Prenda con skinning ────────────────────────────────
                    if self.show_garment:
                        anchors = estimator.compute(results.pose_landmarks)
                        if anchors is not None:
                            garment_bgra = renderer.render(garment, anchors)
                            output = compositor.composite(output, garment_bgra, anchors)

                    # ── Esqueleto ──────────────────────────────────────────
                    if self.show_skeleton:
                        output = compositor.draw_skeleton(output, results)

                    # ── HUD ────────────────────────────────────────────────
                    output = compositor.draw_hud(
                        output,
                        show_skeleton=self.show_skeleton,
                        show_garment=self.show_garment,
                        fps=fps_counter.get(),
                    )

                    cv2.imshow(self.cfg.window_title, output)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    elif key == ord("s"):
                        capture_idx += 1
                        fname = f"tryon_capture_{capture_idx:03d}.png"
                        cv2.imwrite(fname, output)
                        print(f"[TryOn] Captura guardada: {fname}")
                    elif key == ord("d"):
                        self.show_skeleton = not self.show_skeleton
                    elif key == ord("h"):
                        self.show_garment = not self.show_garment

        cv2.destroyAllWindows()
        print("[TryOn] Fin.")