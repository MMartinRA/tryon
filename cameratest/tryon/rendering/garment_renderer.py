"""
rendering/garment_renderer.py
──────────────────────────────
Renderiza una GarmentMesh ya deformada por skinning CPU.

La proyección ahora es directa: los vértices ya están en coordenadas
de pantalla (píxeles), así que solo necesitamos una proyección ortográfica
1:1 y una cámara alineada con el plano del frame.
"""

import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *

from tryon.core.garment import GarmentMesh
from tryon.pose.estimator import BodyAnchors
from tryon.rendering.offscreen import OffscreenRenderer
from tryon.config import RenderConfig


class GarmentRenderer:
    """
    Uso:
        renderer = GarmentRenderer(w, h, cfg.render)
        bgra     = renderer.render(garment, anchors)
    """

    def __init__(self, frame_w: int, frame_h: int, render_cfg: RenderConfig):
        self.w   = frame_w
        self.h   = frame_h
        self.cfg = render_cfg

        self.offscreen = OffscreenRenderer(frame_w, frame_h)
        self._setup_gl()

    def _setup_gl(self):
        self.offscreen.switch_to()
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glShadeModel(GL_SMOOTH)

        c = self.cfg
        glLightfv(GL_LIGHT0, GL_POSITION, (GLfloat * 4)(*c.light_position))
        glLightfv(GL_LIGHT0, GL_DIFFUSE,  (GLfloat * 4)(*c.light_diffuse))
        glLightfv(GL_LIGHT0, GL_AMBIENT,  (GLfloat * 4)(*c.light_ambient))

        # Segunda luz desde atrás para dar volumen
        glEnable(GL_LIGHT1)
        glLightfv(GL_LIGHT1, GL_POSITION, (GLfloat * 4)(-1.0, -1.0, -2.0, 0.0))
        glLightfv(GL_LIGHT1, GL_DIFFUSE,  (GLfloat * 4)(0.3, 0.3, 0.3, 1.0))
        glLightfv(GL_LIGHT1, GL_AMBIENT,  (GLfloat * 4)(0.0, 0.0, 0.0, 1.0))

    # ─── Render principal ────────────────────────────────────────────────────

    def render(self, garment: GarmentMesh, anchors: BodyAnchors) -> np.ndarray:
        """
        1. Deforma el mesh con los anchors actuales.
        2. Renderiza y devuelve BGRA.
        """
        self.offscreen.switch_to()

        # Deformar vértices CPU → re-sube VBO automáticamente
        garment.ensure_gpu_ready()
        garment.update_vertices(anchors)

        self.offscreen.begin()
        self._clear()
        self._set_projection()
        self._set_modelview(anchors)
        self._draw(garment)
        self.offscreen.end()

        return self.offscreen.read_pixels()

    # ─── Setup GL por frame ───────────────────────────────────────────────────

    def _clear(self):
        r, g, b, a = self.cfg.clear_color
        glClearColor(r, g, b, a)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    def _set_projection(self):
        """
        Proyección ortográfica 1:1 con coordenadas de pantalla.
        Los vértices ya están en píxeles después del skinning.
        """
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        # origen arriba-izquierda, z va de -1000 a 1000
        glOrtho(0, self.w, self.h, 0, -1000, 1000)

    def _set_modelview(self, anchors: BodyAnchors):
        """
        Identity: los vértices ya están posicionados por skinning.
        Solo actualizamos la posición de la luz principal para que
        siga la orientación del torso.
        """
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        # Luz principal siempre desde el frente-arriba de la persona
        cx, cy = anchors.shoulder_center
        glLightfv(GL_LIGHT0, GL_POSITION,
                  (GLfloat * 4)(cx, cy - anchors.torso_height, 300.0, 1.0))

    @staticmethod
    def _draw(garment: GarmentMesh):
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        garment.draw()