"""
rendering/offscreen.py
──────────────────────
Contexto OpenGL offscreen basado en un Framebuffer Object (FBO).

Responsabilidades:
  - Crear una ventana pyglet oculta para obtener un contexto OpenGL
  - Crear FBO con texture de color y renderbuffer de profundidad
  - Proveer begin() / end() para delimitar el renderizado
  - Leer pixels y devolver ndarray BGRA listo para OpenCV
"""

import ctypes
import numpy as np
import pyglet
from pyglet.gl import *
from OpenGL.GL import *


class OffscreenRenderer:
    """
    Renderizador offscreen con FBO.

    Uso:
        renderer = OffscreenRenderer(1280, 720)
        renderer.begin()
        # ... draw calls OpenGL ...
        renderer.end()
        bgra = renderer.read_pixels()
    """

    def __init__(self, width: int, height: int):
        self.width  = width
        self.height = height

        # Ventana oculta → provee el contexto OpenGL
        self._window = pyglet.window.Window(
            width=width, height=height, visible=False
        )
        self._window.switch_to()

        self._fbo      = self._create_fbo()
        self._depth_rb = self._create_depth_rb()

        status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
        if status != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"FBO incompleto: {status:#x}")

        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    # ─── FBO setup ───────────────────────────────────────────────────────────

    def _create_fbo(self) -> GLuint:
        fbo = GLuint()
        glGenFramebuffers(1, ctypes.byref(fbo))
        glBindFramebuffer(GL_FRAMEBUFFER, fbo)

        # Texture de color con alpha
        tex = GLuint()
        glGenTextures(1, ctypes.byref(tex))
        glBindTexture(GL_TEXTURE_2D, tex)
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA,
            self.width, self.height, 0,
            GL_RGBA, GL_UNSIGNED_BYTE, None,
        )
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glFramebufferTexture2D(
            GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0
        )
        self._color_tex = tex
        return fbo

    def _create_depth_rb(self) -> GLuint:
        rb = GLuint()
        glGenRenderbuffers(1, ctypes.byref(rb))
        glBindRenderbuffer(GL_RENDERBUFFER, rb)
        glRenderbufferStorage(
            GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, self.width, self.height
        )
        glFramebufferRenderbuffer(
            GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb
        )
        return rb

    # ─── API pública ─────────────────────────────────────────────────────────

    def begin(self):
        """Activa el FBO. Todos los draw calls van a él hasta end()."""
        self._window.switch_to()
        glBindFramebuffer(GL_FRAMEBUFFER, self._fbo)
        glViewport(0, 0, self.width, self.height)

    def end(self):
        """Desactiva el FBO."""
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def read_pixels(self) -> np.ndarray:
        """
        Lee el contenido del FBO.
        Devuelve ndarray (height, width, 4) en formato BGRA, dtype=uint8.
        """
        self._window.switch_to()
        glBindFramebuffer(GL_FRAMEBUFFER, self._fbo)

        buf = (GLubyte * (4 * self.width * self.height))()
        glReadPixels(0, 0, self.width, self.height, GL_RGBA, GL_UNSIGNED_BYTE, buf)

        glBindFramebuffer(GL_FRAMEBUFFER, 0)

        img = np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 4)
        img = np.flipud(img)               # OpenGL: origen abajo-izquierda
        import cv2
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)

    def switch_to(self):
        """Activa el contexto OpenGL de esta ventana."""
        self._window.switch_to()
