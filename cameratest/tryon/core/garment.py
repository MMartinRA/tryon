"""
core/garment.py
───────────────
Carga un GLB y prepara la malla para skinning por CPU.

Novedad vs versión anterior:
  - Analiza el mesh para detectar tipo de manga (musculosa/corta/larga)
  - Asigna a cada vértice un "blend weight" entre anchors del esqueleto
    usando coordenadas normalizadas del bounding box del mesh original.
  - update_vertices(anchors) deforma la malla en CPU cada frame y
    re-sube solo el VBO de posición a GPU (los demás son estáticos).
"""

import ctypes
import numpy as np
import trimesh
from OpenGL.GL import *
from enum import Enum, auto


class SleeveType(Enum):
    TANK    = auto()   # musculosa  — termina en el hombro
    SHORT   = auto()   # manga corta — llega al codo
    LONG    = auto()   # manga larga — llega a la muñeca


def _lerp(a, b, t):
    return a + (b - a) * np.clip(t, 0, 1)


class GarmentMesh:
    """
    Malla de prenda con skinning CPU basado en anchors del esqueleto.

    Flujo:
        g = GarmentMesh("remera.glb")
        g.ensure_gpu_ready()               # llamar con contexto GL activo
        g.update_vertices(anchors)         # cada frame
        g.draw()
    """

    def __init__(self, glb_path: str):
        self.path = glb_path
        mesh = self._load(glb_path)

        # Geometría base (CPU, inmutable)
        self._base_verts = self._center_and_normalize(
            np.array(mesh.vertices, dtype=np.float32)
        )
        self.faces   = np.array(mesh.faces,  dtype=np.uint32)
        self.colors  = self._extract_colors(mesh)
        self.normals = self._compute_normals(self._base_verts, self.faces)

        # Vértices deformados (se actualizan cada frame)
        self.vertices = self._base_verts.copy()

        # Análisis del mesh
        self.sleeve_type = self._detect_sleeve()
        self._weights    = self._compute_weights()

        # GPU
        self._gpu_ready  = False
        self.vao         = None
        self.index_count = self.faces.size

    # ─── Carga ───────────────────────────────────────────────────────────────

    @staticmethod
    def _load(path: str) -> trimesh.Trimesh:
        scene = trimesh.load(path)
        if isinstance(scene, trimesh.Scene):
            return trimesh.util.concatenate(list(scene.dump()))
        return scene

    @staticmethod
    def _center_and_normalize(v: np.ndarray) -> np.ndarray:
        v = v - v.mean(axis=0)
        m = np.abs(v).max()
        return v / m if m > 0 else v

    def _extract_colors(self, mesh) -> np.ndarray:
        try:
            vc = mesh.visual.vertex_colors
            if vc is not None and len(vc) == len(self._base_verts):
                return np.array(vc[:, :3], dtype=np.float32) / 255.0
        except Exception:
            pass
        return np.full((len(self._base_verts), 3), 0.78, dtype=np.float32)

    @staticmethod
    def _compute_normals(verts, faces) -> np.ndarray:
        n = np.zeros_like(verts)
        for face in faces:
            v0, v1, v2 = verts[face]
            fn = np.cross(v1 - v0, v2 - v0)
            length = np.linalg.norm(fn)
            if length > 0:
                fn /= length
            n[face[0]] += fn; n[face[1]] += fn; n[face[2]] += fn
        lens = np.linalg.norm(n, axis=1, keepdims=True)
        lens[lens == 0] = 1
        return n / lens

    # ─── Detección de manga ───────────────────────────────────────────────────

    def _detect_sleeve(self) -> SleeveType:
        """
        Usa el ancho máximo del mesh normalizado para inferir el tipo de manga.
        En el espacio normalizado [-1,1]:
          - musculosa: los brazos del mesh apenas salen del torso (|x| < 0.55)
          - manga corta: ancho medio (0.55 – 0.80)
          - manga larga: ancho grande (> 0.80)
        """
        max_x = float(np.abs(self._base_verts[:, 0]).max())
        if max_x < 0.55:
            st = SleeveType.TANK
        elif max_x < 0.80:
            st = SleeveType.SHORT
        else:
            st = SleeveType.LONG
        print(f"[GarmentMesh] max_x={max_x:.3f}  →  sleeve={st.name}")
        return st

    # ─── Pesos de skinning ────────────────────────────────────────────────────

    def _compute_weights(self) -> np.ndarray:
        """
        Para cada vértice calcula un vector de 9 pesos que suman 1:
          [left_shoulder, right_shoulder,
           left_elbow,    right_elbow,
           left_wrist,    right_wrist,
           left_hip,      right_hip,
           neck]

        La lógica usa las coordenadas normalizadas del mesh original:
          x ∈ [-1, 1]  →  -1 = extremo izquierdo, +1 = extremo derecho
          y ∈ [-1, 1]  →  -1 = arriba (cuello),   +1 = abajo (cadera)
        """
        v  = self._base_verts
        x  = v[:, 0]   # izq ← 0 → der
        y  = v[:, 1]   # arriba ← 0 → abajo
        n  = len(v)

        # Normalizar y a [0,1] dentro del bounding box
        y_min, y_max = y.min(), y.max()
        x_min, x_max = x.min(), x.max()
        yn = (y - y_min) / max(y_max - y_min, 1e-6)   # 0=arriba 1=abajo
        xn = (x - x_min) / max(x_max - x_min, 1e-6)   # 0=izquierda 1=derecha

        # Separación lateral: cuánto a la izquierda/derecha del centro
        # xc ∈ [0,1]:  0 = borde izquierdo, 0.5 = centro, 1 = borde derecho
        xc      = xn
        left    = np.clip(1.0 - xc * 2, 0, 1)   # peso lado izquierdo
        right   = np.clip(xc * 2 - 1,  0, 1)   # peso lado derecho
        center  = 1.0 - left - right             # peso zona central

        # Distribución vertical:
        #   cuello  → yn ~ 0.0
        #   hombro  → yn ~ 0.1
        #   codo    → yn ~ 0.45
        #   muñeca  → yn ~ 0.65  (solo manga larga)
        #   cadera  → yn ~ 1.0
        w_neck   = np.clip(1.0 - yn / 0.15,         0, 1)
        w_shoul  = np.exp(-((yn - 0.10) ** 2) / 0.02)
        w_elbow  = np.exp(-((yn - 0.45) ** 2) / 0.04)
        w_wrist  = np.exp(-((yn - 0.65) ** 2) / 0.03)
        w_hip    = np.clip((yn - 0.75) / 0.25,       0, 1)

        # Para musculosa y manga corta, colapsamos el peso de muñeca al codo
        if self.sleeve_type == SleeveType.TANK:
            w_elbow *= 0;  w_wrist *= 0
        elif self.sleeve_type == SleeveType.SHORT:
            w_wrist *= 0
            # el codo se usa como extremo de manga
        # LONG: usamos todos los weights

        # Construir matriz (N, 9)
        # cols: ls, rs, le, re, lw, rw, lh, rh, neck
        W = np.zeros((n, 9), dtype=np.float32)
        W[:, 0] = w_shoul * left    # left_shoulder
        W[:, 1] = w_shoul * right   # right_shoulder
        W[:, 2] = w_elbow * left    # left_elbow
        W[:, 3] = w_elbow * right   # right_elbow
        W[:, 4] = w_wrist * left    # left_wrist
        W[:, 5] = w_wrist * right   # right_wrist
        W[:, 6] = w_hip   * (left + center * 0.5)   # left_hip
        W[:, 7] = w_hip   * (right + center * 0.5)  # right_hip
        W[:, 8] = w_neck  * center  # neck

        # Renormalizar filas
        row_sum = W.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1
        W /= row_sum
        return W

    # ─── Skinning CPU ─────────────────────────────────────────────────────────

    def update_vertices(self, anchors):
        """
        Deforma los vértices para que se ajusten al esqueleto detectado.
        anchors: BodyAnchors con los puntos del cuerpo en píxeles.
        """
        from tryon.pose.estimator import BodyAnchors

        # Puntos objetivo en pantalla (x, y) — los Z los dejamos en 0
        # Orden: ls, rs, le, re, lw, rw, lh, rh, neck
        targets_2d = np.array([
            anchors.left_shoulder,
            anchors.right_shoulder,
            anchors.left_elbow,
            anchors.right_elbow,
            anchors.left_wrist,
            anchors.right_wrist,
            anchors.left_hip,
            anchors.right_hip,
            anchors.neck,
        ], dtype=np.float32)   # (9, 2)

        # Interpolación: new_pos[i] = sum_j( W[i,j] * target[j] )
        # resultado shape: (N, 2)
        new_xy = self._weights @ targets_2d   # (N,9) @ (9,2) = (N,2)

        self.vertices[:, 0] = new_xy[:, 0]
        self.vertices[:, 1] = new_xy[:, 1]
        # Z: profundidad proporcional al eje Y del mesh base (simula volumen)
        self.vertices[:, 2] = self._base_verts[:, 2] * anchors.shoulder_width * 0.25

        # Recalcular normales con la geometría deformada
        self.normals = self._compute_normals(self.vertices, self.faces)

        # Re-subir VBO de posición y normales a GPU
        if self._gpu_ready:
            self._update_vbo(self._vbo_v, self.vertices)
            self._update_vbo(self._vbo_n, self.normals)

    # ─── GPU ─────────────────────────────────────────────────────────────────

    def ensure_gpu_ready(self):
        if self._gpu_ready:
            return
        self._upload_to_gpu()
        self._gpu_ready = True

    def _upload_to_gpu(self):
        self.vao = GLuint()
        glGenVertexArrays(1, ctypes.byref(self.vao))
        glBindVertexArray(self.vao)

        self._vbo_v = self._make_vbo(self.vertices, attrib=0, components=3, dynamic=True)
        self._vbo_c = self._make_vbo(self.colors,   attrib=1, components=3, dynamic=False)
        self._vbo_n = self._make_vbo(self.normals,  attrib=2, components=3, dynamic=True)
        self._make_ebo(self.faces)

        glBindVertexArray(0)

    @staticmethod
    def _make_vbo(data: np.ndarray, attrib: int, components: int,
                  dynamic: bool = False) -> GLuint:
        vbo = GLuint()
        glGenBuffers(1, ctypes.byref(vbo))
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        usage = GL_DYNAMIC_DRAW if dynamic else GL_STATIC_DRAW
        glBufferData(
            GL_ARRAY_BUFFER, data.nbytes,
            data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            usage,
        )
        glEnableVertexAttribArray(attrib)
        glVertexAttribPointer(attrib, components, GL_FLOAT, GL_FALSE, 0, None)
        return vbo

    @staticmethod
    def _update_vbo(vbo: GLuint, data: np.ndarray):
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferSubData(
            GL_ARRAY_BUFFER, 0, data.nbytes,
            data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    @staticmethod
    def _make_ebo(faces: np.ndarray) -> GLuint:
        ebo = GLuint()
        glGenBuffers(1, ctypes.byref(ebo))
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(
            GL_ELEMENT_ARRAY_BUFFER, faces.nbytes,
            faces.ctypes.data_as(ctypes.POINTER(ctypes.c_uint)),
            GL_STATIC_DRAW,
        )
        return ebo

    def draw(self):
        self.ensure_gpu_ready()
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)

    def __repr__(self):
        return (f"<GarmentMesh '{self.path}' "
                f"verts={len(self._base_verts)} faces={len(self.faces)} "
                f"sleeve={self.sleeve_type.name}>")