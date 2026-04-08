# TryOn – 3D Garment Filter

Prueba virtual de prendas en tiempo real usando MediaPipe Holistic + OpenGL.

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

```bash
# Pasando el GLB por argumento
python main.py remera.glb

# Modo interactivo (pide la ruta)
python main.py
```

### Atajos de teclado

| Tecla | Acción |
|-------|--------|
| `q`   | Salir  |
| `s`   | Guardar captura PNG |
| `d`   | Toggle esqueleto |
| `h`   | Toggle prenda 3D |

---

## Estructura del proyecto

```
tryon/
│
├── main.py                        # Punto de entrada
├── app.py                         # Orquestador principal (TryOnApp)
├── config.py                      # Todos los parámetros configurables
├── requirements.txt
│
├── core/
│   ├── camera.py                  # Abstracción sobre cv2.VideoCapture
│   └── garment.py                 # Carga GLB → GPU (VAO/VBO/EBO)
│
├── pose/
│   └── estimator.py               # Landmarks → GarmentTransform (+ smoothing)
│
├── rendering/
│   ├── offscreen.py               # Contexto OpenGL offscreen con FBO
│   ├── garment_renderer.py        # Renderiza la prenda en el FBO
│   └── compositor.py              # Alpha blend + esqueleto + HUD
│
└── utils/
    └── helpers.py                 # FPSCounter, ask_glb_path
```

---

## Configuración

Todo se controla desde `config.py` sin tocar el resto del código:

```python
from tryon.config import cfg

# Ajustar escala de la prenda
cfg.garment.scale_factor = 2.5

# Bajar el modelo un poco
cfg.garment.vertical_offset = 0.1

# Suavizado más agresivo (menos jitter)
cfg.garment.smoothing_alpha = 0.5

# Usar cámara secundaria
cfg.camera.device_index = 1
```

O con una config completamente nueva:

```python
from tryon.config import AppConfig
from tryon.app import TryOnApp

my_cfg = AppConfig()
my_cfg.garment.scale_factor = 2.8
app = TryOnApp("remera.glb", config=my_cfg)
app.run()
```

---

## Flujo interno

```
Camera (frame BGR)
    │
    ▼
MediaPipe Holistic
    │  pose_landmarks
    ▼
PoseEstimator ──► GarmentTransform (cx, cy, scale, angle, visibility)
    │
    ▼
GarmentRenderer
    │  renderiza GarmentMesh en FBO offscreen
    ▼
Compositor
    │  alpha blend + esqueleto + HUD
    ▼
cv2.imshow
```
