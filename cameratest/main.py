"""
main.py
───────
Punto de entrada del proyecto TryOn.

Uso:
    python main.py remera.glb
    python main.py              # pide la ruta interactivamente
"""

from tryon.utils.helpers import ask_glb_path
from tryon.app import TryOnApp


def main():
    glb_path = ask_glb_path()
    app = TryOnApp(glb_path)
    app.run()


if __name__ == "__main__":
    main()
