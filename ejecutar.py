"""
Lanzador del proyecto: instala las librerias que falten y ejecuta el pipeline.

Ubicacion: raiz del proyecto (junto a requirements.txt)
Uso (no necesita que pip este en el PATH, solo Python):
    python ejecutar.py                 # instala lo que falte y corre todo el pipeline
    python ejecutar.py --mapa          # instala lo que falte y solo regenera el mapa
    python ejecutar.py --solo-instalar # solo instala las librerias
En Windows tambien sirve:  py ejecutar.py

Las librerias se instalan con "<este Python> -m pip install ...", que funciona aunque el
comando "pip" no este en el PATH. Si pip no existe, se intenta activarlo con ensurepip.
Se instalan en el Python que ejecuta este archivo (si usas un entorno virtual, en ese).
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent

# (nombre del modulo al importarlo, nombre del paquete en pip, obligatorio)
LIBRERIAS = [
    ("numpy", "numpy", True),
    ("pandas", "pandas", True),
    ("sklearn", "scikit-learn", True),
    ("xgboost", "xgboost", False),   # opcional: sin el, model.py usa GradientBoosting de scikit-learn
]

PIPELINE = [
    "src/limpieza/limpiar_oferta.py",
    "src/limpieza/limpiar_anual.py",
    "src/features/construir_panel.py",
    "src/modelos/baseline.py",
    "src/modelos/model.py",
    "src/modelos/pronostico_barrio.py",
    "src/modelos/pronostico_ml_distrito.py",
    "src/frontend/generar_mapa.py",
]
SOLO_MAPA = ["src/frontend/generar_mapa.py"]


def falta(modulo):
    return importlib.util.find_spec(modulo) is None


def pip(*args):
    return subprocess.run([sys.executable, "-m", "pip", *args]).returncode


def asegurar_pip():
    if subprocess.run([sys.executable, "-m", "pip", "--version"],
                      capture_output=True).returncode == 0:
        return True
    print("pip no esta disponible en este Python; intentando activarlo (ensurepip)...")
    subprocess.run([sys.executable, "-m", "ensurepip", "--upgrade"])
    return subprocess.run([sys.executable, "-m", "pip", "--version"],
                          capture_output=True).returncode == 0


def instalar_faltantes():
    pendientes = [(m, p, obl) for m, p, obl in LIBRERIAS if falta(m)]
    if not pendientes:
        print("Librerias: todo instalado.")
        return
    print("Faltan librerias: " + ", ".join(p for _, p, _ in pendientes))
    if not asegurar_pip():
        sys.exit("No se pudo activar pip. Instala Python desde python.org marcando "
                 "'Add Python to PATH' o instala pip manualmente.")
    for modulo, paquete, obligatorio in pendientes:
        print(f"\nInstalando {paquete}...")
        pip("install", paquete)
        importlib.invalidate_caches()
        if falta(modulo):
            if obligatorio:
                sys.exit(f"No se pudo instalar {paquete} (obligatoria). Revisa la conexion a "
                         f"internet o prueba:  {sys.executable} -m pip install {paquete}")
            print(f"AVISO: no se pudo instalar {paquete} (opcional); el proyecto funciona sin ella.")


def correr(pasos):
    for rel in pasos:
        ruta = RAIZ / rel
        if not ruta.exists():
            print(f"[omitido] no existe {rel}")
            continue
        print(f"\n{'=' * 64}\n>> {rel}\n{'=' * 64}", flush=True)
        if subprocess.run([sys.executable, str(ruta)], cwd=RAIZ).returncode != 0:
            sys.exit(f"\nFallo {rel}. Se detiene aqui.")
    print("\nListo.")


def main():
    args = set(sys.argv[1:])
    instalar_faltantes()
    if "--solo-instalar" in args:
        return
    correr(SOLO_MAPA if "--mapa" in args else PIPELINE)


if __name__ == "__main__":
    main()