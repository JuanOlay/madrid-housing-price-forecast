"""
Pronostico a 12 meses por DISTRITO con los modelos de machine learning (Ridge y XGBoost).

Ubicacion: src/modelos/pronostico_ml_distrito.py
Uso (desde cualquier carpeta), despues de construir_panel.py:
    python src/modelos/pronostico_ml_distrito.py

Entrada:  data/clean/panel_distrito_mensual.csv  (via model.py)
Salida:   data/clean/pronostico_distrito_ml_12m.csv

Que hace:
  Reutiliza las variables, los hiperparametros y la logica de model.py (estrategia directa:
  un modelo por horizonte h = 1..12, entrenado con los 21 distritos juntos). A diferencia de
  model.py, que solo EVALUA en origenes pasados, aqui el origen es el ULTIMO mes con datos:
  se entrena con todos los ejemplos cuyo objetivo (t + h) ya es conocido y se predice hacia
  adelante.

  factor = exp(variacion_log_predicha) = precio(t+h) / precio(t) del distrito.
  anadir_ml_al_mapa.py aplica ese factor al precio actual de cada barrio.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import model as M          # nombre usado en el proyecto
except ImportError:
    import model as M         # nombre alternativo

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "data" / "clean" / "pronostico_distrito_ml_12m.csv"


def main():
    p = pd.read_csv(M.PANEL, parse_dates=["fecha"])
    X, lv, precios = M.construir_features(p)
    cols = list(X.columns)
    ultimo = precios.index.max()
    fechas = X.index.get_level_values("fecha")

    prueba = X.xs(ultimo, level="fecha").dropna()
    if prueba.empty:
        raise SystemExit(f"Ningun distrito tiene todas las variables en {ultimo:%Y-%m}.")
    nombres = (p[p["nivel"] == "distrito"].drop_duplicates("id_serie")
               .set_index("id_serie")["nombre_distrito"])
    base = precios.loc[ultimo, prueba.index]

    print(f"Origen del pronostico: {ultimo:%Y-%m} | distritos: {len(prueba)} | "
          f"variables: {len(cols)}")

    partes = []
    for h in range(1, M.HORIZONTE + 1):
        y = M.largo(lv.shift(-h) - lv, "y")
        datos = X.join(y)
        entren = datos[(fechas <= M.meses(ultimo, -h)) & datos.notna().all(axis=1)]
        if len(entren) < M.MIN_FILAS_ENTRENAMIENTO:
            print(f"  h={h}: solo {len(entren)} filas de entrenamiento, se omite")
            continue
        for nombre, modelo in M.modelos().items():
            modelo.fit(entren[cols].values, entren["y"].values)
            factor = np.exp(modelo.predict(prueba[cols].values))
            partes.append(pd.DataFrame({
                "id_serie": prueba.index,
                "nombre_distrito": nombres.reindex(prueba.index).to_numpy(),
                "modelo": nombre,
                "h": h,
                "fecha": M.meses(ultimo, h),
                "precio_actual": base.to_numpy(),
                "factor": factor,
                "precio_pred": base.to_numpy() * factor,
            }))
        print(f"  h={h}: entrenado con {len(entren)} filas")

    out = pd.concat(partes, ignore_index=True)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SALIDA, index=False, encoding="utf-8")

    a12 = out[out["h"] == M.HORIZONTE].copy()
    a12["var_pct"] = (a12["factor"] - 1) * 100
    print("\nVariacion pronosticada a 12 meses entre distritos (%):")
    print(a12.groupby("modelo")["var_pct"].describe()[["min", "50%", "max"]].round(1).to_string())
    print(f"\nListo. Pronostico en {SALIDA}")


if __name__ == "__main__":
    main()