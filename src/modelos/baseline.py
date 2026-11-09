"""
Linea base (referencia a superar) para la prediccion de precio de venta a 12 meses.

Ubicacion: src/modelos/baseline.py
Uso (desde cualquier carpeta):
    python src/modelos/baseline.py

Entrada: data/clean/panel_distrito_mensual.csv  (solo los 21 distritos)
Salidas (reports/tablas/):
    baseline_predicciones.csv
    baseline_metricas.csv

Metodo de evaluacion (validacion temporal, nunca aleatoria):
  Se simulan varios "origenes" de prediccion. En cada origen, el metodo solo ve
  datos hasta ese mes y pronostica los 12 meses siguientes, que luego se
  comparan con lo que realmente ocurrio. El origen principal es el ultimo con
  12 meses de realidad disponibles (p.ej. jun-2025 si los datos llegan a jun-2026).

Metodos de referencia:
  naive               el precio no cambia respecto al ultimo mes conocido
  deriva_12m          sigue la tendencia de los ultimos 12 meses
  deriva_amortiguada  sigue la mitad de esa tendencia (suele ser mas prudente)
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
PANEL = RAIZ / "data" / "clean" / "panel_distrito_mensual.csv"
SALIDA = RAIZ / "reports" / "tablas"

HORIZONTE = 12
PASO_ORIGENES = 3          # meses entre origenes de evaluacion
N_ORIGENES_ATRAS = 24      # el origen mas antiguo es 24 meses antes del ultimo dato
HORIZONTES_TABLA = [1, 3, 6, 9, 12]


def meses(fecha, n):
    return fecha + pd.DateOffset(months=n)


def metodos(base0, base12, h):
    ratio = base0 / base12
    return {
        "naive": base0,
        "deriva_12m": base0 * ratio ** (h / 12),
        "deriva_amortiguada": base0 * ratio ** (0.5 * h / 12),
    }


def main():
    p = pd.read_csv(PANEL, parse_dates=["fecha"])
    d = p[p["nivel"] == "distrito"].pivot(index="fecha", columns="id_serie", values="precio_venta_m2")
    ultimo = d.index.max()
    origenes = [meses(ultimo, -k) for k in range(N_ORIGENES_ATRAS, HORIZONTE - 1, -PASO_ORIGENES)]
    principal = meses(ultimo, -HORIZONTE)

    print(f"Distritos: {d.shape[1]} | datos hasta {ultimo:%Y-%m}")
    print(f"Origenes de evaluacion: {', '.join(f'{o:%Y-%m}' for o in origenes)}")
    print(f"Origen principal: {principal:%Y-%m} -> pronostica {meses(principal, 1):%Y-%m} a {ultimo:%Y-%m}")

    partes = []
    for o in origenes:
        base0, base12 = d.loc[o], d.loc[meses(o, -12)]
        for h in range(1, HORIZONTE + 1):
            t = meses(o, h)
            if t > ultimo:
                continue
            real = d.loc[t]
            for nombre, pred in metodos(base0, base12, h).items():
                df = pd.DataFrame({"id_serie": d.columns, "real": real.values, "pred": pred.values})
                df["origen"], df["h"], df["fecha_objetivo"], df["modelo"] = o, h, t, nombre
                partes.append(df)
    res = pd.concat(partes, ignore_index=True).dropna(subset=["real", "pred"])
    res["error_abs"] = (res["pred"] - res["real"]).abs()
    res["error_pct"] = (res["pred"] - res["real"]) / res["real"]
    res["ape"] = res["error_pct"].abs()

    met = (res.groupby(["origen", "modelo", "h"])
              .agg(mape=("ape", "mean"), mae_eur_m2=("error_abs", "mean"), sesgo=("error_pct", "mean"))
              .reset_index())

    SALIDA.mkdir(parents=True, exist_ok=True)
    res.to_csv(SALIDA / "baseline_predicciones.csv", index=False, encoding="utf-8")
    met.to_csv(SALIDA / "baseline_metricas.csv", index=False, encoding="utf-8")

    def tabla(m, titulo):
        piv = m.pivot_table(index="modelo", columns="h", values="mape")
        sel = piv[[h for h in HORIZONTES_TABLA if h in piv.columns]].copy()
        sel["media_1_12"] = piv.mean(axis=1)
        print(f"\n{titulo}  (MAPE, %)")
        print((sel * 100).round(2).to_string())

    tabla(met[met["origen"] == principal], f"ORIGEN PRINCIPAL {principal:%Y-%m}")
    tabla(met, "PROMEDIO DE TODOS LOS ORIGENES")

    # Sesgo a 12 meses en el origen principal: ayuda a ver si se subestima la subida
    s = met[(met["origen"] == principal) & (met["h"] == HORIZONTE)].set_index("modelo")["sesgo"]
    print("\nSesgo a 12 meses en el origen principal (negativo = se queda corto):")
    print((s * 100).round(2).to_string())

    # Error por distrito del mejor metodo en el origen principal a 12 meses
    sub = res[(res["origen"] == principal) & (res["h"] == HORIZONTE)]
    mejor = sub.groupby("modelo")["ape"].mean().idxmin()
    por_d = (sub[sub["modelo"] == mejor].set_index("id_serie")["ape"] * 100).sort_values()
    print(f"\nMejor referencia a 12 meses: {mejor}. Error por distrito (%):")
    print(por_d.round(2).to_string())
    print(f"\nListo. Archivos en {SALIDA}")


if __name__ == "__main__":
    main()