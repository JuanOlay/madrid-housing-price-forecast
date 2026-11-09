"""
Pronostico del precio de venta por BARRIO a 12 meses, con bandas de incertidumbre.

Ubicacion: src/modelos/pronostico_barrio.py
Uso (desde cualquier carpeta), despues de construir_panel.py:
    python src/modelos/pronostico_barrio.py

Entradas:
    data/clean/panel_barrio_mensual.csv
    data/clean/panel_distrito_mensual.csv
Salidas:
    reports/tablas/pronostico_barrio_evaluacion.csv   errores por origen, regla y horizonte
    reports/tablas/pronostico_barrio_bandas.csv       bandas empiricas por horizonte
    data/clean/pronostico_barrio_12m.csv              pronostico final (para Power BI)

Metodo:
  Cada regla define un ritmo de crecimiento anual g que se aplica al precio actual del barrio:
      precio(h) = precio_actual * exp(g * h / 12)
  La evaluacion simula varios origenes (el modelo solo ve datos hasta ese mes) y compara
  con lo que realmente ocurrio. La regla final minimiza el "peor arrepentimiento": la
  distancia al mejor metodo vista desde el origen principal Y desde el promedio de origenes.
  Asi no se premia a la regla que solo funciono bien en una fase del ciclo.
  Las bandas salen de los cocientes real/pronostico observados con esa regla.
  El archivo final incluye dos escenarios: continuidad (ritmo actual del distrito) y
  desaceleracion (la mitad de ese ritmo).

  Aviso: la regla se elige con los mismos datos con los que se evalua, asi que el error
  real futuro puede ser algo mayor que el informado.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
PANEL_B = RAIZ / "data" / "clean" / "panel_barrio_mensual.csv"
PANEL_D = RAIZ / "data" / "clean" / "panel_distrito_mensual.csv"
TABLAS = RAIZ / "reports" / "tablas"
CLEAN = RAIZ / "data" / "clean"

HORIZONTE = 12
PASO_ORIGENES = 3
N_ORIGENES_ATRAS = 24
HORIZONTES_TABLA = [1, 3, 6, 9, 12]
Q_BAJO, Q_ALTO = 0.10, 0.90       # banda del 80%


def meses(fecha, n):
    return fecha + pd.DateOffset(months=n)


def reglas(rb, rd):
    """Ritmo anual (log) que aplica cada regla. rb = ritmo 12m del barrio, rd = del distrito."""
    return {
        "naive": rb * 0.0,
        "barrio_deriva_12m": rb,
        "barrio_amortiguada": 0.5 * rb,
        "distrito_deriva_12m": rd,
        "distrito_amortiguada": 0.5 * rd,
        "distrito_media": 0.75 * rd,
        "mezcla_barrio_distrito": 0.75 * (0.5 * rb + 0.5 * rd),
    }


def ritmos(Pb, Pd, dist_de, origen):
    rb = np.log(Pb.loc[origen] / Pb.loc[meses(origen, -12)])
    rd_dist = np.log(Pd.loc[origen] / Pd.loc[meses(origen, -12)])
    rd = pd.Series(rd_dist.reindex(dist_de).to_numpy(), index=Pb.columns)
    return rb, rd


def tabla(m, titulo):
    piv = m.pivot_table(index="modelo", columns="h", values="mape")
    sel = piv[[h for h in HORIZONTES_TABLA if h in piv.columns]].copy()
    sel["media_1_12"] = piv.mean(axis=1)
    print(f"\n{titulo}  (MAPE, %)")
    print((sel * 100).round(2).sort_values("media_1_12").to_string())
    return sel


def main():
    pb = pd.read_csv(PANEL_B, parse_dates=["fecha"], dtype={"id_distrito": str, "id_barrio": str})
    meta = pb.drop_duplicates("id_serie").set_index("id_serie")[
        ["nombre_barrio", "nombre_distrito", "id_distrito", "usar_venta"]]
    usables = meta.index[meta["usar_venta"]]
    Pb = pb.pivot(index="fecha", columns="id_serie", values="precio_venta_m2")[usables]
    pdist = pd.read_csv(PANEL_D, parse_dates=["fecha"])
    pdist = pdist[pdist["nivel"] == "distrito"]
    Pd = pdist.pivot(index="fecha", columns="id_serie", values="precio_venta_m2")
    dist_de = ("D" + meta.loc[usables, "id_distrito"]).to_numpy()

    ultimo = Pb.index.max()
    origenes = [meses(ultimo, -k) for k in range(N_ORIGENES_ATRAS, HORIZONTE - 1, -PASO_ORIGENES)]
    principal = meses(ultimo, -HORIZONTE)
    print(f"Barrios con venta fiable: {len(usables)} | datos hasta {ultimo:%Y-%m}")
    print(f"Origenes: {', '.join(f'{o:%Y-%m}' for o in origenes)} | principal: {principal:%Y-%m}")

    partes = []
    for o in origenes:
        rb, rd = ritmos(Pb, Pd, dist_de, o)
        base = Pb.loc[o]
        for nombre, g in reglas(rb, rd).items():
            for h in range(1, HORIZONTE + 1):
                t = meses(o, h)
                if t > ultimo:
                    continue
                df = pd.DataFrame({
                    "id_serie": Pb.columns,
                    "real": Pb.loc[t].to_numpy(),
                    "pred": (base * np.exp(g * h / 12)).to_numpy(),
                })
                df["origen"], df["h"], df["modelo"] = o, h, nombre
                partes.append(df)
    res = pd.concat(partes, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna(subset=["real", "pred"])
    res["ape"] = (res["pred"] - res["real"]).abs() / res["real"]
    res["sesgo"] = (res["pred"] - res["real"]) / res["real"]

    met = res.groupby(["origen", "modelo", "h"]).agg(
        mape=("ape", "mean"), mediana_ape=("ape", "median"), sesgo=("sesgo", "mean")).reset_index()
    TABLAS.mkdir(parents=True, exist_ok=True)
    met.to_csv(TABLAS / "pronostico_barrio_evaluacion.csv", index=False, encoding="utf-8")

    tpr = tabla(met[met["origen"] == principal], f"ORIGEN PRINCIPAL {principal:%Y-%m}")
    tp = tabla(met, "PROMEDIO DE TODOS LOS ORIGENES")

    sesgo = met[(met["origen"] == principal) & (met["h"] == HORIZONTE)].set_index("modelo")["sesgo"]
    print("\nSesgo a 12 meses en el origen principal (negativo = se queda corto):")
    print((sesgo * 100).round(2).to_string())

    arrep = pd.concat({
        "arrep_principal": tpr["media_1_12"] - tpr["media_1_12"].min(),
        "arrep_promedio": tp["media_1_12"] - tp["media_1_12"].min(),
    }, axis=1)
    arrep["peor_caso"] = arrep.max(axis=1)
    print("\nArrepentimiento (puntos porcentuales sobre el mejor metodo de cada vista, media 1-12 meses):")
    print((arrep * 100).round(2).sort_values("peor_caso").to_string())
    mejor = arrep["peor_caso"].idxmin()
    print(f"\nRegla elegida (minimo peor arrepentimiento): {mejor}")
    print(f"  a 12 meses: {tp.loc[mejor, 12] * 100:.2f}% de error medio "
          f"(naive: {tp.loc['naive', 12] * 100:.2f}%)")

    # Bandas empiricas con la regla elegida
    r = res[res["modelo"] == mejor].copy()
    r["cociente"] = r["real"] / r["pred"]
    bandas = r.groupby("h")["cociente"].quantile([Q_BAJO, 0.5, Q_ALTO]).unstack()
    bandas.columns = ["q_bajo", "q_mediana", "q_alto"]
    bandas.to_csv(TABLAS / "pronostico_barrio_bandas.csv", encoding="utf-8")
    print(f"\nBandas del {int((Q_ALTO - Q_BAJO) * 100)}% (cociente real/pronostico) por horizonte:")
    print(bandas.loc[HORIZONTES_TABLA].round(3).to_string())

    # Pronostico final desde el ultimo mes con datos
    rb, rd = ritmos(Pb, Pd, dist_de, ultimo)
    todas = reglas(rb, rd)
    g = todas[mejor]
    g_cont, g_desac = todas["distrito_deriva_12m"], todas["distrito_amortiguada"]
    p0 = Pb.loc[ultimo]
    valido = np.isfinite(g) & p0.notna()
    print(f"\nPronostico final desde {ultimo:%Y-%m}: {int(valido.sum())} barrios "
          f"({int((~valido).sum())} sin datos suficientes)")

    filas = []
    for h in range(1, HORIZONTE + 1):
        pred = p0[valido] * np.exp(g[valido] * h / 12)
        f = pd.DataFrame({
            "id_serie": pred.index,
            "fecha": meses(ultimo, h),
            "h": h,
            "precio_actual": p0[valido].to_numpy(),
            "precio_pred": pred.to_numpy(),
            "precio_bajo": (pred * bandas.loc[h, "q_bajo"]).to_numpy(),
            "precio_alto": (pred * bandas.loc[h, "q_alto"]).to_numpy(),
            "esc_continuidad": (p0[valido] * np.exp(g_cont[valido] * h / 12)).to_numpy(),
            "esc_desaceleracion": (p0[valido] * np.exp(g_desac[valido] * h / 12)).to_numpy(),
        })
        filas.append(f)
    out = pd.concat(filas, ignore_index=True)
    out["variacion_pct"] = (out["precio_pred"] / out["precio_actual"] - 1) * 100
    out["metodo"] = mejor
    out = out.merge(meta[["nombre_barrio", "nombre_distrito"]], left_on="id_serie", right_index=True)
    out = out[["id_serie", "nombre_barrio", "nombre_distrito", "fecha", "h", "precio_actual",
               "precio_pred", "precio_bajo", "precio_alto", "esc_continuidad", "esc_desaceleracion",
               "variacion_pct", "metodo"]]
    out.to_csv(CLEAN / "pronostico_barrio_12m.csv", index=False, encoding="utf-8")

    a12 = out[out["h"] == HORIZONTE]["variacion_pct"]
    print(f"Variacion pronosticada a 12 meses entre barrios: mediana {a12.median():+.1f}% | "
          f"p10 {a12.quantile(0.1):+.1f}% | p90 {a12.quantile(0.9):+.1f}%")
    u = out[out["h"] == HORIZONTE]
    for col, nombre in (("esc_desaceleracion", "desaceleracion"), ("precio_pred", "central"),
                        ("esc_continuidad", "continuidad")):
        v = (u[col] / u["precio_actual"] - 1) * 100
        print(f"  Escenario {nombre:<15} mediana {v.median():+.1f}%")
    print(f"\nListo. Pronostico en {CLEAN / 'pronostico_barrio_12m.csv'}")


if __name__ == "__main__":
    main()