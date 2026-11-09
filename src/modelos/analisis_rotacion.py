"""
Contraste de la premisa: los distritos con mas reventa rapida (vivienda vendida con
0-2 anios de posesion) suben mas de precio en el periodo siguiente?

Ubicacion: src/modelos/analisis_rotacion.py   (o src/features/)
Uso (desde cualquier carpeta), despues de limpiar_anual.py y construir_panel.py:
    python src/modelos/analisis_rotacion.py

Entradas:
    data/interim/anual_4_2_1_17_largo.csv   posesion por tramos
    data/interim/anual_4_2_1_16_largo.csv   dias medios de posesion
    data/interim/anual_4_2_1_1_largo.csv    transacciones
    data/clean/panel_distrito_mensual.csv   precio de venta mensual por distrito
Salida:
    reports/tablas/rotacion_distrito_anio.csv

Metodo: cada anio se compara un distrito con los demas (se resta la media del anio,
asi se elimina el ciclo comun a todo Madrid). Dos alineaciones temporales:
  A) informativa: variable del anio Y vs alza de dic(Y) a dic(Y+1)
  B) operativa:   variable del anio Y vs alza de jun(Y+1) a jun(Y+2)
     (el dato de Y se publica hacia mitad de Y+1, asi que solo desde ahi se podria usar)
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
INTERIM = RAIZ / "data" / "interim"
PANEL = RAIZ / "data" / "clean" / "panel_distrito_mensual.csv"
SALIDA = RAIZ / "reports" / "tablas"

# Ultimo anio con datos reales (los posteriores son copias, detectadas en limpiar_anual.py)
ANIO_MIN = {"4_2_1_17": 2017, "4_2_1_16": 2016, "4_2_1_1": 2007}   # 2016 de 4_2_1_17 incompleto
ANIO_MAX = {"4_2_1_17": 2024, "4_2_1_16": 2024, "4_2_1_1": 2025}


def leer_anual(cod, categorias):
    df = pd.read_csv(INTERIM / f"anual_{cod}_largo.csv", dtype={"id_distrito": str})
    df = df[(df["nivel"] == "distrito") & df["categoria"].isin(categorias)]
    df = df[(df["anio"] >= ANIO_MIN[cod]) & (df["anio"] <= ANIO_MAX[cod])]
    return df.pivot_table(index=["id_serie", "anio"], columns="categoria", values="valor", aggfunc="first")


def construir_variables():
    r = leer_anual("4_2_1_17", ["Total", "0-2 años"])
    d = leer_anual("4_2_1_16", ["Total (promedio días)"])
    t = leer_anual("4_2_1_1", ["Total viviendas"])

    v = pd.DataFrame(index=r.index)
    v["rot_0_2"] = r["0-2 años"] / r["Total"].where(r["Total"] > 0)
    v = v.join(d.rename(columns={"Total (promedio días)": "dias_posesion"}), how="outer")
    v = v.join(t.rename(columns={"Total viviendas": "transacciones"}), how="outer").reset_index()
    v = v.sort_values(["id_serie", "anio"])
    g = v.groupby("id_serie")
    cons = g["anio"].diff() == 1
    v["d_rot_0_2"] = np.where(cons, v["rot_0_2"] - g["rot_0_2"].shift(1), np.nan)
    v["d_log_dias"] = np.where(cons, np.log(v["dias_posesion"] / g["dias_posesion"].shift(1)), np.nan)
    v["d_log_trans"] = np.where(cons, np.log(v["transacciones"] / g["transacciones"].shift(1)), np.nan)
    return v


def precios():
    p = pd.read_csv(PANEL, parse_dates=["fecha"])
    p = p[p["nivel"] == "distrito"]
    return p.pivot(index="fecha", columns="id_serie", values="precio_venta_m2")


def alza(P, origen, sid):
    """log(P[origen+12m]/P[origen]) y el ritmo previo log(P[origen]/P[origen-12m])."""
    fin = origen + pd.DateOffset(months=12)
    ini = origen - pd.DateOffset(months=12)
    if fin not in P.index or ini not in P.index or origen not in P.index:
        return np.nan, np.nan
    return np.log(P.loc[fin, sid] / P.loc[origen, sid]), np.log(P.loc[origen, sid] / P.loc[ini, sid])


def alinear(v, P, modo):
    filas = []
    for _, f in v.iterrows():
        y = int(f["anio"])
        origen = pd.Timestamp(year=y, month=12, day=1) if modo == "A" else pd.Timestamp(year=y + 1, month=6, day=1)
        sig, prev = alza(P, origen, f["id_serie"])
        filas.append((sig, prev))
    out = v.copy()
    out["alza_sig"] = [a for a, _ in filas]
    out["ritmo_prev"] = [b for _, b in filas]
    return out.dropna(subset=["alza_sig"])


def ols_cluster(y, X, grupos):
    """MCO con errores estandar robustos agrupados (por distrito)."""
    X = np.column_stack([np.ones(len(y)), X])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(grupos):
        idx = grupos == g
        s = X[idx].T @ u[idx]
        meat += np.outer(s, s)
    G, N, K = len(np.unique(grupos)), len(y), X.shape[1]
    ajuste = (G / (G - 1)) * ((N - 1) / (N - K))
    cov = ajuste * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.diag(cov))


def dentro_de_anio(df, cols):
    """Resta la media de cada anio (todos los distritos), para quitar el ciclo comun."""
    out = df.copy()
    for c in cols:
        out[c] = out[c] - out.groupby("anio")[c].transform("mean")
    return out


def spearman_por_anio(df, x):
    s = df.dropna(subset=[x, "alza_sig"]).groupby("anio").apply(
        lambda g: g[x].corr(g["alza_sig"], method="spearman") if len(g) >= 8 else np.nan,
        include_groups=False)
    return s.dropna()


def informe(v, P, modo, titulo):
    d = alinear(v, P, modo)
    print(f"\n{'=' * 66}\n{titulo}\n{'=' * 66}")

    # 1) Correlacion de rangos por anio
    sp = spearman_por_anio(d, "rot_0_2")
    print("\nCorrelacion de Spearman entre rotacion 0-2 anios (anio Y) y alza siguiente, por anio Y:")
    print(sp.round(2).to_string())
    if len(sp):
        print(f"Promedio: {sp.mean():+.2f} | anios con signo positivo: {(sp > 0).sum()} de {len(sp)}")

    # 2) Regresion dentro de cada anio
    r = d.dropna(subset=["rot_0_2", "ritmo_prev"]).copy()
    r = dentro_de_anio(r, ["rot_0_2", "alza_sig", "ritmo_prev"])
    sd = r["rot_0_2"].std()
    x1 = (r["rot_0_2"] / sd).to_numpy()
    y = (r["alza_sig"] * 100).to_numpy()
    g = r["id_serie"].to_numpy()
    print(f"\nRegresion (puntos porcentuales de alza por 1 desviacion tipica de rotacion; N={len(r)}):")
    b, se = ols_cluster(y, x1[:, None], g)
    print(f"  Solo rotacion:               coef = {b[1]:+.2f} pp | t = {b[1] / se[1]:+.2f}")
    X2 = np.column_stack([x1, (r["ritmo_prev"] * 100 / (r["ritmo_prev"] * 100).std()).to_numpy()])
    b2, se2 = ols_cluster(y, X2, g)
    print(f"  Con control de ritmo previo: coef = {b2[1]:+.2f} pp | t = {b2[1] / se2[1]:+.2f} "
          f"(ritmo previo: {b2[2]:+.2f} pp, t = {b2[2] / se2[2]:+.2f})")
    print("  (|t| > 2 aprox. = relacion distinguible del azar)")

    # 3) Otras variables anuales
    print("\nOtras variables anuales: Spearman medio con el alza siguiente (y anios positivos):")
    filas = []
    for x in ["rot_0_2", "d_rot_0_2", "d_log_trans", "d_log_dias"]:
        s = spearman_por_anio(d, x)
        if len(s):
            filas.append({"variable": x, "corr_media": s.mean(), "anios_positivos": f"{(s > 0).sum()}/{len(s)}"})
    print(pd.DataFrame(filas).to_string(index=False, float_format=lambda z: f"{z:+.2f}"))
    return d


def main():
    v = construir_variables()
    P = precios()
    print(f"Distritos: {v['id_serie'].nunique()} | anios de rotacion: "
          f"{int(v.dropna(subset=['rot_0_2'])['anio'].min())}-{int(v.dropna(subset=['rot_0_2'])['anio'].max())}")
    print(f"Precios hasta {P.index.max():%Y-%m}")

    dA = informe(v, P, "A", "ALINEACION A (informativa): rotacion del anio Y vs alza dic(Y) -> dic(Y+1)")
    dB = informe(v, P, "B", "ALINEACION B (operativa): rotacion del anio Y vs alza jun(Y+1) -> jun(Y+2)")

    SALIDA.mkdir(parents=True, exist_ok=True)
    out = dA.merge(dB[["id_serie", "anio", "alza_sig"]], on=["id_serie", "anio"],
                   how="outer", suffixes=("_A", "_B"))
    out.to_csv(SALIDA / "rotacion_distrito_anio.csv", index=False, encoding="utf-8")
    print(f"\nListo. Tabla en {SALIDA / 'rotacion_distrito_anio.csv'}")


if __name__ == "__main__":
    main()