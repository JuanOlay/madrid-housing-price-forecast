"""
Contraste de la premisa a nivel BARRIO: los barrios con mas reventa rapida (0-2 anios
de posesion) suben mas de precio en los anios siguientes?

Ubicacion: src/modelos/analisis_rotacion_barrio.py
Uso (desde cualquier carpeta), despues de limpiar_anual.py (incluyendo 4_3_20_B):
    python src/modelos/analisis_rotacion_barrio.py

Entradas:
    data/interim/anual_4_3_20_B_largo.csv   precio anual por barrio (2017-2022)
    data/interim/anual_4_2_1_17_largo.csv   posesion por tramos
    data/clean/panel_distrito_mensual.csv   (solo para el chequeo de compatibilidad)
Salida:
    reports/tablas/rotacion_barrio_anio.csv

Variables (barrio b, anio Y):
    rot      = ventas con 0-2 anios de posesion / ventas rastreables en el anio Y
    alza_1   = log(P[Y+1] / P[Y])        (alza del anio siguiente)
    alza_2   = log(P[Y+2] / P[Y+1])      (alza dos anios despues: prueba mas exigente)
    ritmo_prev = log(P[Y] / P[Y-1])      (control: inercia del barrio)
Se comparan barrios dentro del mismo anio (se elimina el ciclo comun) y, en la
especificacion mas estricta, dentro del mismo distrito y anio.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
INTERIM = RAIZ / "data" / "interim"
PANEL = RAIZ / "data" / "clean" / "panel_distrito_mensual.csv"
SALIDA = RAIZ / "reports" / "tablas"

CAT_PRECIO = "Precio vivienda (€/m2)"
MIN_OPERACIONES = 80          # barrios con menos ventas rastreables en el anio se excluyen (rotacion muy ruidosa)
ANIO_PRECIO_MAX = 2022
ANIO_ROT_MIN, ANIO_ROT_MAX = 2017, 2024     # 2016 incompleto y 2025 copiado en 4.2.1.17


def leer(cod, categorias, niveles):
    df = pd.read_csv(INTERIM / f"anual_{cod}_largo.csv", dtype={"id_distrito": str, "id_barrio": str})
    return df[df["nivel"].isin(niveles) & df["categoria"].isin(categorias)]


# --------------------------------------------------------------- compatibilidad
def chequeo_compatibilidad():
    print("=" * 66)
    print("CHEQUEO: el precio anual 4.3.20.B se parece a la oferta mensual (15.B/15.C)?")
    print("=" * 66)
    a = leer("4_3_20_B", [CAT_PRECIO], ["ciudad", "distrito"])
    a = a.pivot_table(index="id_serie", columns="anio", values="valor", aggfunc="first")
    p = pd.read_csv(PANEL, parse_dates=["fecha"])
    p = p[p["nivel"].isin(["ciudad", "distrito"])].copy()
    p["anio"] = p["fecha"].dt.year
    m = p.groupby(["id_serie", "anio"])["precio_venta_m2"].mean().unstack()
    comunes = [c for c in a.columns if c in m.columns]
    series = [s for s in a.index if s in m.index]
    a, m = a.loc[series, comunes], m.loc[series, comunes]

    print("\nCociente 4.3.20.B / media anual de la oferta (mediana de distritos):")
    print(((a / m).drop(index="CIUDAD", errors="ignore").median()).round(2).to_string())

    ga = np.log(a).diff(axis=1).iloc[:, 1:]
    gm = np.log(m).diff(axis=1).iloc[:, 1:]
    if "CIUDAD" in ga.index:
        print("\nAlza anual de la CIUDAD (%):")
        print(pd.DataFrame({"20B": ga.loc["CIUDAD"] * 100, "oferta": gm.loc["CIUDAD"] * 100}).round(1).to_string())
    ga, gm = ga.drop(index="CIUDAD", errors="ignore"), gm.drop(index="CIUDAD", errors="ignore")
    t = pd.concat({"a": ga.unstack(), "m": gm.unstack()}, axis=1).dropna()
    t.index.names = ["anio", "id_serie"]
    t = t.reset_index()
    bruta = t["a"].corr(t["m"])
    dentro = (t["a"] - t.groupby("anio")["a"].transform("mean")).corr(
        t["m"] - t.groupby("anio")["m"].transform("mean"))
    print(f"\nCorrelacion del alza anual entre distritos (N={len(t)}): total = {bruta:+.2f} | "
          f"dentro de cada anio = {dentro:+.2f}")
    print("Lectura: dentro-de-anio alta (> 0.5) = las dos series ordenan igual a los distritos;")
    print("         baja = 4.3.20.B mide otra cosa y el contraste por barrio hay que tomarlo con cautela.")


# --------------------------------------------------------------- datos
def construir():
    pr = leer("4_3_20_B", [CAT_PRECIO], ["barrio"])
    P = pr.pivot_table(index="id_serie", columns="anio", values="valor", aggfunc="first")
    LP = np.log(P)
    dist = pr.drop_duplicates("id_serie").set_index("id_serie")["id_distrito"]

    r = leer("4_2_1_17", ["Total", "0-2 años"], ["barrio"])
    r = r[(r["anio"] >= ANIO_ROT_MIN) & (r["anio"] <= ANIO_ROT_MAX)]
    r = r.pivot_table(index=["id_serie", "anio"], columns="categoria", values="valor", aggfunc="first").reset_index()
    r["ops"] = r["Total"]
    r["rot"] = r["0-2 años"] / r["Total"].where(r["Total"] > 0)

    def lp(y):
        return LP[y] if y in LP.columns else pd.Series(np.nan, index=LP.index)

    filas = []
    for y in range(ANIO_ROT_MIN, ANIO_PRECIO_MAX):
        filas.append(pd.DataFrame({
            "id_serie": LP.index, "anio": y,
            "alza_1": (lp(y + 1) - lp(y)).values,
            "alza_2": (lp(y + 2) - lp(y + 1)).values,
            "ritmo_prev": (lp(y) - lp(y - 1)).values,
        }))
    d = pd.concat(filas, ignore_index=True)
    d = d.merge(r[["id_serie", "anio", "rot", "ops"]], on=["id_serie", "anio"], how="inner")
    d["id_distrito"] = d["id_serie"].map(dist)
    return d


# --------------------------------------------------------------- estadistica
def ols_cluster(y, X, grupos):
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
    cov = (G / (G - 1)) * ((N - 1) / (N - K)) * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.diag(cov))


def dentro(df, cols, claves):
    out = df.copy()
    for c in cols:
        out[c] = out[c] - out.groupby(claves)[c].transform("mean")
    return out


def regresion(d, y, claves, control=False):
    extra = ["ritmo_prev"] if control else []
    z = d.dropna(subset=[y, "rot"] + extra).copy()
    z = z[z.groupby(claves)[y].transform("size") >= 2]
    z = dentro(z, [y, "rot"] + extra, claves)
    if len(z) < 30 or z["rot"].std() == 0:
        return None
    X = [(z["rot"] / z["rot"].std()).to_numpy()]
    if control:
        X.append((z["ritmo_prev"] / z["ritmo_prev"].std()).to_numpy())
    b, se = ols_cluster((z[y] * 100).to_numpy(), np.column_stack(X), z["id_distrito"].to_numpy())
    return b[1], se[1], len(z), z["id_distrito"].nunique()


def spearman_por_anio(d, y):
    z = d.dropna(subset=["rot", y])
    return z.groupby("anio").apply(
        lambda g: g["rot"].corr(g[y], method="spearman") if len(g) >= 20 else np.nan,
        include_groups=False).dropna()


def main():
    chequeo_compatibilidad()

    d = construir()
    d = d[d["ops"] >= MIN_OPERACIONES]
    print(f"\n{'=' * 66}\nCONTRASTE POR BARRIO\n{'=' * 66}")
    print(f"Barrios con datos: {d['id_serie'].nunique()} | observaciones barrio-anio: {len(d)} "
          f"(minimo {MIN_OPERACIONES} ventas rastreables)")

    for y, nombre in (("alza_1", "alza del anio siguiente, log(P[Y+1]/P[Y])"),
                      ("alza_2", "alza dos anios despues, log(P[Y+2]/P[Y+1])  <- mas exigente")):
        print(f"\n--- {nombre} ---")
        sp = spearman_por_anio(d, y)
        if len(sp):
            print("Spearman por anio Y: " + ", ".join(f"{a}: {v:+.2f}" for a, v in sp.items()))
            print(f"Promedio {sp.mean():+.2f} | anios positivos: {(sp > 0).sum()} de {len(sp)}")
        print("Regresion (pp de alza por 1 desv. tipica de rotacion):")
        for etiqueta, claves, ctrl in (
            ("Comparando barrios dentro del mismo anio          ", ["anio"], False),
            ("  + control de ritmo previo                       ", ["anio"], True),
            ("Dentro del mismo distrito y anio (mas estricto)   ", ["id_distrito", "anio"], False),
        ):
            res = regresion(d, y, claves, ctrl)
            if res is None:
                print(f"  {etiqueta} datos insuficientes")
            else:
                b, se, n, g = res
                print(f"  {etiqueta} coef = {b:+.2f} pp | t = {b / se:+.2f} | N = {n} ({g} distritos)")
    print("\n(|t| > 2 aprox. = relacion distinguible del azar)")

    SALIDA.mkdir(parents=True, exist_ok=True)
    d.to_csv(SALIDA / "rotacion_barrio_anio.csv", index=False, encoding="utf-8")
    print(f"\nListo. Tabla en {SALIDA / 'rotacion_barrio_anio.csv'}")


if __name__ == "__main__":
    main()