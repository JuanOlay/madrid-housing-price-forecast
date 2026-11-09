"""
Construye los paneles mensuales a partir de data/interim/.

Ubicacion: src/features/construir_panel.py
Uso (desde cualquier carpeta):
    python src/features/construir_panel.py

Entradas (data/interim/): venta_15B_largo, venta_15C_largo,
                          alquiler_21C_largo, alquiler_21D_largo
Salidas (data/clean/):
    panel_distrito_mensual.csv   ciudad + 21 distritos, 2015-01 a ultimo mes
    panel_barrio_mensual.csv     131 barrios, 2023-01 a ultimo mes
    saltos_a_revisar.csv         saltos > 30% que NO revierten (decision manual)

Reglas de limpieza:
  - Pico: salto > SALTO y el mes siguiente vuelve a < REVERSION del valor previo
    -> se borra y se interpola (estado 'corregido').
  - Huecos de hasta MAX_HUECO meses se interpolan (estado 'interpolado').
  - Huecos mas largos quedan vacios (estado 'ausente').
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
INTERIM = RAIZ / "data" / "interim"
CLEAN = RAIZ / "data" / "clean"

INICIO = pd.Timestamp("2015-01-01")        # inicio de la ventana de entrenamiento
EMPALME = pd.Timestamp("2023-01-01")       # desde aqui se usan las series con barrio (15C, 21D)
COVID_INI = pd.Timestamp("2020-03-01")
COVID_FIN = pd.Timestamp("2021-06-01")
SALTO = 0.30
REVERSION = 0.15
MAX_HUECO = 3


# ---------------------------------------------------------------- lectura
def leer(tipo, cod):
    ruta = INTERIM / f"{tipo}_{cod}_largo.csv"
    if not ruta.exists():
        raise SystemExit(f"Falta {ruta}. Ejecuta antes limpiar_oferta.py")
    df = pd.read_csv(ruta, parse_dates=["fecha"],
                     dtype={"id_distrito": str, "id_barrio": str})
    return df.rename(columns={f"precio_{tipo}_m2": "valor"})


def serie_distrital(tipo, hist, reciente):
    """Empalma: historico (hasta 2022) + serie reciente (desde 2023)."""
    niveles = ["ciudad", "distrito"]
    h = leer(tipo, hist)
    r = leer(tipo, reciente)
    h = h[h["nivel"].isin(niveles) & (h["fecha"] < EMPALME)]
    r = r[r["nivel"].isin(niveles) & (r["fecha"] >= EMPALME)]
    out = pd.concat([h, r], ignore_index=True)
    return out[out["fecha"] >= INICIO]


# ---------------------------------------------------------------- limpieza
def huecos_largos(es_nan):
    """Marca los NaN que pertenecen a huecos de mas de MAX_HUECO meses."""
    mask = np.zeros(len(es_nan), dtype=bool)
    i = 0
    while i < len(es_nan):
        if es_nan[i]:
            j = i
            while j < len(es_nan) and es_nan[j]:
                j += 1
            if j - i > MAX_HUECO:
                mask[i:j] = True
            i = j
        else:
            i += 1
    return mask


def limpiar_serie(s):
    v = s.to_numpy(dtype=float).copy()
    estado = np.where(np.isnan(v), "ausente", "original").astype(object)

    for i in range(1, len(v) - 1):
        p, c, n = v[i - 1], v[i], v[i + 1]
        if np.isnan(p) or np.isnan(c) or np.isnan(n) or p == 0:
            continue
        if abs(c / p - 1) > SALTO and abs(n / p - 1) < REVERSION:
            v[i] = np.nan
            estado[i] = "corregido"

    es_nan = np.isnan(v)
    out = pd.Series(v, index=s.index).interpolate(method="linear", limit_area="inside")
    largos = huecos_largos(es_nan)
    out[largos] = np.nan

    sigue_vacio = out.isna().to_numpy()
    relleno = es_nan & ~sigue_vacio
    estado[relleno & (estado == "ausente")] = "interpolado"
    estado[sigue_vacio] = "ausente"
    return out, estado


def limpiar_df(df, idx):
    """df largo (fecha, id_serie, valor) -> largo limpio con valor, valor_original, estado."""
    ancho = df.pivot(index="fecha", columns="id_serie", values="valor").reindex(idx)
    partes, saltos = [], []
    for sid in ancho.columns:
        out, est = limpiar_serie(ancho[sid])
        partes.append(pd.DataFrame({
            "fecha": idx, "id_serie": sid,
            "valor": out.values, "valor_original": ancho[sid].values, "estado": est,
        }))
        var = out.pct_change(fill_method=None)
        for f in var.index[var.abs() > SALTO]:
            pos = out.index.get_loc(f)
            saltos.append({
                "id_serie": sid, "fecha": f, "variacion": var[f],
                "anterior": out.iloc[pos - 1],
                "valor": out.iloc[pos],
                "siguiente": out.iloc[pos + 1] if pos + 1 < len(out) else np.nan,
            })
    return pd.concat(partes, ignore_index=True), pd.DataFrame(saltos)


def renombrar(df, tipo):
    return df.rename(columns={
        "valor": f"precio_{tipo}_m2",
        "valor_original": f"{tipo}_original",
        "estado": f"estado_{tipo}",
    })


def resumen_estados(df, tipo, etiqueta):
    print(f"\n[{etiqueta}] estado de los datos de {tipo}:")
    print(df[f"estado_{tipo}"].value_counts().to_string())


# ---------------------------------------------------------------- paneles
def panel_distrito():
    venta = serie_distrital("venta", "15B", "15C")
    alq = serie_distrital("alquiler", "21C", "21D")
    ultimo = min(venta["fecha"].max(), alq["fecha"].max())
    idx = pd.date_range(INICIO, ultimo, freq="MS")

    v, saltos_v = limpiar_df(venta, idx)
    a, saltos_a = limpiar_df(alq, idx)
    v, a = renombrar(v, "venta"), renombrar(a, "alquiler")

    meta = (pd.concat([venta, alq])
            .drop_duplicates("id_serie")[["id_serie", "nivel", "id_distrito", "nombre_distrito"]])
    p = v.merge(a, on=["fecha", "id_serie"], how="outer").merge(meta, on="id_serie", how="left")
    p["rentabilidad_bruta"] = p["precio_alquiler_m2"] * 12 / p["precio_venta_m2"]
    p["covid"] = ((p["fecha"] >= COVID_INI) & (p["fecha"] <= COVID_FIN)).astype(int)
    cols = ["fecha", "id_serie", "nivel", "id_distrito", "nombre_distrito",
            "precio_venta_m2", "precio_alquiler_m2", "rentabilidad_bruta", "covid",
            "estado_venta", "estado_alquiler", "venta_original", "alquiler_original"]
    p = p[cols].sort_values(["id_serie", "fecha"])

    saltos_v["tipo"] = "venta"
    saltos_a["tipo"] = "alquiler"
    saltos = pd.concat([saltos_v, saltos_a], ignore_index=True)
    saltos["nivel_panel"] = "distrito"
    return p, saltos


def panel_barrio(p_dist):
    v = leer("venta", "15C")
    a = leer("alquiler", "21D")
    v = v[v["nivel"] == "barrio"]
    a = a[a["nivel"] == "barrio"]
    ultimo = min(v["fecha"].max(), a["fecha"].max())
    idx = pd.date_range(EMPALME, ultimo, freq="MS")

    vl, saltos_v = limpiar_df(v, idx)
    al, saltos_a = limpiar_df(a, idx)
    vl, al = renombrar(vl, "venta"), renombrar(al, "alquiler")

    meta = (pd.concat([v, a]).drop_duplicates("id_serie")
            [["id_serie", "id_distrito", "id_barrio", "nombre_distrito", "nombre_barrio"]])
    usar_v = v.drop_duplicates("id_serie").set_index("id_serie")["usar_en_modelo"].rename("usar_venta")
    usar_a = a.drop_duplicates("id_serie").set_index("id_serie")["usar_en_modelo"].rename("usar_alquiler")

    p = vl.merge(al, on=["fecha", "id_serie"], how="outer").merge(meta, on="id_serie", how="left")
    p = p.merge(usar_v, left_on="id_serie", right_index=True, how="left")
    p = p.merge(usar_a, left_on="id_serie", right_index=True, how="left")
    p["usar_venta"] = p["usar_venta"].fillna(False)
    p["usar_alquiler"] = p["usar_alquiler"].fillna(False)

    # Alquiler del barrio: propio si es fiable; si no, queda vacio y se dispone del distrital
    p.loc[~p["usar_alquiler"], ["precio_alquiler_m2", "estado_alquiler"]] = [np.nan, "no_fiable"]
    p["rentabilidad_bruta"] = p["precio_alquiler_m2"] * 12 / p["precio_venta_m2"]

    d = p_dist[p_dist["nivel"] == "distrito"][["fecha", "id_distrito", "precio_venta_m2", "precio_alquiler_m2"]]
    d = d.rename(columns={"precio_venta_m2": "venta_distrito_m2", "precio_alquiler_m2": "alquiler_distrito_m2"})
    p = p.merge(d, on=["fecha", "id_distrito"], how="left")
    p["covid"] = 0   # los datos por barrio empiezan en 2023, despues del COVID

    cols = ["fecha", "id_serie", "id_distrito", "id_barrio", "nombre_distrito", "nombre_barrio",
            "precio_venta_m2", "precio_alquiler_m2", "rentabilidad_bruta",
            "venta_distrito_m2", "alquiler_distrito_m2",
            "usar_venta", "usar_alquiler", "estado_venta", "estado_alquiler",
            "venta_original", "alquiler_original", "covid"]
    p = p[cols].sort_values(["id_serie", "fecha"])

    saltos_v["tipo"] = "venta"
    saltos_a["tipo"] = "alquiler"
    saltos = pd.concat([saltos_v, saltos_a], ignore_index=True)
    saltos["nivel_panel"] = "barrio"
    return p, saltos


def main():
    CLEAN.mkdir(parents=True, exist_ok=True)

    pd_, saltos_d = panel_distrito()
    print("=== PANEL DISTRITO ===")
    print(f"Rango: {pd_['fecha'].min():%Y-%m} a {pd_['fecha'].max():%Y-%m} | "
          f"series: {pd_['id_serie'].nunique()} | filas: {len(pd_)}")
    resumen_estados(pd_, "venta", "distrito")
    resumen_estados(pd_, "alquiler", "distrito")
    print(f"Filas sin rentabilidad calculable: {pd_['rentabilidad_bruta'].isna().sum()}")
    pd_.to_csv(CLEAN / "panel_distrito_mensual.csv", index=False, encoding="utf-8")

    pb, saltos_b = panel_barrio(pd_)
    print("\n=== PANEL BARRIO ===")
    print(f"Rango: {pb['fecha'].min():%Y-%m} a {pb['fecha'].max():%Y-%m} | "
          f"barrios: {pb['id_serie'].nunique()} | filas: {len(pb)}")
    resumen_estados(pb, "venta", "barrio")
    resumen_estados(pb, "alquiler", "barrio")
    n_v = pb.loc[pb["usar_venta"], "id_serie"].nunique()
    n_a = pb.loc[pb["usar_alquiler"], "id_serie"].nunique()
    n_ambos = pb.loc[pb["usar_venta"] & pb["usar_alquiler"], "id_serie"].nunique()
    print(f"Barrios con venta fiable: {n_v} | con alquiler propio fiable: {n_a} | ambos: {n_ambos}")
    pb.to_csv(CLEAN / "panel_barrio_mensual.csv", index=False, encoding="utf-8")

    saltos = pd.concat([saltos_d, saltos_b], ignore_index=True)
    saltos.to_csv(CLEAN / "saltos_a_revisar.csv", index=False, encoding="utf-8")
    print(f"\n=== SALTOS > {SALTO:.0%} QUE NO REVIERTEN (quedan tras la limpieza): {len(saltos)} ===")
    if len(saltos):
        print(saltos[saltos["nivel_panel"] == "distrito"]
              [["tipo", "id_serie", "fecha", "anterior", "valor", "siguiente", "variacion"]]
              .to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
        n_b = int((saltos["nivel_panel"] == "barrio").sum())
        if n_b:
            print(f"(+ {n_b} saltos de barrio; ver saltos_a_revisar.csv)")
    print(f"\nListo. Archivos en {CLEAN}")


if __name__ == "__main__":
    main()