"""
Limpieza unificada de las series ANUALES del Banco de Datos (estadistica registral).

Ubicacion: src/limpieza/limpiar_anual.py
Uso (desde cualquier carpeta):
    python src/limpieza/limpiar_anual.py             # procesa los cuatro
    python src/limpieza/limpiar_anual.py 4_2_1_17    # solo uno

Entradas (data/raw/):
    4_2_1_1.csv    transacciones de vivienda por tipo
    4_2_1_15.csv   hipoteca media, tipo de interes y cuotas
    4_2_1_16.csv   periodo medio de posesion (dias) por superficie
    4_2_1_17.csv   viviendas transmitidas segun anios de posesion
    4_3_20_B.csv   precio de la vivienda (EUR/m2) por distrito y barrio, anual (4 columnas)

Salidas (data/interim/):
    anual_<codigo>_largo.csv
        columnas: anio, id_serie, nivel, id_distrito, nombre_distrito,
                  id_barrio, nombre_barrio, categoria, valor, repetido_anio_previo,
                  valor_repetido_otro_anio
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
RAW = RAIZ / "data" / "raw"
SALIDA = RAIZ / "data" / "interim"

DATASETS = {
    "4_2_1_1": {
        "archivo": "4_2_1_1.csv", "principal": "Total viviendas", "cero_ausente": False,
        "sumas": {"Total viviendas": ["Nuevas Total", "Usadas"],
                  "Nuevas Total": ["Nuevas Libres", "Nuevas VPO"]},
    },
    "4_2_1_15": {
        "archivo": "4_2_1_15.csv", "principal": "Tipo de interés medio (%)",
        "cero_ausente": True, "sumas": None,
    },
    "4_2_1_16": {
        "archivo": "4_2_1_16.csv", "principal": "Total (promedio días)",
        "cero_ausente": True, "sumas": None,
    },
    "4_2_1_17": {
        "archivo": "4_2_1_17.csv", "principal": "Total", "cero_ausente": False,
        "sumas": {"Total": ["0-2 años", "2-5 años", "5-10 años", "10 y más años"]},
    },
    "4_3_20_B": {
        "archivo": "4_3_20_B.csv", "principal": "Precio vivienda (€/m2)",
        "cero_ausente": True, "sumas": None,
    },
}


def leer(ruta):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(ruta, sep=";", dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"No se pudo leer {ruta} con utf-8 ni latin-1")


def a_numero(serie):
    """Punto = miles, coma = decimal: '239.230,74' -> 239230.74; '..' -> NaN."""
    s = serie.str.strip().str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def partir_codigo(texto):
    m = re.match(r"^\s*(\d+)\.\s*(.+?)\s*$", str(texto))
    return (m.group(1), m.group(2)) if m else (None, str(texto).strip())


def procesar(cod):
    cfg = DATASETS[cod]
    ruta = RAW / cfg["archivo"]
    if not ruta.exists():
        print(f"[{cod}] No existe {ruta}; se omite.")
        return

    df = leer(ruta)
    if df.shape[1] == 5:
        df.columns = ["distrito", "barrio", "anio", "categoria", "valor"]
    elif df.shape[1] == 4:                       # sin categoria: Distrito;Barrio;Anio;Total
        df.columns = ["distrito", "barrio", "anio", "valor"]
        df["categoria"] = cfg["principal"]
    else:
        raise ValueError(f"[{cod}] Se esperaban 4 o 5 columnas y hay {df.shape[1]}")
    for c in ["distrito", "barrio", "categoria"]:
        df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
    df["anio"] = df["anio"].astype(int)
    df["valor"] = a_numero(df["valor"])

    print(f"\n{'=' * 64}\n[{cod}] {cfg['archivo']}\n{'=' * 64}")

    # 'No consta' = viviendas sin ubicacion: se descartan
    no_consta = df["distrito"].str.startswith("00.")
    print(f"Filas 'No consta' descartadas: {int(no_consta.sum())}")
    df = df[~no_consta].copy()

    dist = df["distrito"].str.replace(r"^Total\s+", "", regex=True)
    es_ciudad = (dist == "Ciudad de Madrid") | (df["barrio"] == "Ciudad de Madrid")
    df["nivel"] = np.where(es_ciudad, "ciudad", np.where(dist == df["barrio"], "distrito", "barrio"))
    d, b = dist.map(partir_codigo), df["barrio"].map(partir_codigo)
    df["id_distrito"] = np.where(es_ciudad, None, d.str[0])
    df["nombre_distrito"] = d.str[1]
    df["id_barrio"] = np.where(df["nivel"] == "barrio", b.str[0], None)
    df["nombre_barrio"] = np.where(df["nivel"] == "barrio", b.str[1], None)
    df["id_serie"] = np.where(
        df["nivel"] == "ciudad", "CIUDAD",
        np.where(df["nivel"] == "distrito", "D" + df["id_distrito"].fillna(""),
                 "B" + df["id_barrio"].fillna("")))

    print(f"Anios: {df['anio'].min()} a {df['anio'].max()} | filas: {len(df)} | "
          f"series: {df['id_serie'].nunique()}")
    print(df.groupby("nivel")["id_serie"].nunique().to_string())
    print(f"Duplicados (serie, anio, categoria): "
          f"{int(df.duplicated(['id_serie', 'anio', 'categoria']).sum())}")

    if cfg["cero_ausente"]:
        n0 = int((df["valor"] == 0).sum())
        df.loc[df["valor"] == 0, "valor"] = np.nan
        print(f"Ceros convertidos a ausente: {n0}")

    # Tabla de la ciudad: sirve para ver si el ultimo anio esta completo
    ciudad = df[df["nivel"] == "ciudad"].pivot_table(
        index="anio", columns="categoria", values="valor", aggfunc="first")
    print("\nCIUDAD DE MADRID, valores por anio:")
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", lambda x: f"{x:,.2f}"):
        print(ciudad.to_string())

    # Cobertura por anio de la variable principal
    prin = df[(df["categoria"] == cfg["principal"]) & (df["nivel"] != "ciudad")]
    cob = (prin.groupby(["anio", "nivel"])["valor"].apply(lambda s: s.notna().sum())
           .unstack("nivel").fillna(0).astype(int))
    print(f"\nSeries con dato de '{cfg['principal']}' por anio:")
    print(cob.to_string())

    # Consistencia de sumas
    if cfg["sumas"]:
        print("\nControl de sumas (filas donde el total no coincide con la suma de sus partes):")
        for total, partes in cfg["sumas"].items():
            piv = df.pivot_table(index=["id_serie", "anio"], columns="categoria",
                                 values="valor", aggfunc="first")
            if total not in piv.columns or not all(p in piv.columns for p in partes):
                print(f"  {total}: faltan categorias, se omite")
                continue
            ok = piv[[total] + partes].dropna()
            mal = ok[(ok[total] - ok[partes].sum(axis=1)).abs() > 0.5]
            print(f"  {total} = {' + '.join(partes)}: {len(mal)} descuadres de {len(ok)}")
            if len(mal):
                print(mal.head(5).to_string())

    # Valores identicos al anio previo (posible relleno) en variables continuas
    df = df.sort_values(["id_serie", "categoria", "anio"])
    prev = df.groupby(["id_serie", "categoria"])["valor"].shift(1)
    gap = df.groupby(["id_serie", "categoria"])["anio"].diff()
    df["repetido_anio_previo"] = (df["valor"].notna() & (df["valor"] == prev) & (gap == 1))
    # Valor identico al de OTRO anio de la misma serie (solo variables continuas, con decimales:
    # coincidir al centimo por azar es practicamente imposible -> el anio fue copiado/imputado)
    df["valor_repetido_otro_anio"] = False
    if cfg["cero_ausente"]:
        con = df[df["valor"].notna()]
        dup = con.duplicated(["id_serie", "categoria", "valor"], keep=False)
        df.loc[con.index[dup.to_numpy()], "valor_repetido_otro_anio"] = True
        tasa = con.assign(rep=dup.to_numpy()).groupby("nivel")["rep"].mean()
        print("\nValores identicos a los de otro anio de la misma serie (posible copia), por nivel:")
        print((tasa * 100).round(1).astype(str).add(" %").to_string())
        por_anio = (con[con["nivel"] != "barrio"].assign(rep=dup[con["nivel"] != "barrio"].to_numpy())
                    .groupby("anio")["rep"].mean() * 100)
        print("Mismo control por anio (ciudad + distritos): % de valores repetidos")
        print(por_anio.round(1).to_string())

    # Diagnostico general: cambio relativo mediano respecto al anio previo en los distritos.
    # Un anio con cambio ~0% frente a cambios normales de 5-15% es un anio copiado.
    dd = df[(df["nivel"] == "distrito") & (df["categoria"] == cfg["principal"])]
    if len(dd):
        pv = dd.pivot_table(index="anio", columns="id_serie", values="valor", aggfunc="first")
        cambio = pv.pct_change(fill_method=None).abs().median(axis=1) * 100
        print(f"\nCambio relativo mediano vs anio previo en distritos ('{cfg['principal']}', %):")
        print(cambio.dropna().round(2).to_string())

    SALIDA.mkdir(parents=True, exist_ok=True)
    cols = ["anio", "id_serie", "nivel", "id_distrito", "nombre_distrito",
            "id_barrio", "nombre_barrio", "categoria", "valor", "repetido_anio_previo",
            "valor_repetido_otro_anio"]
    df[cols].to_csv(SALIDA / f"anual_{cod}_largo.csv", index=False, encoding="utf-8")


def main():
    por_minuscula = {k.lower(): k for k in DATASETS}
    pedidos = [por_minuscula.get(x.lower(), x) for x in sys.argv[1:]] or list(DATASETS)
    for cod in pedidos:
        if cod not in DATASETS:
            raise SystemExit(f"Codigo desconocido: {cod}. Usa: {', '.join(DATASETS)}")
    for cod in pedidos:
        procesar(cod)
    print(f"\nListo. Archivos en {SALIDA}")


if __name__ == "__main__":
    main()