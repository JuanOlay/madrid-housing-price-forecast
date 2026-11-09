"""
Limpieza unificada de las series de oferta (venta y alquiler, EUR/m2) del
Banco de Datos del Ayuntamiento de Madrid.

Ubicacion: src/limpieza/limpiar_oferta.py
Uso (desde cualquier carpeta):
    python src/limpieza/limpiar_oferta.py          # procesa los cuatro
    python src/limpieza/limpiar_oferta.py 21D      # solo uno (15B, 15C, 21C o 21D)

Entradas (data/raw/):
    4_3_15_B.csv  venta por distrito y mes
    4_3_15_C.csv  venta por distrito, barrio y mes
    4_3_21_C.csv  alquiler por distrito y mes
    4_3_21_D.csv  alquiler por distrito, barrio y mes

Salidas (data/interim/):
    <tipo>_<codigo>_largo.csv     p.ej. venta_15C_largo.csv, alquiler_21D_largo.csv
    cobertura_<tipo>_<codigo>.csv
    comparacion_<A>_vs_<B>.csv    periodo comun entre parejas (15B-15C, 21C-21D)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
RAW = RAIZ / "data" / "raw"
SALIDA = RAIZ / "data" / "interim"

VENTANA = pd.Timestamp("2015-01-01")   # solo para medir cobertura y saltos; NO recorta filas
COBERTURA_MIN = 0.80
SALTO_MAX = 0.30

DATASETS = {
    "15B": {"archivo": "4_3_15_B.csv", "tipo": "venta"},
    "15C": {"archivo": "4_3_15_C.csv", "tipo": "venta"},
    "21C": {"archivo": "4_3_21_C.csv", "tipo": "alquiler"},
    "21D": {"archivo": "4_3_21_D.csv", "tipo": "alquiler"},
}
PARES = [("15B", "15C"), ("21C", "21D")]

MESES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "octubre": 10,
    "noviembre": 11, "diciembre": 12,
}


def leer(ruta):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(ruta, sep=";", dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"No se pudo leer {ruta} con utf-8 ni latin-1")


def a_numero(serie):
    """Venta: '3.870' (punto = miles). Alquiler: '16,18' (coma = decimal). '..' -> NaN."""
    s = serie.str.strip().str.replace(".", "", regex=False)
    s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def partir_codigo(texto):
    """'011. Palacio' -> ('011', 'Palacio'); 'Ciudad de Madrid' -> (None, 'Ciudad de Madrid')"""
    m = re.match(r"^\s*(\d+)\.\s*(.+?)\s*$", str(texto))
    return (m.group(1), m.group(2)) if m else (None, str(texto).strip())


def procesar(cod):
    cfg = DATASETS[cod]
    tipo = cfg["tipo"]
    ruta = RAW / cfg["archivo"]
    if not ruta.exists():
        print(f"[{cod}] No existe {ruta}; se omite.")
        return None

    df = leer(ruta)
    if df.shape[1] == 5:
        df.columns = ["anio", "distrito", "barrio", "mes", "valor"]
    elif df.shape[1] == 4:
        df.columns = ["anio", "distrito", "mes", "valor"]
        df["barrio"] = df["distrito"]            # sin barrio: el distrito es el nivel mas fino
    else:
        raise ValueError(f"[{cod}] Se esperaban 4 o 5 columnas y hay {df.shape[1]}")
    for c in ["distrito", "barrio", "mes"]:
        df[c] = df[c].str.strip()

    # Fecha y valor
    df["mes_num"] = df["mes"].str.lower().map(MESES)
    if df["mes_num"].isna().any():
        raise ValueError("Meses no reconocidos: " + str(df.loc[df["mes_num"].isna(), "mes"].unique()))
    df["fecha"] = pd.to_datetime(dict(year=df["anio"].astype(int), month=df["mes_num"], day=1))
    df["valor"] = a_numero(df["valor"])

    # Nivel: 'Total Ciudad de Madrid' (alquiler) y 'Ciudad de Madrid' (venta) son la ciudad
    dist = df["distrito"].str.replace(r"^Total\s+", "", regex=True)
    es_ciudad = (dist == "Ciudad de Madrid") | (df["barrio"] == "Ciudad de Madrid")
    df["nivel"] = np.where(es_ciudad, "ciudad", np.where(dist == df["barrio"], "distrito", "barrio"))

    d = dist.map(partir_codigo)
    b = df["barrio"].map(partir_codigo)
    df["id_distrito"] = np.where(es_ciudad, None, d.str[0])
    df["nombre_distrito"] = d.str[1]
    df["id_barrio"] = np.where(df["nivel"] == "barrio", b.str[0], None)
    df["nombre_barrio"] = np.where(df["nivel"] == "barrio", b.str[1], None)
    df["id_serie"] = np.where(
        df["nivel"] == "ciudad", "CIUDAD",
        np.where(df["nivel"] == "distrito", "D" + df["id_distrito"].fillna(""),
                 "B" + df["id_barrio"].fillna("")))
    df["nombre"] = np.where(df["nivel"] == "barrio", df["nombre_barrio"], df["nombre_distrito"])

    # Quitar meses futuros sin dato (posteriores al ultimo mes con algun valor)
    ultima = df.loc[df["valor"].notna(), "fecha"].max()
    df = df[df["fecha"] <= ultima].copy()

    print(f"\n{'=' * 60}\n[{cod}] {tipo.upper()} - {cfg['archivo']}\n{'=' * 60}")
    print(f"Rango con datos: {df.loc[df['valor'].notna(), 'fecha'].min():%Y-%m} a {ultima:%Y-%m}")
    print(f"Filas: {len(df)} | series: {df['id_serie'].nunique()}")
    print(df.groupby("nivel")["id_serie"].nunique().to_string())
    print(f"Duplicados (serie, fecha): {df.duplicated(['id_serie', 'fecha']).sum()}")
    n_cero = int((df["valor"] <= 0).sum())
    print(f"Valores <= 0: {n_cero} (se tratan como ausentes)")
    df.loc[df["valor"] <= 0, "valor"] = np.nan

    # Cobertura
    base = df.groupby("id_serie").agg(nivel=("nivel", "first"), nombre=("nombre", "first"))
    con = df[df["valor"].notna()].groupby("id_serie")["fecha"].agg(
        primera_fecha="min", ultima_fecha="max", meses_con_dato="count")
    vent = df[df["fecha"] >= VENTANA].groupby("id_serie")["valor"].apply(lambda s: s.notna().mean())
    cob = base.join(con).join(vent.rename("cobertura_ventana"))
    cob["meses_con_dato"] = cob["meses_con_dato"].fillna(0).astype(int)
    cob["cobertura_ventana"] = cob["cobertura_ventana"].fillna(0.0)
    cob = cob.reset_index().sort_values("cobertura_ventana")

    tarde = cob[(cob["primera_fecha"] > VENTANA) & (cob["nivel"] != "barrio")]
    if len(tarde):
        print(f"\nSeries (ciudad/distrito) que empiezan despues de {VENTANA:%Y-%m}:")
        print(tarde[["id_serie", "nombre", "primera_fecha"]].to_string(index=False))

    pobres = cob[(cob["nivel"] == "barrio") & (cob["cobertura_ventana"] < COBERTURA_MIN)]
    n_barrios = int((cob["nivel"] == "barrio").sum())
    if n_barrios:
        print(f"\nBarrios con cobertura < {COBERTURA_MIN:.0%}: {len(pobres)} de {n_barrios}")
        print(pobres.head(20)[["id_serie", "nombre", "cobertura_ventana"]].to_string(index=False))

    # Saltos (solo dentro de la ventana de trabajo)
    df = df.sort_values(["id_serie", "fecha"])
    df["var_mensual"] = df.groupby("id_serie")["valor"].pct_change(fill_method=None)
    saltos = df[(df["var_mensual"].abs() > SALTO_MAX) & (df["fecha"] >= VENTANA)]
    print(f"\nSaltos mensuales > {SALTO_MAX:.0%} desde {VENTANA:%Y}: {len(saltos)}")
    if len(saltos):
        print(saltos[["id_serie", "nombre", "fecha", "valor", "var_mensual"]].head(20).to_string(index=False))

    # Guardar
    col = f"precio_{tipo}_m2"
    pobres_ids = set(pobres["id_serie"])
    df["usar_en_modelo"] = ~df["id_serie"].isin(pobres_ids)
    cols = ["fecha", "id_serie", "nivel", "id_distrito", "nombre_distrito",
            "id_barrio", "nombre_barrio", "valor", "usar_en_modelo"]
    SALIDA.mkdir(parents=True, exist_ok=True)
    df[cols].rename(columns={"valor": col}).to_csv(
        SALIDA / f"{tipo}_{cod}_largo.csv", index=False, encoding="utf-8")
    cob.to_csv(SALIDA / f"cobertura_{tipo}_{cod}.csv", index=False, encoding="utf-8")
    return cod


def comparar(a, b):
    tipo = DATASETS[a]["tipo"]
    col = f"precio_{tipo}_m2"
    ra, rb = SALIDA / f"{tipo}_{a}_largo.csv", SALIDA / f"{tipo}_{b}_largo.csv"
    print(f"\n{'=' * 60}\nCOMPARACION {a} vs {b} (periodo comun, ciudad y distrito)\n{'=' * 60}")
    if not (ra.exists() and rb.exists()):
        print("Falta alguno de los dos archivos limpios; se omite.")
        return
    cols = ["id_serie", "fecha", col]
    da = pd.read_csv(ra, parse_dates=["fecha"]).query("nivel in ['ciudad', 'distrito']")[cols]
    db = pd.read_csv(rb, parse_dates=["fecha"]).query("nivel in ['ciudad', 'distrito']")[cols]
    m = da.merge(db, on=["id_serie", "fecha"], suffixes=(f"_{a}", f"_{b}")).dropna()
    if m.empty:
        print("No hay meses comunes con dato en ambas series.")
        return
    m["dif_pct"] = (m[f"{col}_{a}"] - m[f"{col}_{b}"]) / m[f"{col}_{b}"]
    print(f"Periodo comun: {m['fecha'].min():%Y-%m} a {m['fecha'].max():%Y-%m} | filas: {len(m)}")
    print(f"Diferencia media absoluta: {m['dif_pct'].abs().mean():.2%}")
    print(f"Diferencia maxima absoluta: {m['dif_pct'].abs().max():.2%}")
    print(f"Sesgo medio ({a} - {b}): {m['dif_pct'].mean():+.2%}")
    res = (m.groupby("id_serie")["dif_pct"]
           .agg(media_abs=lambda s: s.abs().mean(), sesgo="mean", maximo=lambda s: s.abs().max())
           .sort_values("media_abs", ascending=False))
    print(res.head(10).to_string(float_format=lambda x: f"{x:.2%}"))
    m.to_csv(SALIDA / f"comparacion_{a}_vs_{b}.csv", index=False, encoding="utf-8")


def main():
    pedidos = [x.upper() for x in sys.argv[1:]] or list(DATASETS)
    for cod in pedidos:
        if cod not in DATASETS:
            raise SystemExit(f"Codigo desconocido: {cod}. Usa: {', '.join(DATASETS)}")
    hechos = [c for c in (procesar(c) for c in pedidos) if c]
    for a, b in PARES:
        if a in hechos or b in hechos:
            comparar(a, b)
    print(f"\nListo. Archivos en {SALIDA}")


if __name__ == "__main__":
    main()