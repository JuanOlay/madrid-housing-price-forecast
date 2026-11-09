"""
Limpieza del dataset 4.3.15.B
Precio de oferta de venta (EUR/m2) por Distrito y Mes (sin barrios).

Ubicacion: src/limpieza/limpiar_4_3_15_B.py
Uso (desde cualquier carpeta):
    python src/limpieza/limpiar_4_3_15_B.py

Entrada:  data/raw/4_3_15_B.csv
Salidas (carpeta data/interim/):
    venta_15B_largo.csv        -> datos limpios en formato largo
    cobertura_distritos.csv    -> primera/ultima fecha y % de meses con dato por serie
    comparacion_15B_vs_15C.csv -> diferencias en el periodo comun (si existe 15.C limpio)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
RUTA = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "data" / "raw" / "4_3_15_B.csv"
SALIDA = RAIZ / "data" / "interim"
SALTO_MAX = 0.30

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
    raise ValueError("No se pudo leer el archivo con utf-8 ni latin-1")


def a_numero(serie):
    s = serie.str.strip().str.replace(".", "", regex=False)   # punto = miles
    s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")                  # '..' -> NaN


def partir_codigo(texto):
    m = re.match(r"^\s*(\d+)\.\s*(.+?)\s*$", str(texto))
    return (m.group(1), m.group(2)) if m else (None, str(texto).strip())


def comparar_con_15C(df):
    ruta_c = SALIDA / "venta_15C_largo.csv"
    print("\n=== COMPARACION 15.B vs 15.C (periodo comun) ===")
    if not ruta_c.exists():
        print("No existe data/interim/venta_15C_largo.csv; ejecuta primero limpiar_4_3_15_C.py")
        return
    c = pd.read_csv(ruta_c, parse_dates=["fecha"])
    c = c[c["nivel"].isin(["ciudad", "distrito"])][["id_serie", "fecha", "precio_venta_m2"]]
    c = c.rename(columns={"precio_venta_m2": "valor_15C"})
    b = df[["id_serie", "fecha", "valor"]].rename(columns={"valor": "valor_15B"})
    m = b.merge(c, on=["id_serie", "fecha"], how="inner").dropna(subset=["valor_15B", "valor_15C"])
    if m.empty:
        print("No hay meses comunes con dato en ambas series.")
        return
    m["dif_pct"] = (m["valor_15B"] - m["valor_15C"]) / m["valor_15C"]
    print(f"Periodo comun: {m['fecha'].min():%Y-%m} a {m['fecha'].max():%Y-%m} | filas: {len(m)}")
    print(f"Diferencia media absoluta: {m['dif_pct'].abs().mean():.2%}")
    print(f"Diferencia maxima absoluta: {m['dif_pct'].abs().max():.2%}")
    print(f"Sesgo medio (B - C): {m['dif_pct'].mean():+.2%}")
    resumen = (m.groupby("id_serie")["dif_pct"]
               .agg(media_abs=lambda s: s.abs().mean(), sesgo="mean", maximo=lambda s: s.abs().max())
               .sort_values("media_abs", ascending=False))
    print(resumen.head(10).to_string(float_format=lambda x: f"{x:.2%}"))
    m.to_csv(SALIDA / "comparacion_15B_vs_15C.csv", index=False, encoding="utf-8")


def main():
    df = leer(RUTA)
    df.columns = ["anio", "distrito", "mes", "valor"]
    for c in ["distrito", "mes"]:
        df[c] = df[c].str.strip()

    df["mes_num"] = df["mes"].str.lower().map(MESES)
    if df["mes_num"].isna().any():
        raise ValueError("Meses no reconocidos: " + str(df.loc[df["mes_num"].isna(), "mes"].unique()))
    df["fecha"] = pd.to_datetime(dict(year=df["anio"].astype(int), month=df["mes_num"], day=1))
    df["valor"] = a_numero(df["valor"])

    d = df["distrito"].map(partir_codigo)
    df["id_distrito"] = d.str[0]
    df["nombre_distrito"] = d.str[1]
    df["nivel"] = np.where(df["distrito"] == "Ciudad de Madrid", "ciudad", "distrito")
    df["id_serie"] = np.where(df["nivel"] == "ciudad", "CIUDAD", "D" + df["id_distrito"].fillna(""))

    ultima = df.loc[df["valor"].notna(), "fecha"].max()
    df = df[df["fecha"] <= ultima].copy()    # no recortamos el inicio: queremos toda la historia

    print("=== INFORME DE CALIDAD 15.B ===")
    print(f"Rango de fechas con datos: {df.loc[df['valor'].notna(), 'fecha'].min():%Y-%m} a {ultima:%Y-%m}")
    print(f"Filas: {len(df)} | series: {df['id_serie'].nunique()}")
    print(f"Duplicados (serie, fecha): {df.duplicated(['id_serie', 'fecha']).sum()}")
    print(f"Valores <= 0: {(df['valor'] <= 0).sum()} (se tratan como ausentes)")
    df.loc[df["valor"] <= 0, "valor"] = np.nan

    # Cobertura por serie: cuando empieza realmente cada distrito
    def resumen(g):
        con = g.loc[g["valor"].notna(), "fecha"]
        desde = con.min()
        tramo = g[g["fecha"] >= desde]
        return pd.Series({
            "primera_fecha": desde,
            "ultima_fecha": con.max(),
            "meses_con_dato": len(con),
            "huecos_tras_inicio": int(tramo["valor"].isna().sum()),
        })

    cob = df.groupby(["id_serie", "nombre_distrito"], dropna=False).apply(resumen, include_groups=False).reset_index()
    cob = cob.sort_values("primera_fecha")
    print("\nCuando empieza cada serie (primera fecha con dato):")
    print(cob.to_string(index=False))

    df = df.sort_values(["id_serie", "fecha"])
    df["var_mensual"] = df.groupby("id_serie")["valor"].pct_change(fill_method=None)
    saltos = df[df["var_mensual"].abs() > SALTO_MAX]
    print(f"\nSaltos mensuales > {SALTO_MAX:.0%}: {len(saltos)}")
    print(saltos[["id_serie", "nombre_distrito", "fecha", "valor", "var_mensual"]].head(15).to_string(index=False))

    SALIDA.mkdir(parents=True, exist_ok=True)
    cols = ["fecha", "id_serie", "nivel", "id_distrito", "nombre_distrito", "valor"]
    df[cols].rename(columns={"valor": "precio_venta_m2"}).to_csv(
        SALIDA / "venta_15B_largo.csv", index=False, encoding="utf-8")
    cob.to_csv(SALIDA / "cobertura_distritos.csv", index=False, encoding="utf-8")
    print(f"\nGuardado en {SALIDA}")

    comparar_con_15C(df)


if __name__ == "__main__":
    main()