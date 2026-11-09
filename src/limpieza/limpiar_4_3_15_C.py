"""
Limpieza del dataset 4.3.15.C
Precio de oferta de venta (EUR/m2) por Distrito, Barrio y Mes.

Ubicacion: src/limpieza/limpiar_4_3_15_C.py
Uso (desde cualquier carpeta):
    python src/limpieza/limpiar_4_3_15_C.py

Entrada:  data/raw/4_3_15_C.csv
Salidas (carpeta data/interim/):
    venta_15C_largo.csv       -> datos limpios en formato largo
    cobertura_barrios.csv     -> % de meses con dato por barrio
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]      # carpeta del proyecto
RUTA = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "data" / "raw" / "4.3.15.C.csv"
SALIDA = RAIZ / "data" / "interim"
INICIO = "2015-01-01"        # ventana minima; si el archivo empieza despues, no pasa nada
COBERTURA_MIN = 0.80         # barrios con menos de 80% de meses con dato se marcan
SALTO_MAX = 0.30             # variacion mensual sospechosa (+-30%)

MESES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "octubre": 10,
    "noviembre": 11, "diciembre": 12,
}


def leer(ruta):
    # Todo como texto: el punto es separador de miles y '..' es dato ausente
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(ruta, sep=";", dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("No se pudo leer el archivo con utf-8 ni latin-1")


def a_numero(serie):
    s = serie.str.strip().str.replace(".", "", regex=False)   # quita miles
    s = s.str.replace(",", ".", regex=False)                  # por si hubiera decimales
    return pd.to_numeric(s, errors="coerce")                  # '..' -> NaN


def partir_codigo(texto):
    """'011. Palacio' -> ('011', 'Palacio'); 'Ciudad de Madrid' -> (None, 'Ciudad de Madrid')"""
    m = re.match(r"^\s*(\d+)\.\s*(.+?)\s*$", str(texto))
    return (m.group(1), m.group(2)) if m else (None, str(texto).strip())


def main():
    df = leer(RUTA)
    df.columns = ["anio", "distrito", "barrio", "mes", "valor"]
    for c in ["distrito", "barrio", "mes"]:
        df[c] = df[c].str.strip()

    # Fecha
    df["mes_num"] = df["mes"].str.lower().map(MESES)
    if df["mes_num"].isna().any():
        raise ValueError("Meses no reconocidos: " + str(df.loc[df["mes_num"].isna(), "mes"].unique()))
    df["fecha"] = pd.to_datetime(
        dict(year=df["anio"].astype(int), month=df["mes_num"], day=1)
    )

    # Valor numerico
    df["valor"] = a_numero(df["valor"])

    # Codigos y nombres
    d = df["distrito"].map(partir_codigo)
    b = df["barrio"].map(partir_codigo)
    df["id_distrito"] = d.str[0]
    df["nombre_distrito"] = d.str[1]
    df["id_barrio"] = b.str[0]
    df["nombre_barrio"] = b.str[1]

    # Nivel
    df["nivel"] = np.where(
        df["distrito"] == "Ciudad de Madrid", "ciudad",
        np.where(df["distrito"] == df["barrio"], "distrito", "barrio"),
    )
    # Clave unica de cada serie
    df["id_serie"] = np.where(
        df["nivel"] == "ciudad", "CIUDAD",
        np.where(df["nivel"] == "distrito", "D" + df["id_distrito"].fillna(""),
                 "B" + df["id_barrio"].fillna("")),
    )

    # Quitar futuro: meses posteriores al ultimo con algun dato
    ultima = df.loc[df["valor"].notna(), "fecha"].max()
    df = df[(df["fecha"] <= ultima) & (df["fecha"] >= INICIO)].copy()

    # Controles de calidad
    print("=== INFORME DE CALIDAD ===")
    print(f"Rango de fechas con datos: {df['fecha'].min():%Y-%m} a {ultima:%Y-%m}")
    print(f"Filas: {len(df)} | series: {df['id_serie'].nunique()}")
    print(df.groupby("nivel")["id_serie"].nunique().to_string())

    dup = df.duplicated(["id_serie", "fecha"]).sum()
    print(f"Duplicados (serie, fecha): {dup}")

    ceros = (df["valor"] <= 0).sum()
    print(f"Valores <= 0: {ceros} (se tratan como ausentes)")
    df.loc[df["valor"] <= 0, "valor"] = np.nan

    cob = (
        df.groupby(["id_serie", "nivel", "nombre_barrio"], dropna=False)["valor"]
        .apply(lambda s: s.notna().mean())
        .rename("cobertura")
        .reset_index()
        .sort_values("cobertura")
    )
    pobres = cob[(cob["nivel"] == "barrio") & (cob["cobertura"] < COBERTURA_MIN)]
    print(f"Barrios con cobertura < {COBERTURA_MIN:.0%}: {len(pobres)} de {(cob['nivel'] == 'barrio').sum()}")
    print(pobres.head(15).to_string(index=False))

    df = df.sort_values(["id_serie", "fecha"])
    df["var_mensual"] = df.groupby("id_serie")["valor"].pct_change(fill_method=None)
    saltos = df[df["var_mensual"].abs() > SALTO_MAX]
    print(f"Saltos mensuales > {SALTO_MAX:.0%}: {len(saltos)}")
    print(saltos[["id_serie", "nombre_barrio", "fecha", "valor", "var_mensual"]].head(15).to_string(index=False))

    # Marca de uso en el modelo
    ok = set(cob.loc[cob["cobertura"] >= COBERTURA_MIN, "id_serie"])
    df["usar_en_modelo"] = df["id_serie"].isin(ok)

    # Guardar
    SALIDA.mkdir(parents=True, exist_ok=True)
    cols = ["fecha", "id_serie", "nivel", "id_distrito", "nombre_distrito",
            "id_barrio", "nombre_barrio", "valor", "usar_en_modelo"]
    df[cols].rename(columns={"valor": "precio_venta_m2"}).to_csv(
        SALIDA / "venta_15C_largo.csv", index=False, encoding="utf-8")
    cob.to_csv(SALIDA / "cobertura_barrios.csv", index=False, encoding="utf-8")
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
