import json
import unicodedata
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
GEO = RAIZ / "data" / "reference" / "barrios_madrid.geojson"
FORE = RAIZ / "data" / "clean" / "pronostico_barrio_12m.csv"
PANEL = RAIZ / "data" / "clean" / "panel_barrio_mensual.csv"
ML = RAIZ / "data" / "clean" / "pronostico_distrito_ml_12m.csv"
ERR = RAIZ / "data" / "clean" / "pronostico_barrio_error.csv"            # lo escribe pronostico_barrio.py
ML_EVAL = RAIZ / "reports" / "tablas" / "modelos_predicciones.csv"      # lo escribe model.py
PLANTILLA = Path(__file__).with_name("plantilla_mapa.html")
SALIDA = RAIZ / "reports" / "mapa_pronostico.html"

MODELO_ML = "xgboost"                       # "xgboost" o "ridge"
NOMBRE_ML = {"xgboost": "XGBoost", "ridge": "Ridge"}
# Error medio a 12 meses (MAPE, origen 2025-06) tomado de la salida de model.py; actualizar si se reevalua
ERROR_ML_12M = {"xgboost": "6,4", "ridge": "5,6"}
ERROR_REGLA_12M = "4,7"                     # mejor referencia simple (deriva amortiguada) en ese origen

MESES_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
            "septiembre", "octubre", "noviembre", "diciembre"]

DESCRIPCION_METODO = {
    "distrito_media": "el 75 % del ritmo de los últimos 12 meses de su distrito",
    "distrito_deriva_12m": "el ritmo completo de los últimos 12 meses de su distrito",
    "distrito_amortiguada": "la mitad del ritmo de los últimos 12 meses de su distrito",
    "barrio_deriva_12m": "el ritmo completo de los últimos 12 meses del propio barrio",
    "barrio_amortiguada": "la mitad del ritmo de los últimos 12 meses del propio barrio",
    "mezcla_barrio_distrito": "una mezcla del ritmo del barrio y del distrito (75 % del promedio)",
    "naive": "ningún cambio (el precio se mantiene)",
}


def entero(x):
    return None if pd.isna(x) else int(round(float(x)))


def etiqueta_mes(f):
    return f"{MESES_ES[f.month - 1]} de {f.year}"


def serie(df, col, h_max):
    """Lista ordenada por horizonte h=1..h_max (None si falta)."""
    s = df.set_index("h")[col] if col in df.columns else None
    if s is None:
        return None
    return [entero(s.get(h)) for h in range(1, h_max + 1)]


def norm(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).casefold().strip()


def cargar_factores_ml(h_max):
    """{distrito normalizado: [factor h=1..h_max]} del modelo elegido, o None si no hay."""
    if not ML.exists():
        print(f"AVISO: no existe {ML.name}; el mapa saldra sin el escenario 'Modelo ML'. "
              "Ejecuta antes src/modelos/pronostico_ml_distrito.py")
        return None
    ml = pd.read_csv(ML)
    ml = ml[ml["modelo"] == MODELO_ML]
    out = {}
    for nombre, g in ml.groupby("nombre_distrito"):
        g = g.sort_values("h")
        if list(g["h"]) == list(range(1, h_max + 1)):
            out[norm(nombre)] = g["factor"].tolist()
    if not out:
        print(f"AVISO: {ML.name} no tiene el modelo '{MODELO_ML}' con {h_max} horizontes; sin escenario ML.")
        return None
    return out


def pct1(x):
    """Fraccion -> porcentaje con un decimal (None si falta)."""
    return None if pd.isna(x) else round(float(x) * 100, 1)


def cargar_errores_barrio():
    """{(id_serie, escenario): (mape_medio, mape_12m)} de las reglas por barrio, o None."""
    if not ERR.exists():
        print(f"AVISO: no existe {ERR.name}; el detalle saldra sin errores por barrio. "
              "Vuelve a ejecutar src/modelos/pronostico_barrio.py")
        return None
    e = pd.read_csv(ERR)
    return {(r.id_serie, r.escenario): (r.mape_medio, r.mape_12m) for r in e.itertuples()}


def cargar_error_ml():
    """{id_serie de distrito: (mape_medio, mape_12m)} del modelo ML elegido, o None."""
    if not ML_EVAL.exists():
        return None
    m = pd.read_csv(ML_EVAL)
    m = m[m["modelo"] == MODELO_ML].copy()
    if m.empty:
        return None
    m["ape"] = (m["pred"] - m["real"]).abs() / m["real"]
    medio = m.groupby("id_serie")["ape"].mean()
    a12 = m[m["h"] == 12].groupby("id_serie")["ape"].mean()
    return {sid: (medio[sid], a12.get(sid, float("nan"))) for sid in medio.index}


def main():
    for p in (GEO, FORE, PANEL, PLANTILLA):
        if not p.exists():
            raise SystemExit(f"Falta {p}")

    geo = json.loads(GEO.read_text(encoding="utf-8"))
    cods_geo = {f["properties"]["cod"] for f in geo["features"]}

    panel = pd.read_csv(PANEL, parse_dates=["fecha"], dtype={"id_barrio": str, "id_distrito": str})
    fore = pd.read_csv(FORE, parse_dates=["fecha"])

    # Meses reales (contiguos) y meses de pronostico
    reales = pd.date_range(panel["fecha"].min(), panel["fecha"].max(), freq="MS")
    ultimo_real = reales[-1]
    pron = pd.DatetimeIndex(sorted(fore["fecha"].unique()))
    esperado = pd.date_range(ultimo_real + pd.DateOffset(months=1), periods=len(pron), freq="MS")
    if len(pron) == 0 or not (pron == esperado).all():
        raise SystemExit(
            f"El pronostico ({pron.min():%Y-%m} a {pron.max():%Y-%m}) no empieza el mes siguiente al "
            f"ultimo dato real ({ultimo_real:%Y-%m}). Vuelve a ejecutar construir_panel.py y "
            f"pronostico_barrio.py para que ambos archivos esten alineados.")
    h_max = len(pron)
    factores = cargar_factores_ml(h_max)
    errores = cargar_errores_barrio()
    error_ml = cargar_error_ml() if factores else None

    P = panel.pivot(index="fecha", columns="id_serie", values="precio_venta_m2").reindex(reales)
    meta = panel.drop_duplicates("id_serie").set_index("id_serie")

    barrios = {}
    for sid in P.columns:
        cod = int(sid[1:])
        f = fore[fore["id_serie"] == sid].sort_values("h")
        tiene = len(f) == h_max
        usar = bool(meta.loc[sid, "usar_venta"]) if "usar_venta" in meta.columns else True
        barrios[str(cod)] = {
            "n": str(meta.loc[sid, "nombre_barrio"]),
            "d": str(meta.loc[sid, "nombre_distrito"]),
            "fiable": usar,
            "real": [entero(v) for v in P[sid].to_numpy()],
            "pred": serie(f, "precio_pred", h_max) if tiene else None,
            "bajo": serie(f, "precio_bajo", h_max) if tiene else None,
            "alto": serie(f, "precio_alto", h_max) if tiene else None,
            "cont": serie(f, "esc_continuidad", h_max) if tiene else None,
            "desac": serie(f, "esc_desaceleracion", h_max) if tiene else None,
        }
        if factores and tiene:
            fct = factores.get(norm(meta.loc[sid, "nombre_distrito"]))
            ancla = P[sid].iloc[-1]
            if fct is not None and pd.notna(ancla):
                barrios[str(cod)]["ml"] = [entero(ancla * x) for x in fct]
        # Error historico (MAPE, %) de cada escenario en este barrio: [medio 1-12 m, a 12 m]
        if errores and tiene:
            err = {}
            for esc in ("central", "desaceleracion", "continuidad"):
                v = errores.get((sid, esc))
                if v:
                    err[esc] = [pct1(v[0]), pct1(v[1])]
            if error_ml and "ml" in barrios[str(cod)]:
                v = error_ml.get("D" + str(meta.loc[sid, "id_distrito"]))
                if v:
                    err["ml"] = [pct1(v[0]), pct1(v[1])]
            if err:
                barrios[str(cod)]["err"] = err

    metodo = str(fore["metodo"].iloc[0]) if "metodo" in fore.columns else "desconocido"
    desc = DESCRIPCION_METODO.get(metodo, metodo)
    acerca = (
        "Los precios son precios de oferta de venta (€/m²) del Banco de Datos del Ayuntamiento de "
        f"Madrid (tablas 4.3.15), hasta {etiqueta_mes(ultimo_real)}. El pronóstico central aplica al "
        f"precio actual de cada barrio {desc}. "
        "El escenario «desaceleración» usa la mitad del ritmo de su distrito y "
        "«continuidad» el ritmo completo de los últimos 12 meses. Los barrios en gris no tienen datos de "
        "venta suficientes. Es un ejercicio académico, no asesoramiento financiero."
    )

    if errores:
        acerca += (" La columna «Error medio» del detalle muestra el error porcentual medio (MAPE) que tuvo "
                   "cada método al pronosticar ese barrio en evaluaciones pasadas, promediando todos los "
                   "horizontes de 1 a 12 meses y todos los orígenes de evaluación. Menor es mejor. Como los "
                   "barrios solo tienen datos desde 2023, son pocas observaciones por barrio, así que es una "
                   "guía y no una garantía.")
    meta_mapa = {"metodo": metodo, "acerca": acerca}
    if factores:
        nom = NOMBRE_ML[MODELO_ML]
        meta_mapa["ml_modelo"] = nom
        meta_mapa["acerca"] += (
            f" El escenario «Modelo ML» usa un modelo {nom} entrenado con los 21 distritos que predice "
            "la variación del precio del distrito; a cada barrio se le aplica la variación de su "
            "distrito, así que los barrios de un mismo distrito se mueven igual en porcentaje. En la "
            f"evaluación histórica no superó a la regla simple (error a 12 meses de "
            f"{ERROR_ML_12M[MODELO_ML]} % frente a {ERROR_REGLA_12M} %), por eso no es el escenario central.")

    data = {
        "meses": [f"{d:%Y-%m}" for d in list(reales) + list(pron)],
        "n_real": len(reales),
        "barrios": barrios,
        "meta": meta_mapa,
    }

    def js(obj):
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    html = PLANTILLA.read_text(encoding="utf-8")
    html = html.replace("__DATA__", js(data)).replace("__GEOJSON__", js(geo))
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(html, encoding="utf-8")

    cods_datos = {int(k) for k in barrios}
    con_pron = sum(1 for b in barrios.values() if b["pred"])
    print(f"Meses reales: {reales[0]:%Y-%m} a {ultimo_real:%Y-%m} | pronostico: {pron[0]:%Y-%m} a {pron[-1]:%Y-%m}")
    con_ml = sum(1 for b in barrios.values() if b.get("ml"))
    con_err = sum(1 for b in barrios.values() if b.get("err"))
    print(f"Barrios con error historico: {con_err}")
    print(f"Barrios en los datos: {len(barrios)} | con pronostico: {con_pron} | "
          f"con pronostico ML: {con_ml} | poligonos: {len(cods_geo)}")
    sin_poligono = sorted(cods_datos - cods_geo)
    sin_datos = sorted(cods_geo - cods_datos)
    if sin_poligono:
        print(f"AVISO: {len(sin_poligono)} barrios con datos pero sin poligono: {sin_poligono}")
    if sin_datos:
        print(f"AVISO: {len(sin_datos)} poligonos sin datos (saldran en gris): {sin_datos}")
    print(f"Metodo central: {metodo}")
    print(f"\nListo: {SALIDA} ({SALIDA.stat().st_size / 1024:.0f} KB). Abrelo con doble clic.")


if __name__ == "__main__":
    main()