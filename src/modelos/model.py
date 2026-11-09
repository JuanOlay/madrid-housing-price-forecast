"""
Primeros modelos (Ridge y XGBoost) para predecir el precio de venta a 1-12 meses,
evaluados contra la linea base con el mismo metodo.

Ubicacion: src/modelos/modelo.py
Uso (desde cualquier carpeta), despues de ejecutar baseline.py:
    python src/modelos/modelo.py

Entradas:
    data/clean/panel_distrito_mensual.csv
    reports/tablas/baseline_predicciones.csv
Salidas (reports/tablas/):
    modelos_predicciones.csv
    comparacion_metricas.csv

Planteamiento:
  - Objetivo: variacion logaritmica del precio entre el origen t y t+h (h = 1..12).
    precio_pronosticado = precio_t * exp(variacion_predicha)
  - Un modelo por horizonte (estrategia directa), entrenado con los 21 distritos juntos.
  - Sin fuga de informacion: en cada origen solo se entrena con ejemplos cuyo
    objetivo (t + h) ya era conocido en esa fecha.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    HAY_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor
    HAY_XGB = False

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parents[2]
PANEL = RAIZ / "data" / "clean" / "panel_distrito_mensual.csv"
BASE_PRED = RAIZ / "reports" / "tablas" / "baseline_predicciones.csv"
SALIDA = RAIZ / "reports" / "tablas"

HORIZONTE = 12
PASO_ORIGENES = 3
N_ORIGENES_ATRAS = 24
HORIZONTES_TABLA = [1, 3, 6, 9, 12]
MIN_FILAS_ENTRENAMIENTO = 150


def meses(fecha, n):
    return fecha + pd.DateOffset(months=n)


def largo(df, nombre):
    s = df.unstack()
    s.index.names = ["id_serie", "fecha"]
    return s.rename(nombre)


def construir_features(p):
    v = p.pivot(index="fecha", columns="id_serie", values="precio_venta_m2")
    a = p.pivot(index="fecha", columns="id_serie", values="precio_alquiler_m2")
    cov = p[p["id_serie"] == "CIUDAD"].set_index("fecha")["covid"]
    dist = [c for c in v.columns if c != "CIUDAD"]

    lv, la = np.log(v[dist]), np.log(a[dist])
    lciudad = np.log(v["CIUDAD"])

    f = {}
    for k in (1, 3, 6, 12):
        f[f"r{k}"] = lv - lv.shift(k)
    f["aceleracion"] = f["r3"] * 4 - f["r12"]            # ritmo de 3m anualizado menos ritmo de 12m
    for k in (3, 12):
        f[f"alq_r{k}"] = la - la.shift(k)
    rb = a[dist] * 12 / v[dist]
    f["rent_bruta"] = rb
    f["rent_bruta_d12"] = rb - rb.shift(12)
    rel = lv.sub(lciudad, axis=0)
    f["precio_rel_ciudad"] = rel
    f["precio_rel_d12"] = rel - rel.shift(12)
    f["r12_vs_ciudad"] = f["r12"].sub(lciudad - lciudad.shift(12), axis=0)

    X = pd.concat([largo(df, k) for k, df in f.items()], axis=1)
    X["covid"] = X.index.get_level_values("fecha").map(cov).astype(float)
    return X, lv, v[dist]


def modelos():
    m = {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0))}
    if HAY_XGB:
        m["xgboost"] = XGBRegressor(
            n_estimators=250, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, reg_lambda=5.0,
            random_state=0, n_jobs=1, verbosity=0)
    else:
        m["xgboost"] = GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, random_state=0)
    return m


def importancias(nombre, modelo, cols):
    if nombre == "ridge":
        coef = modelo.named_steps["ridge"].coef_
        return pd.Series(coef, index=cols)
    return pd.Series(modelo.feature_importances_, index=cols)


def metricas(res):
    res = res.copy()
    res["error_abs"] = (res["pred"] - res["real"]).abs()
    res["error_pct"] = (res["pred"] - res["real"]) / res["real"]
    res["ape"] = res["error_pct"].abs()
    return res.groupby(["origen", "modelo", "h"]).agg(
        mape=("ape", "mean"), mae_eur_m2=("error_abs", "mean"), sesgo=("error_pct", "mean")
    ).reset_index()


def tabla(m, titulo):
    piv = m.pivot_table(index="modelo", columns="h", values="mape")
    sel = piv[[h for h in HORIZONTES_TABLA if h in piv.columns]].copy()
    sel["media_1_12"] = piv.mean(axis=1)
    print(f"\n{titulo}  (MAPE, %)")
    print((sel * 100).round(2).sort_values("media_1_12").to_string())
    return sel


def main():
    if not BASE_PRED.exists():
        raise SystemExit("Falta reports/tablas/baseline_predicciones.csv. Ejecuta antes baseline.py")

    p = pd.read_csv(PANEL, parse_dates=["fecha"])
    X, lv, precios = construir_features(p)
    cols = list(X.columns)
    ultimo = precios.index.max()
    origenes = [meses(ultimo, -k) for k in range(N_ORIGENES_ATRAS, HORIZONTE - 1, -PASO_ORIGENES)]
    principal = meses(ultimo, -HORIZONTE)
    fechas = X.index.get_level_values("fecha")

    print(f"Variables ({len(cols)}): {', '.join(cols)}")
    print(f"Modelo de arboles: {'XGBoost' if HAY_XGB else 'GradientBoosting de scikit-learn (xgboost no instalado)'}")
    print(f"Origenes: {', '.join(f'{o:%Y-%m}' for o in origenes)} | principal: {principal:%Y-%m}")

    partes, imp = [], {}
    for h in range(1, HORIZONTE + 1):
        y = largo(lv.shift(-h) - lv, "y")
        datos = X.join(y)
        for o in origenes:
            t = meses(o, h)
            if t > ultimo:
                continue
            entren = datos[(fechas <= meses(o, -h)) & datos.notna().all(axis=1)]
            if len(entren) < MIN_FILAS_ENTRENAMIENTO:
                continue
            test = X.xs(o, level="fecha").dropna()
            if test.empty:
                continue
            for nombre, modelo in modelos().items():
                modelo.fit(entren[cols].values, entren["y"].values)
                yhat = modelo.predict(test[cols].values)
                base = precios.loc[o, test.index].values
                df = pd.DataFrame({
                    "id_serie": test.index,
                    "real": precios.loc[t, test.index].values,
                    "pred": base * np.exp(yhat),
                    "origen": o, "h": h, "fecha_objetivo": t, "modelo": nombre,
                })
                partes.append(df)
                if o == principal and h == HORIZONTE:
                    imp[nombre] = importancias(nombre, modelo, cols)
    ml = pd.concat(partes, ignore_index=True).dropna(subset=["real", "pred"])

    base = pd.read_csv(BASE_PRED, parse_dates=["origen", "fecha_objetivo"])
    comun = ["id_serie", "real", "pred", "origen", "h", "fecha_objetivo", "modelo"]
    todo = pd.concat([base[comun], ml[comun]], ignore_index=True)
    met = metricas(todo)

    SALIDA.mkdir(parents=True, exist_ok=True)
    ml.to_csv(SALIDA / "modelos_predicciones.csv", index=False, encoding="utf-8")
    met.to_csv(SALIDA / "comparacion_metricas.csv", index=False, encoding="utf-8")

    t1 = tabla(met[met["origen"] == principal], f"ORIGEN PRINCIPAL {principal:%Y-%m}")
    t2 = tabla(met, "PROMEDIO DE TODOS LOS ORIGENES")

    refs = ["naive", "deriva_12m", "deriva_amortiguada"]
    for titulo, t in (("origen principal", t1), ("promedio de origenes", t2)):
        mejor_ref = t.loc[[r for r in refs if r in t.index], 12].idxmin()
        for nm in ("ridge", "xgboost"):
            if nm in t.index:
                a, b = t.loc[nm, 12], t.loc[mejor_ref, 12]
                print(f"[{titulo}] {nm} a 12 meses: {a * 100:.2f}% vs mejor referencia "
                      f"({mejor_ref}) {b * 100:.2f}% -> {(1 - a / b) * 100:+.1f}% de mejora")

    sesgo = met[(met["origen"] == principal) & (met["h"] == HORIZONTE)].set_index("modelo")["sesgo"]
    print("\nSesgo a 12 meses en el origen principal (negativo = se queda corto):")
    print((sesgo * 100).round(2).to_string())

    for nm, s in imp.items():
        titulo = "coeficientes (variables estandarizadas)" if nm == "ridge" else "importancia"
        print(f"\n{nm}: {titulo}, horizonte 12, origen principal")
        print(s.reindex(s.abs().sort_values(ascending=False).index).round(3).to_string())
    print(f"\nListo. Archivos en {SALIDA}")


if __name__ == "__main__":
    main()