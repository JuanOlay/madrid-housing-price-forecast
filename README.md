# Predicción del alza de precios de vivienda en Madrid

Pronóstico a 12 meses del precio de la vivienda por distrito y por barrio de Madrid, con un mapa interactivo (Leaflet + OpenStreetMap) que se abre en el navegador.

Proyecto del curso *Planeación de Proyectos y Big Data*, construido siguiendo la guía AWS Data Engineering (módulos 1 a 6).

## Inicio rápido

```
python ejecutar.py
```

(En Windows también: `py ejecutar.py`.) Solo se necesita Python 3.9 o superior; el lanzador instala las librerías que falten, ejecuta todo el proceso y genera el mapa. Después, abrir con doble clic:

```
reports/mapa_pronostico.html
```

| Comando | Qué hace |
| --- | --- |
| `python ejecutar.py` | Instala lo que falte y corre todo el proceso |
| `python ejecutar.py --mapa` | Solo regenera el mapa |
| `python ejecutar.py --solo-instalar` | Solo instala las librerías |

## Qué hace

1. **Limpieza** de los CSV públicos (oferta y series anuales): formato largo, corrección de saltos atípicos, interpolación de huecos cortos y filtro de cobertura.
2. **Paneles** mensuales por distrito y por barrio con variables derivadas (variaciones, alquiler, rentabilidad, precio relativo a la ciudad).
3. **Modelos** de referencia, Ridge y XGBoost por distrito con validación temporal, y reglas de crecimiento para los barrios.
4. **Mapa interactivo** con escenarios (Central, Desaceleración, Continuidad y modelo ML), histórico, pronóstico y error medio por barrio.

## Estructura

```
ejecutar.py               lanzador (instala dependencias y corre el pipeline)
requirements.txt          numpy, pandas, scikit-learn, xgboost (opcional)
data/
  raw/                    datos originales
  interim/                datos en formato largo
  clean/                  paneles y pronósticos (CSV, listos para Power BI)
src/
  limpieza/               limpiar_oferta.py, limpiar_anual.py
  features/               construir_panel.py
  modelos/                baseline.py, model.py, pronostico_barrio.py,
                          pronostico_ml_distrito.py
  frontend/               generar_mapa.py, plantilla_mapa.html
reports/
  tablas/                 evaluación de modelos
  mapa_pronostico.html    mapa generado
```

## Documentación

- [Manual de usuario](MANUAL_USUARIO.md)
- Manual técnico y descripción del programa: documentos del curso.

## Notas

- El mapa necesita internet para cargar el mapa base de OpenStreetMap.
- Los resultados son estimaciones y no incorporan hechos externos (cambios de gobierno, política de vivienda, crisis económicas).
- En el horizonte de 12 meses, los modelos de aprendizaje automático no superaron a las reglas simples; ambos se muestran en el mapa para compararlos.