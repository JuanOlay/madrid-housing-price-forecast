# Manual de usuario – Predicción de precios de vivienda en Madrid

## 1. ¿Qué es y para qué sirve?

El programa estima cuánto subirá el precio de la vivienda en Madrid en los próximos 12 meses, por distrito y por barrio. Procesa los datos públicos, calcula los pronósticos y genera un mapa interactivo que se abre en el navegador, sin necesidad de servidor ni de conocimientos técnicos.

## 2. Requisitos

- Python 3.9 o superior. En Windows, marcar "Add Python to PATH" al instalarlo.
- Conexión a internet: la primera vez, para instalar las librerías (numpy, pandas, scikit-learn y, opcional, xgboost), y siempre que se abra el mapa, para cargar el mapa base de OpenStreetMap.
- Un navegador web actual (Chrome, Edge, Firefox o Safari).
- No hace falta tener `pip` en el PATH.

## 3. Instalación y ejecución

1. Descomprimir la carpeta del proyecto. El archivo `ejecutar.py` debe quedar en la raíz, junto a `requirements.txt`, `data/` y `src/`.
2. Abrir una terminal en esa carpeta (en Windows: clic derecho en la carpeta → "Abrir en Terminal").
3. Ejecutar:

```
python ejecutar.py
```

   En Windows también sirve `py ejecutar.py`.

4. El programa instala solo las librerías que falten, limpia los datos, entrena los modelos, calcula los pronósticos y genera el mapa. Al terminar imprime un resumen de errores en la terminal.
5. Abrir con doble clic el archivo `reports/mapa_pronostico.html`.

Opciones del lanzador:

| Comando | Qué hace |
| --- | --- |
| `python ejecutar.py` | Instala lo que falte y corre todo el proceso |
| `python ejecutar.py --mapa` | Solo regenera el mapa con los resultados ya calculados |
| `python ejecutar.py --solo-instalar` | Solo instala las librerías |

## 4. Uso del mapa interactivo

El mapa colorea cada barrio según su precio de oferta (€/m²). Los barrios en gris no tienen un dato fiable.

| Control | Cómo se usa |
| --- | --- |
| Escenario de pronóstico | Menú del panel izquierdo. Cambia el pronóstico que se dibuja: Central, Desaceleración, Continuidad y, si se generó, el modelo de aprendizaje automático. |
| Ir a un barrio | Menú para saltar directamente a un barrio sin buscarlo en el mapa. |
| Clic en un barrio | Abre el panel de detalle: precio, variación y gráfica del barrio. |
| Barra de tiempo (parte inferior) | Desliza el mes para ver el histórico real y los 12 meses pronosticados. La etiqueta indica si el mes es dato real o pronóstico. |
| Botón ▶ | Reproduce la evolución mes a mes; vuelve a pulsarlo para pausar. |
| Cómo se calcula | Desplegable del panel izquierdo con una explicación breve del método. |

El panel de detalle muestra:

- La tabla con el precio y la variación del barrio, y a su lado el error medio histórico de cada escenario.
- Una gráfica con la serie real y las líneas de cada escenario; el modelo de aprendizaje automático aparece como línea punteada morada.

## 5. Cómo interpretar los resultados

Cada escenario responde a una pregunta distinta sobre el futuro del precio:

| Escenario | Qué supone |
| --- | --- |
| Central | Aplica la regla que mejor se comportó al probarla con datos pasados. Es el pronóstico de referencia. |
| Desaceleración | El precio sigue creciendo, pero a la mitad del ritmo reciente del distrito. |
| Continuidad | El precio sigue creciendo al mismo ritmo de los últimos 12 meses del distrito. |
| Modelo ML | Pronóstico del modelo de aprendizaje automático, calculado por distrito. |

El error medio es el porcentaje en que, históricamente, ese escenario se desvió del precio real en ese barrio. Un error de 5 % significa que el pronóstico se alejó en promedio 5 % del valor observado. Un pronóstico es una estimación, no una garantía: no incorpora hechos externos como cambios de gobierno, de política de vivienda o crisis económicas.

## 6. Archivos de salida y problemas frecuentes

| Archivo | Contenido |
| --- | --- |
| `reports/mapa_pronostico.html` | Mapa interactivo (único archivo, se puede enviar por correo) |
| `data/clean/pronostico_barrio_12m.csv` | Pronóstico a 12 meses por barrio, listo para Power BI |
| `data/clean/pronostico_barrio_error.csv` | Error histórico por barrio y escenario |
| `data/clean/pronostico_distrito_ml_12m.csv` | Pronóstico del modelo ML por distrito |
| `reports/tablas/` | Tablas de evaluación de los modelos |

| Problema | Solución |
| --- | --- |
| "python" no se reconoce como comando | Reinstalar Python marcando "Add Python to PATH", o usar `py ejecutar.py` en Windows. |
| No se pudo instalar una librería | Revisar la conexión a internet y repetir `python ejecutar.py`. |
| El mapa se ve sin fondo de calles | Falta conexión a internet; el mapa base se descarga de OpenStreetMap. |
| No aparece la opción del modelo ML en el menú | Ejecutar el proceso completo (`python ejecutar.py`) y no solo `--mapa`. |
| xgboost no se instala | Es opcional: el programa funciona con una alternativa de scikit-learn. |