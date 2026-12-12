# Dry-run de la ingesta de transiciones 10-K

**Resultados y cambios propuestos · Paso 1 de la ampliación de cloud/ · 12 de diciembre de 2026**

## 1. Qué se ha ejecutado

Primera ejecución completa de la ingesta en modo de prueba (`cloud/admin.py ingest --dry-run`) sobre las siete empresas, tal como la define el documento de diseño del paso 1. Por cada empresa:

1. Inventario de los 10-K originales con *Item 1A* obligatorio (ejercicios cerrados desde el 1 de diciembre de 2005). En Alphabet se usan los dos CIK: Google Inc. hasta 2015 y Alphabet desde entonces.
2. Descarga de los documentos a una caché local (`data/mag7_10k/`, ignorada por git).
3. Segmentación del *Item 1A* con el mismo código que el piloto y construcción de la transición de cada par de años consecutivos.
4. Control de calidad de la segmentación con los umbrales provisionales del diseño.

>! **Sin subidas** El dry-run no crea el cliente de S3 ni necesita credenciales de AWS; sin `--dry-run` el comando se niega a ejecutarse. El único acceso externo son las descargas públicas de la SEC.

El informe completo, sin textos y solo con metadatos y recuentos, está en `output/annual_risk_transitions/corpus/61952f72d66f/dry_run_report.json`. `61952f72d66f` es la versión de extracción: un hash del código de segmentación y de los umbrales.

## 2. Resultado global

| | Total | Aceptados | En cuarentena | Fallidos |
|---|---|---|---|---|
| 10-K | 135 | 81 se segmentan | — | 54 sin segmentar |
| Pares de años | 128 | **32** | 36 | 60 |
| Ítems anotables | — | **976** | — | — |

Son 135 10-K y 128 pares, uno más de lo previsto en el diseño, porque ya existe el 10-K de Apple del ejercicio 2026. Un 10-K que no se segmenta inutiliza los dos pares en los que participa, de ahí que 54 fallos dejen 60 pares fallidos.

| Split | Pares | Aceptados | En cuarentena | Fallidos | Ítems aceptados |
|---|---|---|---|---|---|
| train | 80 | 27 | 13 | 40 | 731 |
| validation (AMZN) | 20 | **0** | 13 | 7 | **0** |
| test (META, TSLA) | 28 | 5 | 10 | 13 | 245 |

>! **Bloqueante** Con la segmentación actual, **validación se queda vacía** y test solo tiene pares de TSLA. El corpus no sirve para evaluar modelos hasta resolver los dos problemas del apartado 3.

Detalle por empresa:

| Empresa | Split | 10-K | Se segmentan | Ejercicios que fallan | Pares aceptados |
|---|---|---|---|---|---|
| AAPL | train | 21 | 10 | 2006–2013, 2016–2018 | 8 de 20 |
| MSFT | train | 21 | 18 | 2017–2019 | 11 de 20 |
| GOOGL | train | 21 | 11 | 2009–2018 | 3 de 20 |
| NVDA | train | 21 | 9 | 2008–2019 | 5 de 20 |
| AMZN | validation | 21 | 15 | 2013–2018 | 0 de 20 |
| META | test | 14 | 7 | 2012–2018 | 0 de 13 |
| TSLA | test | 16 | 11 | 2014–2018 | 5 de 15 |

Los fallos se concentran entre 2013 y 2019 en casi todas las empresas. Eso apunta a la forma en que se generaba el HTML de los 10-K en esa época, no a cada empresa por separado.

## 3. Diagnóstico

### 3.1 El segmentador no reconoce cómo se marcan los encabezados

Los 54 10-K fallidos dan el mismo error: se extrae el *Item 1A*, pero no se detecta ningún encabezado de factor. El segmentador reconoce los encabezados porque están en negrita, y hoy solo considera negrita el texto dentro de `<b>`, de `<strong>` o de un `<span>` con `font-weight: bold`. Revisando el HTML de los documentos fallidos:

| Causa | 10-K | Empresas | Ejemplo |
|---|---|---|---|
| Negrita puesta con estilo en `<font>`, `<div>` o `<p>` | 43 | Las siete: NVDA 12, META 7, AMZN 6, GOOGL 6, TSLA 5, AAPL 4, MSFT 3 | AAPL 2016: `<font style="font-weight:bold">Global and regional economic conditions…</font>` |
| Encabezados en cursiva, sin negrita | 11 | AAPL (7, todos de 2006–2013) y GOOGL (4) | AAPL 2009: `<i>Economic conditions could materially adversely affect the Company.</i>` |

La clasificación se hizo con una heurística sobre el marcado de cada documento y se comprobó a mano en AAPL 2009, 2014 y 2016. Las cifras exactas pueden variar en uno o dos documentos.

### 3.2 Los umbrales de cuarentena están mal calibrados

El diseño fijó umbrales provisionales pendientes de calibrar. El dry-run muestra que algunos marcan como error factores correctos, porque **los pares de GOOGL y NVDA del piloto, que ya revisamos a mano, salen en cuarentena**:

| Comprobación | Umbral | Pares en cuarentena | Qué ocurre |
|---|---|---|---|
| Cobertura del *Item 1A* | ≥ 90 % | 20 | AMZN cubre de forma constante un 84–85 % en todos sus años (13 pares). Probablemente es texto introductorio que no pertenece a ningún factor: **falta comprobarlo** |
| Longitud del encabezado | ≤ 400 caracteres | 14 | GOOGL y META tienen encabezados reales de dos frases. Ejemplo: el de privacidad y seguridad de Alphabet tiene 514 caracteres y está bien segmentado |
| Palabras por factor | ≤ 3.000 | 7 | El factor de NVDA sobre controles de exportación tiene unas 4.050 palabras reales |
| Número mínimo de factores | ≥ 5 | 5 | **Detecta errores reales**: MSFT 2021 (5 factores) y 2022 (1 factor), TSLA 2020 (4 factores) |
| Cambio en el número de factores | ≤ 50 % | 4 | Aparece siempre junto con el anterior, en los mismos 10-K defectuosos |

Un par puede fallar varias comprobaciones a la vez. Conclusión: el control de calidad acierta cuando la segmentación se rompe de verdad, porque salen muy pocos factores. Pero los umbrales de longitud y cobertura castigan rasgos de estilo legítimos de cada empresa.

## 4. Cambios propuestos

### 4.1 Reconocer la negrita puesta con estilos (prioridad alta)

Ampliar la detección de `BoldHeadingDetector.from_html` (`src/text_analysis/risk_factors.py`) para que también considere negrita las etiquetas `<font>`, `<div>` y `<p>` con `font-weight: bold` o con peso 600–900. Es un cambio pequeño y es el que más 10-K puede recuperar: hasta 43.

**Riesgo y cómo controlarlo.** El segmentador es el mismo del piloto. Si el cambio alterase el texto de algún factor de los 10-K del piloto, cambiarían sus `transition_id` y las anotaciones que estamos haciendo dejarían de corresponderse. Antes de aceptar el cambio:

1. Volver a segmentar los 8 10-K del piloto v2 y comprobar que todos los factores conservan exactamente su `text_sha256`.
2. Volver a lanzar el dry-run completo y comparar, 10-K a 10-K, el número de factores de los que ya se segmentaban, para detectar efectos secundarios.
3. Revisar a mano una muestra de los 10-K recuperados: al menos uno por empresa y época.

Si el paso 1 detecta cualquier cambio en el piloto, el arreglo no se integra hasta decidirlo en grupo.

### 4.2 Recalibrar los umbrales con casos ya revisados (prioridad alta)

- **Encabezados:** subir el límite a unos 600 caracteres, de modo que admita los encabezados de dos frases de GOOGL y META.
- **Palabras por factor:** subir el límite (por ejemplo, a 6.000) o quitarlo. Los factores fusionados por error ya los detectan el número mínimo de factores y el cambio entre años.
- **Cobertura:** antes de tocar el umbral, comprobar a qué corresponde el 15 % que falta en AMZN. Si es texto introductorio legítimo, bajar el mínimo al 80 %. Si son factores perdidos, el problema es del segmentador.
- **Mantener** el número mínimo de factores y el límite de cambio entre años, que sí detectan errores reales.
- Guardar en el informe, para cada 10-K, la longitud máxima de encabezado, las palabras del factor más largo y la cobertura. Así los umbrales se recalibran sin volver a segmentar.

### 4.3 Encabezados en cursiva (prioridad baja, decisión del grupo)

Afecta a 11 10-K: AAPL 2006–2013 y 4 de GOOGL. Es más delicado que la negrita, porque la cursiva también se usa para dar énfasis dentro del texto y podría crear encabezados falsos. Opciones:

1. Aceptar la pérdida. AAPL pasaría a empezar en 2014, sin afectar a validación ni a test.
2. Reconocer la cursiva solo cuando el documento no tenga encabezados en negrita y la línea cumpla la forma típica de un encabezado (una frase completa que termina en punto).

Recomendación: la opción 1 por ahora, y retomar la 2 si train se queda corto.

## 5. Siguientes pasos

1. Aplicar el cambio 4.1 con las tres verificaciones descritas.
2. Añadir las estadísticas al informe y recalibrar los umbrales (4.2).
3. Volver a lanzar el dry-run y comparar con este. El objetivo mínimo es que validación (AMZN) y test (META, TSLA) tengan suficientes pares completos para los lotes del diseño: 6 pares de AMZN y 12 de test.
4. Decidir en grupo la opción para los encabezados en cursiva (4.3).

Ninguno de estos pasos depende de que termine el piloto de 24 transiciones, salvo una condición: el cambio 4.1 no puede alterar los factores del piloto.
