# Arreglo del segmentador: negrita con estilos

**Resultados del dry-run, cambios, verificación y problemas pendientes · Paso 1 de la ampliación de cloud/ · 12 de diciembre de 2026**

## 1. Resumen

El segmentador del *Item 1A* solo reconocía la negrita en `<span>`, `<b>` y `<strong>`. En muchos 10-K de 2008–2019 la negrita va en `<font>`, `<div>` o `<p>`, y por eso 43 de los 135 10-K de las siete empresas no se segmentaban. Este informe recoge el arreglo, dos artefactos del segmentador que aparecieron al revisar los documentos recuperados y un fallo de decodificación de caracteres que no estaba previsto.

| | Antes (`61952f72d66f`) | Después (`dcaba459c533`) |
|---|---|---|
| 10-K segmentados | 81 de 135 | **123 de 135** |
| Pares aceptados | 32 de 128 | **64 de 128** |
| Pares fallidos | 60 | 13 |
| Ítems anotables aceptados | 976 | **2.145** |
| Validación (AMZN) | 0 de 20 | **0 de 20** |
| Test (META, TSLA) | 5 de 28 | 11 de 28 |

>! **Objetivo mínimo no alcanzado** El objetivo era que AMZN tuviera al menos 6 pares aceptados y test al menos 12. AMZN y META ya se segmentan, pero siguen en cuarentena. En META es solo por el umbral de longitud del encabezado. En AMZN es por un fallo en la detección de categorías, que el umbral de cobertura detecta correctamente (apartado 5.1).

Los 12 10-K que siguen sin segmentarse son exactamente los de encabezados en cursiva: AAPL 2006–2013 y GOOGL 2009–2012. Quedan fuera de este arreglo por decisión del grupo.

## 2. Resultado del dry-run

Ejecución de `cloud/admin.py ingest --dry-run` sobre las siete empresas, con los umbrales de calidad sin cambios: al menos 5 factores, cobertura mínima del 90 %, encabezados de hasta 400 caracteres, factores de hasta 3.000 palabras y un cambio máximo del 50 % en el número de factores entre años. No se ha subido nada a S3.

| Split | Pares | Aceptados | En cuarentena | Fallidos | Ítems aceptados |
|---|---|---|---|---|---|
| train | 80 | 53 (antes 27) | 14 | 13 | 1.555 |
| validation (AMZN) | 20 | **0** (antes 0) | 20 | 0 | 0 |
| test (META, TSLA) | 28 | 11 (antes 5) | 17 | 0 | 590 |

| Empresa | Split | Pares aceptados (antes → después) | En cuarentena | Fallidos | Motivo de la cuarentena |
|---|---|---|---|---|---|
| AAPL | train | 8 → **12** de 20 | 0 | 8 | — (los fallidos son los años en cursiva) |
| MSFT | train | 11 → **18** de 20 | 2 | 0 | cobertura del 81 % (2008–2010) |
| GOOGL | train | 3 → **5** de 20 | 10 | 5 | encabezados de más de 400 caracteres |
| NVDA | train | 5 → **18** de 20 | 2 | 0 | factor de ~4.000 palabras (2024–2026) |
| AMZN | validation | 0 → **0** de 20 | 20 | 0 | cobertura del 83–89 % |
| META | test | 0 → **0** de 13 | 13 | 0 | encabezados de más de 400 caracteres |
| TSLA | test | 5 → **11** de 15 | 4 | 0 | encabezados de más de 400 caracteres |

Ya no queda ningún par en cuarentena por tener pocos factores ni por un salto en el número de factores entre años. Esos controles detectaban segmentaciones rotas (MSFT 2020–2022, TSLA 2019–2020, AAPL 2014–2015), y ahora esos 10-K se segmentan bien.

## 3. Qué se ha cambiado

Todos los cambios están en `src/text_analysis/risk_factors.py`, en tres commits de la rama `fix/segmentador-negrita-estilos`, con sus pruebas en `src/tests/test_risk_factors.py`. Los umbrales del control de calidad no se han tocado.

### 3.1 Negrita decidida por nodo de texto

Añadir `<font>`, `<div>` y `<p>` a la lista de etiquetas no bastaba. El marcado real presenta tres situaciones:

- **Negrita en la propia etiqueta:** `<font style="font-weight:bold">` (AAPL 2016–2018, AMZN, META, NVDA, GOOGL 2013–2018).
- **Negrita heredada:** un `<font>` sin estilo dentro de un `<div style="font-weight:bold">`.
- **Contenedor en negrita con el cuerpo en normal:** en MSFT 2017–2019 todo el `<p>` está en negrita y el cuerpo vuelve a peso normal con un `<font style="font-weight:normal">` hijo. Leer el texto completo del elemento habría convertido el párrafo entero, de más de 1.000 caracteres, en «encabezado».

La nueva clase `BoldRunExtractor` decide la negrita de cada trozo de texto como lo hace CSS: manda la declaración `font-weight` más cercana, y `<b>`/`<strong>` cuentan como negrita salvo que algo más cercano lo anule. Los trozos en negrita consecutivos dentro del mismo bloque (`p`, `div`, `td`…) forman un run. Un cambio de bloque, un `<br>` o un texto en peso normal lo cortan. Así se cubren los tres casos sin necesidad de un tope de longitud. Ninguno de los 10-K que fallaban usa negrita por clase CSS.

### 3.2 Dos artefactos del segmentador

Al revisar los documentos recuperados aparecieron dos defectos que ya existían en 10-K aceptados y que el arreglo extendía a más documentos:

- **«Item 1A.» como factor.** Cuando el título va en la línea siguiente, «Item 1A.» no contaba como texto de maquetación y salía como un factor de 2 palabras (AAPL, GOOGL, AMZN, META y TSLA hasta 2019).
- **Encabezado repetido al inicio del cuerpo.** Algunos emisores repiten el encabezado como primera frase del cuerpo (META 2012–2014, TSLA 2021–2025). El corte por prefijo lo tomaba como un factor nuevo y dejaba el anterior vacío. Ahora esa línea se queda en el cuerpo.

### 3.3 Caracteres de Windows-1252

La librería que lee el HTML (lxml) convierte `&#146;` en un carácter de control, mientras que edgar-crawler, que extrae el texto, lo convierte en `’`, como hace HTML5. En los 10-K antiguos cualquier encabezado con apóstrofo, comillas o guiones (`&#145;`–`&#151;`) no coincidía con su línea. Los runs se traducen ahora con la tabla de Windows-1252. AAPL 2014–2015 pasa de 12 a 27 factores; GOOGL 2006–2008 gana uno y TSLA 2010–2013 gana tres.

## 4. Verificación

| Comprobación | Resultado |
|---|---|
| Factores de los 8 10-K del piloto `(order, category, heading, sha256(text))` | Idénticos byte a byte tras cada uno de los tres cambios |
| `transition_id` de `annual_risk_transition_pilot_24.csv` | Los 24 siguen existiendo |
| 10-K que ya se segmentaban (81) | Ninguno deja de segmentarse; 18 cambian su número de factores, todos explicados |
| 10-K recuperados | 42 de 43; los 12 que siguen fallando son los de cursiva |
| Revisión manual | ~18 10-K de las siete empresas y de todas las épocas |
| Pruebas | 204 pasan y 1 se omite (antes 198 y 1); 7 pruebas nuevas |

> **Anotaciones del piloto a salvo** El volcado del piloto usa la misma definición que el `transition_id` (`sha256(factor.text)`). Como no cambia ningún factor, las anotaciones de las 24 transiciones siguen correspondiéndose.

### 4.1 Cambios en los 10-K que ya se segmentaban

| 10-K | Factores (antes → después) | Causa |
|---|---|---|
| MSFT 2020, 2021, 2022 | 4, 5, 1 → 27, 27, 27 | Antes mal segmentados (negrita en contenedor); revisados a mano |
| TSLA 2019, 2020 | 12, 4 → 40, 42 | Antes mal segmentados; revisados a mano |
| AAPL 2014, 2015 | 12 → 27 | Encabezados con apóstrofo (apartado 3.3) |
| AAPL, GOOGL, AMZN, META 2019 | −1 cada uno | Desaparece el «Item 1A.» falso |
| TSLA 2021–2025 | −1 cada uno | Desaparece el encabezado duplicado vacío |
| GOOGL 2006–2008 | +1 cada uno | Encabezados con apóstrofo |
| TSLA 2010–2013 | +3 cada uno | Encabezados con apóstrofo |

### 4.2 Una prueba existente modificada

`test_annual_risk_transition_validation.py` ponía dos `<strong>` seguidos dentro del mismo bloque, mientras que el texto simulado los separaba en dos líneas. En un navegador, y en un 10-K real, eso se ve en una sola línea. El extractor nuevo los une, así que se corrigió el fixture para poner cada `<strong>` en su propio `<p>`. El comportamiento no cambia en ningún documento real: lo confirman el piloto y los 81 10-K anteriores.

## 5. Problemas pendientes

### 5.1 AMZN: factores tomados como categorías

>! **No bajar el umbral de cobertura** El informe anterior proponía averiguar qué es el 15 % que falta en AMZN y, si era texto introductorio legítimo, bajar la cobertura mínima al 80 %. No lo es: son factores perdidos.

Varios factores de AMZN tienen encabezados cortos, en mayúsculas iniciales y sin punto final: «We Face Intense Competition», «We Have Foreign Exchange Risk», «We Face Significant Inventory Risk». La regla actual trata como categoría toda línea en negrita de hasta 40 caracteres sin punto final. Así que estos factores se convierten en categorías, su cuerpo queda fuera de cualquier factor y la cobertura se estanca en el 83–89 % en todos los años. Bajar el umbral aceptaría segmentaciones incorrectas en validación.

**Propuesta:** corregir la distinción entre categoría y factor. Una opción es exigir que una categoría vaya seguida de un encabezado y no de un párrafo de cuerpo. Se haría en un PR aparte, con el mismo protocolo de verificación del piloto, porque la regla de categorías afecta a todas las empresas.

### 5.2 Umbral de longitud del encabezado

Longitud máxima de encabezado de los 10-K que superan los 400 caracteres, con el código nuevo:

| Empresa | Ejercicios | Máximo |
|---|---|---|
| GOOGL | 2016–2017 y 2019–2025 | 413–514 |
| GOOGL | 2018 | **808** (encabezado real de tres frases) |
| META | 2012–2025 | 414–542 |
| TSLA | 2010–2011 y 2017 | 401–480 |

Subir el máximo a 600 caracteres, como proponía el informe anterior, liberaría los 13 pares de META y los 4 de TSLA en cuarentena: **test pasaría de 11 a 28 pares aceptados**. GOOGL 2017–2018 y 2018–2019 seguirían en cuarentena, salvo que se suba a ~850 o se acepte esa pérdida en train.

### 5.3 Otros umbrales

- **Palabras por factor:** el factor de controles de exportación de NVDA llega a ~4.050 palabras (2 pares en cuarentena). Se mantiene la propuesta de subir a ~6.000.
- **Cobertura en MSFT 2008–2010** (81 %): sin investigar. Antes de tocar el umbral conviene comprobar si es el mismo fallo de categorías que en AMZN.

### 5.4 Cabecera de página en GOOGL 2015

La cabecera de página «Alphabet Inc. and Google Inc.» aparece 11 veces como encabezado de factor en GOOGL 2015 (43 factores en lugar de ~32). Afecta solo a ese 10-K de train. No se ha corregido porque hace falta una regla genérica de líneas repetidas, que modificaría los cuerpos de muchos otros documentos. Se deja documentado.

### 5.5 Decisiones abiertas del grupo (sin cambios)

- **Encabezados en cursiva** (AAPL 2006–2013 y GOOGL 2009–2012): aceptar la pérdida o reconocerlos con una regla estricta. No afecta a validación ni a test.
- **Alineación a ciegas en test y presupuesto de horas:** apartados 4.7 y 4.2 del diseño.

## 6. Próximos pasos

1. Revisar e integrar el PR de este arreglo (`fix/segmentador-negrita-estilos`).
2. PR aparte para la regla de categorías (apartado 5.1), verificado contra el piloto. Es lo que desbloquea validación.
3. Recalibrar `QualityThresholds` (apartados 5.2 y 5.3) y añadir al informe por 10-K la longitud máxima de encabezado, las palabras del factor más largo y la cobertura.
4. Repetir el dry-run y comprobar los mínimos: al menos 6 pares en validación y 12 en test.

## Anexo: ficheros de referencia

| Qué | Dónde |
|---|---|
| Informe del dry-run antes del arreglo | `output/annual_risk_transitions/corpus/61952f72d66f/dry_run_report.json` |
| Informe del dry-run después del arreglo | `output/annual_risk_transitions/corpus/dcaba459c533/dry_run_report.json` |
| Código modificado | `src/text_analysis/risk_factors.py` |
| Pruebas | `src/tests/test_risk_factors.py`, `src/tests/test_annual_risk_transition_validation.py` |
| Informe anterior del dry-run | `output/pdf/dry_run_ingesta_transiciones_2026-12-12.pdf` |
