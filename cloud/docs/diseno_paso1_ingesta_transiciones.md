# Ingesta de transiciones 10-K y anotación por ítem

**Paso 1 de la ampliación de cloud/ · Documento de diseño · 11 de diciembre de 2026 · Borrador para revisar en grupo**

## 1. Objetivo

Hoy la app de `cloud/` sirve una muestra fija de 24 transiciones que anotamos enteras los tres. Queremos pasar a un corpus con **todas las transiciones disponibles de las siete empresas**. Cada transición será un ítem independiente que puede anotar cualquiera de los tres (Javi, Hugo o Higinio), y las anotaciones terminadas alimentarán un dataset con el que los modelos LLM y ML se evalúan en dos tareas: el **tipo de cambio** y el **emparejamiento de factores**.

El emparejador léxico y el clasificador heurístico actuales son la **línea base**. Los modelos LLM y ML son alternativas que se comparan con ella sobre este dataset. Solo la sustituyen si mejoran en validación y la mejora se confirma en test. La opción más probable es un sistema híbrido: el emparejador léxico propone unos pocos candidatos por factor y el LLM decide entre ellos. Comparar con un LLM todos los factores de un año contra todos los del otro supondría unas 80.000 llamadas en los 127 pares.

El paso 1 cubre la ingesta y el almacenamiento por ítem. La cola de anotación (paso 2) y el dataset versionado con su evaluador (paso 3) tendrán su propio documento, pero el modelo de datos que se define aquí ya está pensado para ellos.

## 2. Punto de partida

| Pieza actual | Limitación para escalar |
|---|---|
| Revisores fijos en `REVIEWERS` (`news-calibration/server.py`) | No admite asignar ítems sueltos ni repartir trabajo |
| Unidad de trabajo: un CSV completo por revisor | Cada persona anota todas las filas; cada guardado sube el archivo entero |
| Índices de factores dentro del zip de la Lambda | Cada par de años nuevo obliga a redesplegar |
| `admin.py seed` copia CSV desde el repositorio | No hay un flujo de ingesta ni un control de calidad de la segmentación |
| `match_correct = no` deja la categoría vacía | No se registra cuál es el factor correcto: no se puede evaluar otro emparejador |

La última fila es la más importante para el objetivo. Con el esquema actual solo se mide la **precisión** del emparejador léxico. No se puede medir su **cobertura** (*recall*) ni puntuar un emparejador nuevo que proponga parejas distintas.

## 3. Volumen esperado

El *Item 1A* es obligatorio en los 10-K de ejercicios cerrados a partir del 1 de diciembre de 2005. Según el inventario de `notebooks/mag7_10k_corpus.ipynb`:

| Empresa | Split | 10-K con Item 1A | Primer y último ejercicio | Pares consecutivos |
|---|---|---|---|---|
| AAPL | train | 20 | 2006 – 2025 | 19 |
| MSFT | train | 21 | 2006 – 2026 | 20 |
| GOOGL | train | 21 | 2005 – 2025 | 20 |
| NVDA | train | 21 | 2006 – 2026 | 20 |
| AMZN | validation | 21 | 2005 – 2025 | 20 |
| META | test | 14 | 2012 – 2025 | 13 |
| TSLA | test | 16 | 2010 – 2025 | 15 |
| **Total** | | **134** | | **127** |

Los pares recientes del piloto tienen entre 23 y 28 factores por año. Estimamos entre **2.500 y 3.500 transiciones de factor**; la cifra exacta saldrá de la primera ingesta, porque los 10-K antiguos suelen tener menos factores.

>! **Presupuesto** A 3–5 minutos por ítem, una sola pasada sobre todo el corpus serían 150–250 horas. Por eso la propuesta es **ingerir todo y anotar solo muestras**. La anotación completa no es realista para tres personas.

## 4. Decisiones de diseño

### 4.1 Ingerir todo, anotar por lotes

La ingesta genera todas las transiciones de los 127 pares y las deja disponibles. Lo que se anota se define en **lotes**: cada lote tiene un manifiesto con su diseño muestral, su semilla y los ítems que incluye. Ampliar la anotación consiste en crear un lote nuevo, sin volver a ingerir nada.

### 4.2 Muestreo distinto según el split

- **train** (AAPL, MSFT, GOOGL, NVDA): muestreo estratificado por la categoría automática, como en el piloto. Así salen suficientes casos de clases raras (`added`, `removed`, `substantive`) para afinar reglas y *prompts*.
- **validation** (AMZN) y **test** (META, TSLA): **pares completos elegidos al azar**, con todos sus factores. Así la distribución de clases es la real y las métricas no necesitan pesos. Además, cada par queda alineado por completo, que es lo único que permite medir la cobertura del emparejamiento.

Propuesta inicial de presupuesto, para discutir:

| Lote | Diseño | Ítems aprox. | Doble anotación | Anotaciones |
|---|---|---|---|---|
| train-1 | Estratificado (incluye 23 de las 24 del piloto; ver 4.6) | 300 | 20 % | 360 |
| validation-1 | 6 pares completos de AMZN | 150 | 20 % | 180 |
| test-1 | 12 pares completos (6 META, 6 TSLA) | 300 | 100 % | 600 |
| **Total** | | **750** | | **1.140** |

Son unas 60–95 horas en total, es decir, **20–30 horas por persona**. El test lleva doble anotación completa y adjudicación porque es la referencia contra la que se comparan todos los modelos. Si se adopta la alineación a ciegas en test (apartado 4.7), hay que sumar unas 10–20 horas.

### 4.3 Emparejamiento evaluable: ampliar el esquema de anotación

Se añade un campo editable, `counterpart_factor_orders`. Cuando el emparejamiento propuesto no es correcto, el anotador indica el `order` del factor correcto en el otro año, consultando el índice de factores que ya muestra la app. Puede ser:

- un número (`7`): la contraparte correcta es otra;
- varios números (`7;8`): el factor se dividió o se fusionó, un caso que el emparejamiento uno a uno no recoge;
- `none`: no hay contraparte.

En los ítems `current_only` y `prior_only` el anotador confirma que de verdad no hay contraparte, o indica cuál es si el emparejador no la encontró. Con pares completos en validación y test, la **alineación de referencia del par** se reconstruye a partir de los ítems, y se pueden calcular precisión, cobertura y F1 de cualquier emparejador.

Queda una regla por fijar en la guía v2: **contra qué se anota el tipo de cambio cuando se corrige la contraparte**. Propuesta:

1. Contraparte única: el tipo de cambio se anota frente a la contraparte correcta.
2. `none`: el tipo es `added` o `removed`.
3. División o fusión: la categoría queda vacía y el ítem solo cuenta para el emparejamiento.

### 4.4 Control de calidad de la segmentación antes de publicar

En el piloto, la revisión manual encontró errores de segmentación en varios formatos de 10-K, y es de esperar que haya más en los de 2005–2010. Cada 10-K y cada par pasan unas comprobaciones automáticas antes de publicarse:

- al menos 5 factores segmentados;
- los factores cubren al menos el 90 % de las palabras del *Item 1A* (la app ya calcula `item_1a_word_count`);
- ningún factor supera las 3.000 palabras, porque eso indica factores fusionados por error;
- encabezados no vacíos y de menos de 400 caracteres;
- el número de factores no cambia más de un 50 % entre los dos años del par.

Un par que no las pasa queda en **cuarentena** con su informe y no se puede anotar hasta revisarlo o corregir el segmentador. Los umbrales se calibran primero con los errores ya conocidos de las versiones v1 y v2 del piloto.

### 4.5 Anotación a ciegas y separación de splits

- El ítem que ve el anotador no contiene la categoría automática, ni los scores, ni las razones. Esos datos se guardan en un prefijo aparte, que la API de anotación no sirve y que solo se usa para muestrear y, en el paso 3, para exportar.
- Cada ítem lleva su `split`. Las etiquetas de test no se exportan a quien desarrolla modelos hasta la evaluación final. Como los tres anotamos y también desarrollamos, la regla es **no ajustar *prompts* ni umbrales mirando ítems de test**, aunque se hayan anotado.

### 4.6 Identidad, idempotencia y versiones

- `transition_id` se mantiene tal como está (`art-` más un hash de la empresa, los números de acceso, el alcance y el texto de los dos factores). Es determinista: volver a ingerir no duplica nada.
- Cada ingesta queda marcada con `extraction_version`, un hash de la configuración del segmentador y del commit. Si cambia el segmentador, los factores cuyo texto cambie generan ítems nuevos. Los ítems antiguos y sus anotaciones nunca se borran: el par registra `superseded_by`.
- Todas las escrituras son condicionales (`IfNoneMatch` al crear e `IfMatch` al actualizar), con el mismo mecanismo que hoy.
- **El piloto de 24 es una foto fija.** Sus CSV (`risk-transition-calibration/v2/`) llevan el texto que vieron los anotadores, así que sus anotaciones siguen siendo válidas para ese texto aunque el segmentador mejore. Decisión del 12 de diciembre de 2026: al corregir los encabezados cortos que terminan en punto, el factor 12 de MSFT 2026 se divide en dos («We may be unable to develop and expand adequate infrastructure.» y «We may experience supply problems.»). Por eso la transición 13 del piloto (`art-31a98fb5480b18d05dc4`) no existe en el corpus con ese identificador. Las otras 23 sí, con el mismo `transition_id`.

### 4.7 Anclaje en la propuesta léxica: alineación a ciegas en test

Los ítems se generan a partir de las parejas que propone el emparejador léxico, y el anotador ve esa propuesta. Esto tiene dos efectos:

- **Sesgo de anclaje:** ante una propuesta razonable, el anotador tiende a darla por buena aunque haya otra contraparte mejor.
- **Ventaja para la línea base:** la referencia se construye partiendo de la salida del léxico, así que la comparación con los LLM y ML le favorece.

El campo `counterpart_factor_orders` permite corregir la propuesta, pero no elimina el anclaje. Por eso los lotes admiten dos modos de anotación, indicados en su manifiesto (`mode`):

| Modo | Qué ve el anotador | Qué decide | Dónde se usa |
|---|---|---|---|
| `proposal` | La pareja propuesta por el léxico y el índice de factores | Si la pareja es correcta; si no, la contraparte correcta; y el tipo de cambio | train y validation |
| `blind_alignment` | Un factor de un año y el índice completo del otro, **sin propuesta** | La contraparte (`counterpart_factor_orders`, obligatorio) y el tipo de cambio frente a ella | test |

En `blind_alignment` la unidad es **cada factor del año actual** de un par completo: se elige su contraparte en el año anterior (uno, varios o `none`). Al terminar el par, los factores del año anterior que nadie ha elegido se presentan en una pasada corta para confirmar que se eliminaron. `match_correct` queda vacío, porque no hay propuesta que juzgar. La categoría automática y la puntuación léxica tampoco se muestran.

**Coste.** Buscar la contraparte en el índice completo añade, a ojo, 1–2 minutos por ítem. Sobre las 600 anotaciones de test son unas 10–20 horas más en total, es decir, unas 3–7 horas por persona.

**Medir el efecto.** Si hay tiempo, en el lote de validación se pueden anotar la mitad de los pares en cada modo. Comparar con qué frecuencia coinciden con el léxico en uno y otro modo da una estimación del anclaje, que vale la pena contar en la memoria.

**Recomendación:** `blind_alignment` en test y `proposal` en el resto. Queda **pendiente de decidir en grupo**.

## 5. Modelo de datos en S3

Se usa el mismo bucket versionado que ahora, con un objeto JSON por ítem y por anotación:

```text
transitions/
  corpus/<extraction_version>/
    pairs/<pair_id>.json            metadatos del par, informe de calidad, lista de transition_id
    items/<transition_id>.json      ítem ciego: textos y metadatos, sin etiquetas automáticas
    automatic/<pair_id>.json        categorías, scores y razones automáticas (no se sirven al anotador)
    factor_index/<pair_id>.json     índice ciego de encabezados de los dos años
    quarantine/<pair_id>.json       pares que no pasan el control de calidad
  batches/<batch_id>/manifest.json  diseño muestral, semilla, modo, ítems y política de doble anotación
  annotations/<transition_id>/<reviewer>.json
  legacy/                           CSV del piloto de 24, sin cambios (foto fija, ver 4.6)
```

Aquí `pair_id` es `<ticker>_<prior_accession>_<current_accession>`. Las anotaciones se identifican solo por `transition_id`, que no depende de la versión de extracción: una anotación sigue siendo válida mientras el texto de los dos factores no cambie.

Ejemplo de anotación:

```json
{
  "transition_id": "art-7116f1aeb7a306dcdbbf",
  "batch_id": "test-1",
  "reviewer": "Hugo",
  "guide_version": "2.0",
  "review_status": "reviewed",
  "match_correct": "no",
  "counterpart_factor_orders": "7",
  "annotated_change_type": "incremental",
  "confidence": "medium",
  "notes": "El factor correcto es el 7; añade dos riesgos de exportación.",
  "saved_at_utc": "2026-12-20T10:31:00Z"
}
```

**Por qué S3 y no DynamoDB.** Con unos 3.000 ítems, tres anotadores y unas 1.000 anotaciones, S3 basta: ya tiene versionado (se recupera cualquier versión anterior) y escrituras condicionales, y no añade servicios a la pila. Listar un prefijo de 3.000 claves son tres peticiones. Conviene revisar la decisión si se superan unos 10.000 ítems o si la cola del paso 2 necesita consultas por estado que en S3 resulten lentas.

## 6. Flujo de ingesta

La ingesta se ejecuta en local o en CloudShell, nunca en la Lambda, porque necesita pandas, BeautifulSoup, el crawler de EDGAR y acceso a la SEC:

```text
python3 cloud/admin.py --bucket NOMBRE ingest --since 2005-12-01 --dry-run
python3 cloud/admin.py --bucket NOMBRE ingest --since 2005-12-01
python3 cloud/admin.py --bucket NOMBRE batch-create test-1 --split test --pairs 12 \
    --seed test-1-v1 --double 1.0 --mode blind_alignment
```

1. **Inventario.** Lista los 10-K de cada empresa, los filtra por la ventana del *Item 1A* y asigna el split según `config/eodhd_dataset_split.json`.
2. **Caché.** Descarga los documentos que falten en `data/mag7_10k/<ticker>/<accession>/`, una ruta que git ignora, con la misma lógica que el constructor del piloto.
3. **Transición.** Para cada par consecutivo, segmenta con `LocalAnnualRiskSnapshotLoader` y construye la transición con `AnnualRiskTransitionBuilder`.
4. **Control de calidad.** Aplica las comprobaciones del apartado 4.4 y deja el par en `corpus/` o en `quarantine/`.
5. **Ítems.** Genera los ítems ciegos y el índice de factores con el mismo código que hoy produce las filas del CSV.
6. **Publicación.** Sube a S3 con escrituras condicionales y escribe un informe en `output/annual_risk_transitions/corpus/<extraction_version>/ingest_report.json`, que sí se versiona en el repositorio.

`--dry-run` hace los pasos 1–4 y muestra el informe sin subir nada. Ejecutar dos veces la misma versión no cambia el bucket.

## 7. Cambios en el código

| Componente | Cambio | Reutiliza |
|---|---|---|
| `src/features/annual_risk_transition_pilot.py` | Generalizar a `AnnualRiskTransitionCorpusBuilder`, que recorre todos los pares consecutivos. El piloto pasa a ser el caso del último par | Caché, loader y builder actuales |
| `AnnualRiskTransitionCalibrationSampler` | Extraer `TransitionItemFactory` (id, columnas ciegas, índice de factores) y una interfaz `SamplingStrategy` con dos implementaciones: `StratifiedByCategory` (la actual) y `WholePairs` (nueva) | Lógica de id y columnas, semilla SHA-256 |
| Nuevo `src/features/transition_quality_gate.py` | Comprobaciones del apartado 4.4 con umbrales configurables y un informe por par | `LoadedAnnualRiskSnapshot.summary()` |
| Nuevo `cloud/item_store.py` | `ItemAnnotationRepository` sobre `DirStore` o `S3Store`: leer ítem, leer y guardar anotación | `TransitionAnnotationSchema.validate_reviewed_row`, escritura condicional |
| `TransitionAnnotationSchema` | Campo `counterpart_factor_orders` y las reglas del apartado 4.3 | Validación de fila existente |
| `transition_factor_index` y `build_package.py` | Leer el índice desde el store y dejar de incluir `output/` en el zip | — |
| Manifiesto de lote y `transitions.js` | Campo `mode` (`proposal` o `blind_alignment`). En modo a ciegas, la API no devuelve la pareja propuesta y la interfaz pide la contraparte desde el índice (la interfaz se implementa en el paso 2) | Panel de índice de factores existente |
| `cloud/admin.py` | Comandos `ingest` y `batch-create` (con `--mode`); `pull` exporta las anotaciones por ítem a CSV en el repositorio | `S3Store`, `seed` |

**Tests**, todos sobre `DirStore`, sin AWS:

- la ingesta es idempotente;
- el control de calidad manda a cuarentena los casos conocidos del piloto v1;
- ninguna ruta de la API de anotación devuelve campos de `automatic/`;
- en un lote `blind_alignment`, la API no devuelve la contraparte propuesta;
- las reglas de `counterpart_factor_orders`;
- las anotaciones del piloto de 24 siguen siendo legibles.

## 8. Qué queda para los pasos 2 y 3

- **Paso 2 · Cola y roles.** Ruta `/api/transitions/next`, reservas con caducidad, doble anotación según el manifiesto del lote, interfaz de un ítem cada vez y cuentas gestionadas desde `admin.py`.
- **Paso 3 · Dataset y evaluación.** Adjudicación de desacuerdos, acuerdo entre anotadores (α de Krippendorff) y exportación congelada a `datasets/transitions/vN/`. El evaluador común en `src/evals/` medirá el tipo de cambio con macro-F1 y matriz de confusión, y el emparejamiento con precisión, cobertura y F1 de las parejas en los pares completos, separando siempre por split. Ojo: `datasets/` está hoy en `.gitignore`, así que habrá que decidir si las versiones congeladas viven en el repositorio o solo en S3.

## 9. Riesgos y decisiones pendientes

>! **Antes de empezar** El piloto de 24 no está cerrado: en el repositorio, Higinio tiene 24/24 revisadas y Hugo y Javi 0/24. Hay que bajar sus anotaciones de S3 (`admin.py pull`), calcular el acuerdo y congelar la guía. Abrir lotes nuevos con una guía que aún cambia daría etiquetas incoherentes entre sí.

- **Segmentación en 10-K antiguos.** Probablemente sea la principal fuente de cuarentenas. Si afecta a muchos pares de 2005–2010, habrá que decidir entre corregir el segmentador o acotar los años.
- **Guía v2.** El campo `counterpart_factor_orders` y su regla se calibran con un lote pequeño de train (unos 30 ítems) antes de abrir validación y test.
- **Presupuesto de horas.** Las cifras del apartado 4.2 son una propuesta; hay que ajustarlas a las horas reales disponibles antes del depósito del TFM.
- **Alineación a ciegas en test (apartado 4.7).** Hay que decidir si se adopta y si se mide el anclaje en validación. Afecta al presupuesto de horas y a la interfaz del paso 2.
- **Contaminación del test.** Al anotar y desarrollar las mismas personas, la separación depende de la disciplina del grupo. Que conste en la memoria como limitación.
- **Coste en AWS.** Despreciable: unos pocos megabytes en S3 y una Lambda con poco tráfico.

## 10. Criterios de aceptación del paso 1

1. `ingest --dry-run` lista 134 10-K y 127 pares, cada uno con su split.
2. Cada par tiene su informe de calidad, y los que están en cuarentena indican el motivo.
3. Repetir la ingesta no cambia nada en el bucket.
4. Ninguna ruta de anotación expone datos de `automatic/` y, en los lotes `blind_alignment`, tampoco la pareja propuesta (lo cubren tests).
5. El índice de factores se sirve desde S3 y el zip de la Lambda no incluye `output/`.
6. Las 24 transiciones del piloto y sus anotaciones siguen accesibles.
