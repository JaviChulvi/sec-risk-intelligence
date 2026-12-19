# Decisiones cerradas del equipo

Registro corto de decisiones ya tomadas. No revertir sin acuerdo del grupo.

| Fecha / PR | Decisión | Referencia |
|---|---|---|
| 2026-11 / `#5`–`#6` | **EODHD** es la fuente principal de noticias (descartado FNSPID). | `reports/eodhd_pilot_report.md` |
| 2026-11 | **Split fijo por empresa** (compartido en noticias y 10-K): `train` = AAPL, MSFT, GOOGL, NVDA; `validation` = AMZN; `test` = META, TSLA. Nunca afinar reglas, prompts ni umbrales mirando `test`. **Reabierto el 2026-12-19 (`#32`)**: sigue vigente solo hasta que se defina el nuevo split. | `config/eodhd_dataset_split.json` |
| 2026-11 | **Concentración de clientes** excluida provisionalmente del dataset principal de noticias (foco en `cybersecurity` y `critical_suppliers`); sigue válida en 10-K. | `reports/eodhd_customer_concentration_exclusion.md` |
| 2026-12 / `#16` | El piloto de **24 transiciones v2** es una foto fija; sus CSV llevan el texto exacto anotado. | `cloud/docs/diseno_paso1_ingesta_transiciones.md` (§4.6) |
| 2026-12 / `#18` | La app de calibración corre en **AWS Lambda + S3 versionado** (sin DynamoDB mientras <10.000 ítems). | `cloud/README.md` |
| 2026-12 / `#21`, `#23` | El emparejador léxico y el clasificador heurístico son la **línea base**; los LLM/ML solo la sustituyen si mejoran en validación y se confirma en test. | `cloud/docs/diseno_paso1_ingesta_transiciones.md` (§1) |
| 2026-12 / `#25`–`#28` | Los **12 10-K antiguos con encabezados en cursiva** (AAPL 2006–2013, GOOGL 2009–2012, solo `train`) quedan fuera por ahora para no introducir falsos encabezados. | `reports/arreglo_segmentador_negrita_2026-12-12.md` (§5.5) |
| 2026-12 / `#28` | Al corregir encabezados cortos con punto final en MSFT, el factor 12 de MSFT 2026 se divide en dos; la transición 13 del piloto (`art-31a98fb5480b18d05dc4`) no existe con ese ID en el corpus nuevo (las otras 23 sí). | `cloud/docs/diseno_paso1_ingesta_transiciones.md` (§4.6) |
| 2026-12-19 / `#32` | **Pérdida de información:** el ámbito de búsqueda en el año *t* es `Item 1A` + `Item 1C` (desde 2023). Lo que pase a otras secciones del 10-K cuenta como pérdida y se declara como limitación. | `reports/definicion_perdida_informacion_borrador_2026-12-18.md` (§2, §8) |
| 2026-12-19 / `#32` | **Pérdida de información:** quitar calificativos sin contenido de riesgo ("diverse", "sustainable") **no es pérdida**. Excepción: si el calificativo delimita la exposición ("renewable energy suppliers"), se evalúa como elemento de exposición. | `reports/definicion_perdida_informacion_borrador_2026-12-18.md` (§3, §8) |
| 2026-12-19 / `#32` | **Pérdida de información:** atenuar la modalidad ("will" a "may") sin perder ningún hecho **no es pérdida**. Pasar de "we have experienced" a "we may experience" sí lo es (`occurred_fact`). | `reports/definicion_perdida_informacion_borrador_2026-12-18.md` (§3, §8) |
| 2026-12-19 / `#32` | **Pérdida de información:** **sin escala de importancia** en v1; la etiqueta es `none` / `partial` / `total` con sus tipos. | `reports/definicion_perdida_informacion_borrador_2026-12-18.md` (§4, §8) |
| 2026-12-19 / `#32` | **Se reabre el split por empresa** para el dataset ampliado (más empresas y sectores). Mientras no se defina el nuevo, se mantiene la asignación actual y `config/eodhd_dataset_split.json` no se modifica. La regla de no afinar nada mirando `test` sigue en vigor. | `reports/replanteamiento_feedback_tutor_2026-12-18.md` (§3) |
| 2026-12-19 / `#32` | **Noticias aparcadas.** No se invierte más esfuerzo en el dataset de noticias ni en el contraste 10-K ↔ noticias; lo hecho (EODHD vs. FNSPID, calibración de 40 noticias, filtro léxico) pasa a anexo o trabajo futuro. Tampoco se usarán casos ilustrativos elegidos a mano. | `reports/replanteamiento_feedback_tutor_2026-12-18.md` (§5) |
| 2026-12-19 / `#32` | **AAPL, MSFT, GOOGL y NVDA siguen en `train`** en el nuevo split: ya se han leído a fondo en el piloto de 24 y en el conjunto de desarrollo de pérdida de información. | `reports/replanteamiento_feedback_tutor_2026-12-18.md` (§3) |

## Pendientes de decisión en grupo

- **Diseño del nuevo split por empresa** (propuesta: estratificar por sector y valorar reservar un sector completo para `test`). Ya fijado: AAPL, MSFT, GOOGL y NVDA en `train`. Falta asignar AMZN, META, TSLA y las empresas nuevas; AMZN, META y TSLA ya se miraron al afinar el segmentador (`#26`, `#27`), así que `test` debería formarse sobre todo con empresas nuevas.
- **Alineación a ciegas en test** (`blind_alignment` en test y posible 50/50 en validación para medir sesgo de anclaje): `cloud/docs/diseno_paso1_ingesta_transiciones.md` (§4.7).
- **Presupuesto final de anotación** (propuesta inicial: 750 ítems / 1.140 anotaciones, ~20–30 h/persona + 3–7 h si hay alineación a ciegas).
- **Ubicación de datasets congelados** (`datasets/transitions/vN/` en Git vs. solo S3; `datasets/` está en `.gitignore`).
