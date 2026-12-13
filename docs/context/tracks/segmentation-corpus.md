# Track: Segmentación `Item 1A` y Corpus 10-K

Actualizado: 2026-12-13 | Último PR: `#28` (`a3bee54`)

## Estado actual
El segmentador y el control de calidad están **listos** para ingerir el corpus completo de las 7 empresas (`extraction_version`: `b80af62d6785`).

| Métrica (`b80af62d6785`) | Total | `train` | `validation` (AMZN) | `test` (META, TSLA) |
|---|---:|---:|---:|---:|
| 10-K cargados | 123 / 135 | 72 / 84 | 21 / 21 | 30 / 30 |
| Pares aceptados | **115 / 128** | 67 / 80 | **20 / 20** | **28 / 28** |
| Pares en cuarentena | **0** | 0 | 0 | 0 |
| Pares fallidos | 13 | 13 | 0 | 0 |
| Ítems aceptados | **3.935** | 1.967 | 485 | 1.483 |

Distribución automática en los 3.935 ítems: `incremental` 1.188, `unchanged` 676, `editorial` 657, `substantive` 482, `unclear` 469, `removed` 259, `added` 204.

Los únicos 13 pares fallidos corresponden a los 12 10-K antiguos con encabezados en cursiva (AAPL 2006–2013 y GOOGL 2009–2012, todos en `train`).

## Evolución reciente (PRs `#24`–`#28`)
- `#24` (`61952f72d66f`): dry-run inicial + quality gate → 32/128 pares aceptados.
- `#25` (`dcaba459c533`): `BoldRunExtractor` (negrita CSS en `<font>`/`<div>`/`<p>`), Windows-1252, artefactos `"Item 1A."` y encabezado duplicado → 64/128.
- `#26` (`a1f22f2badf0`): encabezados cortos en mayúsculas iniciales de AMZN → validación sube a 20/20 (84/128).
- `#27` (`c262de57e015`): recalibración de `QualityThresholds` (`min_factors=10`, `min_coverage=0.90`, `max_factor_words=6000`, `max_heading_chars=1000`, `max_factor_count_change=0.50`) + limpieza de cabeceras de página repetidas → test sube a 28/28 (113/128).
- `#28` (`b80af62d6785`): marcador `PAGE` y encabezados cortos de MSFT 2006–2011 → 0 cuarentenas (115/128).

## Próximos pasos
- No tocar el segmentador salvo que aparezcan errores reales al anotar.
- Mantener la verificación de no-regresión contra los 8 10-K del piloto si se modifica `src/text_analysis/risk_factors.py`.

## Archivos clave
- `src/text_analysis/risk_factors.py`
- `src/features/annual_risk_transition_corpus.py`
- `src/features/transition_quality_gate.py`
- `output/annual_risk_transitions/corpus/b80af62d6785/dry_run_report.json`
- `reports/dry_run_ingesta_transiciones_2026-12-12.md`, `reports/arreglo_segmentador_negrita_2026-12-12.md`
