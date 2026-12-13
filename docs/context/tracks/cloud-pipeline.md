# Track: Infraestructura Cloud y Pipeline de Ingesta (`cloud/`)

Actualizado: 2026-12-13 | Últimos PRs: `#18`, `#21`, `#23`, `#24`

## Estado actual
- **Desplegado (`#18`):** app de calibración en AWS Lambda + S3 versionado (`cloud/app.py`, `cloud/template.yaml`, `cloud/admin.py`). Sirve CSV completos por revisor para el piloto de 24 transiciones y las 40 noticias.
- **Diseño del Paso 1 cerrado (`#21`, `#23`):** `cloud/docs/diseno_paso1_ingesta_transiciones.md`.
- **Implementado del Paso 1 (`#24`–`#28`):** `cloud/admin.py ingest --dry-run` (solo local, sin S3), `AnnualRiskTransitionCorpusBuilder` y `transition_quality_gate.py`.

## Pendiente del Paso 1 (siguiente bloque de código)
1. Extraer `TransitionItemFactory` y `SamplingStrategy` (`StratifiedByCategory` para `train`; `WholePairs` para `validation` y `test`).
2. Añadir `counterpart_factor_orders` y sus reglas en `TransitionAnnotationSchema`.
3. Crear `cloud/item_store.py` (`ItemAnnotationRepository` sobre `DirStore` / `S3Store` con escrituras condicionales `IfNoneMatch`/`IfMatch`).
4. Implementar en `cloud/admin.py`:
   - `ingest` real a S3 bajo `transitions/corpus/<extraction_version>/`;
   - `batch-create` con `--mode proposal|blind_alignment`;
   - `pull` de anotaciones por ítem.
5. Servir `factor_index` desde S3 y dejar de empaquetar `output/` en `cloud/build_package.py`.
6. Tests en `DirStore` (sin AWS): idempotencia, aislamiento de `automatic/`, aislamiento de propuesta en `blind_alignment`, reglas de `counterpart_factor_orders` y compatibilidad con el piloto de 24.

## Futuro (Pasos 2 y 3)
- **Paso 2:** ruta `/api/transitions/next`, reservas con caducidad, doble anotación por manifiesto e interfaz de `blind_alignment` en `news-calibration/transitions.js`.
- **Paso 3:** adjudicación, $\alpha$ de Krippendorff y exportación congelada de `datasets/transitions/vN/`.

## Archivos clave
- `cloud/docs/diseno_paso1_ingesta_transiciones.md`
- `cloud/admin.py`, `cloud/app.py`, `cloud/build_package.py`, `cloud/template.yaml`
- `src/features/annual_risk_transition_calibration.py`, `src/features/annual_risk_transition_corpus.py`
- `src/tests/test_cloud_app.py`, `src/tests/test_annual_risk_transition_corpus.py`
