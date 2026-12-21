# Track: Piloto de Anotación 10-K y Guía v2

Actualizado: 2026-12-21 | Últimos PRs: `#32`, `#33`, `#34`, rama `JaviChulvi/llm-study`

## Pérdida de información (etiqueta principal desde 2026-12-19)
- Definición v0 con los puntos A-D cerrados (ver `docs/context/decisions.md`): `reports/definicion_perdida_informacion_borrador_2026-12-18.md`.
- Conjunto de desarrollo de 30 factores `train`: `risk-transition-calibration/information-loss-dev-v0/` (generador: `src/features/information_loss_dev_set.py`).
  - **Javi:** 30 / 30 revisadas (en esta rama; nota de sesión en `docs/context/sessions/2026-12-21-javi-perdida-dev-v0.md`).
  - **Higinio:** 0 / 30 en el repo.
  - **Hugo:** 0 / 30 en el repo.
- Se anota en la app local, vista `/losses` (`python3 news-calibration/server.py`); reglas en `src/features/information_loss_schema.py`.
- Siguiente paso: completar las pasadas independientes de Higinio y Hugo, medir acuerdo en `loss_label`, ajustar una vez y congelar v1. La adjudicación de tipos de cambio de abajo pasa a segundo plano.

## Estado actual (bloqueante principal)
Muestra piloto v2 de **24 transiciones** (solo `train`: AAPL, MSFT, GOOGL, NVDA) en `risk-transition-calibration/v2/`:
- **Higinio:** 24 / 24 revisadas (en repo).
- **Javi:** 24 / 24 revisadas (`#22`, en repo).
- **Hugo:** 0 / 24 en el repo (comprobar si están en S3 con `cloud/admin.py pull` o pendientes de anotar).

## Hallazgo preliminar (Higinio vs. Javi, 24 ítems)
- `match_correct`: acuerdo en **21/24 (87,5 %)**. Los 3 desacuerdos (`#5`, `#6`, `#17`) tienen el mismo patrón: Higinio marcó `(no, "")` y Javi `(yes, added/removed)`.
- `annotated_change_type` (en los 19 ítems donde ambos marcaron `match_correct = yes`): acuerdo exacto de **10/19 (52,6 %)**, con desplazamiento sistemático de severidad:
  - 4 casos `incremental` (Higinio) vs. `substantive` (Javi) (`#2`, `#10`, `#16`, `#19`).
  - 2 casos `editorial` vs. `substantive` (`#4`, `#7`).
  - 2 casos `editorial` vs. `unchanged` (`#8`, `#9`).
  - 1 caso `incremental` vs. `editorial` (`#11`).

**Conclusión:** no abrir lotes grandes hasta resolver estas fronteras en la **Guía v2**; si no, las etiquetas saldrán con bajo acuerdo entre anotadores.

## Próximos pasos
1. Bajar/completar las 24 anotaciones de Hugo.
2. Analizar los desacuerdos a 3 bandas ($\alpha$ de Krippendorff + matriz de confusión) y adjudicar los 24 ítems.
3. Congelar **Guía v2**, fijando explícitamente:
   - fronteras entre `unchanged` / `editorial` / `incremental` / `substantive`;
   - regla de `match_correct` en `current_only` / `prior_only`;
   - uso de `counterpart_factor_orders` (1:1, `7;8` en divisiones/fusiones, `none`).
4. Validar Guía v2 con un lote pequeño de `train` (~30 ítems) antes de abrir `validation-1` y `test-1`.

## Archivos clave
- `risk-transition-calibration/v2/annual_risk_transition_pilot_24*.csv`
- `reports/annual_risk_transition_annotation_guide.md`
- `reports/annual_risk_transition_change_taxonomy.md`
- `scripts/generate_annual_risk_transition_annotation_guide_pdf.py`
