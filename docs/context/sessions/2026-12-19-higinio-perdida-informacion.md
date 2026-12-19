# Giro hacia la pérdida de información (feedback del tutor)
Fecha: 2026-12-19 | Autor: Higinio | Rama/PR: `feat/perdida-informacion-definicion` | Track: `docs/context/tracks/annotation-pilot.md`

## Objetivo
- Responder al feedback del tutor: centrar el TFM en la pérdida de información, definirla antes de anotar y ampliar el dataset.

## Hecho y verificado
- Propuesta de replanteamiento: `reports/replanteamiento_feedback_tutor_2026-12-18.md` (+ PDF).
- Borrador v0 de la definición: `reports/definicion_perdida_informacion_borrador_2026-12-18.md` (+ PDF). No congelado.
- Conjunto de desarrollo de 30 factores `train` (2019+), enriquecido en candidatos a pérdida y a ciegas: `risk-transition-calibration/information-loss-dev-v0/`.
- Generador reproducible: `uv run python -m src.features.information_loss_dev_set` (sin red, usa la caché de 10-K y el dry-run `b80af62d6785`).
- `AnnualRiskTransitionCalibrationSampler` expone `annotation_fields`/`editable_fields` como atributos de clase (comportamiento del piloto sin cambios). 215 tests pasan.

## Hallazgos / decisiones locales
- El piloto de 24 no sirve para afinar la definición: casi todo son adiciones (2-3 candidatos de pérdida).
- Los estratos por fila no se guardan (anotación a ciegas); se recuperan re-ejecutando con la misma semilla.
- Hay 4 factores de COVID en el conjunto; vigilar si sesgan la discusión.
- Puntos A-D del borrador aprobados por el grupo y registrados en `docs/context/decisions.md`. Split por empresa reabierto (registrado en `decisions.md`); AAPL, MSFT, GOOGL y NVDA siguen en `train`; falta asignar el resto. Noticias aparcadas (anexo o trabajo futuro), registrado en `decisions.md` y en el track de noticias.

## Siguiente paso
1. Puntos A-D cerrados: A (ámbito `Item 1A` + `Item 1C`), B (calificativos sin contenido de riesgo no son pérdida, salvo los que delimitan la exposición), C (atenuar la modalidad no es pérdida; perder un hecho ocurrido sí) y D (sin escala de importancia).
2. Anotar los tres el conjunto de desarrollo por separado; medir acuerdo en `loss_label`.
3. Ajustar una vez y congelar la definición v1.

## Archivos clave
- `reports/resumen_cambios_perdida_informacion_2026-12-19.md`
- `src/features/information_loss_dev_set.py`
- `risk-transition-calibration/information-loss-dev-v0/information_loss_dev_set_manifest.json`
