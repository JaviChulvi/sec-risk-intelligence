# Anotación de Javi y calibración de `information-loss-dev-v0`
Fecha: 2026-12-21 | Autor: Javi | Rama/PR: `JaviChulvi/llm-study` | Track: `docs/context/tracks/annotation-pilot.md`

> **Aviso para Higinio y Hugo:** si todavía no habéis anotado los 30 factores de `risk-transition-calibration/information-loss-dev-v0/`, **no leáis la sección de hallazgos por ítem** hasta terminar vuestra pasada independiente, para evitar sesgo de anclaje.

## Objetivo
- Completar las 30 anotaciones de Javi sobre `risk-transition-calibration/information-loss-dev-v0/information_loss_dev_set_javi.csv` siguiendo el borrador v0 con los puntos A–D cerrados (`reports/definicion_perdida_informacion_borrador_2026-12-18.md`).
- Detectar los casos frontera reales de la definición v0 antes de la sesión de ajuste único para congelar v1.

## Hecho y verificado
- **Anotaciones de Javi (30/30):** volcadas en `risk-transition-calibration/information-loss-dev-v0/information_loss_dev_set_javi.csv` tras cruzar consenso multi-modelo independiente (15 modelos distintos en esfuerzo `medium` sobre un paquete compacto con diffs y búsqueda en todo `Item 1A + Item 1C`) y verificación manual en la vista local `/losses`.
- **Validación del CSV:**
  - `30/30` filas en estado `reviewed` cumpliendo `LossAnnotationSchema` y `src/features/information_loss_schema.py::loss_annotation_error()` con 0 errores.
  - Todas las columnas inmutables coinciden con `information_loss_dev_set.csv`; todas las citas literales (`evidence_prior` y `evidence_current`) verificadas sobre los textos fuente de `t-1` y `current_item_1a/*.md`.
- **Distribución resultante (30 ítems):** `19 partial`, `9 none` (3 idénticos, 3 `rewritten`, 2 `more_specific`, 1 `temporal_update`), `2 total` (`#07` y `#13`).
- **Acuerdo entre los 15 modelos evaluados en local:**
  - $\alpha$ de Krippendorff global: **0,8725** (nominal) / **0,8830** (ordinal).
  - Unanimidad exacta (`15/15`) en **21/30** ítems; consenso fuerte (`12–14/15`) en **8/30**; mayoría (`10/15`) en **1/30** (`#22`).
  - Coincidencia entre la mayoría de ambas familias de proveedores: **29/30** (única divergencia en `#22`).

## Hallazgos / decisiones locales para cerrar Definición v1
1. **Contradicción sobre riesgos que dejan de aplicar (COVID) entre ambos documentos del 18/12:** `reports/replanteamiento_feedback_tutor_2026-12-18.md` (§2) incluye «Riesgos que dejan de aplicar (por ejemplo, COVID)» bajo *lo que no es pérdida*, mientras que `reports/definicion_perdida_informacion_borrador_2026-12-18.md` (§6) fija que **sí es pérdida** por criterio estrictamente documental. En las anotaciones se ha seguido `definicion` §6; conviene alinear ambos documentos al congelar v1 (hay 4 casos de COVID: `#07`, `#13`, `#28`, `#30`).
2. **Supresión de ejemplos ilustrativos (`such as ...`) y marcas paraguas en factores que crecen (`#19`, `#25`, `#29`):** al no existir escala de materialidad (punto D), quitar estados concretos (`California, Colorado, and Virginia` → `states in the U.S.` en `#25`), leyes nombradas o geografías (`in both Europe and the U.S.` → `globally` en `#19`) o nombres de tiendas (`Mac/TV/Watch App Store` → `the App Store` en `#29`) entra como `partial / generalization`. Conviene confirmar explícitamente esta frontera en v1.
3. **Actualización temporal frente a pérdida de hecho ocurrido (`#03`, `#22`):** en `#03` (Apple semiconductores) el paso de escasez pasada a escasez vigente más concreta (`is experiencing`) generó 12/15 `none / temporal_update` frente a 3/15 `partial`; en `#22` (Apple App Store/DMA) fue el ítem más dividido (10/15 `partial` por desaparecer la comunicación `outside the App Store` frente a 5/15 `none / temporal_update`).
4. **Frontera `partial` vs. `total` cuando desaparece un factor dedicado (`#07` y `#13`):** los 15 modelos coincidieron en `total` tanto en `#07` (NVDA COVID) como en `#13` (GOOGL COVID), aunque en NVDA 2024 subsisten menciones genéricas a pandemias/confinamientos en `#3`, `#7` y `#9`. Conviene fijar explícitamente si esas menciones genéricas bastan para `partial` o si eliminar el riesgo concreto (`COVID-19`) es `total`.
5. **Relevancia para modelado (Fase 2–3):** de los 7 factores marcados como `prior_only` por el emparejador léxico 1:1, **5 sobreviven fusionados o renombrados en otro factor de `Item 1A`** (`#06`, `#11`, `#14`, `#16`, `#26`), confirmando que los modelos automáticos necesitan búsqueda sobre todo `Item 1A + Item 1C` y no solo emparejamiento 1:1.

## Siguiente paso
1. Completar las pasadas independientes de Higinio y Hugo sobre los 30 factores de `information-loss-dev-v0`.
2. Medir acuerdo humano en `loss_label` ($\alpha$ de Krippendorff), revisar discrepancias y resolver los puntos 1–4 de arriba en una única actualización para congelar la **Definición v1** (fecha + commit).
3. Validar con `dry-run` (`--since 2019-01-01`, incluyendo `Item 1C`) el universo ampliado del S&P 500 por sectores para cerrar el nuevo split por empresa.

## Archivos clave
- `risk-transition-calibration/information-loss-dev-v0/information_loss_dev_set_javi.csv`
- `docs/context/tracks/annotation-pilot.md`
- `reports/definicion_perdida_informacion_borrador_2026-12-18.md`
- `reports/replanteamiento_feedback_tutor_2026-12-18.md`
- `src/features/information_loss_schema.py`
