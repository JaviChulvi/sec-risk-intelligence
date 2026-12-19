# Track: Modelado, Línea Base y Evaluación (`src/evals/`)

Actualizado: 2026-12-13

## Estado actual
- **Línea base implementada (transiciones 10-K):** emparejamiento léxico y clasificación heurística en 7 categorías (`src/features/annual_risk_transition.py`, `src/features/risk_change_classification.py`).
- **Evals previos en `src/evals/`:** `risk_factor_listing.py` (listado explícito de factores) y `hidden_risk_annual.py` (riesgos ocultos anuales en un único `Item 1A`, con fixtures `eval.json` y `hidden_risk_annual.discovery.json`).
- **Hueco principal del TFM:** aún no existe el evaluador común de transiciones ni métricas comparativas (reglas vs. ML vs. LLM vs. híbrido) sobre un dataset anotado.

## Reglas metodológicas estrictas
- **Splits por empresa:** `train` (AAPL, MSFT, GOOGL, NVDA), `validation` (AMZN), `test` (META, TSLA). **Reabierto el 2026-12-19 (`#32`)** para el dataset ampliado; esta asignación sigue vigente hasta definir la nueva (ver `docs/context/decisions.md`).
- **Cero fuga de test:** prompts, umbrales y hiperparámetros se ajustan solo en `train` y se eligen en `validation`.
- **Arquitectura objetivo probable:** sistema **híbrido** (emparejador léxico propone top-*k* candidatos por factor → LLM/ML elige contraparte y clasifica el cambio). Comparar todos contra todos con un LLM supondría ~80.000 llamadas en los 127 pares.

## Próximos pasos (estudios posibles ya en `train`)
1. **Estudio exploratorio del corpus `train` (`b80af62d6785`, 1.967 ítems):** auditar distribución de categorías, `unclear` y `added`/`removed` para distinguir cambios reales de fallos del emparejador léxico.
2. **Estudio de cobertura top-*k* del emparejador léxico:** estimar qué *k* maximiza cobertura con bajo coste de llamadas LLM.
3. **Diseñar el evaluador común (`src/evals/`):**
   - Emparejamiento en pares completos: precisión, cobertura y F1 (soportando `1:1`, divisiones/fusiones `7;8` y `none`).
   - Tipo de cambio: macro-F1 y matriz de confusión por split.
4. Operacionalizar qué cuenta como **pérdida de información relevante** entre 10-K consecutivos antes de comparar familias de modelos.

## Archivos clave
- `src/features/annual_risk_transition.py`, `src/features/risk_change_classification.py`
- `src/evals/risk_factor_listing.py`, `src/evals/hidden_risk_annual.py`
- `src/llm/deepseek.py`, `src/prompts/`
- `reports/informe_ejecutivo_avances_tfm_2026-12-10.md`
