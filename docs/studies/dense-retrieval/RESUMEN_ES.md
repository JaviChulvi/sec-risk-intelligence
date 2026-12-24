# Estudio 1 — Resumen Ejecutivo (Guía rápida para el equipo)

**Qué resuelve este estudio:** evalúa cómo recuperar toda la evidencia relevante en el `Item 1A + Item 1C` completo del año `t` para cada factor de riesgo del año `t-1`, comparando el emparejador léxico actual (`1:1`), una línea base léxica reparada (`BM25+` / `TF-IDF` / índice de entidades y cifras), embeddings densos, dispersos aprendidos (`SPLADE`), *late-interaction* (`ColBERT` / `BGE-M3`) y *cross-encoders*, medido tanto en cobertura de evidencia (`EC@2,048` tokens) como en **impacto real sobre el verificador LLM final**.

> **Estado metodológico:** Fases 0–4 completadas en `train` (`AAPL/MSFT/GOOGL/NVDA`), expansión exploratoria a `9` empresas S&P 500 adicionales (`13` empresas / `7` sectores GICS, `85` pares, `2.315` factores, `39/39` `Item 1C` extraídos) y contrafactuales sintéticos (`D4`). **`AMZN`, `META` y `TSLA` siguen en cuarentena** y la Fase 5 (validación/test ciegos bajo Definición v1) permanece bloqueada. `extraction_version = b80af62d6785` y `cloud/` (solo stdlib) quedan intactos.

---

## 1. Cinco hallazgos clave para el TFM

1. **La recuperación focalizada supera a pasar el `Item 1A + 1C` completo al LLM (`+8,8` a `+30,8 pp` en Macro-F1 y `-71%` de tokens):**
   - Con el documento completo (`A4`, ~`15.300` tokens), `deepseek-chat` sufrió dilución de atención y perdió **6 pérdidas parciales reales** (`Partial Recall = 47,4%`, `Macro-F1 = 0,762`).
   - Con un paquete recuperado de `2.048` tokens, `deepseek-chat` sube a **`0,850–0,873` Macro-F1** (`94–97%` del techo oráculo `0,900`), elimina el `100%` de falsos `total` en factores supervivientes (`100% → 0,0%`), logra **`0,0%` falsos positivos en movimientos intactos** (`relocated`/`split`/`merged`/`1C`) y recorta **`71,1%–71,7%`** de tokens de entrada.
   - El mismo patrón se repite en un verificador abierto local (`Qwen2.5-7B-Instruct` en Colab T4: **`0,486–0,558` vs `0,250`** con contexto completo), aunque 7B sigue sufriendo `95–100%` de falsos positivos en reorganizaciones intactas (confirmando que la calidad del verificador —Estudio 2— sigue siendo imprescindible).

2. **Los cambios estructurales en CPU arreglan el primer bloque, pero `Item 1C` y las paráfrasis exigen recuperación semántica:**
   - Solo eliminar la asignación exclusiva `1:1`, bajar `HEADING_WEIGHT` (`0,50 → 0,10`) y conservar tokens cortos (`AI/EU/US/IP/5G/19/14`) sube `dev-v0` en **`+17,9 pp`** (`0,750 → 0,929`) sin GPU y recupera los `5/5` falsos `prior_only`.
   - Pero en **transiciones reales `Item 1A → Item 1C` del S&P 500 (`n=28`, 9 empresas fuera de MAG7)**, la mejor línea base léxica (`B5`) cae a **`0,321`**, mientras **`SPLADE` alcanza `0,857` (`+53,6 pp`)** y **`Qwen3-Embedding-0.6B` alcanza `0,750` (`+42,9 pp`)**. Incluso añadiendo un *reranker* sobre lista corta léxica (`G2`), el techo sigue en `0,000–0,357` porque BM25 no mete el pasaje correcto en el top-40.

3. **Granularidad a frase, empaquetado por cobertura y modelos compactos vencen a modelos gigantes (y desmienten `FinBERT`):**
   - Recuperar a nivel de **frase** supera a embeddings de factor completo en **`+35,7 pp`** con presupuesto ajustado (`0,536 → 0,893`), evitando además el truncado silencioso a `512` tokens (`26%–37%` de los `2.315` factores).
   - El **empaquetado por cobertura** supera a `top-k` en **`+17,9 pp`** (`0,929` vs `0,750` a `B=512`) y duplica la recuperación de divisiones `1:N` (`0,60` vs `0,30`).
   - **`Qwen3-Embedding-0.6B`** (`512`-d MRL, `0,055` CCU/1k factores) iguala a `Qwen3-Embedding-8B` con **`11,7×` menos coste**; búsqueda exacta local en `numpy` tarda **`2,6–13,9 ms`/filing** (no hace falta FAISS).
   - **`ProsusAI/finbert`** fue el peor de los `19` modelos neuronales (`0,679`, `MRR = 0,072`). **`BGE-M3` ColBERT MaxSim** lidera la detección de frases desaparecidas (`0,4592` AUPRC, `2,65×` `B5`).

4. **Bypass exacto conservador seguro y trampas reales del S&P 500 ya resueltas en código reutilizable:**
   - El bypass exacto con verificación de contexto (`src/retrieval/classical.py`) ahorra **`56,93%`** de frases sin cambios bloqueando `714` trampas de alcance (`0/20` falsos bypass en cabeceras de lista cambiadas vs `20/20` en coincidencia literal ingenua).
   - **Trampas detectadas al ampliar a S&P 500:** `XOM` resuelve hoy en SEC al nuevo CIK `0002115436` (0 10-K históricos, requiere tabla de CIK predecesores); `Item 1C` varía `61×` entre sectores (`24` palabras en `JPM` por referencia cruzada a `Item 7` vs `1.466` en `V`); limpiar listas con `;\n` y pies de página no en negrita reduce un `78%` las frases fusionadas `>150` palabras y suma `+3,6 pp` sin tocar el texto literal ni el hash `b80af62d6785`.

5. **Arquitectura recomendada para congelar y validar a ciegas en Fase 5 (`D5`/`D6`):**
   - Vista limpia con offsets inmutables (`src/features/retrieval_units.py` + `src/features/item_1c_scope.py`) → bypass exacto conservador → recuperación híbrida `Qwen3-Embedding-0.6B` (`512`-d) + `SPLADE` / `B5` (`k=40` sin duplicados) → `Qwen3-Reranker-0.6B` (`0/10` inversiones de polaridad) o `BGE-Reranker-v2-m3` (`4×` más rápido) → empaquetado por cobertura (`2.048` tokens) → respaldo a contexto completo `A4` solo en predicciones `total` (~`6,7%`, usando un verificador fuerte).

---

## 2. Gráficos principales

![Descomposición clásica vs línea base](figures/fig1_phase1_classical_ladder.png)
![Cribado neuronal de 19 modelos frente a léxico ajustado B5](figures/fig3_neural_vs_lexical_screening.png)
![Evaluación end-to-end con verificador congelado (DeepSeek + Qwen2.5-7B)](figures/fig6_end_to_end_verifier_swap.png)

---

## 3. Orden de lectura recomendado

1. **5 min:** este resumen (`RESUMEN_ES.md`) + los 6 gráficos en [`figures/`](figures/).
2. **15 min:** resultados completos, tablas e hipótesis en [`04-experimental-results.md`](04-experimental-results.md).
3. **Detalle técnico y trazabilidad:**
   - Diseño y universo de modelos: [`01-option-discovery-and-model-universe.md`](01-option-discovery-and-model-universe.md) · [`02-experimental-design-and-eval-protocol.md`](02-experimental-design-and-eval-protocol.md)
   - Registro de riesgos y auditoría: [`03-issues-risks-and-tracker.md`](03-issues-risks-and-tracker.md)
   - Notebooks ejecutados en Colab (`12,39` CCUs totales):
     - [`notebooks/study1_01_dense_sparse_multivector_colab_output.ipynb`](../../../notebooks/study1_01_dense_sparse_multivector_colab_output.ipynb)
     - [`notebooks/study1_02_rerankers_hybrids_exhaustive_colab_output.ipynb`](../../../notebooks/study1_02_rerankers_hybrids_exhaustive_colab_output.ipynb)
     - [`notebooks/study1_03_downstream_verifier_swap_colab_output.ipynb`](../../../notebooks/study1_03_downstream_verifier_swap_colab_output.ipynb)
