# Estudio 2 — Resumen Ejecutivo (Guía rápida para el equipo)

**Qué resuelve este estudio:** evalúa si **LLMs de pesos abiertos** desplegados en GPUs de Google Colab (`vLLM` + decodificación estructurada `XGrammar` + caché de prefijo KV) o vía API abierta (`DeepSeek`) pueden igualar o acercarse al panel frontera de 15 modelos (`agy` Gemini/Claude + `codex` GPT) en la detección de pérdida documental de información en `Form 10-K` anuales, construyendo una **frontera de Pareto real de coste (`$/1.000 factores`) y latencia frente a calidad y anclaje literal**.

> **Estado metodológico:** Fases 0–2 ejecutadas de principio a fin con datos reales (`dev-v0` `30` ítems + `705` factores `train >= 2019` en `27` pares completos `Item 1A + 1C` de `AAPL/MSFT/GOOGL/NVDA`), puentes frontera en vivo (`F0`/`F1`/`F2`), API `DeepSeek (M15)` y notebooks ejecutados en Colab (`L4` + `T4`, **`39,57` CCUs totales**, `6,0%` del presupuesto de `660` CCUs, `0` VMs activas). **`AMZN`, `META` y `TSLA` siguen en cuarentena** y las **Fases 3–4 (validación humana ciega bajo Definición v1 y test S&P 500) permanecen bloqueadas (`OW-01`)**. `src/features/information_loss_schema.py` sigue siendo 100% stdlib y `pyproject.toml` queda intacto.

---

## 1. Seis hallazgos clave para el TFM

1. **La API abierta `DeepSeek (M15)` empata con la frontera (`100%` esquema y anclaje literal por `$3,26–$11,93/1k`), mientras Colab `L4` (`8B–20B`, `$0,25–$0,84/1k`) logra `100%` de *recall* de pérdida (`Any-Loss Recall`):**
   - Con presupuesto adecuado de razonamiento (`8k–12k` tokens; evitando el `27%–40%` de truncado a `2k–4k`), **`DeepSeek-v4-Pro` (`$11,93/1k`, `97,7%` caché)** empata exactamente con `Gemini-4-Neon F1` (`ΔMacro-F1 = 0,0000`, `100%` esquema, `100%` anclaje literal) y **`DeepSeek-Flash` (`$3,26/1k`, `93,6%` caché, `p50 = 7,7s`)** alcanza `0,9454` Proxy Macro-F1 (`28/30`, `100%` esquema y anclaje).
   - En Colab `L4` (`$0,27/h`), **`Qwen3-14B-AWQ` (sin *thinking*)** logra **`100%` esquema en primer intento**, **`97,7%` anclaje literal**, `1.015 f/h` y **`$0,27/1k`**. **`R1-Distill-Qwen-14B-AWQ (1,5k)`** lidera el Proxy Macro-F1 local (`0,7795`, `$0,76/1k`) y **`Qwen3-14B-AWQ +Think (1k)`** alcanza **`0,9767` Any-Loss F1** y `10/15` sondas adversariales (`$0,84/1k`, único modelo local que resiste inyección de prompt `P13`).
   - En 3 clases (`none/partial/total`), los modelos `8B–20B` locales aún ceden `-0,19` a `-0,33` frente a frontera (y fallan sistemáticamente las sondas `P1` reubicación, `P5` modalidad `will→may` y `P13` inyección), por lo que brillan como **filtro rápido de Etapa 1** y no como sustituto único.

2. **Los sesgos de granularidad (`F0→F1`) y cobertura documental (`F1→F2`) están cuantificados (`OW-01`, `OW-02`, `OW-06`):**
   - Pasar el mismo modelo frontera de `F0` (30 ítems en 1 llamada) a `F1` (1 ítem/llamada) cambia `6,7%` (`2/30`) de etiquetas en `gemini-4-neon` y `gpt-6.3-astra`, y `16,7%` (`5/30`) en `claude-sonnet-5-5`.
   - Al leer el `Item 1A + 1C` completo (`F2`), **tanto Claude como GPT** encontraron frases literales supervivientes omitidas en el paquete compacto en `#07` NVDA COVID (`"government lockdowns to control case spread..."`), corrigiendo `total → partial`. Como `dev-v0` solo tiene `2` etiquetas `total` de consenso, corregir ambas hundió el Proxy Macro-F1 exploratorio de Claude de `0,982 → 0,598` pese a tener `100%` esquema y `100%` citas literales: prueba empírica directa de `OW-01`/`OW-02`/`OW-07`.

3. **La caché de prefijo KV *document-first* (`Arch C`) acelera `4,3×–7,1×` (`90,1%–99,7%` hit APC), pero los modelos pequeños (`8B`) colapsan a 15k tokens (corroborando Estudio 1 a escala de `705` factores):**
   - En `3` repeticiones aleatorizadas en Colab `T4` (midiendo `/metrics` de `vLLM` directamente), `O3 doc_first` (`90,1%–99,7%` APC, `116–193 f/h`, `$0,68–$1,14/1k`, `100%` esquema) supera **`4,29×–7,14×`** a `O2 factor_first` (`29,1%` APC, `27,1 f/h`, `$4,87/1k`). Bajo concurrencia `4` (`n=56`), `O2` colapsó por *thrashing* de KV (`19,4 f/h`, `6,05×` más lento, `55,4%` esquema, `$6,82/1k`).
   - **Hallazgo crítico en `705` factores reales:** al pasar `Qwen3-8B-AWQ` de paquete compacto (`Arch B`, `395 f/h`, `$0,34/1k`) al `Item 1A + 1C` completo (`Arch C`, `101 f/h`, `85,4%` APC, `$1,31/1k`), el esquema subió (`89,4% → 99,0%`) pero **las predicciones `partial` colapsaron de `387/705` a `0/705` (`0,0%`)**, cayendo el Proxy F1 de `0,496 → 0,252`. Esto replica de forma independiente a escala `23,5×` mayor el resultado de Estudio 1 en `Qwen2.5-7B` (`0,250` completo vs `0,486–0,558` con recuperación de `2.048` tokens).

4. **Efectos ocultos del razonamiento (*thinking*), la cuantización y el preentrenamiento financiero:**
   - Activar *thinking* en `Qwen3-14B-AWQ` sube Proxy F1 (`0,638 → 0,744`) y resistencia a inyección (`P13`), **pero degrada el anclaje literal en `-17,1 pp` (`97,7% → 80,6%`)** por parafraseo y triplica el coste (`$0,27 → $0,84/1k`). En `Qwen3.5-9B`, las comillas tipográficas provocan una caída de `-21,5 pp` en anclaje literal (`66,7%` bruto vs `88,2%` normalizado).
   - En `L4` (Ada `FP8` nativo), `Qwen3-8B-FP8` mejora el anclaje literal **`+7,9 pp`** frente a `AWQ4` (`93,6%` vs `85,7%`), mientras `XGrammar` no añade coste de rendimiento (`1.095` vs `1.102 f/h`) y el oráculo puro en `Transformers` (`Qwen3-4B`, sin gramática) solo pasa `30%` de esquema (probando la necesidad de `OW-14`/`OW-15`).
   - **Tríada causal financiera (`M14a/b/c`):** `Llama-3-8B` base (`23,3%` esquema) < `Finance-Llama3-8B` (`53,3%` esquema, `40%` usable) < `Llama-3-8B-Instruct` (**`100%` esquema, `90%` usable**): el ajuste instruccional supera al preentrenamiento financiero puro.

5. **Punteros de evidencia (`Arch F`) y descomposición atómica (`Arch E`) fallan sobre `8B` a documento completo:**
   - `Arch F` (`72` factores difíciles) eleva el anclaje literal al **`100,0%` (`+32,2 pp`)** mediante copia determinista en Python, pero inflar 500+ frases con IDs `[P###-S###]` provocó spam de IDs (`13,9%` truncados), caída de velocidad `5,3×` (`18,8 f/h`, `$7,03/1k`) y desplome de Proxy F1 (`0,114`). `Arch E` (`30` ítems) corrió a `9,9 f/h` (`39,8×` más lento) y colapsó a `30/30 none`.

6. **La cascada estructural (`Arch G`) vence al azar por `+18,1 pp`, mientras escalar por autoconfianza fracasa (`H7`, `OW-12`):**
   - Escalar según `confidence != "high"` (`P1`) rinde **`-10,9 pp` PEOR que escalar al azar** (`0,611` vs `0,720` en `14B → DeepSeek-Flash`) por exceso de confianza en fallos sutiles.
   - En cambio, el enrutado estructural (`P2`: salida inválida, cita no anclada, centinela o `prior_only`) en **`L4 Qwen3-8B-AWQ ($0,25) → DeepSeek-Flash 8k ($3,26)`** recorta el coste un **`42,3%` (`$1,88/1k`)**, logra **`100,0%` de anclaje literal** y alcanza **`0,8730` Proxy Macro-F1** (**`+18,1 pp` sobre la media aleatoria `0,692` y `+10,3 pp` por encima del percentil 95 de 1.000 semillas aleatorias**).

> **Nota operativa (`OW-16`):** Colab devolvió HTTP 503 sostenido al solicitar `H100`/`A100`/`L4` entre el 24 y el 25 dic (tras completar Notebook 1 en `L4`), por lo que el cribado opcional `24B–120B` `BF16`/`FP8` (Notebook 2) queda pendiente de ejecutarse en cuanto vuelva la capacidad de `80 GB`. **Recomendación integrada Estudio 1 + Estudio 2 para Fase 3 ciega:** paquete recuperado de `2.048` tokens (Estudio 1, `-71%` tokens) → verificador `DeepSeek-Flash (8k)` o cascada estructural `L4 Qwen3-14B/8B → DeepSeek-Flash`, con respaldo `Arch C` a documento completo solo en `total` (~`6,7%`).

---

## 2. Gráficos principales

![Frontera de Pareto coste vs calidad exploratoria y anclaje objetivo](figures/fig1_pareto_cost_vs_quality.png)
![Aislamiento causal H2 de caché de prefijo KV y comparación de arquitecturas](figures/fig3_prefix_cache_and_ow13.png)
![Cascada estructural Arch G frente a autoconfianza y contrafactual aleatorio de 1.000 semillas](figures/fig7_cascade_vs_random_counterfactual.png)

---

## 3. Orden de lectura recomendado

1. **5 min:** este resumen (`RESUMEN_ES.md`) + los 7 gráficos en [`figures/`](figures/).
2. **15 min:** resultados completos, tablas de bootstrap pareado, matriz de 15 sondas y presupuesto CCU en [`04-experimental-results.md`](04-experimental-results.md).
3. **Detalle técnico y trazabilidad:**
   - Diseño, universo 2026 y protocolo: [`01-option-discovery-and-model-universe.md`](01-option-discovery-and-model-universe.md) · [`02-experimental-design-and-eval-protocol.md`](02-experimental-design-and-eval-protocol.md)
   - Registro de riesgos `OW-01`–`OW-18` y auditoría Codex: [`03-issues-risks-and-tracker.md`](03-issues-risks-and-tracker.md)
   - Notebooks ejecutados en Colab (`39,57` CCUs totales):
     - [`notebooks/01_l4_screening_and_quant_colab.ipynb`](notebooks/01_l4_screening_and_quant_colab.ipynb) (`NVIDIA L4`, `5,23` CCUs)
     - [`notebooks/03_prefix_cache_architectures_705_train_colab.ipynb`](notebooks/03_prefix_cache_architectures_705_train_colab.ipynb) (`Tesla T4`, `705` factores, `34,34` CCUs)
