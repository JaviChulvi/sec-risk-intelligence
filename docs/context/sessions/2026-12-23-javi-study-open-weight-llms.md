# Ejecución de Estudio 2: Benchmark de LLMs Open-Weight en Google Colab vs. Frontera (`agy`/`codex`)
Fecha: 2026-12-25 | Autor: Javi | Rama/PR: `JaviChulvi/study-open-weight-llms` (sin commit) | Track: `docs/context/tracks/modeling-evals.md`

## Objetivo
- Ejecutar Fases 0–2 del Estudio 2 (harness reutilizable, puente frontera `F0/F1/F2`, API abierta `DeepSeek M15`, cribado Colab `L4` y arquitectura a escala `705` factores en Colab) construyendo una frontera de Pareto real coste/latencia vs. calidad exploratoria y anclaje literal, sin tocar el contrato `information_loss_schema.py` (stdlib) ni los splits en cuarentena (`AMZN/META/TSLA`).

## Hecho y verificado
- **Fase 0 (código reutilizable y tests):** implementados `src/llm/openai_compat.py` (cierra las 9 brechas `OW-14`/`OW-15`), `src/prompts/information_loss.py` (`O0/O1/O2/O3`, punteros `Arch F`, descomposición `Arch E`), `src/evals/information_loss.py` (9 métricas, IPW, bootstrap pareado por empresa `5.000` réplicas, `15` sondas adversariales) y `src/tests/test_study2_information_loss.py` (**32 tests pasando**, `information_loss_schema.py` verificado puro stdlib).
- **Fase 1 (Puente frontera + `DeepSeek M15` + Colab `L4` Notebook 1, `5,23` CCUs):**
  - Puente `F0→F1` cuantificado (`6,7%` flips en Gemini/GPT, `16,7%` en Claude); `F2` (documento completo `1A+1C`) recuperó texto literal omitido en `#07` NVDA COVID (`total → partial`) probando `OW-01`/`OW-02`.
  - `DeepSeek-v4-Pro (12k)` (`$11,93/1k`, `97,7%` caché) empata exactamente con `Gemini-4-Neon F1` (`ΔF1 = 0,000`, `100%` esquema y anclaje); `DeepSeek-Flash (8k)` (`$3,26/1k`, `93,6%` caché) logra `0,9454` Proxy F1 y `100%` esquema/anclaje.
  - Ejecutado `studies/open-weight-llms/notebooks/01_l4_screening_and_quant_colab.ipynb` en `NVIDIA L4` (`14` brazos, `10` pruebas de encaje VRAM, `15` sondas, tríada causal `M14a/b/c`): `Qwen3-14B-AWQ` nothink alcanza `100%` esquema 1er intento, `97,7%` anclaje literal y `1.015 f/h` (`$0,27/1k`); `R1-Distill-14B-AWQ (1,5k)` lidera Proxy F1 local (`0,7795`, `$0,76/1k`); `Qwen3-14B-AWQ +Think` sube Any-Loss F1 a `0,9767` y resiste inyección `P13` (`10/15`), pero baja anclaje `-17,1 pp`; `Qwen3.5-9B` sufre `-21,5 pp` de deriva Unicode en comillas; `Llama-3-8B-Instruct` (`100%` esquema) supera a `Finance-Llama3-8B` (`53,3%`).
- **Fase 2 (`705` factores `train`, Colab `T4` Notebook 3, `34,34` CCUs):**
  - Ejecutado de principio a fin (`rc=0`) `studies/open-weight-llms/notebooks/03_prefix_cache_architectures_705_train_colab.ipynb` (`39,57` CCUs acumulados en todo el Estudio 2 = `6,0%` del presupuesto de `660`; `0` VMs activas; saldo `3.225,99` CCUs).
  - `O3 doc_first` (`90,1%–99,7%` hit APC en `/metrics`, `116–193 f/h`, `$0,68–$1,14/1k`) acelera **`4,3×–7,1×`** frente a `O2 factor_first` (`27,1 f/h`, `$4,87/1k`) y evita el colapso de KV bajo concurrencia `4` (`6,05×` más lento, `55,4%` esquema).
  - En los `705` factores reales, `Qwen3-8B-AWQ` sufre **colapso binario a 15k tokens** (`387 → 0` predicciones `partial`, Proxy F1 `0,496 → 0,252`), corroborando Estudio 1 a escala `23,5×` mayor; `Arch F` punteros logra `100%` anclaje pero colapsa en indexado 8B (`0,114` F1, `18,8 f/h`); `Arch E` colapsa a `30/30 none` (`9,9 f/h`); el oráculo puro `Transformers` (`Qwen3-4B`) prueba por qué hace falta gramática (`30%` esquema sin `XGrammar`).
  - **Cascada `Arch G` (`1.000` semillas):** escalar por autoconfianza (`P1`) rinde `-10,9 pp` **peor que el azar** (`OW-12`); el enrutado estructural (`P2`) en `L4 Qwen3-8B → DeepSeek-Flash (8k)` logra `0,873` Proxy F1 (`+18,1 pp` sobre azar, `+10,3 pp` sobre p95), `100%` anclaje y `-42,3%` de coste (`$1,88/1k`).
- **Paquete autocontenido en raíz:** migrado a `studies/open-weight-llms/` con `RESUMEN_ES.md`, `04-experimental-results.md`, 7 gráficos 300 DPI en `figures/` y los 2 notebooks ejecutados en `notebooks/`.

## Bloqueos / siguiente paso
- **Capacidad Colab `80 GB` (`OW-16`):** `H100`/`A100`/`G4`/`L4` devolvieron HTTP 503 sostenido el 24–25 dic; el cribado opcional de `24B–120B` Dense vs MoE (Notebook 2) queda documentado y pendiente de que vuelva la capacidad de `80 GB`.
- **Fases 3–4 (bloqueadas):** requieren anotación humana ciega en `dev-v0` (`higinio`/`hugo`), congelar Definición v1 (`OW-03`) y el split S&P 500 de validación/test (`OW-04`/`OW-05`).
- **Arquitectura recomendada combinada (Estudio 1 + Estudio 2):** paquete recuperado de `2.048` tokens (Estudio 1) → verificador `DeepSeek-Flash (8k)` o cascada estructural `L4 Qwen3-14B/8B → DeepSeek-Flash`, con respaldo `Arch C` completo solo en `total` (~`6,7%`).

## Archivos clave
- `studies/open-weight-llms/RESUMEN_ES.md`
- `studies/open-weight-llms/README.md`
- `studies/open-weight-llms/04-experimental-results.md`
- `studies/open-weight-llms/02-experimental-design-and-eval-protocol.md`
- `studies/open-weight-llms/03-issues-risks-and-tracker.md`
- `studies/open-weight-llms/notebooks/01_l4_screening_and_quant_colab.ipynb`
- `studies/open-weight-llms/notebooks/03_prefix_cache_architectures_705_train_colab.ipynb`
- `src/llm/openai_compat.py`, `src/prompts/information_loss.py`, `src/evals/information_loss.py`, `src/tests/test_study2_information_loss.py`
