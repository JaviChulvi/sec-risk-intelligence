# SEC Risk Intelligence

Análisis automático de riesgos ocultos en informes financieros usando LLMs.

Este repositorio está centrado en la parte de LLMs y evaluación del proyecto de
tesis. El baseline principal consume fixtures de evaluación autocontenidos, y
también incluye una integración exploratoria para descargar el último `10-K` de
una compañía desde la SEC y extraer secciones mediante `edgar-crawler`.

## Objetivo de Investigación

Los informes financieros declaran riesgos explícitos, pero también pueden
contener señales implícitas relevantes para inversores, auditores, consultores y
equipos de riesgo. El objetivo de la tesis es construir un flujo asistido por
LLMs que compare filings a lo largo del tiempo y detecte señales de riesgo
oculto como:

- Cambios de tono o urgencia entre filings consecutivos.
- Riesgos que aparecen, desaparecen o se vuelven menos específicos.
- Contradicciones entre `Risk Factors` y `MD&A`.
- Riesgos operativos, regulatorios, de ciberseguridad, mercado o clientes que
  estén implícitos en la discusión de management pero no claramente declarados.
- Cambios en el lenguaje de mitigación, confianza, incertidumbre o
  responsabilidad.

Cada hallazgo del modelo debe ser auditable: compañía, año, sección del filing y
texto de evidencia deben estar disponibles para revisión manual.

## Alcance Actual

El primer baseline es deliberadamente estrecho:

- Compañía: Guidewire Software, Inc. (`GWRE`)
- Filings: los últimos cinco informes anuales incluidos en el fixture
- Sección: `Item 1A. Risk Factors`
- Tarea: pedir al LLM que liste los encabezados explícitos de factores de riesgo
  declarados por la compañía

Esto todavía no es la tarea de riesgos ocultos. Es una prueba de cordura: antes
de pedir al modelo inferencias más sutiles, comprobamos que puede recuperar de
forma fiable los riesgos que ya están listados en el filing.

## Fixture de Evaluación

`eval.json` es autocontenido. Cada caso incluye:

- `company`, `ticker`, `cik`, `year` y metadata del filing
- `risk_factor_used`: metadata de la sección y recuento de palabras
- `input.text`: el texto completo de `Item 1A. Risk Factors` usado en el prompt
- `expected_result_by_llm`: la lista ordenada esperada de encabezados de riesgo
  declarados

El runner de evaluación no necesita archivos SEC locales ni textos extraídos en
otros ficheros. El futuro scraping o extracción debería producir el mismo formato
de fixture autocontenido para que la parte LLM sea reproducible.

## Entorno

Copia el archivo de ejemplo, edita los valores locales y no subas `.env` al repo.

```bash
cp .env.example .env
```

Puedes crear o gestionar las API keys de DeepSeek desde la plataforma de
DeepSeek:

```text
https://platform.deepseek.com/usage
```

El cliente de DeepSeek carga `.env` cuando el notebook crea el cliente. Las
variables obligatorias para ejecutar las evals son `DEEPSEEK_API_KEY` y
`DEEPSEEK_MODEL`. Mantén las claves fuera de notebooks, logs y archivos
commiteados.

La SEC pide un `User-Agent` descriptivo para acceder a EDGAR. Usa
`SEC_USER_AGENT` con nombre y email reales cuando ejecutes notebooks que
descargan filings en vivo.

## Instalación

Para instalar el entorno completo con las versiones fijadas en `uv.lock`, usa
Python 3.10 o superior y [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked --all-extras --group dev
```

El comando crea `.venv` con las dependencias de extracción, notebooks, pruebas
y generación de PDF. Ejecuta las pruebas con `uv run --locked --all-extras --group dev pytest -q`.
Las versiones pueden variar entre plataformas o versiones de Python según los
marcadores del lockfile. Tras cambiar dependencias, actualiza `uv.lock` con `uv lock`.

Para una instalación mínima con pip también puedes usar:

```bash
python3 -m pip install -e .
```

Para usar el notebook con tablas y gráficos:

```bash
python3 -m pip install -e ".[notebook]"
```

Para usar la integración de descarga/extracción SEC con `edgar-crawler`:

```bash
python3 -m pip install -e ".[data-extraction]"
```

Para ejecutar notebooks que combinan extracción y LLM, instala ambos extras:

```bash
python3 -m pip install -e ".[notebook,data-extraction]"
```

Ejecuta la suite de tests:

```bash
python3 -m pytest -q
```

## Descargar el Histórico de 10-K de las Siete Magníficas

Para reunir primero el corpus documental de las siete magníficas, usa
`notebooks/mag7_10k_corpus.ipynb`. Descarga todos los `10-K` y `10-K405`
enumerados en los índices recientes e históricos de EDGAR, incluyendo el
emisor histórico Google. Requiere los extras `notebook,data-extraction` y un
`SEC_USER_AGENT` real en `.env`. Guarda originales, texto de lectura e
inventarios JSON/CSV con estados y rutas relativas en `data/mag7_10k/`.
Las descargas se pueden reanudar. No incluye enmiendas, llamadas a LLMs,
noticias ni selección del último año; esa exploración se hará en otro notebook.

### Validar localmente una transición anual de riesgos

El comando siguiente reutiliza dos HTML ya descargados, extrae y segmenta sus
secciones `Item 1A`, construye el emparejamiento anual y escribe un JSON auditable.
No accede a la red. La fecha de presentación se proporciona explícitamente porque
no está garantizada dentro del documento inline XBRL:

```bash
python3 scripts/validate_annual_risk_transition.py \
  --company-key JPM --ticker JPM \
  --prior-html data/edgar_crawler_live/RAW_FILINGS/10-K/19617_10K_2023_000001961724000225.htm \
  --prior-filing-date 2024-02-16 \
  --current-html data/edgar_crawler_live/RAW_FILINGS/10-K/19617_10K_2024_000001961725000270.htm \
  --current-filing-date 2025-02-14 \
  --output output/annual_risk_transitions/jpm_2023_2024.json
```

El accession, CIK, compañía y fecha de cierre se infieren de los HTML y sus nombres
de caché. Se pueden sobrescribir las fechas de cierre y los accession mediante
`--prior-report-date`, `--current-report-date`, `--prior-accession-number` y
`--current-accession-number`.

Las siete categorías de cambio (`unchanged`, `editorial`, `incremental`,
`substantive`, `added`, `removed` y `unclear`), sus reglas y limitaciones están
documentadas en
[`reports/annual_risk_transition_change_taxonomy.md`](reports/annual_risk_transition_change_taxonomy.md).

### Generar el piloto de anotación de transiciones

El piloto común utiliza únicamente las empresas del split `train` definido en
`config/eodhd_dataset_split.json`: AAPL, MSFT, GOOGL y NVDA. Descarga o reutiliza
los dos `10-K` más recientes de cada empresa, construye las transiciones y selecciona
24 filas diversas sin mostrar la categoría automática a los anotadores:

```bash
python3 scripts/build_annual_risk_transition_pilot.py \
  --annotators Javi Hugo Higinio \
  --sample-size 24
```

Requiere un `SEC_USER_AGENT` real en `.env` la primera vez. Las ejecuciones
posteriores reutilizan los documentos de `data/mag7_10k_pilot/`. Los CSV y su
manifiesto se escriben en `risk-transition-calibration/`; las transiciones fuente,
en `output/annual_risk_transitions/mag7_pilot/`. El comando se niega a sobrescribir
una copia que ya contenga anotaciones.

La guía operativa está en
[`reports/annual_risk_transition_annotation_guide.md`](reports/annual_risk_transition_annotation_guide.md)
y su versión PDF se genera con:

```bash
python3 scripts/generate_annual_risk_transition_annotation_guide_pdf.py
```

Durante el piloto, AMZN (`validation`) y META/TSLA (`test`) permanecen cerrados para
que los cambios en la guía o en los umbrales no contaminen la evaluación posterior.

## Descargar Noticias FNSPID y Medir Cobertura de las Mag7

Usa `notebooks/mag7_fnspid_news.ipynb` después del notebook de 10-K. Requiere
`data/mag7_10k/manifest.json` y los extras `notebook`; no necesita claves de API.
Descarga los dos CSV originales de FNSPID (aproximadamente 29 GB), con revisión
fijada, caché reanudable y comprobación SHA-256. Filtra por bloques los símbolos
de las Mag7, incluidos `FB/META` y `GOOG/GOOGL`, y deduplica en SQLite.

Guarda artículos, procedencia, tablas empresa/año, huecos, diagnóstico y un mapa
de cobertura bajo `data/mag7_fnspid/`. Las ventanas se derivan del manifiesto SEC:
años naturales completos desde el primer cierre/presentación hasta la última
presentación. Distingue los años fuera del periodo FNSPID declarado (1999–2023)
de los años sin noticias recuperadas. Un artículo no vacío no garantiza texto
completo; se pierden noticias sin ticker y no se infiere ausencia de eventos.
El notebook incluye las fuentes, la licencia académica/no comercial y las reglas
de deduplicación. La descarga se reutiliza; el filtrado se repite si se interrumpe.

## Piloto Complementario de Noticias EODHD

El piloto acotado de EODHD está documentado en
[`src/news/README.md`](src/news/README.md). Incluye un adaptador desacoplado,
consultas reanudables, normalización, control de calidad del texto, deduplicación,
filtro auditable de tres familias y propuestas de episodios. Las noticias permanecen
separadas de las evals documentales. Los cuerpos y respuestas se conservan solo en
rutas locales ignoradas por Git; el histórico completo requiere autorización expresa.

## Anotar las 40 Noticias de Calibración

La app y sus archivos están en [`news-calibration/`](news-calibration/README.md).
Coloca el CSV original en `news-calibration/samples/` y ejecuta:

```bash
python3 news-calibration/server.py
```

Abre `http://127.0.0.1:8765/`, selecciona tu nombre y anota. Cada guardado actualiza
`news-calibration/annotations/calibration_sample_40_<nombre>.csv`. La misma aplicación
ofrece la vista de transiciones en `http://127.0.0.1:8765/transitions`; esta utiliza
directamente los CSV de `risk-transition-calibration/`.

## Ejecutar el Baseline con DeepSeek

Usa el notebook:

```text
notebooks/deepseek_risk_factor_eval.ipynb
```

Los outputs se escriben en:

```text
eval_runs/<run_id>/
```

Cada ejecución incluye `summary.json` y un archivo JSON por cada caso evaluado.
Los umbrales por defecto son:

- Recall: `0.98`
- Precision: `0.95`
- Similitud mínima del título: `0.88`

El notebook ejecuta todos los casos de `eval.json` por defecto y añade
comprobaciones previas, tablas de métricas, gráficos y análisis de errores.

## Ejecutar la Eval Anual Genérica de Riesgos Implícitos

La segunda eval analiza un solo año por caso. Cada caso contiene únicamente
`Item 1A. Risk Factors` de un `10-K` para una compañía y pide al LLM que
identifique riesgos implícitos o infraenfatizados con citas exactas del mismo
texto anual.

El flujo es agnóstico de compañía y sector: el modelo debe elegir un
`risk_domain` genérico y generar su propio `sector_specific_topic` a partir de
la evidencia del filing. Así podemos usar el mismo prompt y scorer para
software, bancos, aseguradoras u otros sectores sin crear una taxonomía manual
por compañía.

Usa el notebook:

```text
notebooks/deepseek_hidden_risk_annual_eval.ipynb
```

El fixture autocontenido está en:

```text
hidden_risk_annual.discovery.json
```

Los outputs se escriben en:

```text
eval_runs/hidden_risk_annual_discovery/<run_id>/
```

Esta eval no pasa al modelo el filing anterior ni años futuros. La comparación
año a año se hace después, agregando las salidas estructuradas por año. Si un
caso no incluye `expected_hidden_risks`, el runner usa discovery mode y puntúa
soporte de evidencia y claims no soportados. Si más adelante añadimos
`expected_hidden_risks` revisados manualmente a un caso concreto, el mismo runner
cambia a benchmark mode para ese caso.

## Ejecutar un 10-K Vivo con edgar-crawler

El notebook de integración descarga el último `10-K` disponible para JPMorgan
Chase & Co. (`JPM`), guarda una copia cacheada en el layout esperado por
`edgar-crawler`, extrae `Item 1A. Risk Factors` con `ExtractItems` y después
ejecuta el mismo prompt del baseline:

```text
notebooks/jpmorgan_latest_10k_risk_factor_prompt.ipynb
```

La API de alto nivel está en:

```python
from src.data_extraction import (
    fetch_company_10k_risk_factors,
    fetch_latest_10k_risk_factors,
)

# Caso puntual: último 10-K de JPM.
risk_section = fetch_latest_10k_risk_factors("JPM")

# Más general: últimos dos 10-K de una compañía.
sections = fetch_company_10k_risk_factors("JPM", limit=2)

# Años concretos por periodo de reporte.
sections = fetch_company_10k_risk_factors("JPM", report_years={2024, 2025})
```

Internamente, el flujo es:

1. Resolver ticker/CIK mediante la SEC.
2. Listar filings por `form`, `limit` y/o años de reporte.
3. Descargar el documento principal del filing.
4. Guardarlo bajo `data/edgar_crawler_live/RAW_FILINGS/<form>/`.
5. Construir la fila de metadata que espera `edgar-crawler`.
6. Ejecutar `edgar-crawler` `ExtractItems`.
7. Pasar `item_1A` al prompt de evaluación existente.

Los datos descargados y outputs de ejecución quedan ignorados por Git:

```text
data/
eval_runs/
```

## Cómo se Puntúa la Evaluación

En este baseline, esperamos que el modelo recupere los encabezados explícitos de
factores de riesgo ya declarados por la compañía. La respuesta esperada está
guardada en cada caso bajo:

```text
expected_result_by_llm.risk_factors[].title
```

La salida del modelo se parsea desde:

```text
risk_factors[].title
```

El scorer normaliza los títulos antes de compararlos: minúsculas, comillas,
reemplazo de `&` por `and`, eliminación de puntuación y colapso de espacios
repetidos. Después compara cada título esperado contra el mejor título predicho
que aún no se haya usado. Un match se acepta cuando la similitud es al menos el
umbral de similitud de título, actualmente `0.88`.

Para cada caso:

- `expected_count`: número de encabezados esperados en `eval.json`.
- `predicted_count`: número de encabezados devueltos por el modelo.
- `matched_count`: encabezados esperados emparejados correctamente con
  encabezados del modelo.
- `recall = matched_count / expected_count`.
- `precision = matched_count / predicted_count`.
- `missing`: encabezados esperados que el modelo no recuperó.
- `unexpected`: encabezados del modelo que no emparejan con la lista esperada.

Un caso pasa únicamente cuando se cumplen ambas condiciones:

- `recall >= 0.98`
- `precision >= 0.95`

La ejecución completa pasa solo si pasan todos los casos seleccionados. Esto
evita recompensar al modelo por producir muchos riesgos plausibles: debe
recuperar los encabezados declarados por la compañía sin omitir elementos
esperados ni añadir demasiados encabezados no soportados.

## Contrato con la Pipeline de Datos

La pipeline separada de scraping y extracción SEC debería entregar a este repo
un fixture JSON con la misma forma que `eval.json`. La forma mínima útil de un
caso es:

```json
{
  "id": "gwre-2025-10k-item-1a-risk-factor-listing",
  "company": "Guidewire Software, Inc.",
  "ticker": "GWRE",
  "cik": "0001528396",
  "year": 2025,
  "filing": {
    "form": "10-K",
    "filing_date": "2025-09-15",
    "accession_number": "0001528396-25-000221"
  },
  "risk_factor_used": {
    "section": "Item 1A. Risk Factors",
    "source": "embedded_eval_json",
    "word_count": 20000
  },
  "input": {
    "section": "Item 1A. Risk Factors",
    "text": "Full section text..."
  },
  "expected_result_by_llm": {
    "risk_factor_count": 1,
    "risk_factors": [
      {
        "order": 1,
        "category": "Risks Related to our Business",
        "title": "Example disclosed risk heading."
      }
    ]
  }
}
```

Para las siguientes evaluaciones de riesgos ocultos, este fixture puede crecer e
incluir pares de años y múltiples secciones, especialmente `Risk Factors` junto
con `MD&A`.

## Flujo LLM Previsto

La pipeline prevista para riesgos ocultos es:

1. Recibir secciones extraídas desde la pipeline externa de datos.
2. Construir pares de años consecutivos, por ejemplo `2024 -> 2025`.
3. Pedir al LLM que compare las dos secciones y devuelva JSON estructurado.
4. Exigir spans de evidencia citados para cada hipótesis de riesgo oculto.
5. Guardar la salida del modelo junto al caso de evaluación.
6. Validar manualmente una muestra.

El prompt de comparación debería pedir al modelo que identifique:

- Riesgos nuevos introducidos este año.
- Riesgos eliminados o suavizados respecto al año anterior.
- Cambios de tono en severidad, urgencia, especificidad, incertidumbre o
  confianza.
- Contradicciones entre filings previos y actuales.
- Riesgos implícitos en `MD&A` que no estén claramente reflejados en
  `Risk Factors`.
- Cambios en lenguaje de mitigación o accountability.

El modelo debe poder devolver que no hay hallazgos cuando la evidencia sea
débil. El valor de la tesis viene de un análisis disciplinado y auditable, no de
forzar que cada par de años produzca un resultado dramático.

## Plan de Validación

Crea un pequeño conjunto etiquetado manualmente antes de escalar:

- Seleccionar varios pares de años de Guidewire.
- Muestrear hallazgos del modelo en distintos tipos de señal.
- Etiquetar manualmente si cada hallazgo está soportado por el texto citado.
- Medir falsos positivos, claims no soportados y cambios obvios omitidos.
- Revisar prompts y schemas de salida antes de añadir más compañías.

Métricas útiles de validación:

- Tasa de soporte por evidencia.
- Tasa de claims no soportados.
- Tasa de hallazgos duplicados.
- Puntuación de utilidad humana.
- Acuerdo entre etiquetas manuales y categorías del LLM.

## Estructura del Proyecto

```text
.
|-- AGENTS.md                 # Instrucciones para agentes
|-- README.md
|-- pyproject.toml            # Dependencias y configuración de pruebas
|-- uv.lock                   # Resolución de dependencias
|-- eval.json                 # Evaluación de riesgos explícitos
|-- hidden_risk_annual.discovery.json
|-- config/                   # Configuraciones de adquisición y noticias
|-- latex/                    # Fuentes y figuras de la memoria del TFM
|-- news-calibration/         # Aplicación, muestra y anotaciones
|-- notebooks/                # Exploración y evaluaciones
|-- output/pdf/               # Documentos PDF del proyecto
|-- papers/                   # Referencias de investigación
|-- reports/                  # Informes y guías
|-- scripts/                  # Generadores de documentos
`-- src/
    |-- data_extraction/      # Descarga y extracción de filings SEC
    |-- evals/                # Evaluaciones
    |-- features/             # Variables derivadas
    |-- llm/                  # Cliente LLM
    |-- news/                 # Pipeline y revisión de noticias
    |-- prompts/              # Prompts de evaluación
    |-- tests/                # Pruebas del proyecto
    `-- text_analysis/        # Análisis del texto
```

La aplicación de anotación se documenta en [news-calibration/README.md](news-calibration/README.md) y el pipeline de noticias en [src/news/README.md](src/news/README.md).

## Próximos Hitos

- Probar el fixture discovery con un banco u otra compañía sin cambiar el
  prompt ni el scorer.
- Revisar manualmente algunos hallazgos discovery y convertirlos en
  `expected_hidden_risks` sólo cuando queramos un benchmark gold.
- Añadir `MD&A` cuando queramos evaluar contradicciones o riesgos implícitos
  fuera de `Risk Factors`.
- Ampliar el fixture genérico con más compañías y sectores.
