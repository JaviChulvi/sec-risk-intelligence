# Contexto compartido del proyecto

Lee **solo** el `track` relevante para tu tarea (no cargues todos a la vez).

## Índice de frentes (`tracks/`)

| Si trabajas en… | Lee este fichero |
|---|---|
| Segmentador `Item 1A`, caché SEC, control de calidad o `dry-run` | `docs/context/tracks/segmentation-corpus.md` |
| Piloto de 24 transiciones, Guía v2 o acuerdo entre anotadores | `docs/context/tracks/annotation-pilot.md` |
| App AWS (`cloud/`), S3, `admin.py`, lotes o cola de anotación | `docs/context/tracks/cloud-pipeline.md` |
| Línea base, modelos ML/LLM/híbridos o evaluador (`src/evals/`) | `docs/context/tracks/modeling-evals.md` |
| Noticias EODHD, filtros léxicos o calibración de 40 noticias (**aparcado**, solo anexo) | `docs/context/tracks/news-dataset.md` |
| Decisiones ya cerradas por el equipo (no reabrir sin motivo) | `docs/context/decisions.md` |

## Notas de sesión (`sessions/`)

- Para dejar contexto al cambiar de sesión, agente o compañero, crea un fichero propio: `docs/context/sessions/YYYY-MM-DD-<nombre>-<tema>.md` (ver `docs/context/sessions/README.md`).
- Al cerrar un hito o PR que cambie el estado de un frente, actualiza su `track` (mantener <60 líneas) y borra la nota de sesión obsoleta en el mismo PR.
