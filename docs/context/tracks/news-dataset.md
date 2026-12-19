# Track: Noticias EODHD y Calibración

Actualizado: 2026-12-19 | Últimos PRs: `#8`, `#13`, `#14`, `#15`, `#32`

> **Frente aparcado (2026-12-19, `#32`).** El grupo decidió no seguir con las noticias: no hay episodios suficientes para un contraste fiable. Lo hecho pasa a anexo o trabajo futuro. No abrir trabajo nuevo aquí sin una decisión del grupo (ver `docs/context/decisions.md`).

## Estado actual
- **Fuente elegida:** EODHD (descartado FNSPID tras comparativa de cobertura).
- **Familias de riesgo activas en noticias:** `cybersecurity` y `critical_suppliers` (concentración de clientes excluida provisionalmente por falta de episodios de referencia elegibles).
- **Calibración de 40 noticias completada** por los tres (`news-calibration/annotations/calibration_sample_40_*.csv`: 40/40 Higinio, 40/40 Hugo, 40/40 Javi):
  - Acuerdo inicial en relevancia: **31/40 (77,5 %)**.
  - 3 casos resueltos rápidamente como errores individuales; 6 casos convertidos en criterios explícitos añadidos al final de `reports/risk_news_annotation_guide.md`.
- **Estado del filtro (`config/eodhd_dataset_split.json`):** `filter_freeze: pending` (afinar y congelar en `train` antes de abrir `validation` y `test`; ventana reservada `2026-01-01` a `2026-09-30`).

## Papel en el TFM
Anexo o trabajo futuro. Antes de aparcarse, el papel previsto era un **contraste exploratorio** frente a las alertas de pérdida de información entre 10-K, **nunca** para construir la etiqueta documental.

## Próximos pasos
- Ninguno activo. Solo resumir lo hecho para el anexo de la memoria (comparativa de fuentes, calibración de 40 noticias y filtro léxico). El filtro queda como está (`filter_freeze: pending`).

## Archivos clave
- `config/eodhd_dataset_split.json`, `config/eodhd_reference_filter.json`
- `news-calibration/annotations/calibration_sample_40_*.csv`
- `reports/risk_news_annotation_guide.md`, `reports/eodhd_handoff_context.md`
- `src/news/` (`src/news/README.md`)
