# Track: Noticias EODHD y Calibración

Actualizado: 2026-12-13 | Últimos PRs: `#8`, `#13`, `#14`, `#15`

## Estado actual
- **Fuente elegida:** EODHD (descartado FNSPID tras comparativa de cobertura).
- **Familias de riesgo activas en noticias:** `cybersecurity` y `critical_suppliers` (concentración de clientes excluida provisionalmente por falta de episodios de referencia elegibles).
- **Calibración de 40 noticias completada** por los tres (`news-calibration/annotations/calibration_sample_40_*.csv`: 40/40 Higinio, 40/40 Hugo, 40/40 Javi):
  - Acuerdo inicial en relevancia: **31/40 (77,5 %)**.
  - 3 casos resueltos rápidamente como errores individuales; 6 casos convertidos en criterios explícitos añadidos al final de `reports/risk_news_annotation_guide.md`.
- **Estado del filtro (`config/eodhd_dataset_split.json`):** `filter_freeze: pending` (afinar y congelar en `train` antes de abrir `validation` y `test`; ventana reservada `2026-01-01` a `2026-09-30`).

## Papel en el TFM
Las noticias posteriores se usan como **contraste exploratorio** frente a las alertas de pérdida de información documental entre 10-K, **nunca** para construir la etiqueta documental del 10-K.

## Próximos pasos
1. Congelar el filtro de dos familias en `train` y actualizar `filter_freeze` en `config/eodhd_dataset_split.json`.
2. Cuando las transiciones 10-K tengan definida la etiqueta de pérdida de información, diseñar el contraste exploratorio 10-K ↔ noticias en `cybersecurity` y `critical_suppliers`.

## Archivos clave
- `config/eodhd_dataset_split.json`, `config/eodhd_reference_filter.json`
- `news-calibration/annotations/calibration_sample_40_*.csv`
- `reports/risk_news_annotation_guide.md`, `reports/eodhd_handoff_context.md`
- `src/news/` (`src/news/README.md`)
