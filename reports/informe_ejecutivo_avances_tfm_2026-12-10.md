# Riesgos en las siete magníficas

**TFM · Informe ejecutivo de avances · 10 de diciembre de 2026**

## Estado general

La propuesta inicial se ha convertido en dos pilotos de anotación auditables: uno compara factores de riesgo de 10-K consecutivos y otro identifica noticias sobre riesgos empresariales. **Todavía no se ha medido si el sistema detecta pérdidas de información relevantes entre informes anuales** ni si esas alertas se relacionan con acontecimientos posteriores.

## Avances realizados

**Comparación de 10-K.** Se ha implementado la extracción, segmentación y correspondencia de factores de *Item 1A* entre dos ejercicios, con una taxonomía de siete tipos de cambio documental. El piloto de 24 transiciones usa Apple, Microsoft, Alphabet y NVIDIA, reservadas para entrenamiento. La revisión manual detectó errores de segmentación en varios formatos de 10-K; se corrigieron y se creó una muestra v2 trazable. Nos encontramos actualmente en fase de anotación de dicha muestra.

**Noticias y calibración.** Se eligió EODHD como fuente principal de noticias, tras realizar una comparativa con otras fuentes gratuitas como FNSPID, de Hugging Face. Anotamos de forma independiente las mismas 40 noticias. Coincidimos en la decisión de relevancia en 31/40 casos (77,5 %), 3 de los cuáles llegamos a consenso rápidamente por fallos individuales al anotar, y para los otros 6 acordamos una serie de criterios a tener en cuenta a partir de ahora, y que aparecen al final de risk_news_annotation_guide.pdf. 

**Ajuste de alcance.** La concentración de clientes sigue siendo un riesgo válido en el análisis de 10-K, pero se ha excluido provisionalmente del dataset principal de noticias por falta de episodios de referencia elegibles. La anotación de noticias se centra ahora en ciberseguridad y proveedores críticos. Este cambio acota el contraste posterior; no modifica la pregunta central sobre pérdida de información documental.

## Próximos hitos

1. Aplicar la misma metodología que la realizada en la anotación de las noticias para las 24 transiciones de los 10-Ks.
2. Congelar guías y etiquetas, y evaluar el emparejamiento y la clasificación documental en las empresas reservadas para validación y prueba, ya con muestras más grandes que las usadas para calibrar las reglas de anotación.
3. Definir los casos de pérdida de información con evidencia en ambos 10-K; después comparar reglas, ML, LLM y LLM+ML. Las noticias posteriores se usarán como contraste exploratorio, sin construir con ellas la etiqueta documental.

**Anexos:** `risk_news_annotation_guide.pdf` y `annual_risk_transition_annotation_guide.pdf`.
