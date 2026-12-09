# Taxonomía de cambios entre factores de riesgo anuales

## Propósito y alcance

Esta taxonomía clasifica las diferencias entre factores de riesgo emparejados de
dos secciones consecutivas `Item 1A. Risk Factors`. También identifica factores
sin correspondencia como añadidos o eliminados.

Las clasificaciones automáticas tienen `review_status: candidate`. No constituyen
una etiqueta humana definitiva ni demuestran que el cambio tenga capacidad
predictiva. El texto y las señales que justifican cada decisión deben conservarse
para revisión.

## Categorías

### `unchanged`

El título, cuerpo y categoría del factor son iguales después de normalizar
mayúsculas, puntuación y espacios ordinarios. No se ha detectado ningún cambio
textual relevante.

No significa que la exposición real de la empresa no haya cambiado; únicamente
significa que la divulgación comparada permanece estable.

### `editorial`

La redacción cambia, pero no se detecta una modificación del contenido económico o
causal del riesgo. Incluye cambios de formato, puntuación, capitalización, espacios,
nombre corporativo unido o separado y reformulaciones casi idénticas con una
variación mínima de longitud.

Un cambio no se clasifica como editorial cuando aparecen señales sensibles como
lenguaje experiencial, un cambio de modalidad o nuevas cifras. Esta categoría no
requiere revisión en los casos puramente tipográficos, aunque debe auditarse sobre
una muestra.

### `incremental`

El mismo riesgo se mantiene y recibe detalles, precisión o énfasis adicionales de
alcance limitado. El emparejamiento debe tener confianza alta, la similitud del
cuerpo debe mantenerse elevada y la variación de longitud debe ser moderada.

Ejemplos posibles son añadir un canal de impacto secundario, precisar una medida de
mitigación o actualizar una explicación sin alterar la naturaleza principal del
riesgo. Requiere revisión humana porque una frase corta puede ser material.

### `substantive`

La divulgación candidata cambia de manera potencialmente significativa. La regla
automática utiliza como señales:

- aparición o eliminación de lenguaje sobre hechos ya experimentados;
- fortalecimiento o debilitamiento de modalidad, por ejemplo de `may` a `will`;
- ampliación o contracción grande del cuerpo del riesgo;
- mantenimiento del título con una reescritura profunda del cuerpo.

También pueden ser sustantivos los cambios de causas, consecuencias, geografías,
dependencias, concentraciones o mitigaciones, aunque esas dimensiones requieren
revisión humana o clasificadores posteriores. Toda clasificación sustantiva
automática es candidata y requiere revisión.

### `added`

Existe un factor en el 10-K actual para el que el algoritmo no encontró una
correspondencia aceptable en el 10-K anterior. Es un cambio estructural candidato.

Debe comprobarse que no sea el resultado de un renombrado profundo, una división de
un factor anterior o un error de segmentación.

### `removed`

Existe un factor en el 10-K anterior para el que no se encontró correspondencia en
el 10-K actual. Es una eliminación estructural candidata.

Debe comprobarse que el contenido no se haya fusionado dentro de otro factor o
trasladado a otra sección.

### `unclear`

La evidencia léxica no permite asignar con seguridad una de las categorías
anteriores. Incluye cambios de categoría sin una señal de contenido concluyente,
renombrados profundos, emparejamientos cercanos al umbral y combinaciones
contradictorias de similitud y longitud.

`unclear` no es un error: evita convertir incertidumbre del algoritmo en un falso
cambio sustantivo. Siempre requiere revisión humana.

## Orden de decisión automático

Para factores ya emparejados se aplica el siguiente orden:

1. Igualdad normalizada: `unchanged`.
2. Diferencias puramente tipográficas: `editorial`.
3. Señales de modalidad o experiencia: `substantive`.
4. Cambio de categoría sin evidencia concluyente: `unclear`.
5. Similitud muy alta y variación mínima: `editorial`.
6. Expansión, contracción o reescritura grande: `substantive`.
7. Cambio limitado con confianza alta: `incremental`.
8. Resto de casos: `unclear`.

Los factores no emparejados se clasifican como `added` o `removed`.

## Interpretación para el análisis temporal

- `unchanged` y `editorial` representan el grupo de control documental más
  conservador.
- `incremental` puede utilizarse como señal separada, sin combinarlo inicialmente
  con `substantive`.
- `substantive`, `added` y `removed` son candidatos a señales explicativas, siempre
  después de revisión.
- `unclear` debe excluirse del análisis principal o tratarse en análisis de
  sensibilidad.

Las noticias posteriores no intervienen en esta clasificación. Esta separación
evita ajustar la etiqueta documental con conocimiento del resultado futuro.

## Limitaciones

- El matching es uno-a-uno y no representa divisiones o fusiones.
- La similitud léxica no equivale a similitud semántica.
- Una modificación breve puede ser sustantiva aunque la similitud sea casi total.
- Una reescritura extensa puede conservar exactamente el mismo significado.
- Los umbrales deben calibrarse con varios pares de 10-K revisados manualmente y
  congelarse antes del análisis de noticias.
