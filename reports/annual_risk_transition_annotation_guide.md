# Guía breve de anotación de cambios entre factores de riesgo 10-K

**Versión:** 1.0 · **Unidad de anotación:** transición de un factor de riesgo entre
dos 10-K consecutivos · **Piloto:** 24 filas de empresas del split `train`

## Objetivo

Decidir de forma independiente si el emparejamiento propuesto entre dos factores de
riesgo es correcto y, cuando lo sea, clasificar el cambio documental como
`unchanged`, `editorial`, `incremental`, `substantive`, `added`, `removed` o
`unclear`.

La clasificación se refiere al cambio en la **divulgación del 10-K**, no a si la
exposición económica real de la empresa aumentó o disminuyó. Tampoco evalúa todavía
si el cambio anticipa noticias posteriores.

No consultar noticias ni la categoría automática durante la anotación. Cada miembro
debe trabajar únicamente sobre su copia del CSV y no revisar las respuestas de los
demás hasta terminar todas las filas.

## Decisión por fila

1. Leer los encabezados y cuerpos anterior y actual completos.
2. Evaluar `match_correct`:

   - `yes`: ambos textos representan el mismo factor; en filas de un solo año,
     significa que se ha verificado que no existe una correspondencia razonable;
   - `no`: los textos emparejados representan riesgos distintos o el supuesto
     añadido/eliminado tiene una correspondencia omitida;
   - `unclear`: la evidencia disponible no permite decidir el emparejamiento.

3. Si `match_correct=yes`, asignar exactamente una categoría en
   `annotated_change_type`.
4. Si `match_correct=no` o `unclear`, dejar `annotated_change_type` vacío y explicar
   el problema en `notes`. Si se identifica otra correspondencia, indicar su orden o
   encabezado.
5. Completar `confidence`, `reviewer` y una justificación breve; después cambiar
   `review_status` de `pending` a `reviewed`.

## Categorías

### `unchanged`

El contenido es igual después de ignorar diferencias ordinarias de espacios,
mayúsculas, puntuación o codificación. No hay una modificación informativa.

No significa que el riesgo real de la empresa permanezca constante: solo que el
texto divulgado no cambia de forma relevante.

### `editorial`

Hay una reformulación puramente estilística sin cambio de significado: corrección
gramatical, formato, orden menor, nombre corporativo o paráfrasis prácticamente
equivalente.

No usar `editorial` si aparece o desaparece una causa, consecuencia, alcance,
geografía, cifra, hecho ocurrido, nivel de certeza o mitigación relevante.

### `incremental`

El riesgo principal sigue siendo el mismo, pero se añade, elimina o actualiza un
detalle limitado que aporta información. El cambio no altera de manera central la
naturaleza, causas o consecuencias del riesgo.

Ejemplos: añadir un canal secundario de impacto, actualizar una medida de mitigación
o precisar un ámbito sin cambiar el riesgo principal.

### `substantive`

El texto modifica de forma material la divulgación del riesgo. Puede cambiar su
naturaleza, causas, consecuencias, alcance, probabilidad expresada, severidad,
geografía, dependencia, concentración, mitigación o indicar que el riesgo ya se ha
materializado.

La longitud por sí sola no decide esta categoría. Una frase breve puede ser
sustantiva y una reescritura extensa puede conservar el significado.

### `added`

El factor aparece en el 10-K actual y no tiene una correspondencia razonable en el
anterior. Antes de confirmarlo, revisar los encabezados del año anterior para
descartar un renombrado, una división o un error de emparejamiento. La columna
`factor_index` apunta a un índice neutro de encabezados de ambos años.

### `removed`

El factor estaba en el 10-K anterior y no tiene una correspondencia razonable en el
actual. Antes de confirmarlo, comprobar que no se haya renombrado, fusionado o
trasladado dentro de otro factor, utilizando `factor_index` cuando sea necesario.

### `unclear`

El emparejamiento es correcto, pero la evidencia textual no permite distinguir con
fiabilidad entre `editorial`, `incremental` y `substantive`, o contiene señales
contradictorias. No usarlo solo para terminar más rápido: primero debe revisarse el
texto completo.

`unclear` como categoría solo se usa cuando `match_correct=yes`. Si lo dudoso es el
emparejamiento, usar `match_correct=unclear` y dejar la categoría vacía.

## Fronteras principales

### `editorial` frente a `incremental`

Preguntar: **¿el texto nuevo aporta alguna afirmación que un lector razonable no
podía extraer del texto anterior?** Si no, suele ser `editorial`. Si sí, pero el
nuevo detalle es limitado y mantiene el riesgo central, suele ser `incremental`.

### `incremental` frente a `substantive`

Preguntar: **¿el cambio podría alterar razonablemente la interpretación de la
naturaleza, causas, consecuencias o estado del riesgo?** Si sí, usar `substantive`.
Si solo precisa o amplía de forma secundaria, usar `incremental`.

### `substantive` frente a `added` o `removed`

`substantive` exige una correspondencia entre ambos años. Un renombrado profundo
sigue siendo `substantive` si representa el mismo riesgo. `added` y `removed` se
reservan para factores sin correspondencia razonable.

## Campos editables

| Campo | Valores permitidos | Regla |
|---|---|---|
| `review_status` | `pending`, `reviewed` | Marcar `reviewed` solo al completar todos los campos aplicables. |
| `match_correct` | `yes`, `no`, `unclear` | Se evalúa antes que la categoría. |
| `annotated_change_type` | Las siete categorías | Obligatoria únicamente cuando `match_correct=yes`. |
| `confidence` | `high`, `medium`, `low` | Confianza en la decisión completa de la fila. |
| `reviewer` | Nombre del miembro | Viene rellenado en cada copia. |
| `notes` | Texto breve | Citar el fragmento o diferencia decisiva; no resumir el 10-K completo. |

No editar las columnas comprendidas entre `review_order` y `current_document`.

## Protocolo del piloto

- Las 24 filas proceden únicamente de `train`: AAPL, MSFT, GOOGL y NVDA. AMZN
  (`validation`) y META/TSLA (`test`) permanecen cerrados durante la calibración.
- Los tres miembros reciben las mismas filas y el mismo orden, pero en archivos
  separados.
- La categoría automática, sus razones, señales y puntuaciones de similitud no
  aparecen en los CSV.
- No consultar noticias posteriores ni utilizar conocimiento del resultado futuro.
- Tras terminar, se mide el acuerdo por separado para `match_correct` y para
  `annotated_change_type` sobre los emparejamientos aceptados.
- Los desacuerdos se discuten por consenso. La guía se ajusta usando solo `train`.
- Después se congelan instrucciones y umbrales antes de abrir `validation`; `test`
  queda reservado para la evaluación final.

## Casos especiales

- **División:** un factor anterior se reparte en varios actuales. El matching uno a
  uno puede ser insuficiente; marcar el emparejamiento dudoso o incorrecto y explicar
  la división.
- **Fusión:** varios factores anteriores pasan a uno actual. Aplicar el mismo criterio
  y documentar los encabezados implicados.
- **Cambio de categoría:** no implica por sí solo cambio sustantivo; evaluar el texto.
- **Cifras o modalidad:** una nueva cifra o pasar de `may` a `will` puede ser
  sustantivo aunque cambien pocas palabras.
- **Experiencia previa:** indicar que la empresa ya sufrió el incidente suele ser
  sustantivo, pero debe leerse en contexto.

## Ejemplos de notas

- `editorial`: «Reordena la frase y actualiza el nombre corporativo; conserva causas
  y consecuencias.»
- `incremental`: «Añade una dependencia secundaria del proveedor, sin cambiar el
  riesgo principal ni su impacto.»
- `substantive`: «El texto actual indica que el incidente ya ocurrió y añade un
  impacto operativo concreto.»
- emparejamiento incorrecto: «Los factores tratan riesgos distintos; el factor actual
  parece corresponder al encabezado 7 del año anterior.»
