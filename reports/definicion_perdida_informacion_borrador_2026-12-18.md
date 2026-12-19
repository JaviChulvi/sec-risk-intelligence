# Definición de pérdida de información entre 10-K consecutivos

**Borrador v0 para discusión del equipo · 18 de diciembre de 2026 · Actualizado el 19 de diciembre (puntos A-D cerrados) · No congelado**

## 1. Propósito

Esta definición fija qué anotamos como **pérdida de información** entre el `Item 1A` de un 10-K (año *t-1*) y el del año siguiente (año *t*). Debe cerrarse **antes** de anotar el dataset ampliado y servirá, sin cambios, como guía para los anotadores y como instrucción para el LLM de preanotación.

La etiqueta es **documental**: se decide solo con el texto de los dos 10-K. No juzga si la pérdida está justificada, si la empresa oculta algo ni si el riesgo sigue existiendo en la realidad. Las noticias y cualquier conocimiento externo quedan fuera.

## 2. Definición

> **Definición** Hay pérdida de información cuando un **elemento informativo** sobre un riesgo, presente en el `Item 1A` del año *t-1*, no puede recuperarse en el ámbito de búsqueda del año *t*, ni literalmente, ni parafraseado, ni de forma igual o más específica.

La unidad de anotación es **cada factor de riesgo del año t-1**. La pregunta es siempre la misma: ¿conserva el 10-K del año *t* la información de este factor? Los factores nuevos del año *t* no se anotan para esta etiqueta, porque una adición no puede ser pérdida.

**Ámbito de búsqueda en *t*:** todo el `Item 1A` (no solo el factor emparejado) y, para ejercicios 2023 y posteriores, el `Item 1C` de ciberseguridad. El resto del 10-K (MD&A, notas, `Legal Proceedings`) queda fuera. **Decidido por el equipo el 19 de diciembre de 2026** (punto A de la sección 8).

## 3. Elementos informativos

Un elemento informativo es un dato que un lector puede usar para valorar el riesgo. Son elementos informativos:

| Tipo | Qué es | Ejemplo de redacción |
|---|---|---|
| Riesgo | La existencia misma del riesgo descrito | "The trading price of our stock may continue to be volatile" |
| Exposición | Entidades, geografías, productos, clientes, proveedores o socios concretos | "Taiwan and China, which comprise a significant portion of our revenue" |
| Cuantificación | Cifras, porcentajes, importes, plazos, número de empleados | "approximately 4,700 employees" |
| Hecho ocurrido | Algo que la empresa dice que ya ha sucedido | "We have experienced ... incidents" |
| Canal causal | Por qué o cómo se produciría el daño | "in response to ... our share repurchase or dividend programs" |
| Consecuencia | Qué daño concreto podría producirse | "suspension or revocation of business licenses" |
| Mitigación | Medidas que la empresa dice tener o no tener | "business continuity and disaster recovery planning" |

**No son elementos informativos:** conectores y fórmulas ("For example,", "among others"), reordenaciones, sinónimos sin cambio de alcance ("impact" por "affect"), repeticiones de algo que sigue dicho en otra frase, calificativos sin contenido de riesgo ("diverse", "sustainable"; punto B, salvo que delimiten la exposición) y fórmulas legales genéricas ("could harm our business, financial condition and results of operations").

## 4. Etiquetas

| Campo | Valores | Uso |
|---|---|---|
| `loss_label` | `none`, `partial`, `total` | `total`: desaparece el riesgo entero. `partial`: el riesgo sigue, pero se pierde al menos un elemento informativo. `none`: todo se conserva. |
| `loss_types` | uno o varios: `exposure`, `quantification`, `occurred_fact`, `causal_channel`, `consequence`, `mitigation`, `generalization` | Solo si `loss_label` no es `none`. `generalization`: lo concreto se sustituye por una fórmula genérica. |
| `not_loss_reason` | `relocated`, `split`, `merged_intact`, `rewritten`, `more_specific`, `temporal_update`, `regulatory_restructure` | Solo si `loss_label = none` y hubo cambios en el texto. |
| `evidence_prior` | cita literal de *t-1* | Obligatoria si hay pérdida: el elemento perdido. |
| `evidence_current` | cita literal de *t* o "no encontrado en 1A/1C" | Obligatoria siempre que haya cambios. |
| `confidence` | `low`, `medium`, `high` | Como en la guía v2. |

## 5. Procedimiento de decisión

1. Leer el factor completo de *t-1* y listar sus elementos informativos (tabla de la sección 3).
2. Para cada elemento, buscarlo primero en el factor emparejado de *t* y, si no aparece, en el resto del `Item 1A` y en el `Item 1C`. Buscar por concepto, no solo por palabras exactas.
3. Si el elemento aparece igual, parafraseado o más específico: se conserva.
4. Si aparece en forma más genérica (por ejemplo, una geografía concreta pasa a "certain regions"): es pérdida de tipo `generalization`.
5. Si no aparece: es pérdida del tipo correspondiente.
6. Si se pierden todos los elementos, incluido el propio riesgo: `total`. Si se pierde al menos uno, pero el riesgo sigue: `partial`. Si no se pierde ninguno: `none`, con `not_loss_reason`.
7. Ante la duda entre conservado y perdido tras buscar en todo el ámbito: marcar la pérdida con `confidence = low` y explicarlo. No dejar la duda sin registrar.

## 6. Lo que no es pérdida

- **Reubicación (`relocated`):** el contenido pasa a otro factor del `Item 1A`.
- **División (`split`):** un factor se divide en varios y entre todos conservan sus elementos.
- **Fusión sin pérdida (`merged_intact`):** el factor se integra en otro y conserva sus elementos. Si al fusionarse pierde alguno, es `partial`.
- **Actualización temporal (`temporal_update`):** lo que era futuro pasa a vigente u ocurrido ("will take effect" pasa a "have already taken effect"). La información se actualiza, no se pierde.
- **Reestructuración regulatoria (`regulatory_restructure`):** movimientos causados por la reforma de la SEC de 2020 (resumen de riesgos, bloque *General Risk Factors*) o por el `Item 1C` desde 2023, siempre que el contenido siga en el ámbito de búsqueda.

**Sí es pérdida, aunque parezca razonable:** que un riesgo deje de mencionarse porque ya no aplica (por ejemplo, COVID). La etiqueta es documental y no valora justificaciones. Si el propio 10-K del año *t* dice explícitamente que el riesgo ha terminado, se indica en `notes`, pero la etiqueta no cambia.

## 7. Casos del piloto como ejemplos

Estos casos salen del piloto de 24 transiciones (`train`). Su etiqueta aquí es provisional y sirve para discutir la definición; no son etiquetas definitivas.

| Ítem | Qué cambia | Etiqueta propuesta |
|---|---|---|
| `#13`/`#15` y `#3` MSFT | El factor de infraestructura de 2025 se divide en dos en 2026; las frases sobre terrenos, energía y GPU siguen en el nuevo factor | `none` / `split` |
| `#23` MSFT | Desaparece la mención a OpenAI como socio estratégico en el factor de IA, pero sigue en otro factor del `Item 1A` (adquisiciones y alianzas) | `none` / `relocated` |
| `#18` AAPL | La frase sobre continuidad de negocio se reescribe ("vendors" pasa a "suppliers") y se conserva | `none` / `rewritten` |
| `#10` GOOGL | Obligaciones de la EU AI Act pasan de futuras a vigentes | `none` / `temporal_update` para ese cambio; el resto de frases eliminadas del factor está pendiente de revisar |
| `#4` NVDA | Desaparece "Taiwan and China, which comprise a significant portion of our revenue"; en 2026 solo quedan tensiones geopolíticas en esas regiones, sin el peso en ingresos | candidato `partial` / `exposure` (pendiente de confirmar que no está en otro factor con otra redacción) |
| `#17` GOOGL | Desaparece el factor general de volatilidad bursátil; en 2025 solo queda una mención dentro del factor de recompras y dividendos | candidato `partial` o `total` / `causal_channel` (según qué causas sobrevivan) |
| `#22` NVDA | Se elimina "and diverse" al describir la plantilla buscada | `none` / `rewritten` (punto B) |

>! **Limitación** El piloto se diseñó para tipos de cambio, no para pérdidas: casi todos sus cambios son adiciones y solo hay 2-3 candidatos reales de pérdida. No basta para afinar esta definición (ver sección 9).

## 8. Puntos abiertos para decidir en grupo

**A. Ámbito de búsqueda. Cerrado (19/12/2026): `Item 1A` + `Item 1C`.** No se busca en el resto del 10-K: sería inviable anotar a mano y el TFM trata la divulgación de riesgos. Consecuencia que debe figurar en las limitaciones: un riesgo materializado que pasa a `Legal Proceedings`, o contenido trasladado al MD&A, cuenta como pérdida en `1A`.

**B. Calificativos sin contenido de riesgo. Cerrado (19/12/2026): no es pérdida.** Quitar calificativos como "diverse" o "sustainable" no se anota como pérdida, para que la etiqueta no mida cambios de estilo corporativo. Si la eliminación parece relevante, se comenta en `notes`. **Excepción:** si el calificativo delimita la exposición (por ejemplo, "renewable" en "renewable energy suppliers", que dice de qué proveedores se depende), se evalúa como elemento de exposición: si desaparece, es pérdida `partial` de tipo `exposure` o `generalization`.

**C. Atenuación de la modalidad. Cerrado (19/12/2026): no es pérdida.** Pasar de "will" a "may" (u otra atenuación de certeza) sin perder ningún hecho no se anota como pérdida; se comenta en `notes`. **No confundir con la pérdida de un hecho ocurrido:** pasar de "we have experienced" a "we may experience" sí es pérdida (`occurred_fact`), porque desaparece un elemento informativo de la sección 3, no solo la modalidad.

**D. Materialidad. Cerrado (19/12/2026): no hay escala de importancia.** La etiqueta se queda en `none`, `partial` y `total` con sus tipos. La lista cerrada de tipos de elemento ya actúa como umbral y una escala subjetiva bajaría el acuerdo entre anotadores, como pasó con `incremental` y `substantive`.

## 9. Cómo cerrar la definición

1. Puntos A-D de la sección 8 cerrados el 19/12/2026.
2. Construir un **conjunto de desarrollo de 20-30 factores de `train`** con más probabilidad de pérdida: factores `removed`, factores con contracción del cuerpo superior al 20 % y factores en los que desaparecen cifras o entidades nombradas. Añadir unos 10 factores sin cambios aparentes como control.
3. Anotarlo los tres por separado con este borrador, medir el acuerdo en `loss_label` y discutir los desacuerdos.
4. Ajustar la redacción **una sola vez**, congelar como v1 (fecha y commit) y excluir esos factores de la evaluación.
5. A partir de ahí, no tocar la definición. Si aparece un caso no previsto, se registra en `notes` y se trata en las limitaciones, no cambiando la regla.
