# Resumen de cambios: giro hacia la pérdida de información

**Para el equipo · 19 de diciembre de 2026 · Cambios aún sin commit**

A raíz del feedback del tutor sobre el informe de avances, se han preparado tres piezas: una propuesta de replanteamiento, un borrador de la definición de pérdida de información y un conjunto de desarrollo para afinarla. Nada de esto es definitivo: las decisiones marcadas como pendientes requieren acuerdo del grupo.

## 1. Propuesta de replanteamiento

Documento: `reports/replanteamiento_feedback_tutor_2026-12-18.md` (PDF en `output/pdf/`).

- **Etiqueta principal:** pasar del tipo de cambio (siete categorías, acuerdo Higinio-Javi del 52,6 %) a **pérdida de información**, definida y congelada antes de anotar más.
- **Definición primero (Fase 0):** afinarla con pocos ejemplos de `train` y congelarla antes de crear el dataset, como pide el tutor.
- **Dataset ampliado:** 30-40 empresas de 4-5 sectores, solo ejercicios 2019 en adelante, para no disparar el coste de adaptar el segmentador. Implica reabrir el split por empresa (decidido el 19/12/2026; diseño pendiente).
- **Preanotación con LLM:** anotación a ciegas (la etiqueta humana se guarda antes de ver la del LLM), muestra aleatoria de los descartes para estimar lo que se le escapa y separar el LLM que filtra del que se evalúa.
- **Noticias:** se congelan y pasan a anexo o trabajo futuro (decidido el 19/12/2026).
- Incluye la tabla de fases (0 a 3) y la lista de lo que dejaríamos de hacer.

## 2. Borrador de la definición de pérdida de información

Documento: `reports/definicion_perdida_informacion_borrador_2026-12-18.md` (PDF en `output/pdf/`).

- **Unidad:** cada factor del 10-K del año *t-1*. Pregunta: ¿conserva el 10-K del año *t* su información?
- **Pérdida:** un elemento informativo de *t-1* no aparece en el `Item 1A` de *t* (ni en el `Item 1C` desde 2023), ni literal, ni parafraseado, ni de forma más específica.
- **Elementos informativos (lista cerrada):** riesgo, exposición, cuantificación, hecho ocurrido, canal causal, consecuencia y mitigación.
- **Etiquetas:** `loss_label` (`none`, `partial`, `total`), `loss_types`, `not_loss_reason`, evidencia citada de ambos años y `confidence`.
- **No es pérdida:** reubicación, división, fusión sin pérdida, actualización temporal y reestructuración por la reforma de la SEC de 2020 o el `Item 1C`. **Sí lo es** que un riesgo deje de mencionarse porque ya no aplica: la etiqueta es documental.
- **Comprobado en el piloto:** lo eliminado en MSFT `#3` y `#23` y AAPL `#18` sigue en otro factor o reescrito (no es pérdida). La frase de NVIDIA `#4` sobre el peso de Taiwán y China en los ingresos no aparece en 2026: mejor candidato a pérdida parcial.

> **Decidido en grupo** A) ámbito de búsqueda: `Item 1A` + `Item 1C` (19/12/2026). Lo que pasa a otras secciones del 10-K cuenta como pérdida y se recoge en las limitaciones. B) quitar calificativos sin contenido de riesgo ("diverse", "sustainable") no es pérdida, salvo que delimiten la exposición ("renewable energy suppliers"), en cuyo caso se evalúan como exposición (19/12/2026). C) atenuar la modalidad ("will" a "may") sin perder ningún hecho no es pérdida; pasar de "we have experienced" a "we may experience" sigue siendo pérdida de hecho ocurrido (19/12/2026). D) no hay escala de importancia de la pérdida (19/12/2026). Además, se reabre el split por empresa (19/12/2026); mientras no se defina el nuevo, se mantiene el actual. Las noticias se aparcan y pasan a anexo (19/12/2026). AAPL, MSFT, GOOGL y NVDA siguen en `train` en el nuevo split (19/12/2026).

>! **Pendiente de decidir en grupo** Resto del diseño del nuevo split: dónde van AMZN, META, TSLA y las empresas nuevas.

## 3. Conjunto de desarrollo para afinar la definición

Carpeta: `risk-transition-calibration/information-loss-dev-v0/`.

El piloto de 24 no sirve para afinar la definición: se diseñó para tipos de cambio y casi todos sus cambios son adiciones. Se ha construido un conjunto nuevo de **30 factores de `train`**, enriquecido con los casos más probables de pérdida:

| Estrato | Seleccionados | Candidatos |
|---|---:|---:|
| Factor eliminado (sin contraparte en *t*) | 7 | 26 |
| Desaparece lenguaje de hecho ocurrido | 4 | 13 |
| El cuerpo se contrae un 20 % o más | 6 | 39 |
| Desaparecen 3 o más cifras o nombres propios | 5 | 60 |
| Control sin cambios o solo editoriales | 8 | 206 |

- **Cobertura:** AAPL 8, MSFT 8, GOOGL 7, NVDA 7; 27 transiciones distintas, ejercicios 2019-2026.
- **Exclusiones:** los 21 factores del piloto con lado anterior; el conjunto completo queda fuera de la evaluación final.
- **A ciegas:** los CSV no muestran ni el estrato ni la clasificación automática; el manifiesto solo guarda recuentos agregados.
- **Ficheros:** un CSV base, una copia por anotador (`_higinio`, `_hugo`, `_javi`), el manifiesto y `current_item_1a/`, con el `Item 1A` completo del año *t* de cada transición (y el `Item 1C` desde 2023) para buscar fuera del factor emparejado.
- **Aviso:** hay 4 factores sobre COVID; sirven para la regla de "el riesgo deja de aplicar", pero pesan algo más de lo ideal.

## 4. Cambios de código

- **Nuevo:** `src/features/information_loss_dev_set.py`. Reconstruye las transiciones desde el dry-run `b80af62d6785` y los 10-K ya en caché (sin red), aplica los estratos con semilla fija y escribe los ficheros. Se ejecuta con `uv run python -m src.features.information_loss_dev_set` (unos 45 segundos).
- **Reutilización:** hereda del muestreador del piloto los identificadores `art-...`, las columnas de factor, la escritura de CSV y la protección contra sobrescribir anotaciones.
- **Modificado:** `src/features/annual_risk_transition_calibration.py`. Las columnas de anotación pasan a ser atributos de clase para que otro esquema pueda reutilizar la protección. El piloto se comporta igual.
- **Tests:** `src/tests/test_information_loss_dev_set.py`. Toda la batería pasa (215 tests) y el lint está limpio.
- **Limitación:** la detección de cifras y nombres propios es heurística. Se filtraron referencias internas ("Form 10-Q", "Note 8", meses); la selección final no cambió.

## 5. Próximos pasos

1. Diseñar el nuevo split por empresa. Los puntos A-D de la definición, la reapertura del split y el aparcamiento de las noticias ya están decididos.
2. Anotar los tres, por separado, los 30 factores con el borrador.
3. Medir el acuerdo en `loss_label`, discutir desacuerdos, ajustar la definición una sola vez y congelarla como v1.
4. Revisar y fusionar el PR `#32`, que ya incluye la nota de sesión y las decisiones A-D en `decisions.md`.
