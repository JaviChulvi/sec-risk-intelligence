# Replanteamiento de la línea de trabajo

**Propuesta para el equipo a partir del feedback del tutor · 18 de diciembre de 2026**

El tutor recomienda tres cosas: centrar el TFM en las pérdidas de información, ampliar el dataset (más empresas y de otros sectores, con preanotación por LLM y validación manual) y definir qué es una pérdida de información antes de anotar. Este documento traduce esas recomendaciones en cinco cambios concretos sobre el plan actual.

## 1. Cambiar la etiqueta: de tipo de cambio a pérdida de información

Hoy anotamos el **tipo de cambio** entre factores (siete categorías: `unchanged`, `editorial`, `incremental`, `substantive`, `added`, `removed`, `unclear`). En el piloto de 24 transiciones, el acuerdo Higinio-Javi en esa etiqueta es del **52,6 %** (10/19), con un desplazamiento sistemático de severidad. Ampliar el dataset con esta etiqueta solo escalaría el ruido.

Propuesta: la etiqueta principal pasa a ser **pérdida de información**, definida y congelada antes de anotar más. El tipo de cambio queda, como mucho, como variable auxiliar simplificada. Esto afecta al esquema de la app de anotación, a las métricas del evaluador común y al muestreo.

## 2. Definir la pérdida de información antes de anotar (Fase 0)

Qué debe fijar la definición:

- **Unidad de anotación:** para cada factor del 10-K del año *t-1*, ¿conserva el 10-K del año *t* su información? Es anotable con evidencia de ambos documentos.
- **Tipos de pérdida:** eliminación completa; pérdida de especificidad (desaparecen cifras, entidades nombradas, plazos o cuantificaciones); generalización o dilución; fusión con pérdida.
- **Lo que no es pérdida, por escrito:**
  - Reubicación por cambios regulatorios: la modernización del Item 1A de la SEC en 2020 (resumen de riesgos, *General Risk Factors*) y el nuevo **Item 1C** de ciberseguridad desde el ejercicio 2023. Ambos provocan reducciones en el Item 1A que no son pérdidas y afectan directamente a la familia `cybersecurity`.
  - Riesgos que se materializan y pasan a describirse como hechos.
  - Riesgos que dejan de aplicar (por ejemplo, COVID).
- **No juzgar si la pérdida está justificada.** Eso exige conocimiento externo. La etiqueta mide pérdida **documental** observable en los dos 10-K.

Procedimiento:

1. Afinar la definición con las 24 transiciones del piloto y unos 20 ejemplos más de `train`.
2. Congelarla con fecha y commit, y no modificarla después.
3. Excluir de la evaluación los ítems usados para afinarla.
4. Dejar escritas de antemano las métricas y las comparaciones previstas (preregistro sencillo).

## 3. Ampliar el dataset: muchas empresas, pocos años

El segmentador necesitó cinco PRs (`#24`-`#28`) para llegar a 115/128 pares aceptados con solo 7 empresas, con arreglos específicos por empresa. Ampliar a decenas de empresas con todo su histórico consumiría el TFM en arreglos de segmentación.

Propuesta:

- **30-40 empresas del S&P 500 de 4-5 sectores**, solo **ejercicios 2019 en adelante**, cuyos HTML son más homogéneos (Inline XBRL, reforma de 2020). Resultado aproximado: 6 transiciones por empresa, unos 200-250 pares.
- **Mantener las 7 empresas actuales**, sin seguir recuperando años antiguos.
- **Los pares que no pasen el control de calidad se descartan** y se documenta el posible sesgo de selección; no se adapta el segmentador a cada formato nuevo.
- **Reabrir el split por empresa (decidido por el grupo el 19/12/2026):** hoy el test son solo META y TSLA. Proponemos estratificar por sector y valorar reservar un sector completo para test. AAPL, MSFT, GOOGL y NVDA se quedan en `train` (decidido el 19/12/2026), porque ya se han leído en el piloto y en el conjunto de desarrollo. El resto del diseño sigue pendiente.
- **Título del TFM:** "Riesgos en las siete magníficas" dejaría de describir el trabajo; conviene confirmarlo con el tutor.

## 4. Preanotación con LLM: protocolo

El LLM actúa como **filtro de candidatos**, no como etiqueta que se confirma.

1. **Generación de candidatos:** emparejador léxico más un LLM configurado para alta cobertura, con la definición congelada en el prompt. Como referencia, en el corpus actual `removed` (259) y `substantive` (482) suman unos 740 de 3.935 ítems.
2. **Anotación a ciegas (riesgo de anclaje):** la app no muestra la salida del LLM hasta que el anotador envía su etiqueta. Esa etiqueta inicial se guarda y no se puede modificar; la comparación y la adjudicación posteriores se registran aparte. **El LLM se evalúa solo contra las etiquetas previas a ver su respuesta.**
3. **Medir lo que se le escapa:** en la cola se mezcla una **muestra aleatoria de ítems descartados por el LLM**, indistinguibles de los marcados (saber que un ítem viene marcado ya condiciona). Con esa muestra se estima la cobertura del filtro mediante pesos. Si la pérdida es rara, la muestra puede no contener ningún caso: con 0 fallos en *n* ítems, la cota superior al 95 % es de unos 3/*n* (con *n* = 150, un 2 %).
4. **Circularidad:** si el mismo LLM que filtra es luego uno de los modelos evaluados, el dataset le favorece, porque los casos que omite están infrarrepresentados. Usar un modelo o prompt distinto para filtrar y para evaluar, o calcular las métricas ponderando con la muestra aleatoria.
5. **Acuerdo entre anotadores:** triple anotación solo en un ~20 % de los ítems para medir el acuerdo (alfa de Krippendorff); el resto, anotación simple. Así es viable con tres personas.

## 5. Noticias: congelar y pasar a anexo

**Decidido por el grupo el 19/12/2026.**

Con 7 empresas y 2 familias de riesgo hay muy pocos episodios para cualquier contraste estadístico entre alertas documentales y noticias posteriores, y construir esas etiquetas no es trivial. El trabajo realizado (comparativa EODHD/FNSPID, calibración de 40 noticias con 77,5 % de acuerdo, filtro léxico) se documenta como anexo o trabajo futuro y no se invierte más esfuerzo en él. Tampoco se usarán casos ilustrativos elegidos a mano, para no introducir el sesgo que el tutor señala.

## Orden propuesto

| Fase | Qué | Se reutiliza |
|---|---|---|
| 0 | Definición de pérdida de información, afinada con el piloto y congelada | piloto de 24 transiciones, guía v2 |
| 1 | Corpus ampliado (ejercicios 2019 en adelante, varios sectores) y nuevo split | segmentador, control de calidad, ingesta |
| 2 | Candidatos con reglas y LLM; cola a ciegas con negativos aleatorios | app de anotación en AWS, emparejador léxico |
| 3 | Evaluador común: reglas vs. LLM vs. híbrido en test | `src/evals/` |

## Lo que dejaríamos de hacer

- Adjudicar las siete categorías de tipo de cambio del piloto de 24 transiciones.
- Completar las anotaciones pendientes del piloto con el esquema actual, salvo para usarlas como material de la Fase 0.
- Congelar y seguir afinando el filtro de noticias.
- Adaptar el segmentador a los 10-K antiguos (encabezados en cursiva y formatos previos a 2019).
