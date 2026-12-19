# Anotación de noticias

Desde la raíz del repositorio (Python 3.10 o posterior, sin dependencias adicionales):

```sh
python3 news-calibration/server.py
```

Abre `http://127.0.0.1:8765/` para noticias,
`http://127.0.0.1:8765/transitions` para las transiciones 10-K o
`http://127.0.0.1:8765/losses` para la pérdida de información. Las vistas
comparten sesión, persistencia y control de revisiones, pero mantienen formularios
y validaciones independientes.

Todo lo necesario está en esta carpeta:

```text
news-calibration/
  samples/calibration_sample_40.csv            # Original
  annotations/calibration_sample_40_javi.csv   # Respuestas de Javi
  annotations/calibration_sample_40_hugo.csv   # Respuestas de Hugo
  annotations/calibration_sample_40_higinio.csv # Respuestas de Higinio
  server.py                                  # Arrancar la app
```

Los archivos de cada revisor se crean al guardar por primera vez.

## Archivos y revisores

- Coloca el CSV original en `news-calibration/samples/`, o usa **Archivo → Cargar otro CSV**.
  En **Archivo** también puedes seleccionar otra muestra.
  La muestra compartida debe tener las noticias pendientes y sin respuestas.
- Selecciona **Javi**, **Hugo** o **Higinio**. Cada perfil tiene sus propias
  respuestas y progreso. El CSV original permanece intacto.
- **Guardar y siguiente** confirma una decisión y guarda en disco.
  **Guardar borrador** guarda los campos actuales como pendientes sin avanzar.
  **Dejar pendiente** conserva una duda sin marcarla como revisada.
  Cambiar de noticia, muestra o revisor también guarda el borrador actual.
- **Descargar CSV** exporta todas las filas del revisor seleccionado, incluidas
  las pendientes, conservando columnas, orden e información original.

Las respuestas se guardan en
`news-calibration/annotations/<nombre-original>_<revisor>.csv`.
Por ejemplo, `calibration_sample_40.csv` se guarda para Javi como
`calibration_sample_40_javi.csv`; las siguientes veces se actualiza ese mismo
archivo. La descarga usa también ese nombre.
El navegador conserva además borradores sin guardar. Si otra pestaña modifica
el mismo perfil, la app evita sobrescribir sus cambios: descarga tu borrador
antes de pulsar **Descartar borrador y recargar guardado**.

El formato de referencia es `calibration_sample_40.csv`: 40 filas y 18 columnas.
La aplicación conserva todas las columnas de procedencia y solo modifica
`review_status`, `relevant_risk_news`, `company_relevance`, `event_status`,
`confirmed_risk_families`, `noise_type`, `reviewer` y `notes`.
La relación con la empresa se edita explícitamente, incluso en los borradores.
Una decisión positiva requiere relación empresarial confirmada, familia, estado y nota; una negativa requiere
relación con la empresa, motivo y nota. Las dudas quedan pendientes.
La noticia se muestra en un iframe junto al formulario. Yahoo bloquea su página
original en iframes, por lo que se muestra una vista de lectura del texto público
disponible, sin scripts ni anuncios interactivos. Puede ser parcial; no se accede
a contenido restringido. Otros medios se incrustan directamente; si lo bloquean,
se conserva **Abrir noticia original**. Un error de lectura no impide anotar.

Los perfiles son locales, sin cuentas ni autenticación. El servidor escucha
solo en este ordenador; cada compañero puede ejecutar su propia copia con la
misma muestra y entregar su CSV. La muestra original se incluye en el repositorio;
los archivos de cada revisor se generan localmente al guardar.
Para usar otra carpeta o puerto: `--data-dir RUTA --port 8766`.

Este flujo carga la muestra ya seleccionada por Higinio. No necesita
`risk_news_candidates.csv`, acceso a EODHD ni volver a generar las 40 noticias.

## Arquitectura compartida

La interfaz separa ya la infraestructura reutilizable de las reglas específicas de
noticias:

- `calibration-core.js` gestiona API, sesión, borradores locales, revisiones,
  conflictos y exportación CSV sin conocer los campos de una anotación concreta.
- `app.js` conserva únicamente la presentación y las decisiones propias de noticias.
- `src/calibration/csv_annotation_repository.py` implementa lectura, rutas seguras,
  validación de columnas inmutables y escritura atómica por revisor.
- `NewsAnnotationSchema`, en `server.py`, define la identidad y las reglas semánticas
  de las noticias sobre el repositorio común.
- `TransitionAnnotationSchema` aplica las reglas de `match_correct`, categoría,
  confianza y compatibilidad con `comparison_scope`.
- `transitions.html` y `transitions.js` presentan los factores anterior y actual,
  además del índice neutro de encabezados, sin mostrar las etiquetas automáticas.

Los CSV de transiciones se leen por defecto desde `risk-transition-calibration/v2/`.
La muestra base y las copias de Javi, Hugo e Higinio conservan sus nombres actuales;
la aplicación distingue la base de las copias por revisor sin mover ni duplicar
archivos. Para usar otra versión, arranca el servidor con
`--transition-data-dir RUTA`.

## Pérdida de información (`/losses`)

Anota, para cada factor del 10-K anterior (*t-1*), si el 10-K del año *t* conserva
su información, según `reports/definicion_perdida_informacion_borrador_2026-12-18.md`
(puntos A-D cerrados). Lee por defecto `risk-transition-calibration/information-loss-dev-v0/`
(muestra base y copias de Javi, Hugo e Higinio); para otra carpeta usa `--loss-data-dir RUTA`.

- Muestra el factor de *t-1* y el que propone el emparejador léxico en *t*, con el
  resaltado de diferencias, y un panel con el `Item 1A` completo de *t* (y el `Item 1C`
  desde 2023) con buscador. El panel lee `current_item_1a/<fichero>.md` dentro de la
  carpeta de datos; no sirve ficheros de fuera.
- Campos: `loss_label` (`none`, `partial`, `total`), `loss_types` (varios, separados
  por `|`), `not_loss_reason` (solo con `none`), `evidence_prior`, `evidence_current`,
  `confidence` y `notes` (opcional).
- Al guardar se aplican las reglas de `src/features/information_loss_schema.py`: una
  pérdida exige tipos y evidencia de ambos años; un motivo de no pérdida exige evidencia
  del año *t*.
- `review-page.js` (sesión, navegación y guardado) y `factor-cards.js` (tarjetas de
  factores con diff) son compartidos con `/transitions`. Por ahora la vista solo existe
  en local; la app en AWS sirve los dos módulos porque los usa `/transitions`.
