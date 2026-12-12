# Calibración alojada en AWS

La misma aplicación de `news-calibration/` (noticias y transiciones 10-K), con
acceso por usuario y los CSV centralizados en S3. La app local sigue funcionando
igual; aquí solo se añade el alojamiento.

## Qué se crea

| Recurso | Para qué |
|---|---|
| Lambda + Function URL | Sirve la web y la API por HTTPS. Sin servidores que mantener. |
| Bucket S3 privado y versionado | Muestras y anotaciones. Cada guardado conserva la versión anterior. |
| Rol IAM | La Lambda solo puede leer y escribir en ese bucket. |

Todo está en `cloud/template.yaml` (CloudFormation, pila `tfm-calibration`).

## Permisos

- Cada revisor entra con su usuario y contraseña (`/login`). La sesión es una
  cookie firmada, `HttpOnly` y `Secure`, que caduca a los 7 días.
- El revisor sale de la sesión, no del desplegable: cada cuenta solo puede leer y
  guardar sus propias anotaciones. La anotación a ciegas la impone el servidor.
- Las contraseñas se guardan con PBKDF2-SHA256 en `auth/users.json` dentro del bucket.
- Los guardados usan escritura condicional de S3: una pestaña desactualizada recibe
  un conflicto en lugar de sobrescribir.

## Desplegar o actualizar

Desde AWS CloudShell (o cualquier terminal con credenciales de AWS):

```sh
git clone https://github.com/JaviChulvi/sec-risk-intelligence && cd sec-risk-intelligence
bash cloud/deploy.sh
```

El script crea o actualiza la pila, sube el código, copia al bucket las muestras y
anotaciones del repositorio **sin sobrescribir nada que ya exista** y crea las cuentas
que falten, mostrando sus contraseñas una sola vez. Usa la región de la sesión (desplegado en `eu-north-1`, Estocolmo, cuenta del proyecto TFM-MIAX).

## Administración

```sh
python3 cloud/admin.py --bucket NOMBRE pull              # baja las anotaciones al repo
python3 cloud/admin.py --bucket NOMBRE seed              # sube muestras nuevas del repo
python3 cloud/admin.py --bucket NOMBRE user-reset Hugo   # nueva contraseña
```

### Ingesta de transiciones 10-K (en pruebas)

```sh
uv run python cloud/admin.py ingest --dry-run                    # las siete empresas
uv run python cloud/admin.py ingest --dry-run --companies AAPL   # solo algunas
```

Inventaría los 10-K con *Item 1A* (ejercicios desde el 1 de diciembre de 2005),
los descarga a `data/mag7_10k/` (ignorado por git), los segmenta, construye cada
par de años consecutivos y aplica el control de calidad. Escribe el informe en
`output/annual_risk_transitions/corpus/<extraction_version>/dry_run_report.json`.
**No sube nada ni necesita credenciales de AWS**; sin `--dry-run` se niega a ejecutarse.

`pull` deja los CSV en sus carpetas habituales (`news-calibration/annotations/` y
`risk-transition-calibration/v2/`), de modo que los scripts de comparación y consenso
del repositorio funcionan sin cambios y el resultado se versiona con un commit normal.

Estructura del bucket:

```text
news/samples/                 muestras de noticias
news/annotations/             <muestra>_<revisor>.csv
transitions/                  muestra y copias por revisor (v2)
auth/                         cuentas y secreto de sesión
```

## Ampliación en curso

Diseño del paso 1 (ingesta de todas las transiciones 10-K y anotación por ítem):
[`docs/diseno_paso1_ingesta_transiciones.pdf`](docs/diseno_paso1_ingesta_transiciones.pdf).
La fuente es el `.md` de la misma carpeta; el PDF se regenera con
`uv run python scripts/markdown_report_pdf.py cloud/docs/diseno_paso1_ingesta_transiciones.md cloud/docs/diseno_paso1_ingesta_transiciones.pdf --footer "TFM · Diseño del paso 1 · Ingesta de transiciones 10-K"`.

## Borrar todo

```sh
aws cloudformation delete-stack --stack-name tfm-calibration
```

El bucket se conserva a propósito (`DeletionPolicy: Retain`) para no perder
anotaciones; se borra a mano cuando ya estén en el repositorio.
