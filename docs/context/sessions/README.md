# Notas de sesión (`docs/context/sessions/`)

Usa esta carpeta para guardar contexto de una sesión de trabajo o PR sin pisar el trabajo de otros compañeros.

## Reglas
1. **Un fichero por sesión/tema:** `YYYY-MM-DD-<nombre>-<tema-corto>.md` (ej.: `2026-12-13-javi-paso1-item-store.md`). Así nunca hay conflictos de Git.
2. **Solo rutas relativas** del repositorio (nunca `/Users/...`, ni secretos, ni textos de noticias EODHD).
3. **Limpieza:** cuando el PR se fusione y el estado pase al `track` correspondiente en `docs/context/tracks/`, borra la nota de sesión obsoleta en ese mismo PR.

## Plantilla

```markdown
# <Título corto>
Fecha: YYYY-MM-DD | Autor: <Javi/Hugo/Higinio> | Rama/PR: `<rama o #PR>` | Track: `docs/context/tracks/<frente>.md`

## Objetivo
- Qué intentas resolver.

## Hecho y verificado
- Cambios realizados, commits y comprobaciones ejecutadas.

## Hallazgos / decisiones locales
- Cosas importantes que el siguiente agente debe saber.

## Siguiente paso
- 1–3 pasos concretos para retomar.

## Archivos clave
- `ruta/relativa/al/archivo.py`
```
