# Agent Instructions

## Shared Context

This repository keeps modular, teammate-shared context under `docs/context/` so agents load only what they need:

- Start by reading `docs/context/INDEX.md`, then open **only** the relevant `docs/context/tracks/<track>.md` (and `docs/context/decisions.md` if needed). Do not load unrelated tracks.
- To save context from a session or PR without Git conflicts, write a new file `docs/context/sessions/YYYY-MM-DD-<name>-<topic>.md` following `docs/context/sessions/README.md`.
- When a PR changes a track's state, update its `docs/context/tracks/<track>.md` (keep it under ~60 lines) and remove obsolete session notes in the same PR.
- Keep all committed files, notebooks, and documentation portable for teammates: relative repo paths only, no personal absolute filesystem paths, no secrets, and no raw licensed news text.
