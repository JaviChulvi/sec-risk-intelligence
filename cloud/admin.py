"""Administration of the hosted calibration bucket.

    python3 cloud/admin.py --bucket NAME seed          # upload repo samples/annotations (never overwrites)
    python3 cloud/admin.py --bucket NAME pull          # download cloud annotations into the repo
    python3 cloud/admin.py --bucket NAME users-init    # create missing accounts, print passwords once
    python3 cloud/admin.py --bucket NAME user-reset Hugo
    python3 cloud/admin.py ingest --dry-run [--companies AAPL]   # local only, no bucket needed
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cloud.app import REVIEWERS, USERS_KEY, S3Store, StoreConflict, new_user_record  # noqa: E402

NEWS = ROOT / "news-calibration"
TRANSITIONS = ROOT / "risk-transition-calibration" / "v2"


def local_files() -> dict[str, Path]:
    files = {f"news/samples/{p.name}": p for p in sorted((NEWS / "samples").glob("*.csv"))}
    files |= {f"news/annotations/{p.name}": p for p in sorted((NEWS / "annotations").glob("*.csv"))}
    files |= {f"transitions/{p.name}": p for p in sorted(TRANSITIONS.glob("*.csv"))}
    return files


def seed(store: S3Store) -> None:
    for key, path in local_files().items():
        try:
            store.put(key, path.read_bytes(), expected_etag=None)
            print("subido   ", key)
        except StoreConflict:
            print("ya existe", key)


def pull(store: S3Store) -> None:
    targets = {
        "news/samples/": NEWS / "samples",
        "news/annotations/": NEWS / "annotations",
        "transitions/": TRANSITIONS,
    }
    for prefix, folder in targets.items():
        for key in store.list(prefix):
            if not key.endswith(".csv"):
                continue
            raw, _ = store.get(key)
            target = folder / key.removeprefix(prefix)
            changed = not target.exists() or target.read_bytes() != raw
            target.write_bytes(raw)
            print("actualizado" if changed else "sin cambios", target.relative_to(ROOT))


def set_users(store: S3Store, reviewers: list[str], *, only_missing: bool) -> None:
    found = store.get(USERS_KEY)
    users = json.loads(found[0]) if found else {}
    created = {}
    for reviewer in reviewers:
        username = reviewer.casefold()
        if only_missing and username in users:
            continue
        password = secrets.token_urlsafe(15)
        users[username] = new_user_record(reviewer, password)
        created[username] = password
    if created:
        store.put(USERS_KEY, json.dumps(users, indent=1).encode(), expected_etag=found[1] if found else None)
    for username, password in created.items():
        print(f"usuario: {username:<8} contraseña: {password}")
    if not created:
        print("No hay cuentas nuevas que crear.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bucket", help="Required by every command except ingest --dry-run")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("seed")
    sub.add_parser("pull")
    sub.add_parser("users-init")
    sub.add_parser("user-reset").add_argument("reviewer", choices=REVIEWERS)
    sub.add_parser("ingest", help="Build all 10-K transitions and check segmentation (--dry-run)")
    args, extra = parser.parse_known_args()
    if extra and args.command != "ingest":
        parser.error(f"Argumentos no reconocidos: {' '.join(extra)}")
    if args.command == "ingest":
        # Imported only here: the corpus builder needs pandas and the SEC crawler,
        # which the deploy shell does not install. It refuses to run without
        # --dry-run and never creates an S3 client.
        from src.features.annual_risk_transition_corpus import main as corpus_main

        corpus_main(extra)
        sys.exit(0)
    if not args.bucket:
        parser.error("--bucket es obligatorio para este comando.")
    store = S3Store(args.bucket)
    if args.command == "seed":
        seed(store)
    elif args.command == "pull":
        pull(store)
    elif args.command == "users-init":
        set_users(store, list(REVIEWERS), only_missing=True)
    else:
        set_users(store, [args.reviewer], only_missing=False)
