"""Hosted calibration app: the local annotation UI behind a login, stored in S3.

The handler serves the same pages, schemas and validation as
``news-calibration/server.py``. It differs from the local server in three ways:

* every request needs a signed session cookie obtained at ``/login``;
* the reviewer is taken from the session, so each account can only read and
  write its own annotations (blind annotation is enforced by the server);
* samples and annotations live in an object store (S3 in production) and are
  written with conditional puts, so a stale tab can never overwrite a save.

Runs on AWS Lambda behind a Function URL (payload format 2.0). It only needs the
standard library; ``boto3`` is imported lazily and ships with the Lambda runtime.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import importlib.util
import json
import os
import secrets
import sys
import tempfile
import time
from html import escape
from pathlib import Path
from urllib.parse import parse_qs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import (  # noqa: E402
    CalibrationConflictError,
    CsvAnnotationRepository,
)

ASSETS = PROJECT_ROOT / "news-calibration"


def _light_package(name: str) -> None:
    """Register a package without running its __init__.py.

    ``src.features`` and ``src.data_extraction`` import pandas and the SEC
    crawler eagerly; the calibration app only needs two light submodules.
    """
    import types

    if name in sys.modules:
        return
    package = types.ModuleType(name)
    package.__path__ = [str(PROJECT_ROOT.joinpath(*name.split(".")))]
    sys.modules[name] = package


import src  # noqa: E402

for _name in ("src.features", "src.data_extraction"):
    _light_package(_name)
_spec = importlib.util.spec_from_file_location("calibration_local_server", ASSETS / "server.py")
local_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(local_server)

REVIEWERS = local_server.REVIEWERS
SESSION_COOKIE = "calibration_session"
SESSION_SECONDS = 7 * 24 * 3600
PBKDF2_ITERATIONS = 600_000
USERS_KEY = "auth/users.json"
SECRET_KEY = "auth/session_secret"
STATIC = {
    "/": "index.html",
    "/index.html": "index.html",
    "/app.js": "app.js",
    "/calibration-core.js": "calibration-core.js",
    "/transitions": "transitions.html",
    "/transitions.html": "transitions.html",
    "/transitions.js": "transitions.js",
    # Modules imported by transitions.js (shared with the local information-loss view).
    "/factor-cards.js": "factor-cards.js",
    "/review-page.js": "review-page.js",
    "/style.css": "style.css",
}
MIME = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}


class StoreConflict(RuntimeError):
    """The object changed (or appeared) since it was read."""


class DirStore:
    """Filesystem object store with the same contract as S3Store (tests, local runs)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key

    def get(self, key: str) -> tuple[bytes, str] | None:
        path = self._path(key)
        if not path.is_file():
            return None
        raw = path.read_bytes()
        return raw, hashlib.sha256(raw).hexdigest()

    def put(self, key: str, data: bytes, *, expected_etag: str | None) -> None:
        current = self.get(key)
        if (current[1] if current else None) != expected_etag:
            raise StoreConflict(key)
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def list(self, prefix: str) -> list[str]:
        base = self._path(prefix)
        if not base.is_dir():
            return []
        return sorted(prefix + path.name for path in base.iterdir() if path.is_file())


class S3Store:
    """S3 object store. Writes are conditional on the ETag that was read."""

    def __init__(self, bucket: str) -> None:
        import boto3

        self.bucket = bucket
        self.client = boto3.client("s3")

    def get(self, key: str) -> tuple[bytes, str] | None:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except self.client.exceptions.NoSuchKey:
            return None
        return response["Body"].read(), response["ETag"]

    def put(self, key: str, data: bytes, *, expected_etag: str | None) -> None:
        from botocore.exceptions import ClientError

        condition = {"IfMatch": expected_etag} if expected_etag else {"IfNoneMatch": "*"}
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                ContentType="text/csv; charset=utf-8" if key.endswith(".csv") else "application/octet-stream",
                **condition,
            )
        except ClientError as error:
            if error.response["Error"]["Code"] in {"PreconditionFailed", "ConditionalRequestConflict"}:
                raise StoreConflict(key) from error
            raise

    def list(self, prefix: str) -> list[str]:
        keys: list[str] = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix, Delimiter="/"):
            keys.extend(item["Key"] for item in page.get("Contents", []))
        return sorted(keys)


class StoredRepository:
    """Runs the shared CSV repository on a scratch copy of the stored objects.

    Each call downloads the objects it needs, delegates parsing and validation to
    ``CsvAnnotationRepository`` and uploads the result with a conditional put.
    """

    def __init__(self, *, store, prefix: str, schema, flat_layout: bool, workdir: Path) -> None:
        self.store = store
        self.prefix = prefix
        self.flat_layout = flat_layout
        self.local = CsvAnnotationRepository(
            root=workdir, schema=schema, reviewers=REVIEWERS, flat_layout=flat_layout
        )
        self.local.ensure_directories()

    def _key(self, path: Path) -> str:
        return self.prefix + path.relative_to(self.local.root).as_posix()

    def _fetch(self, path: Path) -> str | None:
        found = self.store.get(self._key(path))
        if found is None:
            path.unlink(missing_ok=True)
            return None
        path.write_bytes(found[0])
        return found[1]

    def list_samples(self) -> list[str]:
        samples_prefix = self.prefix if self.flat_layout else self.prefix + "samples/"
        suffixes = tuple(f"_{reviewer.casefold()}.csv" for reviewer in REVIEWERS)
        names = (key.removeprefix(samples_prefix) for key in self.store.list(samples_prefix))
        return sorted(
            name
            for name in names
            if name.lower().endswith(".csv")
            and "/" not in name
            and not (self.flat_layout and name.casefold().endswith(suffixes))
        )

    def read_sample(self, name: str):
        if self._fetch(self.local.sample_path(name)) is None:
            raise FileNotFoundError(name)
        return self.local.read_sample(name)

    def load_for_reviewer(self, name: str, reviewer: str) -> dict[str, object]:
        if self._fetch(self.local.sample_path(name)) is None:
            raise FileNotFoundError(name)
        self._fetch(self.local.annotation_path(name, reviewer))
        return self.local.load_for_reviewer(name, reviewer)

    def import_sample(self, name: str, text: str) -> str:
        path = self.local.sample_path(name)
        existed = self._fetch(path) is not None
        self.local.import_sample(name, text)
        if not existed:
            try:
                self.store.put(self._key(path), path.read_bytes(), expected_etag=None)
            except StoreConflict as error:
                raise FileExistsError(
                    "Ya existe otra muestra con ese nombre. Renombra el CSV antes de cargarlo."
                ) from error
        return name

    def save_annotations(self, *, sample_id, filename, reviewer, rows, expected_revision) -> str:
        if self._fetch(self.local.sample_path(filename)) is None:
            raise FileNotFoundError(filename)
        path = self.local.annotation_path(filename, reviewer)
        etag = self._fetch(path)
        revision = self.local.save_annotations(
            sample_id=sample_id,
            filename=filename,
            reviewer=reviewer,
            rows=rows,
            expected_revision=expected_revision,
        )
        try:
            self.store.put(self._key(path), path.read_bytes(), expected_etag=etag)
        except StoreConflict as error:
            raise CalibrationConflictError(
                "Otra pestaña ha guardado cambios. Descarga tu borrador antes de recargar lo guardado."
            ) from error
        return revision


# --- Accounts and sessions -------------------------------------------------


def hash_password(password: str, salt: bytes, iterations: int = PBKDF2_ITERATIONS) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations).hex()


def new_user_record(reviewer: str, password: str) -> dict[str, object]:
    if reviewer not in REVIEWERS:
        raise ValueError(f"Revisor desconocido: {reviewer}")
    salt = secrets.token_bytes(16)
    return {
        "reviewer": reviewer,
        "salt": salt.hex(),
        "iterations": PBKDF2_ITERATIONS,
        "hash": hash_password(password, salt),
    }


class Accounts:
    def __init__(self, store) -> None:
        self.store = store
        self._secret: bytes | None = None

    def secret(self) -> bytes:
        if self._secret is None:
            found = self.store.get(SECRET_KEY)
            if found is None:
                try:
                    self.store.put(SECRET_KEY, secrets.token_bytes(32), expected_etag=None)
                except StoreConflict:
                    pass
                found = self.store.get(SECRET_KEY)
            self._secret = found[0]
        return self._secret

    def check_password(self, username: str, password: str) -> str | None:
        found = self.store.get(USERS_KEY)
        users = json.loads(found[0]) if found else {}
        record = users.get(username.strip().casefold())
        if not isinstance(record, dict) or record.get("reviewer") not in REVIEWERS:
            # Spend the same time as a real check so usernames cannot be probed.
            hash_password(password, b"\0" * 16)
            return None
        candidate = hash_password(
            password, bytes.fromhex(record["salt"]), int(record["iterations"])
        )
        return record["reviewer"] if hmac.compare_digest(candidate, record["hash"]) else None

    def issue(self, reviewer: str, now: float | None = None) -> str:
        payload = json.dumps(
            {"r": reviewer, "exp": int((now or time.time()) + SESSION_SECONDS)},
            separators=(",", ":"),
        ).encode()
        body = base64.urlsafe_b64encode(payload).decode().rstrip("=")
        signature = hmac.new(self.secret(), body.encode(), hashlib.sha256).hexdigest()
        return f"{body}.{signature}"

    def reviewer_from(self, token: str, now: float | None = None) -> str | None:
        body, _, signature = token.partition(".")
        expected = hmac.new(self.secret(), body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return None
        try:
            payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        except (ValueError, TypeError):
            return None
        if payload.get("exp", 0) < (now or time.time()) or payload.get("r") not in REVIEWERS:
            return None
        return payload["r"]


# --- HTTP ------------------------------------------------------------------

LOGIN_PAGE = """<!doctype html>
<html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Calibración · Acceso</title>
<style>
body{{font:16px system-ui,sans-serif;background:#f4f5f7;color:#1c2733;display:grid;place-items:center;min-height:100vh;margin:0}}
form{{background:#fff;padding:32px;border-radius:12px;box-shadow:0 2px 12px #0002;width:min(340px,calc(100vw - 32px));box-sizing:border-box}}
h1{{font-size:20px;margin:0 0 20px}}label{{display:block;margin:12px 0 4px;font-size:14px}}
input{{width:100%;padding:10px;font:inherit;border:1px solid #b6bec8;border-radius:8px;box-sizing:border-box}}
button{{margin-top:20px;width:100%;padding:10px;font:inherit;font-weight:600;background:#16405b;color:#fff;border:0;border-radius:8px;cursor:pointer}}
p{{color:#a3261c;font-size:14px;margin:12px 0 0}}
</style>
<form method="post" action="/login">
<h1>Calibración de anotaciones</h1>
<label for="u">Usuario</label><input id="u" name="username" autocomplete="username" required autofocus>
<label for="p">Contraseña</label><input id="p" name="password" type="password" autocomplete="current-password" required>
<button>Entrar</button>{error}
</form></html>"""

SESSION_BAR = (
    '<div style="display:flex;justify-content:flex-end;padding:3px 24px;background:#f4f6f4;'
    'border-bottom:1px solid #dfe5df;font:13px system-ui,sans-serif">'
    '<form method="post" action="/logout" style="position:static;border:0;padding:0;margin:0">'
    'Sesión: <b>{reviewer}</b> · <button style="font:inherit;font-weight:400;border:0;'
    'background:none;color:#16405b;text-decoration:underline;cursor:pointer;padding:0;'
    'min-height:0">Cerrar sesión</button></form></div>'
)


def response(status: int, body: bytes | str, content_type: str, **extra) -> dict:
    raw = body.encode() if isinstance(body, str) else body
    result = {
        "statusCode": status,
        "headers": {
            "Content-Type": content_type,
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "same-origin",
            **extra.pop("headers", {}),
        },
        "body": base64.b64encode(raw).decode(),
        "isBase64Encoded": True,
    }
    result.update(extra)
    return result


def json_response(status: int, value: dict) -> dict:
    return response(status, json.dumps(value, ensure_ascii=False), "application/json; charset=utf-8")


def redirect(location: str, **extra) -> dict:
    return response(303, "", "text/plain", headers={"Location": location}, **extra)


def cookie(value: str, max_age: int) -> str:
    return f"{SESSION_COOKIE}={value}; Max-Age={max_age}; Path=/; HttpOnly; Secure; SameSite=Lax"


class App:
    def __init__(self, store, workdir: Path) -> None:
        self.accounts = Accounts(store)
        self.news = StoredRepository(
            store=store,
            prefix="news/",
            schema=local_server.NewsAnnotationSchema(),
            flat_layout=False,
            workdir=Path(workdir) / "news",
        )
        self.transitions = StoredRepository(
            store=store,
            prefix="transitions/",
            schema=local_server.TransitionAnnotationSchema(),
            flat_layout=True,
            workdir=Path(workdir) / "transitions",
        )

    def repository(self, path: str):
        if path.startswith("/api/transitions/"):
            return self.transitions, path.removeprefix("/api/transitions")
        if path.startswith("/api/"):
            return self.news, path.removeprefix("/api")
        return None, ""

    def handle(self, event: dict) -> dict:
        http = event.get("requestContext", {}).get("http", {})
        method = http.get("method", "GET")
        path = event.get("rawPath") or "/"
        headers = {key.lower(): value for key, value in (event.get("headers") or {}).items()}
        query = parse_qs(event.get("rawQueryString") or "")
        body = event.get("body") or ""
        raw_body = base64.b64decode(body) if event.get("isBase64Encoded") else body.encode()

        cookies = dict(
            item.split("=", 1) for item in (event.get("cookies") or []) if "=" in item
        )
        reviewer = self.accounts.reviewer_from(cookies.get(SESSION_COOKIE, ""))

        if method == "POST":
            if headers.get("origin") != f"https://{headers.get('host')}":
                return json_response(403, {"error": "Petición no permitida desde otro origen."})
            if path == "/login":
                return self.login(raw_body)
            if path == "/logout":
                return redirect("/login", cookies=[cookie("", 0)])
            if reviewer is None:
                return json_response(401, {"error": "La sesión ha caducado. Recarga la página y vuelve a entrar."})
            return self.post(path, raw_body, reviewer)
        if method != "GET":
            return json_response(405, {"error": "Método no permitido."})
        if path == "/login":
            if reviewer is not None:
                return redirect("/")
            return response(200, LOGIN_PAGE.format(error=""), "text/html; charset=utf-8")
        if reviewer is None:
            if path.startswith("/api/"):
                return json_response(401, {"error": "La sesión ha caducado. Recarga la página y vuelve a entrar."})
            return redirect("/login")
        return self.get(path, query, reviewer)

    def login(self, raw_body: bytes) -> dict:
        form = parse_qs(raw_body.decode("utf-8", "replace"))
        reviewer = self.accounts.check_password(
            form.get("username", [""])[0], form.get("password", [""])[0]
        )
        if reviewer is None:
            page = LOGIN_PAGE.format(error="<p>Usuario o contraseña incorrectos.</p>")
            return response(401, page, "text/html; charset=utf-8")
        return redirect("/", cookies=[cookie(self.accounts.issue(reviewer), SESSION_SECONDS)])

    @staticmethod
    def own(requested: str, reviewer: str) -> None:
        if requested != reviewer:
            raise PermissionError("Solo puedes consultar y guardar tus propias anotaciones.")

    def get(self, path: str, query: dict, reviewer: str) -> dict:
        repository, endpoint = self.repository(path)
        first = lambda name, default="": query.get(name, [default])[0]  # noqa: E731
        try:
            if repository is not None and endpoint == "/samples":
                return json_response(
                    200, {"samples": repository.list_samples(), "reviewers": [reviewer]}
                )
            if repository is not None and endpoint == "/sample":
                self.own(first("reviewer"), reviewer)
                return json_response(200, repository.load_for_reviewer(first("name"), reviewer))
            if endpoint == "/factor-index" and repository is self.transitions:
                _, _, rows = repository.read_sample(first("name"))
                index = int(first("index", "-1"))
                if not 0 <= index < len(rows):
                    raise ValueError("Transición no disponible.")
                return json_response(200, local_server.transition_factor_index(rows[index]))
            if path == "/article":
                _, _, rows = self.news.read_sample(first("name"))
                index = int(first("index", "-1"))
                if not 0 <= index < len(rows):
                    raise ValueError("Noticia no disponible.")
                return response(200, local_server.reader_page(rows[index]), "text/html; charset=utf-8")
            if path in STATIC:
                asset = ASSETS / STATIC[path]
                raw = asset.read_bytes()
                if asset.suffix == ".html":
                    bar = SESSION_BAR.format(reviewer=escape(reviewer)).encode()
                    raw = raw.replace(b"<body>", b"<body>" + bar, 1)
                return response(200, raw, MIME[asset.suffix] + "; charset=utf-8")
            return json_response(404, {"error": "Ruta no disponible."})
        except PermissionError as error:
            return json_response(403, {"error": str(error)})
        except FileNotFoundError:
            return json_response(404, {"error": "No se encuentra la muestra."})
        except (ValueError, csv.Error, KeyError, TypeError, OSError) as error:
            return json_response(400, {"error": str(error)})

    def post(self, path: str, raw_body: bytes, reviewer: str) -> dict:
        repository, endpoint = self.repository(path)
        try:
            payload = json.loads(raw_body)
            if not isinstance(payload, dict):
                raise ValueError("La petición no es válida.")
            if repository is not None and endpoint == "/samples":
                name, text = payload["filename"], payload["csv"]
                if not isinstance(name, str) or not isinstance(text, str):
                    raise ValueError("Selecciona un archivo CSV.")
                return json_response(200, {"filename": repository.import_sample(name, text)})
            if repository is not None and endpoint == "/annotations":
                self.own(payload["reviewer"], reviewer)
                revision = repository.save_annotations(
                    sample_id=payload["id"],
                    filename=payload["filename"],
                    reviewer=reviewer,
                    rows=payload["rows"],
                    expected_revision=payload.get("revision", ""),
                )
                return json_response(200, {"revision": revision})
            return json_response(404, {"error": "Ruta no disponible."})
        except PermissionError as error:
            return json_response(403, {"error": str(error)})
        except (FileExistsError, CalibrationConflictError) as error:
            return json_response(409, {"error": str(error)})
        except FileNotFoundError:
            return json_response(404, {"error": "No se encuentra la muestra."})
        except (ValueError, csv.Error, KeyError, TypeError, OSError) as error:
            return json_response(400, {"error": f"No se pudo guardar: {error}"})


_app: App | None = None


def lambda_handler(event, context):
    global _app
    if _app is None:
        workdir = Path(tempfile.gettempdir()) / "calibration"
        _app = App(S3Store(os.environ["CALIBRATION_BUCKET"]), workdir)
    return _app.handle(event)
