"""Local shared samples and independent reviewer CSV annotations."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from functools import lru_cache
from html import escape
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ASSETS = Path(__file__).resolve().parent
PROJECT_ROOT = ASSETS.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import (  # noqa: E402
    CalibrationConflictError,
    CsvAnnotationRepository,
    CsvAnnotationSchema,
)
from src.features.annual_risk_transition_calibration import (  # noqa: E402
    ANNOTATION_EDITABLE_FIELDS,
    ANNOTATION_FIELDS,
)
from src.features.information_loss_schema import (  # noqa: E402
    LOSS_ANNOTATION_FIELDS,
    LOSS_COMPARISON_SCOPES,
    LOSS_EDITABLE_FIELDS,
    loss_annotation_error,
)

DATA = ASSETS
TRANSITION_DATA = PROJECT_ROOT / "risk-transition-calibration" / "v2"
LOSS_DATA = PROJECT_ROOT / "risk-transition-calibration" / "information-loss-dev-v0"
REVIEWERS = ("Javi", "Hugo", "Higinio")
READER_HOSTS = {"finance.yahoo.com", "uk.finance.yahoo.com"}


class NewsAnnotationSchema(CsvAnnotationSchema):
    editable_fields = (
        "review_status",
        "relevant_risk_news",
        "company_relevance",
        "event_status",
        "confirmed_risk_families",
        "noise_type",
        "reviewer",
        "notes",
    )
    required_fields = frozenset(
        {"review_order", "article_id", "company", "title", "link", *editable_fields}
    )
    empty_sample_error = "El CSV no contiene noticias."
    duplicate_identity_error = "Hay noticias duplicadas o sin identificador."
    row_count_error = "La anotación debe conservar todas las noticias de la muestra."
    immutable_error = "No se pueden cambiar los datos originales de las noticias."

    def identity(self, row: dict[str, str]) -> tuple[str, ...]:
        return row["company"], row["article_id"]

    def validate_base_row(self, row: dict[str, str]) -> None:
        answered = any(
            row[field]
            for field in self.editable_fields
            if field not in {"review_status", "reviewer"}
        )
        if row["review_status"] != "pending" or answered:
            raise ValueError(
                "La muestra compartida debe estar pendiente y sin respuestas. "
                "Conserva las anotaciones en el CSV de cada revisor."
            )

    def validate_reviewed_row(self, row: dict[str, str]) -> None:
        if not row["notes"].strip():
            raise ValueError("Cada noticia revisada necesita una nota.")
        if row["relevant_risk_news"] == "true":
            families = row["confirmed_risk_families"].split("|")
            if row["company_relevance"] != "true" or not set(families) <= {
                "cybersecurity",
                "critical_suppliers",
            }:
                raise ValueError(
                    "Confirma la empresa y la familia de los riesgos relevantes."
                )
            if (
                row["event_status"] not in {"materialized", "exposure", "emerging"}
                or row["noise_type"]
            ):
                raise ValueError(
                    "Indica el estado del riesgo y deja vacío el motivo de ruido."
                )
        elif row["relevant_risk_news"] == "false":
            if (
                row["company_relevance"] not in {"true", "false", "unclear"}
                or not row["noise_type"].strip()
            ):
                raise ValueError(
                    "Indica la relación empresarial y el motivo de la noticia negativa."
                )
            if row["event_status"] or row["confirmed_risk_families"]:
                raise ValueError(
                    "Una noticia negativa no debe tener familia o estado de riesgo."
                )
        else:
            raise ValueError("Las noticias dudosas deben quedar pendientes.")


class TransitionAnnotationSchema(CsvAnnotationSchema):
    editable_fields = ANNOTATION_EDITABLE_FIELDS
    required_fields = frozenset(ANNOTATION_FIELDS)
    empty_sample_error = "El CSV no contiene transiciones."
    duplicate_identity_error = "Hay transiciones duplicadas o sin identificador."
    row_count_error = "La anotación debe conservar todas las transiciones de la muestra."
    immutable_error = "No se pueden cambiar los datos originales de las transiciones."

    matched_change_types = {
        "unchanged",
        "editorial",
        "incremental",
        "substantive",
        "unclear",
    }

    def identity(self, row: dict[str, str]) -> tuple[str, ...]:
        return (row["transition_id"],)

    def validate_base_row(self, row: dict[str, str]) -> None:
        answered = any(
            row[field]
            for field in self.editable_fields
            if field not in {"review_status", "reviewer"}
        )
        if row["review_status"] != "pending" or answered:
            raise ValueError(
                "La muestra compartida debe estar pendiente y sin respuestas. "
                "Conserva las anotaciones en el CSV de cada revisor."
            )
        if row["comparison_scope"] not in {"both_years", "current_only", "prior_only"}:
            raise ValueError("La transición tiene un comparison_scope no válido.")

    def validate_reviewed_row(self, row: dict[str, str]) -> None:
        if row["match_correct"] not in {"yes", "no", "unclear"}:
            raise ValueError("Indica si el emparejamiento es correcto.")
        if row["confidence"] not in {"high", "medium", "low"}:
            raise ValueError("Indica la confianza de la anotación.")
        if not row["notes"].strip():
            raise ValueError("Cada transición revisada necesita una nota.")
        change_type = row["annotated_change_type"]
        if row["match_correct"] != "yes":
            if change_type:
                raise ValueError(
                    "Una transición con matching incorrecto o dudoso debe dejar "
                    "la categoría vacía."
                )
            return
        expected_by_scope = {
            "both_years": self.matched_change_types,
            "current_only": {"added"},
            "prior_only": {"removed"},
        }
        if change_type not in expected_by_scope[row["comparison_scope"]]:
            raise ValueError(
                "La categoría anotada no es compatible con comparison_scope."
            )


class ArticleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.block = None
        self.parts = []
        self.blocks = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "div":
            if self.depth:
                self.depth += 1
            elif attrs.get("data-testid") == "article-body":
                self.depth = 1
        if self.depth and tag in {"p", "h2", "h3"}:
            self.block, self.parts = tag, []
        if self.block and tag == "br":
            self.parts.append(" ")

    def handle_data(self, data):
        if self.depth and self.block:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == self.block:
            text = " ".join("".join(self.parts).split())
            if text:
                self.blocks.append(f"<{tag}>{escape(text)}</{tag}>")
            self.block = None
        if tag == "div" and self.depth:
            self.depth -= 1


class ArticleRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https" or urlsplit(newurl).netloc not in READER_HOSTS:
            raise ValueError("El medio redirige a otra página; abre el enlace original.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@lru_cache(maxsize=80)
def article_text(url: str) -> str:
    if urlsplit(url).scheme != "https" or urlsplit(url).netloc not in READER_HOSTS:
        raise ValueError("Este medio no tiene vista de lectura integrada.")
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with build_opener(ArticleRedirect()).open(request, timeout=12) as response:
        raw = response.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError("La página es demasiado grande para la vista de lectura.")
    parser = ArticleText()
    parser.feed(raw.decode("utf-8", errors="replace"))
    if not parser.blocks:
        raise ValueError("El medio no ha facilitado texto legible. Abre el original o deja la noticia pendiente.")
    return "".join(parser.blocks)


def reader_page(row: dict) -> bytes:
    try:
        body = article_text(row["link"])
    except (OSError, ValueError) as error:
        body = f"<p role='alert'>No se pudo cargar la lectura: {escape(str(error))}</p>"
    return ("<!doctype html><html lang='en'><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width'>"
            "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; style-src 'unsafe-inline'\">"
            "<title>Lectura de la noticia</title><style>body{font:17px/1.65 system-ui;color:#263c39;"
            "max-width:760px;margin:24px auto;padding:0 24px;background:white}"
            "h2{font-size:20px}a{color:#205c48}small{color:#5d6b66}</style>"
            f"{body}<small>Texto público disponible en origen · Puede ser parcial</small>"
            f"<p><a href='{escape(row['link'], quote=True)}' target='_blank' rel='noopener noreferrer'>Abrir original ↗</a></p></html>").encode()

class LossAnnotationSchema(CsvAnnotationSchema):
    """Information-loss label of one prior-year factor (definition v0, points A-D closed)."""

    editable_fields = LOSS_EDITABLE_FIELDS
    required_fields = frozenset(LOSS_ANNOTATION_FIELDS)
    empty_sample_error = "El CSV no contiene factores."
    duplicate_identity_error = "Hay factores duplicados o sin identificador."
    row_count_error = "La anotación debe conservar todos los factores de la muestra."
    immutable_error = "No se pueden cambiar los datos originales de los factores."

    def identity(self, row: dict[str, str]) -> tuple[str, ...]:
        return (row["transition_id"],)

    def validate_base_row(self, row: dict[str, str]) -> None:
        answered = any(
            row[field]
            for field in self.editable_fields
            if field not in {"review_status", "reviewer"}
        )
        if row["review_status"] != "pending" or answered:
            raise ValueError(
                "La muestra compartida debe estar pendiente y sin respuestas. "
                "Conserva las anotaciones en el CSV de cada revisor."
            )
        if row["comparison_scope"] not in LOSS_COMPARISON_SCOPES:
            raise ValueError("Cada fila debe partir de un factor del 10-K anterior.")

    def validate_reviewed_row(self, row: dict[str, str]) -> None:
        error = loss_annotation_error(row)
        if error:
            raise ValueError(error)


def loss_current_item_1a(row: dict[str, str], data_root: Path) -> dict:
    """Full Item 1A (and Item 1C) of year t, looked up by file name in the sample folder.

    Only the name of ``current_item_1a_file`` is used, so a copied sample folder
    (``--loss-data-dir``) works and no path can leave ``<data_root>/current_item_1a``.
    """
    reference = Path(row["current_item_1a_file"])
    folder = (Path(data_root) / "current_item_1a").resolve()
    path = (folder / reference.name).resolve()
    if (
        reference.parent.name != "current_item_1a"
        or path.suffix.lower() != ".md"
        or path.parent != folder
        or not path.is_file()
    ):
        raise ValueError("El Item 1A no pertenece a la muestra de pérdida de información.")
    return {"path": row["current_item_1a_file"], "markdown": path.read_text(encoding="utf-8")}


def transition_factor_index(row: dict[str, str]) -> dict:
    allowed_root = (
        PROJECT_ROOT / "output" / "annual_risk_transitions" / "mag7_pilot"
    ).resolve()
    path = (PROJECT_ROOT / row["factor_index"]).resolve()
    if not path.is_relative_to(allowed_root) or path.suffix.lower() != ".json":
        raise ValueError("El índice de factores no pertenece al piloto local.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("purpose") != "blind_annotation_factor_heading_index":
        raise ValueError("El índice de factores no es apto para anotación ciega.")
    return payload


class Handler(BaseHTTPRequestHandler):
    def calibration_api(self, path: str):
        if path.startswith("/api/losses/"):
            return self.server.loss_repository, path.removeprefix("/api/losses")
        if path.startswith("/api/transitions/"):
            return self.server.transition_repository, path.removeprefix(
                "/api/transitions"
            )
        if path.startswith("/api/"):
            return self.server.news_repository, path.removeprefix("/api")
        return None, ""

    def valid_host(self) -> bool:
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def reply(self, status: int, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def json(self, status: int, value: dict) -> None:
        self.reply(status, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if urlsplit(self.path).path in {"/api/sample", "/api/transitions/sample"}:
            with self.server.annotation_lock:
                self.get()
        else:
            self.get()

    def get(self) -> None:
        if not self.valid_host():
            self.json(403, {"error": "Usa la dirección local de la aplicación."})
            return
        route = urlsplit(self.path)
        repository, endpoint = self.calibration_api(route.path)
        try:
            if repository is not None and endpoint == "/samples":
                self.json(
                    200,
                    {
                        "samples": repository.list_samples(),
                        "reviewers": repository.reviewers,
                    },
                )
            elif repository is not None and endpoint == "/sample":
                query = parse_qs(route.query)
                name = query.get("name", [""])[0]
                reviewer = query.get("reviewer", [""])[0]
                self.json(200, repository.load_for_reviewer(name, reviewer))
            elif endpoint == "/factor-index" and repository is self.server.transition_repository:
                query = parse_qs(route.query)
                _, _, rows = repository.read_sample(query.get("name", [""])[0])
                index = int(query.get("index", ["-1"])[0])
                if not 0 <= index < len(rows):
                    raise ValueError("Transición no disponible.")
                self.json(200, transition_factor_index(rows[index]))
            elif endpoint == "/current-item-1a" and repository is self.server.loss_repository:
                query = parse_qs(route.query)
                _, _, rows = repository.read_sample(query.get("name", [""])[0])
                index = int(query.get("index", ["-1"])[0])
                if not 0 <= index < len(rows):
                    raise ValueError("Factor no disponible.")
                self.json(200, loss_current_item_1a(rows[index], repository.root))
            elif route.path == "/article":
                query = parse_qs(route.query)
                _, _, rows = self.server.news_repository.read_sample(
                    query.get("name", [""])[0]
                )
                index = int(query.get("index", ["-1"])[0])
                if not 0 <= index < len(rows):
                    raise ValueError("Noticia no disponible.")
                self.reply(200, reader_page(rows[index]), "text/html; charset=utf-8")
            elif route.path in {
                "/",
                "/index.html",
                "/app.js",
                "/calibration-core.js",
                "/transitions",
                "/transitions.html",
                "/transitions.js",
                "/losses",
                "/losses.html",
                "/losses.js",
                "/review-page.js",
                "/factor-cards.js",
                "/style.css",
            }:
                if route.path == "/":
                    asset = ASSETS / "index.html"
                elif route.path in {"/transitions", "/losses"}:
                    asset = ASSETS / (route.path[1:] + ".html")
                else:
                    asset = ASSETS / route.path[1:]
                mime = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}[asset.suffix]
                self.reply(200, asset.read_bytes(), mime + "; charset=utf-8")
            else:
                self.json(404, {"error": "Ruta no disponible."})
        except FileNotFoundError:
            self.json(404, {"error": "No se encuentra el CSV en la carpeta samples."})
        except (ValueError, csv.Error, KeyError, TypeError, OSError) as error:
            self.json(400, {"error": str(error)})

    def do_POST(self) -> None:
        with self.server.annotation_lock:
            self.post()

    def post(self) -> None:
        if not self.valid_host() or self.headers.get("Origin") != f"http://{self.headers.get('Host')}":
            self.json(403, {"error": "Guarda desde esta aplicación local."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8_000_000:
                raise ValueError("El archivo debe ocupar menos de 8 MB.")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("La petición no es válida.")
            repository, endpoint = self.calibration_api(urlsplit(self.path).path)
            if repository is not None and endpoint == "/samples":
                name, text = payload["filename"], payload["csv"]
                if not isinstance(name, str) or not isinstance(text, str):
                    raise ValueError("Selecciona un archivo CSV.")
                try:
                    filename = repository.import_sample(name, text)
                except FileExistsError as error:
                    self.json(409, {"error": str(error)})
                    return
                self.json(200, {"filename": filename})
            elif repository is not None and endpoint == "/annotations":
                try:
                    new_revision = repository.save_annotations(
                        sample_id=payload["id"],
                        filename=payload["filename"],
                        reviewer=payload["reviewer"],
                        rows=payload["rows"],
                        expected_revision=payload.get("revision", ""),
                    )
                except CalibrationConflictError as error:
                    self.json(409, {"error": str(error)})
                    return
                self.json(200, {"revision": new_revision})
            else:
                self.json(404, {"error": "Ruta no disponible."})
        except (ValueError, csv.Error, KeyError, TypeError, OSError) as error:
            self.json(400, {"error": f"No se pudo guardar: {error}"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument(
        "--transition-data-dir",
        type=Path,
        default=TRANSITION_DATA,
    )
    parser.add_argument("--loss-data-dir", type=Path, default=LOSS_DATA)
    args = parser.parse_args()
    root = args.data_dir.resolve()
    news_repository = CsvAnnotationRepository(
        root=root,
        schema=NewsAnnotationSchema(),
        reviewers=REVIEWERS,
    )
    transition_repository = CsvAnnotationRepository(
        root=args.transition_data_dir.resolve(),
        schema=TransitionAnnotationSchema(),
        reviewers=REVIEWERS,
        flat_layout=True,
    )
    loss_repository = CsvAnnotationRepository(
        root=args.loss_data_dir.resolve(),
        schema=LossAnnotationSchema(),
        reviewers=REVIEWERS,
        flat_layout=True,
    )
    news_repository.ensure_directories()
    transition_repository.ensure_directories()
    loss_repository.ensure_directories()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.news_repository = news_repository
    server.transition_repository = transition_repository
    server.loss_repository = loss_repository
    server.annotation_lock = Lock()
    print(
        f"Calibración local: http://127.0.0.1:{args.port}/ "
        f"· transiciones: http://127.0.0.1:{args.port}/transitions "
        f"· pérdida de información: http://127.0.0.1:{args.port}/losses",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
