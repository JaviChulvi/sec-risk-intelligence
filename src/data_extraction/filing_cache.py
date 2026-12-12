"""Local cache of SEC filing documents, shared by the pilot and the corpus builders."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol

from src.data_extraction.sec_filings import FilingMetadata


class TextClient(Protocol):
    def get_text(self, url: str) -> str: ...


class SecFilingCache:
    """Store each filing's primary document at ``<root>/<ticker>/<accession>/original.<ext>``.

    Downloads are paced so that consecutive requests stay well under the SEC's
    fair-access limit of ten requests per second.
    """

    def __init__(
        self,
        *,
        client: TextClient,
        root: Path,
        min_interval_seconds: float = 0.2,
    ) -> None:
        self.client = client
        self.root = Path(root)
        self.min_interval_seconds = min_interval_seconds
        self._last_download = 0.0

    def path(self, ticker: str, filing: FilingMetadata) -> Path:
        suffix = Path(filing.primary_document).suffix or ".htm"
        return self.root / ticker / filing.accession_number / f"original{suffix}"

    def ensure(self, ticker: str, filing: FilingMetadata, *, refresh: bool = False) -> tuple[Path, bool]:
        """Return the cached path and whether it was already cached."""
        path = self.path(ticker, filing)
        if path.exists() and path.stat().st_size and not refresh:
            return path, True
        wait = self.min_interval_seconds - (time.monotonic() - self._last_download)
        if wait > 0:
            time.sleep(wait)
        document = self.client.get_text(filing.document_url)
        self._last_download = time.monotonic()
        if not document.strip():
            raise ValueError(f"SEC returned an empty filing: {filing.document_url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_text(document, encoding="utf-8")
        temporary.replace(path)
        return path, False
