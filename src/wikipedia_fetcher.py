"""Wikipedia data fetcher using MediaWiki API.

This module uses native HTTP requests only (no LLM APIs).
"""

import json
import logging
from pathlib import Path
import time
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

from src.config import RAW_CACHE_DIR
from src.entities import Entity


WIKI_API = "https://en.wikipedia.org/w/api.php"
DEFAULT_HEADERS = {
    "User-Agent": (
        "LocalWikipediaRAGHomework/1.0 "
        "(student project; contact: https://github.com/example/local-wikipedia-rag)"
    )
}
EXCLUDED_SECTION_KEYWORDS = {
    "references",
    "external links",
    "see also",
    "notes",
    "bibliography",
    "further reading",
    "sources",
}

logger = logging.getLogger(__name__)


class WikipediaFetcher:
    """Fetch and cache Wikipedia data for an entity."""

    def __init__(self, cache_dir: Path | None = None, request_delay_seconds: float = 0.2) -> None:
        self.cache_dir = cache_dir or RAW_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.request_delay_seconds = request_delay_seconds
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)

    def fetch(self, entity: Entity, refresh: bool = False) -> dict | None:
        """Fetch one entity and return a normalized dictionary.

        Required output keys:
        - title
        - url
        - entity_type
        - raw_text
        """
        cache_path = self.cache_dir / f"{entity.entity_id}.json"
        try:
            if cache_path.exists() and not refresh:
                return json.loads(cache_path.read_text(encoding="utf-8"))

            title, summary = self._fetch_plain_extract(entity.wikipedia_title)
            sections = self._fetch_sections(entity.wikipedia_title)
            section_texts = [section["text"] for section in sections]
            raw_text = "\n\n".join([summary] + section_texts).strip()

            payload = {
                "entity_id": entity.entity_id,
                "name": entity.name,
                "title": title or entity.name,
                "wikipedia_title": entity.wikipedia_title,
                "url": f"https://en.wikipedia.org/wiki/{quote(entity.wikipedia_title)}",
                "entity_type": entity.type,
                "summary": summary.strip(),
                "sections": sections,
                "raw_text": raw_text,
            }
            cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return payload
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to fetch entity '%s' (%s): %s", entity.name, entity.wikipedia_title, exc)
            return None

    def _fetch_plain_extract(self, wikipedia_title: str) -> tuple[str, str]:
        params = {
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "explaintext": 1,
            "redirects": 1,
            "titles": wikipedia_title,
        }
        data = self._request_json(params, request_label=f"extract:{wikipedia_title}")
        pages = data.get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})
        title = page.get("title", wikipedia_title)
        extract = page.get("extract", "") or ""
        logger.info("Extract length: %s for %s", len(extract), wikipedia_title)
        return title, extract

    def _fetch_sections(self, wikipedia_title: str) -> list[dict[str, str]]:
        index_params = {
            "action": "parse",
            "format": "json",
            "page": wikipedia_title,
            "prop": "sections",
            "redirects": 1,
        }
        sections = self._request_json(
            index_params,
            request_label=f"sections-index:{wikipedia_title}",
        ).get("parse", {}).get("sections", [])

        output: list[dict[str, str]] = []
        # Limit section requests so ingestion cannot look stuck on a single page.
        max_sections = 20
        for section in sections:
            if len(output) >= max_sections:
                logger.info("Section limit reached (%s) for %s", max_sections, wikipedia_title)
                break
            idx = section.get("index")
            heading = (section.get("line") or "Untitled").strip()
            if not idx or self._is_excluded_section(heading):
                continue

            html_params = {
                "action": "parse",
                "format": "json",
                "page": wikipedia_title,
                "prop": "text",
                "section": idx,
                "redirects": 1,
            }
            try:
                html = self._request_json(
                    html_params,
                    request_label=f"section:{wikipedia_title}:{heading}",
                ).get("parse", {}).get("text", {}).get("*", "")
                text = self._html_to_text(html)
                if text:
                    output.append({"heading": heading, "text": text})
            except Exception as section_exc:  # noqa: BLE001
                logger.warning(
                    "Skipping section '%s' for %s due to error: %s",
                    heading,
                    wikipedia_title,
                    section_exc,
                )
                continue
        return output

    def _request_json(self, params: dict, request_label: str) -> dict:
        """Send MediaWiki request with headers, timeout and safe logging."""
        logger.info("Requesting Wikipedia API for %s", request_label)
        try:
            response = self.session.get(
                WIKI_API,
                params=params,
                timeout=20,
            )
        except requests.RequestException as exc:
            logger.error("Wikipedia request error: %s | params=%s", exc, params)
            raise

        logger.info("Wikipedia status code: %s for %s", response.status_code, request_label)
        if response.status_code >= 400:
            preview = (response.text or "")[:300].replace("\n", " ")
            logger.error(
                "Wikipedia request failed: status=%s | preview=%s | params=%s",
                response.status_code,
                preview,
                params,
            )
            response.raise_for_status()

        # Small delay helps avoid request bursts and temporary throttling.
        if self.request_delay_seconds > 0:
            time.sleep(self.request_delay_seconds)
        return response.json()

    @staticmethod
    def _is_excluded_section(heading: str) -> bool:
        normalized = heading.strip().lower()
        return any(keyword in normalized for keyword in EXCLUDED_SECTION_KEYWORDS)

    @staticmethod
    def _html_to_text(html: str) -> str:
        try:
            soup = BeautifulSoup(html, "lxml")
        except Exception:  # noqa: BLE001
            # Fallback to Python's built-in parser when lxml is missing.
            soup = BeautifulSoup(html, "html.parser")
        for node in soup(["sup", "table", "style", "script", "figure", "img"]):
            node.decompose()
        lines = [line.strip() for line in soup.get_text("\n").splitlines()]
        cleaned = [line for line in lines if line]
        return "\n".join(cleaned)
