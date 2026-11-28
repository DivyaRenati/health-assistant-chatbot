"""Live client for the NIH National Library of Medicine MedlinePlus Health Topics API."""
from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import requests

from . import config

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-zA-Z]+")
_STOPWORDS = {
    "i", "me", "my", "have", "had", "has", "am", "is", "are", "was", "were", "be", "been",
    "a", "an", "the", "and", "or", "but", "for", "with", "since", "from", "of", "in", "on",
    "at", "to", "it", "this", "that", "very", "really", "mild", "severe", "bad", "some",
    "feeling", "feel", "getting", "got", "last", "past", "day", "days", "week", "weeks",
    "hour", "hours", "today", "yesterday", "two", "three", "four", "five", "one", "also",
}


def extract_search_terms(text: str) -> list[str]:
    """Extract concise medical/symptom keywords from a conversational user message."""
    seen: set[str] = set()
    terms: list[str] = []
    for word in _WORD_RE.findall(text.lower()):
        if len(word) > 2 and word not in _STOPWORDS and word not in seen:
            seen.add(word)
            terms.append(word)
    return terms


@dataclass(frozen=True)
class HealthTopic:
    title: str
    url: str
    organization: str
    summary: str


def _strip_html(text: str) -> str:
    cleaned = _TAG_RE.sub(" ", html.unescape(text or ""))
    return _WS_RE.sub(" ", cleaned).strip()


def parse_medlineplus_xml(xml_text: str, max_summary_chars: int = 700) -> list[HealthTopic]:
    """Parse MedlinePlus XML search response into structured HealthTopic records."""
    root = ET.fromstring(xml_text)
    topics: list[HealthTopic] = []
    for doc in root.findall(".//document"):
        url = doc.attrib.get("url", "").strip()
        fields: dict[str, str] = {}
        for content in doc.findall("content"):
            name = content.attrib.get("name", "")
            value = "".join(content.itertext())
            if name and value:
                fields[name] = _strip_html(value)
        title = fields.get("title", "").strip()
        summary = fields.get("FullSummary") or fields.get("snippet") or ""
        if len(summary) > max_summary_chars:
            summary = summary[:max_summary_chars].rsplit(" ", 1)[0] + "..."
        if title:
            topics.append(
                HealthTopic(
                    title=title,
                    url=url,
                    organization=fields.get("organizationName", "NIH MedlinePlus"),
                    summary=summary,
                )
            )
    return topics


def _query_api(term: str, limit: int) -> list[HealthTopic]:
    try:
        resp = requests.get(
            config.MEDLINEPLUS_API_URL,
            params={"db": "healthTopics", "term": term, "retmax": limit},
            timeout=config.MEDLINEPLUS_TIMEOUT_S,
        )
        resp.raise_for_status()
        return parse_medlineplus_xml(resp.text)
    except (requests.RequestException, ET.ParseError):
        return []


def search_medlineplus(query: str, max_results: int | None = None) -> list[HealthTopic]:
    """Query NIH MedlinePlus Health Topics using extracted symptom terms with fallback."""
    query = query.strip()
    if not query:
        return []
    limit = max_results or config.MEDLINEPLUS_MAX_RESULTS
    terms = extract_search_terms(query)
    # MedlinePlus uses AND matching; try concise keyword groups from most specific to broader
    candidates = []
    if terms:
        candidates.append(" ".join(terms[:4]))
        if len(terms) > 2:
            candidates.append(" ".join(terms[:2]))
        candidates.append(terms[0])
    else:
        candidates.append(query)

    for candidate in dict.fromkeys(candidates):
        topics = _query_api(candidate, limit)
        if topics:
            return topics
    return []


def format_topics_for_prompt(topics: list[HealthTopic]) -> str:
    """Format retrieved MedlinePlus topics into a compact context block for the LLM."""
    if not topics:
        return "No MedlinePlus articles were retrieved for this query."
    blocks = []
    for idx, t in enumerate(topics, start=1):
        blocks.append(f"[{idx}] {t.title} ({t.organization})\nURL: {t.url}\nSummary: {t.summary}")
    return "\n\n".join(blocks)
