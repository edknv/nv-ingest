# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in recovery tools for the native-answer benchmark."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

from nemo_retriever._agentic.nemo_agent import Agent, BaseTool, ToolError
from nemo_retriever._agentic.nemo_agent.llm import get_query_id
from nemo_retriever._agentic.nemo_agent.tools.base_tool import tool_error_text

_MAX_CALLS_PER_TOOL = 4
_MAX_PAGE_CHARS = 6_000
_MAX_LEXICAL_HITS = 5
_PDF_LOCK = Lock()  # PDFium calls must be serialized across documents.


class _RecoveryTool(BaseTool):
    def __init__(self, name, description, parameters, required):
        self._schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": parameters,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    def _spec(self):
        return self._schema


_OPEN = _RecoveryTool(
    "open_evidence",
    "Read original PDF page text for a previously retrieved hit when the indexed text is "
    "incomplete or the table columns are interleaved. Select left or right for two-column pages. "
    "Use the returned evidence ID in log_answer citations if you rely on this result.",
    {
        "doc_id": {"type": "string", "description": "An ID from this query's results."},
        "region": {"type": "string", "enum": ["full", "left", "right"]},
        "offset": {"type": "integer", "minimum": 0, "description": "Character offset within this region."},
    },
    ["doc_id"],
)

_LEXICAL = _RecoveryTool(
    "search_lexical",
    "Search the same corpus for distinctive terms when semantic search misses a name, "
    "date, or identifier. Use the returned evidence IDs in log_answer citations if you rely on them.",
    {"query": {"type": "string", "description": "Distinctive terms or identifiers to look up."}},
    ["query"],
)


class RecoveryCorpus:
    """Read only the benchmark's materialized corpus, never a model-supplied path."""

    def __init__(self, root: Path, arm: str):
        self.root = root
        self.arm = arm
        self._temp = None
        self._pdfs = {}
        self._db_path = None

    @property
    def tool(self):
        return _OPEN if self.arm == "open_evidence" else _LEXICAL

    def __enter__(self):
        if self.arm == "open_evidence":
            for path in sorted(self.root.rglob("*.pdf")):
                if path.stem in self._pdfs:
                    raise ValueError(f"Ambiguous PDF basename in the recovery corpus: {path.stem}")
                self._pdfs[path.stem] = path
            if not self._pdfs:
                raise ValueError("open_evidence requires the materialized benchmark PDFs")
            return self
        if self.arm != "search_lexical":
            raise ValueError(f"Unknown recovery arm: {self.arm}")

        paths = sorted(self.root.glob("*.txt"))
        if not paths:
            raise ValueError("search_lexical requires the materialized benchmark text corpus")
        self._temp = TemporaryDirectory(prefix="retriever-lexical-")
        self._db_path = Path(self._temp.name) / "corpus.sqlite"
        try:
            with closing(sqlite3.connect(self._db_path)) as db, db:
                db.execute("CREATE VIRTUAL TABLE corpus USING fts5(doc_id UNINDEXED, text)")
                db.executemany(
                    "INSERT INTO corpus VALUES (?, ?)",
                    ((path.stem, path.read_text(encoding="utf-8")) for path in paths),
                )
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        if self._temp is not None:
            self._temp.cleanup()

    def open_page(self, hit, *, region="full", offset=0):
        from pypdfium2 import PdfDocument, PdfiumError

        if region not in ("full", "left", "right") or type(offset) is not int or offset < 0:
            raise ToolError("Use region full, left, or right and a nonnegative integer offset.")
        basename = hit.get("pdf_basename") or Path(str(hit.get("source") or "")).stem
        path = self._pdfs.get(basename)
        page_number = hit.get("page_number")
        if path is None or not isinstance(page_number, int) or page_number < 1:
            raise ToolError("The original PDF and page number are unavailable for this evidence.")
        try:
            with _PDF_LOCK, closing(PdfDocument(path)) as pdf:
                if page_number > len(pdf):
                    raise ToolError("The retrieved page number is outside the original PDF.")
                page = pdf[page_number - 1]
                text_page = page.get_textpage()
                left, bottom, right, top = page.get_bbox()
                midpoint = (left + right) / 2
                if region == "left":
                    right = midpoint
                elif region == "right":
                    left = midpoint
                text = text_page.get_text_bounded(left=left, bottom=bottom, right=right, top=top)
        except (OSError, PdfiumError) as exc:
            raise ToolError("The original PDF page could not be read.") from exc
        excerpt = text[offset : offset + _MAX_PAGE_CHARS]
        if not excerpt.strip():
            raise ToolError("No PDF text is available in the requested region and offset.")
        return {
            **hit,
            "text": excerpt,
            "fidelity": "pdf_text_layer",
            "region": region,
            "offset": offset,
            "next_offset": offset + len(excerpt) if offset + len(excerpt) < len(text) else None,
        }

    def search(self, *, query, excluded):
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ToolError("Provide a nonempty query of at most 500 characters.")
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))[:16]
        if not terms:
            raise ToolError("Provide at least one searchable term.")
        match = " OR ".join(f'"{term}"' for term in terms)
        hits = []
        with closing(sqlite3.connect(self._db_path)) as db:
            rows = db.execute(
                "SELECT doc_id, snippet(corpus, 1, '', '', ' … ', 64) "
                "FROM corpus WHERE corpus MATCH ? ORDER BY rank, doc_id",
                (match,),
            )
            for doc_id, text in rows:
                if doc_id in excluded:
                    continue
                hits.append({"pdf_basename": doc_id, "text": text, "fidelity": "corpus_text"})
                if len(hits) == _MAX_LEXICAL_HITS:
                    break
        return hits


class RecoveryAgent(Agent):
    def __init__(self, *, corpus, hit_cache, hit_cache_lock, **kwargs):
        self._corpus = corpus
        self._hit_cache = hit_cache
        self._hit_cache_lock = hit_cache_lock
        tool = corpus.tool
        super().__init__(tool_overrides={tool.name: tool}, **kwargs)

    async def _dispatch_tool_call(self, state, fn_name, fn_kwargs):
        if fn_name != self._corpus.tool.name:
            return await super()._dispatch_tool_call(state, fn_name, fn_kwargs)

        entry = {"tool_name": fn_name, "query_type": "recovery", "input": fn_kwargs, "output": []}
        prior_calls = sum(call.get("query_type") == "recovery" for call in state.retrieval_log)
        state.retrieval_log.append(entry)
        qid = str(get_query_id())
        try:
            if prior_calls >= _MAX_CALLS_PER_TOOL:
                raise ToolError("Recovery call budget exhausted. Use the evidence already gathered.")
            if fn_name == "open_evidence":
                doc_id = fn_kwargs.get("doc_id")
                if not isinstance(doc_id, str) or doc_id not in state.retrieved_docs:
                    raise ToolError("Provide a document ID returned earlier in this query.")
                with self._hit_cache_lock:
                    hit = self._hit_cache.get((qid, doc_id))
                if hit is None:
                    raise ToolError("The selected evidence is unavailable.")
                page_options = {key: value for key, value in fn_kwargs.items() if key != "doc_id"}
                hits = [self._corpus.open_page(hit, **page_options)]
            else:
                hits = self._corpus.search(excluded=state.exclude_docs, **fn_kwargs)
        except (TypeError, ToolError) as exc:
            entry["status"] = "error"
            return [{"type": "text", "text": tool_error_text(fn_name, exc)}], False

        evidence = []
        for rank, hit in enumerate(hits, start=1):
            alias = f"recovery-{uuid4().hex[:12]}"
            with self._hit_cache_lock:
                self._hit_cache[(qid, alias)] = hit
            state.retrieved_docs.add(alias)
            entry["output"].append({"id": alias, "score": 1 / rank})
            evidence.append(
                {
                    "id": alias,
                    **{
                        key: hit[key]
                        for key in (
                            "text",
                            "pdf_basename",
                            "page_number",
                            "fidelity",
                            "region",
                            "offset",
                            "next_offset",
                        )
                        if key in hit
                    },
                }
            )
        entry["status"] = "ok" if hits else "no_matches"
        return [{"type": "text", "text": json.dumps({"status": entry["status"], "evidence": evidence})}], False
