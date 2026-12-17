# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in recovery tools for the native-answer benchmark."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing
from io import BytesIO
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


class _RecoveryError(ToolError):
    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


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
    "Choose OCR when the text layer is garbled or lacks the needed table layout. "
    "Use the returned evidence ID in log_answer citations if you rely on this result.",
    {
        "doc_id": {"type": "string", "description": "An ID from this query's results."},
        "region": {"type": "string", "enum": ["full", "left", "right"]},
        "view": {"type": "string", "enum": ["text", "ocr"]},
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
                key = path.stem.casefold()
                if key in self._pdfs:
                    raise ValueError(f"Ambiguous PDF basename in the recovery corpus: {path.stem}")
                self._pdfs[key] = path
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

    def open_page(self, hit, *, region="full", offset=0, view="text"):
        from pypdfium2 import PdfDocument, PdfiumError

        if view not in ("text", "ocr") or region not in ("full", "left", "right"):
            raise _RecoveryError("invalid_view", "Choose text or ocr, and region full, left, or right.")
        if type(offset) is not int or offset < 0:
            raise _RecoveryError("invalid_offset", "Use a nonnegative integer offset.")
        basename = hit.get("pdf_basename") or Path(str(hit.get("source") or "")).stem
        path = self._pdfs.get(str(basename).casefold())
        page_number = hit.get("page_number")
        if path is None:
            raise _RecoveryError("source_missing", "The original PDF is unavailable for this evidence.")
        if type(page_number) is not int or page_number < 1:
            raise _RecoveryError("page_missing", "The retrieved evidence has no valid PDF page number.")
        try:
            with _PDF_LOCK, closing(PdfDocument(path)) as pdf:
                if page_number > len(pdf):
                    raise _RecoveryError("page_out_of_range", "The retrieved page number is outside the original PDF.")
                page = pdf[page_number - 1]
                text_page = page.get_textpage()
                left, bottom, right, top = page.get_bbox()
                midpoint = (left + right) / 2
                if region == "left":
                    right = midpoint
                elif region == "right":
                    left = midpoint
                text = text_page.get_text_bounded(left=left, bottom=bottom, right=right, top=top)
                image = None
                if view == "ocr" or not text.strip():
                    width, height = page.get_size()
                    with closing(page.render(scale=min(3.0, 2400 / max(width, height)), grayscale=True)) as bitmap:
                        image = bitmap.to_pil().copy()
        except (OSError, PdfiumError) as exc:
            raise _RecoveryError("pdf_unreadable", "The original PDF page could not be read.") from exc
        fidelity = "pdf_text_layer"
        if image is not None:
            text = _ocr_page(image, region)
            fidelity = "ocr"
        excerpt = text[offset : offset + _MAX_PAGE_CHARS]
        if not excerpt.strip():
            raise _RecoveryError("no_text", "No PDF text is available in the requested region and offset.")
        return {
            **hit,
            "text": excerpt,
            "fidelity": fidelity,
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


def _ocr_page(image, region):
    executable = shutil.which("tesseract")
    if executable is None:
        raise _RecoveryError("ocr_unavailable", "Page OCR is unavailable on this runner.")
    width, height = image.size
    if region == "left":
        image = image.crop((0, 0, width // 2, height))
    elif region == "right":
        image = image.crop((width // 2, 0, width, height))
    with BytesIO() as pixels:
        image.save(pixels, format="PNG")
        try:
            result = subprocess.run(
                [executable, "stdin", "stdout", "--psm", "3" if region == "full" else "6"],
                input=pixels.getvalue(),
                capture_output=True,
                check=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            raise _RecoveryError("ocr_failed", "Page OCR failed.") from exc
    return result.stdout.decode("utf-8", errors="replace")


def load_fixed_pages(cfg, page_ids):
    """Read archived page identities from the pinned LanceDB snapshot without searching."""
    import lancedb

    from nemo_retriever.common.vdb.records import normalize_retrieval_results

    wanted = {page for pages in page_ids.values() for page in pages}
    found = {}
    if wanted:
        options = cfg.vdb_kwargs
        table = lancedb.connect(options["uri"]).open_table(options["table_name"])
        columns = [name for name in table.schema.names if name not in {"vector", "embedding"}]
        batches = table.search().select(columns).limit(None).to_batches(batch_size=256)
        for batch in batches:
            for hit in normalize_retrieval_results([batch.to_pylist()])[0]:
                page_id = hit.get("pdf_page") or hit.get("pdf_basename")
                if page_id in wanted:
                    found.setdefault(page_id, hit)
            if len(found) == len(wanted):
                break
        if missing := wanted - found.keys():
            raise ValueError(f"The pinned index lacks {len(missing)} archived evidence pages.")
    return {qid: [(page_id, found[page_id]) for page_id in pages] for qid, pages in page_ids.items()}


class RecoveryAgent(Agent):
    def __init__(self, *, corpus, hit_cache, hit_cache_lock, fixed_search=False, **kwargs):
        self._corpus = corpus
        self._hit_cache = hit_cache
        self._hit_cache_lock = hit_cache_lock
        tool = corpus.tool if corpus is not None else None
        super().__init__(tool_overrides={tool.name: tool} if tool is not None else None, **kwargs)
        if fixed_search:
            # The existing prologue still supplies the frozen hits, but the model
            # cannot issue new searches or change their order.
            del self._tool_map[self._retrieve_tool.name]
            self._tool_specs = [entry.spec for entry in self._tool_map.values()]
            instruction = "Answer the question using the supplied evidence and submit citations with log_answer."
            if tool is _OPEN:
                instruction += (
                    " Use open_evidence with an exact supplied evidence ID when text is incomplete or garbled."
                )
            elif tool is _LEXICAL:
                instruction += " Use search_lexical to look up distinctive terms missing from the supplied evidence."
            self._system_msg["content"] = [{"type": "text", "text": instruction}]

    async def _dispatch_tool_call(self, state, fn_name, fn_kwargs):
        if self._corpus is None or fn_name != self._corpus.tool.name:
            return await super()._dispatch_tool_call(state, fn_name, fn_kwargs)

        entry = {"tool_name": fn_name, "query_type": "recovery", "input": fn_kwargs, "output": []}
        prior_calls = sum(call.get("query_type") == "recovery" for call in state.retrieval_log)
        state.retrieval_log.append(entry)
        qid = str(get_query_id())
        try:
            if prior_calls >= _MAX_CALLS_PER_TOOL:
                raise _RecoveryError("budget_exhausted", "Recovery call budget exhausted. Use the evidence gathered.")
            if fn_name == "open_evidence":
                doc_id = fn_kwargs.get("doc_id")
                if not isinstance(doc_id, str) or doc_id not in state.retrieved_docs:
                    raise _RecoveryError("unknown_evidence_id", "Provide a document ID returned in this query.")
                with self._hit_cache_lock:
                    hit = self._hit_cache.get((qid, doc_id))
                if hit is None:
                    raise _RecoveryError("missing_hit", "The selected evidence is unavailable.")
                page_options = {key: value for key, value in fn_kwargs.items() if key != "doc_id"}
                hits = [self._corpus.open_page(hit, **page_options)]
            else:
                hits = self._corpus.search(excluded=state.exclude_docs, **fn_kwargs)
        except (TypeError, ToolError) as exc:
            entry["status"] = "error"
            entry["failure_reason"] = getattr(exc, "reason", "invalid_arguments")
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
