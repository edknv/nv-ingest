# SPDX-FileCopyrightText: Copyright (c) 2024-25, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator that re-ranks retrieved documents using an LLM-based selection agent.

The selection logic lives in the private
:class:`~nemo_retriever._agentic.nemo_agent.SelectionAgent`. This operator adapts the
RRF-stage DataFrame into that library's inputs and applies a three-tier gate per
query: pass through the ReAct agent's ``final_results`` when present, otherwise
run the selection agent, otherwise fall back to the RRF ranking.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from nemo_retriever._agentic.nemo_agent import SelectionAgent, SelectionAgentConfig
from nemo_retriever._agentic.nemo_agent.atif import persist_atif_trajectory
from nemo_retriever._agentic.nemo_agent.llm import bind_query_id, bind_stage, create_llm, create_llm_config
from nemo_retriever._agentic.nemo_agent.pplx import _focused_text
from nemo_retriever._agentic.nemo_agent.results import ERROR_BAD_FINISH_REASON, AgentRunResult
from nemo_retriever.operators.abstract_operator import AbstractOperator
from nemo_retriever.operators.cpu_operator import CPUOperator

logger = logging.getLogger(__name__)

_LOG_PREVIEW_CHARS = 300
_LOG_DOC_ID_LIMIT = 20

#: Max LLM steps for the selection sub-agent (mirrors the reference workflow).
_SELECTION_MAX_STEPS = 10
COMPACT_TERMINAL_STAGE = "compact_terminal_selector"
COMPACT_TERMINAL_COMPLETION_TOKENS = 32_768
_NATIVE_POOL_MINIMUM = 480
_FULL_TEXT_DOCUMENTS = 8
_TEXT_CHARACTERS = 2400
_LEADING_CHARACTERS = 400
_TOTAL_TEXT_CHARACTERS = 300_000
_EXCERPT_SEPARATOR = "\n[…]\n"


def _preview_text(value: Any, *, limit: int = _LOG_PREVIEW_CHARS) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def _compact_documents(question: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    remaining = len(documents) - _FULL_TEXT_DOCUMENTS
    if remaining <= 0:
        return documents
    protected = sum(len(document["text"]) for document in documents[:_FULL_TEXT_DOCUMENTS])
    if protected >= _TOTAL_TEXT_CHARACTERS:
        return documents
    limit = min(_TEXT_CHARACTERS, (_TOTAL_TEXT_CHARACTERS - protected) // remaining)
    span = limit - _LEADING_CHARACTERS - len(_EXCERPT_SEPARATOR)
    terms = set(re.findall(r"\w{3,}", question.casefold()))
    compact = documents[:_FULL_TEXT_DOCUMENTS]
    for document in documents[_FULL_TEXT_DOCUMENTS:]:
        text = document["text"]
        if len(text) > limit:
            if span > 0:
                excerpt = _focused_text(terms, text[_LEADING_CHARACTERS:], span)
                text = text[:_LEADING_CHARACTERS] + _EXCERPT_SEPARATOR + excerpt
            else:
                text = text[:limit]
            document = {**document, "text": text}
        compact.append(document)
    return compact


class SelectionAgentOperator(AbstractOperator, CPUOperator):
    """Re-rank retrieved documents using an LLM-based selection agent.

    For each ``query_id`` group produced by :class:`RRFAggregatorOperator`, the
    operator applies a three-tier gate:

    1. **final_results** — if the ReAct agent produced a non-empty final list
       (recovered from ``react_final_rank``), pass those doc ids through.
    2. **selection_agent** — otherwise run
       :class:`~nemo_retriever._agentic.nemo_agent.SelectionAgent` over the RRF-ranked
       candidates (with the RRF scores arming its context-overflow shrink retry).
    3. **rrf** — if selection produced nothing (failure / empty), fall back to
       the top RRF-ranked candidates.

    Input DataFrame schema
    ----------------------
    query_id   : str  — unique query identifier
    query_text : str  — original query text shown to the LLM
    doc_id     : str  — candidate document identifier
    text       : str  — document text content shown to the LLM
    rrf_score        : float, optional — used to order candidates and as the
                       selection shrink-retry priority / RRF fallback
    react_final_rank : int, optional — ReAct final ordering (drives tier 1)
    (any additional columns are ignored)

    Output DataFrame schema
    -----------------------
    query_id      : str  — same ``query_id`` as the input
    doc_id        : str  — selected document ID
    rank          : int  — 1-indexed rank (1 = most relevant)
    message       : str  — always empty (retained for schema compatibility)
    result_source : str  — one of ``{"final_results", "selection_agent", "rrf"}``

    Parameters
    ----------
    llm_model : str
        Model identifier forwarded verbatim to the backend.
    invoke_url : str
        LLM endpoint. Forwarded as the LLM config's ``base_url``.
    top_k : int
        Number of documents to select per query. Defaults to ``10``.
    api_key : str, optional
        Literal API key **or** an ``"os.environ/VAR_NAME"`` reference.
    max_tokens : int, optional
        Per-request completion budget (the LLM config's ``max_completion_tokens``).
    max_steps : int
        Maximum selection-agent LLM steps per query. Defaults to ``10``.
    system_prompt_override : str, optional
        Forwarded as the selection agent's ``system_prompt`` (``None`` selects
        the packaged default selection prompt).
    text_truncation : int
        Maximum characters of each document's text passed to the agent.
        ``0`` disables truncation. Defaults to ``0``.
    parallel_tool_calls : bool, optional
        Forwarded as the LLM config's ``parallel_tool_calls`` (sent to the
        provider only when set).
    base_url : str, optional
        Deprecated alias for ``invoke_url``.
    reasoning_effort : str, optional
        Forwarded as the LLM config's ``reasoning_effort``.
    temperature : float, optional
        Forwarded as the LLM config's ``temperature`` (sent to the provider
        only when set).
    backend : {"callable", "litellm"}
        LLM backend to build. ``"callable"`` (default) drives an OpenAI-compatible
        completion callable: ``chat_completion_fn`` when supplied (the in-process
        vLLM adapter), otherwise the shared ``invoke_chat_completion_step`` HTTP
        client against ``invoke_url``.
    chat_completion_fn : callable, optional
        OpenAI-compatible completion callable (e.g. the local in-process vLLM
        adapter). When set, forwarded to the ``"callable"`` LLM backend.
    compact_terminal_rrf_fallback : bool
        Try compact evidence for eligible terminal pools and use RRF directly
        when the compact response reaches its completion limit.

    Notes
    -----
    The :class:`~nemo_retriever._agentic.nemo_agent.SelectionAgent` and LLM backend are
    built lazily on first ``process`` call so the operator stays reconstructable
    via ``get_constructor_kwargs``. ``select_sync`` performs one ``asyncio.run``
    per query and must not be called from inside a running event loop.
    """

    _NVIDIA_BUILD_ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"

    def __init__(
        self,
        *,
        llm_model: str,
        invoke_url: Optional[str] = None,
        top_k: int = 10,
        api_key: Optional[str] = None,
        max_tokens: Optional[int] = None,
        max_steps: int = _SELECTION_MAX_STEPS,
        system_prompt_override: Optional[str] = None,
        text_truncation: int = 0,
        parallel_tool_calls: Optional[bool] = None,
        base_url: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        temperature: Optional[float] = None,
        backend: str = "callable",
        chat_completion_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        compact_terminal_rrf_fallback: bool = False,
    ) -> None:
        super().__init__()
        self._llm_model = llm_model
        self._top_k = top_k
        self._api_key = api_key
        self._max_tokens = max_tokens
        self._max_steps = max_steps
        self._system_prompt_override = system_prompt_override
        self._text_truncation = text_truncation
        self._parallel_tool_calls = parallel_tool_calls
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort
        self._backend = backend
        # When set, an OpenAI-compatible completion callable (e.g. the in-process
        # local vLLM adapter). Forwarded to the "callable" LLM backend by _build_llm.
        self._chat_completion_fn = chat_completion_fn
        self._compact_terminal_rrf_fallback = compact_terminal_rrf_fallback

        if invoke_url is not None:
            self._invoke_url = invoke_url
        elif base_url is not None:
            import warnings

            warnings.warn(
                "SelectionAgentOperator: 'base_url' is deprecated, use 'invoke_url' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            self._invoke_url = base_url.rstrip("/") + "/v1/chat/completions"
        else:
            self._invoke_url = self._NVIDIA_BUILD_ENDPOINT

        # Built lazily on first process(); never part of the picklable ctor state.
        self._sel: Optional[SelectionAgent] = None
        self._compact_sel: Optional[SelectionAgent] = None

    # ------------------------------------------------------------------
    # private agent construction (lazy, memoized)
    # ------------------------------------------------------------------

    def _build_llm(self, *, compact: bool = False) -> Any:
        config = create_llm_config(
            self._backend,
            model=str(self._llm_model),
            base_url=self._invoke_url,
            api_key=self._api_key,
            reasoning_effort=self._reasoning_effort or None,
            temperature=self._temperature,
            parallel_tool_calls=self._parallel_tool_calls,
            max_completion_tokens=COMPACT_TERMINAL_COMPLETION_TOKENS if compact else self._max_tokens,
        )
        completion_fn = self._chat_completion_fn
        if self._backend == "callable" and completion_fn is None:
            # Remote run on the default backend: supply the shared chat-completions
            # client. Imported HERE and injected, never imported by the agent
            # library, which must not depend on the rest of nemo_retriever.
            from nemo_retriever.models.nim.chat_completions import invoke_chat_completion_step

            completion_fn = invoke_chat_completion_step
        kwargs = {"completion_fn": completion_fn} if completion_fn is not None else {}
        return create_llm(config, **kwargs)

    def _ensure_agent(self, *, compact: bool = False) -> SelectionAgent:
        agent = self._compact_sel if compact else self._sel
        if agent is not None:
            return agent
        agent = SelectionAgent(
            config=SelectionAgentConfig(
                target_top_k=int(self._top_k),
                extended_relevance=True,
                enable_think=False,
                end_tool_with_msg=False,
                shrink_attempts=2,
                max_steps=int(self._max_steps),
                on_error="never_raise",
                system_prompt=self._system_prompt_override,
            ),
            llm=self._build_llm(compact=compact),
            stage=COMPACT_TERMINAL_STAGE if compact else None,
        )
        if compact:
            self._compact_sel = agent
        else:
            self._sel = agent
        return agent

    def pop_query_usage(self, query_id: str) -> Dict[str, Any]:
        """Transfer the accumulated provider usage for one query to the caller.

        Parameters
        ----------
        query_id:
            Graph-assigned query ID used while executing the agent.

        Returns
        -------
        dict[str, Any]
            Stage-keyed provider usage, or an empty mapping when the agent has
            not been initialized or no usage was reported.

        Notes
        -----
        This operation removes the query's usage from the operator-owned
        backend. A second call for the same ID returns an empty mapping unless
        additional LLM calls have recorded new usage.
        """
        usage = {}
        for agent in (self._sel, self._compact_sel):
            if agent is not None:
                usage.update(agent.llm.pop_query_usage(str(query_id)))
        return usage

    # ------------------------------------------------------------------
    # AbstractOperator interface
    # ------------------------------------------------------------------

    def preprocess(self, data: Any, **kwargs: Any) -> pd.DataFrame:
        """Validate that *data* is a DataFrame with the required columns."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"SelectionAgentOperator expects a pd.DataFrame, got {type(data).__name__!r}.")
        required = {"query_id", "query_text", "doc_id", "text"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(
                f"Input DataFrame is missing required column(s): {sorted(missing)}. " f"Expected: {sorted(required)}."
            )
        return data.copy()

    def process(self, data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        """Apply the three-tier selection gate for each query group."""
        self._ensure_agent()
        rows: List[Dict[str, Any]] = []

        for query_id, group in data.groupby("query_id", sort=False):
            query_text = str(group["query_text"].iloc[0]) if "query_text" in group.columns else ""
            ordered = group.sort_values("rrf_score", ascending=False) if "rrf_score" in group.columns else group

            # Candidate documents in RRF-descending order, deduplicated (first wins),
            # plus the {doc_id: rrf_score} priority side-table (covers every candidate).
            documents: List[Dict[str, Any]] = []
            seen: set[str] = set()
            for _, row in ordered.iterrows():
                doc_id = str(row["doc_id"])
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                text = str(row["text"])
                if self._text_truncation and int(self._text_truncation) > 0:
                    text = text[: int(self._text_truncation)]
                documents.append({"id": doc_id, "text": text})
            scores: Optional[Dict[str, float]] = None
            if "rrf_score" in ordered.columns:
                scores = {str(row["doc_id"]): float(row["rrf_score"]) for _, row in ordered.iterrows()}

            logger.info(
                "SelectionAgentOperator: query=%s candidates=%d query=%r",
                query_id,
                len(documents),
                _preview_text(query_text),
            )

            # Tier 1: ReAct produced a final list (success or salvage) -> pass through.
            react_final = self._react_final_doc_ids(ordered)
            if react_final:
                doc_ids = list(react_final)
                result_source = "final_results"
            else:
                doc_ids = []
                result_source = ""
                # Tier 2: run the selection agent over the RRF candidates.
                if self._compact_terminal_rrf_fallback and self._top_k <= len(documents) < _NATIVE_POOL_MINIMUM:
                    doc_ids, result_source = self._try_compact(query_text, documents, scores, str(query_id))
                if documents and not doc_ids:
                    result = self._run_selection(query_text, documents, scores, str(query_id))
                    if result is not None and result.succeeded and result.final_doc_ids:
                        doc_ids = [str(d) for d in result.final_doc_ids][: int(self._top_k)]
                        result_source = "selection_agent"
                # Tier 3: fall back to the RRF ranking.
                if not doc_ids:
                    doc_ids = ordered["doc_id"].astype(str).drop_duplicates().head(int(self._top_k)).tolist()
                    result_source = "rrf"

            logger.info(
                "SelectionAgentOperator: query=%s result_source=%s selected=%s",
                query_id,
                result_source,
                doc_ids[:_LOG_DOC_ID_LIMIT],
            )
            for rank, doc_id in enumerate(doc_ids, 1):
                rows.append(
                    {
                        "query_id": query_id,
                        "doc_id": str(doc_id),
                        "rank": rank,
                        "message": "",
                        "result_source": result_source,
                    }
                )

        if not rows:
            return pd.DataFrame(columns=["query_id", "doc_id", "rank", "message", "result_source"])

        return pd.DataFrame(rows)

    def postprocess(self, data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        return data

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _react_final_doc_ids(self, ordered_group: pd.DataFrame) -> List[str]:
        """Recover the ReAct agent's final ranked doc ids from ``react_final_rank``.

        Returns an empty list when the ReAct agent produced no final results — the
        gate branches on non-emptiness, so the None-vs-empty distinction that the
        old code relied on is irrelevant here.
        """
        if "react_final_rank" not in ordered_group.columns:
            return []
        final_rows = ordered_group[ordered_group["react_final_rank"].notna()]
        if final_rows.empty:
            return []
        final_rows = final_rows.copy()
        final_rows["react_final_rank"] = final_rows["react_final_rank"].astype(int)
        doc_ids: List[str] = []
        for doc_id in final_rows.sort_values("react_final_rank")["doc_id"].astype(str):
            if doc_id and doc_id not in doc_ids:
                doc_ids.append(doc_id)
            if len(doc_ids) >= int(self._top_k):
                break
        return doc_ids

    def _run_selection(
        self,
        query_text: str,
        documents: List[Dict[str, Any]],
        scores: Optional[Dict[str, float]],
        query_id: str,
        *,
        compact: bool = False,
    ) -> Optional[AgentRunResult]:
        """Run the selection agent, returning None on an unexpected failure."""
        try:
            agent = self._ensure_agent(compact=True) if compact else self._ensure_agent()
            result = agent.select_sync(
                query_text,
                documents,
                scores=scores,
                query_id=query_id,
                raw_log_dir=None,
            )
            persist_atif_trajectory(result.atif_trace)
            return result
        except Exception as exc:  # production: fall back to RRF rather than crash
            logger.warning("SelectionAgentOperator: selection failed for query %r: %s", query_id, exc, exc_info=True)
            return None

    def _try_compact(
        self, query: str, documents: List[Dict[str, Any]], scores: Optional[Dict[str, float]], query_id: str
    ) -> tuple[List[str], str]:
        compact = _compact_documents(query, documents)
        if compact == documents:
            return [], ""
        result = self._run_selection(query, compact, scores, query_id, compact=True)
        candidates = [document["id"] for document in documents]
        ranks = result.final_doc_ids if result is not None and result.succeeded else []
        valid = len(ranks) == self._top_k and len(set(ranks)) == self._top_k and set(ranks) <= set(candidates)
        error = result.error if result is not None else None
        use_rrf = (
            error is not None and error.category == ERROR_BAD_FINISH_REASON
            and error.message == "LLM failed with finish_reason 'length'"
        )
        if self._compact_sel is not None:
            with bind_query_id(query_id), bind_stage(COMPACT_TERMINAL_STAGE):
                self._compact_sel.llm._record_usage({
                    "compact_selection_attempts": 1,
                    "valid_compact_rankings": int(valid),
                    "rrf_after_completion_length": int(use_rrf),
                })
        if valid:
            return ranks, "selection_agent"
        if use_rrf:
            return candidates[: self._top_k], "rrf"
        return [], ""
