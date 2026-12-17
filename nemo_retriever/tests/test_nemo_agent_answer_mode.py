# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Answer mode: the ``log_answer`` end tool and the result fields it fills.

Run with:
    cd nemo_retriever && uv run pytest tests/test_nemo_agent_answer_mode.py -v
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from nemo_retriever._agentic.nemo_agent import (
    Agent,
    AgentConfig,
    LogAnswer,
    ToolError,
    create_retrieve_tool,
)
from nemo_retriever._agentic.nemo_agent.llm import create_llm, create_llm_config

_ANSWER = "The capacity is 42 GB."
_CITATIONS = ["doc_1", "doc_2"]


def _tool_call_response(name: str, args: dict) -> dict:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-end",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


def _run(config: AgentConfig, end_call: str, end_args: dict, seen: list | None = None):
    """Run one agent step whose only LLM reply is the given end-tool call."""

    def completion(**kwargs):
        if seen is not None:
            seen.append(kwargs)
        return _tool_call_response(end_call, end_args)

    agent = Agent(
        config=config,
        llm=create_llm(create_llm_config("callable", model="test-model"), completion_fn=completion),
        retrieve_tool=create_retrieve_tool(
            "default",
            lambda _query, _top_k: [
                {"id": doc_id, "text": f"Evidence from {doc_id}", "score": 1.0} for doc_id in _CITATIONS
            ],
        ),
    )
    return agent.run_sync("How much capacity?", query_id="q1")


def _answer_config() -> AgentConfig:
    return AgentConfig(mode="answer", user_msg_type="with_results", on_error="never_raise")


def _offered_tool_names(call_kwargs: dict) -> set:
    return {spec["function"]["name"] for spec in call_kwargs["tools"]}


def test_compact_repeat_hit_sends_evidence_when_the_first_hit_has_no_passage():
    requests = []

    def completion(**kwargs):
        requests.append(kwargs["messages"])
        if len(requests) < 3:
            return _tool_call_response("retrieve", {"query": "follow-up"})
        return _tool_call_response("log_answer", {"answer": _ANSWER, "citations": ["doc_1"], "message": "Found it."})

    def retrieve(query, _top_k):
        return [{"id": "doc_1", "score": 1.0, "text": _ANSWER if query == "follow-up" else ""}]

    agent = Agent(
        config=AgentConfig(mode="answer", compact_repeat_hits=True),
        llm=create_llm(create_llm_config("callable", model="test-model"), completion_fn=completion),
        retrieve_tool=create_retrieve_tool("default", retrieve),
    )
    result = agent.run_sync("How much capacity?")
    assert result.succeeded
    assert json.loads(requests[1][-1]["content"]) == {"id": "doc_1", "score": 1.0, "text": _ANSWER}
    assert json.loads(requests[2][-1]["content"]) == {"id": "doc_1", "score": 1.0, "seen": True}


class TestAnswerModeRun:
    """End-to-end: an answer-mode agent ends via ``log_answer``."""

    def test_answer_mode_offers_log_answer_instead_of_final_results(self):
        seen: list = []
        _run(
            _answer_config(),
            "log_answer",
            {"answer": _ANSWER, "citations": _CITATIONS, "message": "Found it."},
            seen=seen,
        )
        names = _offered_tool_names(seen[0])
        assert "log_answer" in names
        assert "final_results" not in names

    def test_answer_and_citations_are_exposed_on_the_result(self):
        result = _run(
            _answer_config(),
            "log_answer",
            {"answer": _ANSWER, "citations": _CITATIONS, "message": "Found it."},
        )
        assert result.succeeded
        assert result.answer == _ANSWER
        assert result.citations == _CITATIONS
        assert result.end_payload == {"answer": _ANSWER, "citations": _CITATIONS, "message": "Found it."}
        assert result.final_doc_ids == []

    def test_no_supporting_document_stays_an_empty_list(self):
        result = _run(
            _answer_config(),
            "log_answer",
            {"answer": _ANSWER, "citations": [], "message": "Nothing supports this."},
        )
        assert result.succeeded
        assert result.citations == []

    def test_unknown_string_citation_is_not_salvaged_from_malformed_call(self):
        result = _run(
            AgentConfig(
                mode="answer",
                user_msg_type="with_results",
                on_error="never_raise",
                max_steps=1,
            ),
            "log_answer",
            {"answer": _ANSWER, "citations": ["ghost", 42], "message": "Malformed citation list."},
        )

        assert not result.succeeded
        assert result.error is not None
        assert result.error.category == "max_steps"
        assert result.citations is None
        assert result.end_payload is None

    def test_answer_mode_normalizes_select_only_prompt_settings(self):
        llm = create_llm(
            create_llm_config("callable", model="test-model"),
            completion_fn=lambda **_kwargs: _tool_call_response(
                "log_answer",
                {"answer": _ANSWER, "citations": []},
            ),
        )
        retrieve_tool = create_retrieve_tool("default", lambda _query, _top_k: [])

        with patch(
            "nemo_retriever._agentic.nemo_agent.agent.render_system_prompt",
            return_value="answer prompt",
        ) as render_prompt:
            Agent(
                config=AgentConfig(
                    mode="answer",
                    enforce_top_k=True,
                    target_top_k=99,
                    end_tool_with_msg=False,
                ),
                llm=llm,
                retrieve_tool=retrieve_tool,
            )

        assert render_prompt.call_args.kwargs["enforce_top_k"] is False
        assert render_prompt.call_args.kwargs["top_k"] is None

    def test_select_mode_leaves_answer_and_citations_unset(self):
        result = _run(
            AgentConfig(mode="select", target_top_k=1, user_msg_type="simple", on_error="never_raise"),
            "final_results",
            {"doc_ids": ["d1"], "search_successful": "true", "message": "Selected d1."},
        )
        assert result.succeeded
        assert result.answer is None
        assert result.citations is None
        assert result.final_doc_ids == ["d1"]


class TestLogAnswerSpec:
    """The tool spec the model sees."""

    def test_answer_citations_and_message_are_required_by_default(self):
        spec = LogAnswer().spec["function"]
        assert spec["name"] == "log_answer"
        assert set(spec["parameters"]["required"]) == {"answer", "citations", "message"}

    def test_message_is_dropped_when_disabled(self):
        spec = LogAnswer(include_msg=False).spec["function"]
        assert spec["parameters"]["required"] == ["answer", "citations"]
        assert "message" not in spec["parameters"]["properties"]

    def test_citations_is_declared_as_a_string_array(self):
        citations = LogAnswer().spec["function"]["parameters"]["properties"]["citations"]
        assert citations["type"] == "array"
        assert citations["items"] == {"type": "string"}


class TestLogAnswerValidation:
    """``_validate_payload`` is the contract; ``try_end`` is how the loop reaches it."""

    def test_valid_call_returns_the_payload(self):
        assert LogAnswer()._validate_payload(answer=_ANSWER, citations=_CITATIONS, message="ok") == {
            "answer": _ANSWER,
            "citations": _CITATIONS,
            "message": "ok",
        }

    def test_message_is_omitted_when_not_supplied(self):
        assert LogAnswer(include_msg=False)._validate_payload(answer=_ANSWER, citations=["d1"]) == {
            "answer": _ANSWER,
            "citations": ["d1"],
        }

    def test_citations_are_stripped_deduped_and_blanks_dropped(self):
        payload = LogAnswer(include_msg=False)._validate_payload(
            answer=_ANSWER, citations=[" doc_1 ", "doc_2", "doc_1", "  ", "doc_2"]
        )
        assert payload["citations"] == ["doc_1", "doc_2"]

    def test_empty_citations_list_is_allowed(self):
        payload = LogAnswer(include_msg=False)._validate_payload(answer=_ANSWER, citations=[])
        assert payload["citations"] == []

    def test_omitting_citations_is_a_type_error(self):
        with pytest.raises(TypeError):
            LogAnswer(include_msg=False)._validate_payload(answer=_ANSWER)

    def test_non_list_citations_is_a_type_error(self):
        with pytest.raises(TypeError):
            LogAnswer(include_msg=False)._validate_payload(answer=_ANSWER, citations="doc_1")

    def test_non_string_citation_items_is_a_type_error(self):
        with pytest.raises(TypeError):
            LogAnswer(include_msg=False)._validate_payload(answer=_ANSWER, citations=["doc_1", 2])

    @pytest.mark.parametrize("answer", ["", "   "])
    def test_blank_answer_is_recoverable_error(self, answer):
        with pytest.raises(ToolError):
            LogAnswer(include_msg=False)._validate_payload(answer=answer, citations=[])

    def test_non_string_answer_is_a_type_error(self):
        with pytest.raises(TypeError):
            LogAnswer(include_msg=False)._validate_payload(answer=["not", "a", "string"], citations=[])

    def test_missing_message_is_a_type_error(self):
        with pytest.raises(TypeError):
            LogAnswer()._validate_payload(answer=_ANSWER, citations=_CITATIONS)

    def test_try_end_reports_invalid_calls_without_raising(self):
        payload, text = LogAnswer(include_msg=False).try_end(answer=_ANSWER)
        assert payload is None
        assert "log_answer" in text


class TestLogAnswerSalvage:
    """A failed run still surfaces the model's last answer attempt."""

    def test_answer_and_citations_are_salvaged_from_an_invalid_call(self):
        assert LogAnswer().salvage_payload({"answer": _ANSWER, "citations": [" doc_1 ", ""], "message": "m"}) == {
            "answer": _ANSWER,
            "citations": ["doc_1"],
            "message": "m",
        }

    def test_explicit_empty_citations_are_preserved_when_salvaging_answer(self):
        assert LogAnswer().salvage_payload({"answer": _ANSWER, "citations": []}) == {
            "answer": _ANSWER,
            "citations": [],
        }

    def test_message_alone_salvages_nothing(self):
        assert LogAnswer().salvage_payload({"message": "no answer here"}) is None

    def test_citations_alone_salvages_nothing(self):
        assert LogAnswer().salvage_payload({"citations": ["doc_1"]}) is None


def test_open_evidence_cites_the_recovered_pdf_page(tmp_path, monkeypatch):
    from pathlib import Path
    from shutil import copyfile
    from threading import Lock

    from nemo_retriever.query._recovery_experiment import RecoveryAgent, RecoveryCorpus

    pdf = Path(__file__).resolve().parents[2] / "data" / "woods_frost.pdf"
    copyfile(pdf, tmp_path / "source.pdf")
    cache = {("q1", "source_1"): {"pdf_basename": "source", "page_number": 1, "text": "Indexed preview"}}
    evidence_ids = []

    def completion(**kwargs):
        if kwargs["messages"][-1]["role"] != "tool":
            assert "open_evidence" in _offered_tool_names(kwargs)
            return _tool_call_response("open_evidence", {"doc_id": "source_1"})
        (evidence,) = json.loads(kwargs["messages"][-1]["content"])["evidence"]
        assert evidence["fidelity"] == "pdf_text_layer"
        assert evidence["text"] != "Indexed preview"
        evidence_ids.append(evidence["id"])
        return _tool_call_response("log_answer", {"answer": "The answer", "citations": evidence_ids})

    async def retrieve(_query, _top_k):
        return [{"id": "source_1", "text": "Indexed preview", "score": 1}]

    llm = create_llm(create_llm_config("callable", model="test-model"), completion_fn=completion)

    async def complete_async(messages, tools=None, **kwargs):
        return llm._completion_impl(messages, tools, **kwargs)

    monkeypatch.setattr(llm, "_acompletion_impl", complete_async)
    with RecoveryCorpus(tmp_path, "open_evidence") as corpus:
        agent = RecoveryAgent(
            corpus=corpus,
            hit_cache=cache,
            hit_cache_lock=Lock(),
            config=AgentConfig(mode="answer", max_steps=2, end_tool_with_msg=False, on_error="raise_all"),
            llm=llm,
            retrieve_tool=create_retrieve_tool("default", retrieve),
        )
        result = agent.run_sync("Which passage?", query_id="q1")
    assert result.succeeded
    assert result.citations == evidence_ids
    assert result.retrieval_log[-1]["output"][0]["id"] == evidence_ids[0]
    assert cache[("q1", evidence_ids[0])]["pdf_basename"] == "source"


def test_search_lexical_returns_matching_corpus_text_and_respects_exclusions(tmp_path):
    from nemo_retriever.query._recovery_experiment import RecoveryCorpus

    (tmp_path / "doc-1.txt").write_text("The exception for XYZ-307 is documented here.", encoding="utf-8")
    (tmp_path / "doc-2.txt").write_text("The default applies to otherwise similar documents.", encoding="utf-8")
    with RecoveryCorpus(tmp_path, "search_lexical") as corpus:
        results = corpus.search(query="XYZ-307", excluded=set())
        assert [result["pdf_basename"] for result in results] == ["doc-1"]
        assert "XYZ-307" in results[0]["text"]
        assert corpus.search(query="XYZ-307", excluded={"doc-1"}) == []


def test_open_evidence_uses_bounded_ocr_for_scanned_pdf(tmp_path, monkeypatch):
    from pathlib import Path
    from shutil import copyfile
    from types import SimpleNamespace

    from nemo_retriever.query import _recovery_experiment as recovery

    pdf = Path(__file__).resolve().parents[2] / "data" / "scanned_only.pdf"
    copyfile(pdf, tmp_path / "source.pdf")
    monkeypatch.setattr(recovery.shutil, "which", lambda _: "tesseract")

    def ocr(command, *, input, capture_output, check, timeout):
        assert command == ["tesseract", "stdin", "stdout", "--psm", "6"]
        assert input.startswith(b"\x89PNG")
        assert capture_output and check and timeout == 30
        return SimpleNamespace(stdout=b"Recovered row and value.")

    monkeypatch.setattr(recovery.subprocess, "run", ocr)
    with recovery.RecoveryCorpus(tmp_path, "open_evidence") as corpus:
        hit = corpus.open_page({"pdf_basename": "Source", "page_number": 1}, region="left")
    assert hit["fidelity"] == "ocr"
    assert hit["text"] == "Recovered row and value."
