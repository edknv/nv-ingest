# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from importlib import import_module
from io import BytesIO

import pytest
from nemo_retriever._agentic.nemo_agent import pplx
from nemo_retriever._agentic.nemo_agent.llm import get_stage
from nemo_retriever._agentic.nemo_agent.llm.usage import normalize_usage_breakdown
from nemo_retriever.operators.graph_ops.react_agent_operator import ReActAgentOperator
from nemo_retriever.query.options import QueryAgenticOptions, QueryRequest
from nemo_retriever.query.workflow import build_agentic_config
from typer.testing import CliRunner

IDS = [f"doc-{i}" for i in range(10)]
DECIDER = "http://localhost:8000"


def _completion(content, *, tool=None, usage=None):
    message = {"role": "assistant", "content": content, "reasoning_content": "reasoned"}
    if tool is not None:
        name, args = tool
        message["tool_calls"] = [
            {
                "id": "call",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args),
                },
            }
        ]
    return {"choices": [{"message": message, "finish_reason": "tool_calls" if tool else "stop"}], "usage": usage}


def _run(
    monkeypatch,
    *,
    local_score,
    recheck_score=0.9,
    early_usage=True,
    invalid_ranking=False,
    native_finish=35,
    enable_pplx=True,
    fallback_turn=None,
    cost_increase_after=3,
    ultra_only=False,
):
    calls, decision_turns, evidence = [], [], {}
    native_count = 0

    def decide(url, body):
        assert not ultra_only
        assert url == DECIDER
        request = json.loads(body)
        assert request.pop("model") == "pplx-decider-v1.2"
        turn = request["state"]["completed_hosted_turns"]
        decision_turns.append(turn)
        evidence[turn] = request
        if local_score is None:
            raise OSError("decision service unavailable")
        score = local_score(turn) if callable(local_score) else local_score
        return score, {"input_tokens": 200, "output_tokens": 2, "cached_tokens": 0}

    def complete(messages, tools, **kwargs):
        nonlocal native_count
        stage = get_stage()
        calls.append((stage, messages, tools))
        usage = {"prompt_tokens": 100, "completion_tokens": 10}
        if early_usage:
            usage["prompt_tokens_details"] = {"cached_tokens": 0}
        if stage in {"ultra_adaptive_evidence_check", "ultra_only_evidence_check"}:
            if ultra_only:
                assert kwargs["max_retries"] == kwargs["max_429_retries"] == 1
            turn = json.loads(messages[-1]["content"])["state"]["completed_hosted_turns"]
            score = recheck_score(turn) if callable(recheck_score) else recheck_score
            if score is None:
                raise OSError("provider unavailable")
            return _completion(
                json.dumps({"evidence_complete": score, "further_search_low_value": 0.8}), usage=usage
            )
        if stage == "pplx_compact_finalize":
            ids = IDS[::-1] if not invalid_ranking else IDS[:-1] + ["not-retrieved"]
        else:
            assert stage == "main_agent"
            native_count += 1
            usage["prompt_tokens"] = 200 if native_count > cost_increase_after else 100
            if native_count < native_finish:
                return _completion(None, tool=("retrieve", {"query": f"clue {native_count}"}), usage=usage)
            ids = IDS
        return _completion(None, tool=("final_results", {"doc_ids": ids, "search_successful": "true"}), usage=usage)

    monkeypatch.setattr(pplx, "_pplx_decide", decide)
    operator = ReActAgentOperator(
        llm_model="fixture",
        retriever_fn=lambda *_: [{"doc_id": doc, "score": 1.0, "text": f"Evidence for {doc}"} for doc in IDS],
        max_steps=36,
        pplx_decision_url=DECIDER if enable_pplx and not ultra_only else None,
        pplx_fallback_turn=fallback_turn,
        ultra_only_evidence_check=ultra_only,
        chat_completion_fn=complete,
    )
    result = operator._ensure_agent().run_sync("Question", query_id="q")
    return result, calls, decision_turns, evidence, operator.pop_query_usage("q")


def test_early_decline_recheck_uses_exact_evidence_and_keeps_usage_separate(monkeypatch):
    result, calls, turns, evidence, usage = _run(monkeypatch, local_score=0.0)
    assert result.succeeded and result.final_doc_ids == IDS[::-1]
    assert turns == [6]
    assert [stage for stage, _, _ in calls] == ["main_agent"] * 6 + [
        "ultra_adaptive_evidence_check",
        "pplx_compact_finalize",
    ]
    _, recheck, tools = calls[-2]
    assert not tools and json.loads(recheck[-1]["content"]) == evidence[6]
    _, compact, tools = calls[-1]
    assert tools == calls[0][2] and len(compact) == 3
    compact_data = json.loads(compact[1]["content"].split("\n", 1)[1])
    assert {row["doc_id"] for row in compact_data["candidates"]} == set(IDS)
    assert any(message.get("reasoning_content") == "reasoned" for message in calls[1][1])
    assert usage["pplx_evidence_check"]["input_tokens"] == 200
    assert usage["ultra_adaptive_evidence_check"]["prompt_tokens"] == 100
    assert usage["pplx_compact_finalize"]["prompt_tokens"] == 100
    assert normalize_usage_breakdown(usage)["input_tokens"] == 1100


def test_invalid_compact_ranking_preserves_history_and_fixed_check(monkeypatch):
    result, calls, turns, _, usage = _run(monkeypatch, local_score=0.9, invalid_ranking=True)
    assert result.succeeded and result.final_doc_ids == IDS
    assert turns == [6, 32]
    assert usage["pplx_compact_finalize"]["attempts"] == 2
    after_compact = calls[7][1]
    assert calls[7][0] == "main_agent"
    assert all("Rank the candidates" not in str(msg.get("content")) for msg in after_compact)


@pytest.mark.parametrize("local_score,recheck_score", [(None, 0.9), (0.0, 0.0)])
def test_failed_or_declined_decision_continues_native_react(monkeypatch, local_score, recheck_score):
    result, _, turns, _, usage = _run(monkeypatch, local_score=local_score, recheck_score=recheck_score)
    assert result.succeeded and result.final_doc_ids == IDS
    assert turns == [6, 32]
    assert usage["pplx_evidence_check"]["attempts"] == 2
    if local_score is None:
        assert usage["pplx_evidence_check"]["missing_output_records"] == 2
    else:
        assert usage["ultra_adaptive_evidence_check"]["attempts"] == 2


def test_missing_cache_telemetry_keeps_fixed_check(monkeypatch):
    result, _, turns, _, _ = _run(monkeypatch, local_score=0.9, early_usage=False)
    assert result.final_doc_ids == IDS[::-1]
    assert turns == [32]


@pytest.mark.parametrize("early_score", [0.0, None])
def test_ultra_only_keeps_fallback_after_early_decline_or_failure(monkeypatch, early_score):
    result, calls, _, _, usage = _run(
        monkeypatch, local_score=None, ultra_only=True,
        recheck_score=lambda turn: early_score if turn < 32 else 0.09443528700910912,
    )
    assert result.succeeded and result.final_doc_ids == IDS[::-1]
    checks = [json.loads(messages[-1]["content"])["state"]["completed_hosted_turns"]
              for stage, messages, _ in calls if stage == "ultra_only_evidence_check"]
    assert checks == [6, 32]
    assert usage["ultra_only_evidence_check"]["early_checks"] == 1
    assert usage["ultra_only_evidence_check"]["fixed_checks"] == 1
    assert usage["pplx_compact_finalize"]["fixed_valid_exits"] == 1


def test_ultra_only_invalid_rankings_resume_plain_react(monkeypatch):
    result, calls, _, _, usage = _run(monkeypatch, local_score=None, ultra_only=True, invalid_ranking=True)
    assert result.succeeded and result.final_doc_ids == IDS
    assert usage["ultra_only_evidence_check"]["attempts"] == 2
    assert usage["pplx_compact_finalize"]["attempts"] == 2
    assert calls[-1][0] == "main_agent"


@pytest.mark.parametrize("fallback_turn", [8, 16, 24, 32])
def test_configured_fallback_uses_completed_hosted_turns(monkeypatch, fallback_turn):
    result, _, turns, _, _ = _run(monkeypatch, local_score=0.9, early_usage=False, fallback_turn=fallback_turn)
    assert result.final_doc_ids == IDS[::-1]
    assert turns == [fallback_turn]


def test_earlier_fallback_preserves_later_adaptive_check(monkeypatch):
    result, _, turns, _, _ = _run(
        monkeypatch, local_score=0.0, recheck_score=0.0, fallback_turn=8, cost_increase_after=9
    )
    assert result.succeeded
    assert turns == [8, 12]


def test_fallback_and_adaptive_cannot_check_on_same_turn(monkeypatch):
    _, _, turns, _, _ = _run(monkeypatch, local_score=0.0, recheck_score=0.0, fallback_turn=8, cost_increase_after=5)
    assert turns == [8, 9]


def test_opt_in_and_workflow_config(monkeypatch):
    result, calls, turns, _, usage = _run(monkeypatch, local_score=0.9, enable_pplx=False, native_finish=2)
    assert result.final_doc_ids == IDS and turns == []
    assert list(usage) == ["main_agent"]
    assert [m.get("reasoning_content") for m in calls[1][1] if m["role"] == "assistant"] == [None]
    request = QueryRequest(query="Question", agentic=QueryAgenticOptions(enabled=True, pplx_decision_url=DECIDER + "/"))
    assert build_agentic_config(request).pplx_decision_url == DECIDER
    invalid = QueryRequest(query="Question", agentic=QueryAgenticOptions(enabled=True, pplx_decision_url="file:///tmp"))
    with pytest.raises(ValueError, match="HTTP"):
        build_agentic_config(invalid)


def test_systemone_wire_contract(monkeypatch):
    body = b'{"model":"pplx-decider-v1.2"}'

    def urlopen(request, *, timeout):
        assert request.full_url == DECIDER + "/v1/systemone" and request.data == body
        assert request.get_method() == "POST" and timeout == 120
        return BytesIO(
            json.dumps(
                {
                    "model": "pplx-decider-v1.2",
                    "answers": {
                        key: {"type": "noul", "noul": 0.7} for key in ("evidence_complete", "further_search_low_value")
                    },
                    "usage": {"input_tokens": 100, "output_tokens": 2},
                }
            ).encode()
        )

    monkeypatch.setattr(pplx, "urlopen", urlopen)
    score, usage = pplx._pplx_decide(DECIDER, body)
    assert score == 0.7 and usage == {"input_tokens": 100, "output_tokens": 2, "cached_tokens": 0}


def test_cli_passes_decision_url_to_select_workflow(monkeypatch):
    cli = import_module("nemo_retriever.cli.main")
    query = import_module("nemo_retriever.cli.query.app")

    def retrieve(request):
        assert build_agentic_config(request).pplx_decision_url == DECIDER
        return []

    monkeypatch.setattr(query, "query_agentic_documents", retrieve)
    args = ["query", "Question", "--agentic", "--agentic-pplx-decision-url", DECIDER]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0 and json.loads(result.output) == []
    rejected = CliRunner().invoke(cli.app, args + ["--agentic-mode", "answer"])
    assert rejected.exit_code == 1 and "requires --agentic" in rejected.output
