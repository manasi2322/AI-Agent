"""The tool loop, driven by scripted model turns (no network)."""

import json
from types import SimpleNamespace

import pytest

from contract_investigator.agent.toolbox import Toolbox
from contract_investigator.agent.tools import TOOLS
from contract_investigator.categories import Category
from contract_investigator.config import Settings
from contract_investigator.errors import LLMOutputError, LLMRefusalError
from contract_investigator.ingest import load_document
from contract_investigator.llm import ClaudeClient, LLMResult, MockClient
from contract_investigator.logging_setup import EventLog
from contract_investigator.pipeline import ask
from contract_investigator.retrieval import build_index
from contract_investigator.schemas import FindingStatus

LAW = ("This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware, "
       "without regard to its conflict of laws principles.")


def submit(present=True, quotes=(LAW,), answer="Delaware law."):
    return ("submit_finding", {"present": present, "answer": answer, "quotes": list(quotes), "confidence": "high"})


def search(query):
    return ("search_contract", {"query": query, "k": 3})


class ScriptedClient:
    """Each script entry is one model turn: a list of tool calls, or a plain-text reply."""

    name = "scripted"

    def __init__(self, *script, stop_reason=None):
        self.script, self.stop_reason, self.requests = list(script), stop_reason, []

    def converse(self, system, messages, tools):
        self.requests.append((system, list(messages), tools))
        turn = self.script.pop(0)
        if isinstance(turn, str):
            content = [SimpleNamespace(type="text", text=turn)]
        else:
            content = [SimpleNamespace(type="thinking", thinking="", signature="sig")] + [
                SimpleNamespace(type="tool_use", id=f"t{len(self.requests)}_{i}", name=n, input=a)
                for i, (n, a) in enumerate(turn)]
        return LLMResult(text=turn if isinstance(turn, str) else "", model="claude-opus-5-5", latency_s=0.1,
                         usage={"input_tokens": 1000, "output_tokens": 100}, content=content,
                         stop_reason=self.stop_reason or ("end_turn" if isinstance(turn, str) else "tool_use"))

    def last_results(self):
        return self.requests[-1][1][-1]["content"]


@pytest.fixture
def doc(saas_path, settings):
    return load_document(saas_path, settings)


def run(doc, client, settings, category=Category.GOVERNING_LAW, **kw):
    return ask(doc, client, settings, category=category, **kw)


def test_search_then_submit(doc, settings):
    client = ScriptedClient([search("governing law")], [submit()])
    f = run(doc, client, settings)
    assert (f.system, f.status, f.llm_calls) == ("agent", FindingStatus.VERIFIED, 2)
    assert doc.text[f.evidence[0].start:f.evidence[0].end] == LAW
    assert [c.name for c in f.tool_calls] == ["search_contract", "submit_finding"]
    assert "11.1" in f.tool_calls[0].sections
    assert f.usage == {"input_tokens": 2000, "output_tokens": 200}
    assert f.cost_usd == pytest.approx((2000 * 4 + 200 * 20) / 1e6)


def test_history_is_append_only_and_prefix_is_stable(doc, settings):
    client = ScriptedClient([search("law")], [search("governed")], [submit()])
    run(doc, client, settings)
    for (sys_a, msgs_a, tools_a), (sys_b, msgs_b, tools_b) in zip(client.requests, client.requests[1:]):
        assert sys_a == sys_b and tools_a is tools_b
        assert msgs_b[: len(msgs_a)] == msgs_a
    assert client.requests[1][1][1]["content"][0].type == "thinking"  # replayed, not stripped


def test_parallel_calls_return_in_one_message_and_errors_are_reported(doc, settings):
    client = ScriptedClient([search("law"), ("read_section", {"ref": "99"}), ("no_such_tool", {})], [submit()])
    run(doc, client, settings)
    results = client.last_results()
    assert [r["tool_use_id"] for r in results] == ["t1_0", "t1_1", "t1_2"]
    assert [r["is_error"] for r in results] == [False, True, True]


def test_bad_quote_gets_one_retry_then_succeeds(doc, settings):
    client = ScriptedClient([submit(quotes=["Delaware law governs."])], [submit()])
    f = run(doc, client, settings)
    assert f.status == FindingStatus.VERIFIED
    assert "Delaware law governs." in client.last_results()[0]["content"]


def test_second_bad_quote_is_kept_but_uncertain(doc, settings):
    bad = [submit(quotes=["Delaware law governs."])]
    f = run(doc, ScriptedClient(bad, bad), settings)
    assert f.status == FindingStatus.UNCERTAIN
    assert "1_of_1_quotes_not_found_in_source" in f.warnings


def test_absence_needs_three_distinct_searches(doc, settings):
    absent = submit(present=False, quotes=(), answer="No non-compete.")
    client = ScriptedClient([search("non-compete"), search("Non-Compete")], [absent],
                            [search("exclusivity"), search("restrict competing business")], [absent])
    f = run(doc, client, settings, category=Category.NON_COMPETE)
    assert f.status == FindingStatus.ABSENT and f.llm_calls == 4
    assert "you made 1" in client.requests[2][1][-1]["content"][0]["content"]


def test_budget_blocks_extra_lookups(doc, settings):
    tight = Settings(log_dir=settings.log_dir, retrieval="bm25", max_tool_calls=2)
    client = ScriptedClient([search("a1"), search("b1"), search("c1")], [submit()])
    f = run(doc, client, tight)
    assert [r["is_error"] for r in client.last_results()] == [False, False, True]
    assert "budget" in client.last_results()[2]["content"] and f.status == FindingStatus.VERIFIED


def test_text_reply_is_reprompted_once(doc, settings):
    assert run(doc, ScriptedClient("It is Delaware.", [submit()]), settings).present
    with pytest.raises(LLMOutputError, match="without calling submit_finding"):
        run(doc, ScriptedClient("It is Delaware.", "Still Delaware."), settings)


def test_loop_is_bounded(doc, settings):
    tight = Settings(log_dir=settings.log_dir, retrieval="bm25", max_tool_calls=1)
    with pytest.raises(LLMOutputError, match="within 6 turns"):
        run(doc, ScriptedClient(*[[search("law")]] * 20), tight)


def test_refusal_is_raised_after_logging(doc, settings):
    events = EventLog(settings.log_dir)
    with pytest.raises(LLMRefusalError):
        run(doc, ScriptedClient("", stop_reason="refusal"), settings, events=events)
    logged = [json.loads(line)["event"] for line in events.path.read_text().splitlines()]
    assert logged[-2:] == ["llm_call", "error"]


def test_mock_agent_end_to_end_logs_every_step(doc, settings):
    events = EventLog(settings.log_dir)
    f = run(doc, MockClient(), settings, category=Category.RENEWAL_TERM, events=events)
    assert f.status == FindingStatus.VERIFIED and "automatically renew" in f.evidence[0].text
    logged = [json.loads(line) for line in events.path.read_text().splitlines()]
    assert [e["event"] for e in logged] == ["question", "index_built", "llm_call", *["tool_call"] * 3,
                                            "llm_call", "tool_call", "verification", "finding"]
    tool = next(e for e in logged if e["event"] == "tool_call")
    assert tool["input"]["query"] and tool["output"] and "latency_s" in tool


def test_toolbox_lookups(doc, settings):
    box = Toolbox(build_index(doc, settings))
    assert "4. TERM AND RENEWAL" in box.outline()
    assert "gross negligence" in box.run("lookup_definition", {"term": "Excluded Claims"}).content
    assert "not defined" in box.run("lookup_definition", {"term": "Force Majeure"}).content
    assert box.run("read_section", {"ref": "9"}).sections == ["9.1", "9.2", "9.3"]
    assert box.run("search_contract", {"query": " ", "k": 5}).is_error


def test_claude_converse_request_shape():
    client = ClaudeClient.__new__(ClaudeClient)
    client.settings, calls = Settings(), []
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    block = SimpleNamespace(type="tool_use", id="t", name="search_contract", input={})

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(stop_reason="tool_use", content=[block], usage=usage, model="claude-opus-5-5")

    client._client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    result = client.converse("sys", [{"role": "user", "content": "q"}], TOOLS)
    assert result.content == [block]
    assert calls[0]["tools"] is TOOLS and all(t["strict"] for t in TOOLS)
    assert "tool_choice" not in calls[0]  # forced tool use is a 400 on Opus 5.5
    assert calls[0]["cache_control"] == {"type": "ephemeral"} and "format" not in calls[0]["output_config"]


def test_real_sdk_replays_response_blocks_unchanged(doc, settings):
    """Real Anthropic client over a fake HTTP transport: checks the bytes we would send."""
    import anthropic
    import httpx2

    def reply(content, stop):
        return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": content,
                "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 50, "output_tokens": 5}}

    first = [{"type": "thinking", "thinking": "", "signature": "SIG=="},
             {"type": "tool_use", "id": "tu_1", "name": "search_contract", "input": {"query": "law", "k": 3}}]
    name, args = submit()
    replies = [reply(first, "tool_use"), reply([{"type": "tool_use", "id": "tu_2", "name": name, "input": args}], "tool_use")]
    requests = []

    def handler(request):
        requests.append((request, json.loads(request.content)))
        return httpx2.Response(200, json=replies[len(requests) - 1])

    client = ClaudeClient.__new__(ClaudeClient)
    client.settings, client.events, client.name = settings, EventLog(settings.log_dir), settings.model
    client._client = anthropic.Anthropic(
        api_key="test", http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    f = run(doc, client, settings)

    assert f.status == FindingStatus.VERIFIED
    request, body = requests[1]
    assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]
    assert body["fallbacks"] == "default" and body["model"] == "claude-opus-5-5"
    sent = body["messages"][1]["content"]
    assert {k: sent[0][k] for k in first[0]} == first[0]
    assert {k: sent[1][k] for k in first[1]} == first[1]
    assert set(sent[0]) == set(first[0])  # nothing added either
    assert body["messages"][2]["content"][0]["tool_use_id"] == "tu_1"
    assert requests[0][1]["messages"] == body["messages"][:1]
