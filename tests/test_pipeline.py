import json
from types import SimpleNamespace

import pytest

from contract_investigator.categories import Category
from contract_investigator.config import Settings
from contract_investigator.errors import InvalidQuestionError, LLMOutputError, LLMRefusalError
from contract_investigator.ingest import load_document
from contract_investigator.llm import ClaudeClient, LLMResult, MockClient, check_stop_reason
from contract_investigator.logging_setup import EventLog
from contract_investigator.pipeline import ask
from contract_investigator.schemas import FindingStatus


class FixedClient:
    """Returns a canned model answer, to exercise verification paths."""

    name = "fixed"

    def __init__(self, payload):
        self.payload = payload

    def answer(self, *a, **k):
        text = self.payload if isinstance(self.payload, str) else json.dumps(self.payload)
        return LLMResult(text=text, model="claude-opus-5-5", latency_s=0.5, stop_reason="end_turn",
                         usage={"input_tokens": 2000, "output_tokens": 100})


@pytest.fixture
def doc(saas_path, settings):
    return load_document(saas_path, settings)


def test_mock_end_to_end_writes_jsonl(doc, settings):
    events = EventLog(settings.log_dir)
    f = ask(doc, MockClient(), settings, system="b1", category=Category.GOVERNING_LAW, events=events)
    assert f.status == FindingStatus.VERIFIED and "Delaware" in f.evidence[0].text
    logged = [json.loads(line)["event"] for line in events.path.read_text().splitlines()]
    assert logged == ["question", "llm_call", "verification", "finding"]


def test_fabricated_quote_downgrades_to_uncertain(doc, settings):
    client = FixedClient({"present": True, "answer": "Delaware law.", "confidence": "high",
                          "quotes": ["This contract is governed by Delaware law."]})
    f = ask(doc, client, settings, system="b1", category=Category.GOVERNING_LAW)
    assert f.status == FindingStatus.UNCERTAIN
    assert any("not_found" in w for w in f.warnings)
    assert f.cost_usd == pytest.approx((2000 * 4 + 100 * 20) / 1e6)


def test_absent_answer(doc, settings):
    client = FixedClient({"present": False, "answer": "No non-compete.", "quotes": [], "confidence": "high"})
    assert ask(doc, client, settings, system="b1", category=Category.NON_COMPETE).status == FindingStatus.ABSENT


def test_schema_violation_raises(doc, settings):
    with pytest.raises(LLMOutputError):
        ask(doc, FixedClient('{"present": "yes"}'), settings, system="b1", category=Category.GOVERNING_LAW)


def test_question_validation(doc, settings):
    with pytest.raises(InvalidQuestionError):
        ask(doc, MockClient(), settings)
    with pytest.raises(InvalidQuestionError):
        ask(doc, MockClient(), settings, question="x" * 5000)


# --- ClaudeClient response handling, with the SDK stubbed out ---------------------------
def _stub_claude(response, **settings_kw):
    client = ClaudeClient.__new__(ClaudeClient)
    client.settings = Settings(**settings_kw)
    client.name = client.settings.model
    client.events = EventLog.__new__(EventLog)
    client.events.emit = lambda *a, **k: None
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return response

    client._client = SimpleNamespace(messages=SimpleNamespace(create=create),
                                     beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    return client, calls


def _response(stop_reason="end_turn", text='{"ok": 1}', model="claude-opus-5-5"):
    usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=None,
                            cache_creation_input_tokens=50)
    content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(stop_reason=stop_reason, content=content, usage=usage, model=model,
                           stop_details=SimpleNamespace(category="other"), _request_id="req_1")


def test_claude_client_request_shape_and_usage():
    client, calls = _stub_claude(_response())
    result = client.answer("sys", "CONTRACT", "Q?", Category.RENEWAL_TERM, {"type": "object"})
    req = calls[0]
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    assert req["output_config"]["effort"] == "medium"
    assert req["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "thinking" not in req  # Opus 5.5: thinking is adaptive by default
    assert result.text == '{"ok": 1}'
    assert result.usage == {"input_tokens": 100, "output_tokens": 20,
                            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 50}


def test_claude_client_without_fallback_uses_plain_endpoint():
    client, calls = _stub_claude(_response(), refusal_fallback=False)
    client.answer("sys", "C", "Q", None, {})
    assert "fallbacks" not in calls[0] and "betas" not in calls[0]


@pytest.mark.parametrize("stop_reason,exc", [("refusal", LLMRefusalError), ("max_tokens", LLMOutputError)])
def test_claude_client_bad_stop_reasons(stop_reason, exc):
    client, _ = _stub_claude(_response(stop_reason=stop_reason))
    with pytest.raises(exc):
        check_stop_reason(client.answer("sys", "C", "Q", None, {}), client.settings)


def test_truncated_call_is_still_logged_with_its_tokens(doc, settings):
    client, _ = _stub_claude(_response(stop_reason="max_tokens"))
    events = EventLog(settings.log_dir)
    with pytest.raises(LLMOutputError):
        ask(doc, client, settings, system="b1", category=Category.RENEWAL_TERM, events=events)
    logged = [json.loads(line) for line in events.path.read_text().splitlines()]
    assert [e["event"] for e in logged] == ["question", "llm_call", "error"]
    assert logged[1]["output_tokens"] == 20


def test_missing_credentials_is_config_error(monkeypatch, saas_path, settings):
    from contract_investigator.errors import ConfigError

    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(settings.log_dir))  # no on-disk profile
    doc = load_document(saas_path, settings)
    with pytest.raises(ConfigError):
        ask(doc, ClaudeClient(Settings(max_retries=0)), settings, system="b1", category=Category.RENEWAL_TERM)


def test_contract_text_cannot_close_the_data_block(settings):
    from contract_investigator.prompts import contract_block

    from .conftest import CONTRACTS

    block = contract_block(load_document(CONTRACTS / "equipment_lease_with_injection.txt", settings).text)
    assert block.count("</contract>") == 1 and block.endswith("</contract>")
