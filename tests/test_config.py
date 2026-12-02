import math

import pytest

from contract_investigator.config import Settings, cost_usd
from contract_investigator.errors import ConfigError


def test_defaults_from_empty_env(monkeypatch, tmp_path):
    for var in ("CI_MODEL", "CI_EFFORT", "CI_MAX_TOKENS"):
        monkeypatch.delenv(var, raising=False)
    s = Settings.from_env(env_file=tmp_path / "missing.env")
    assert s.model == "claude-opus-5-5"
    assert s.effort == "medium"


def test_inline_comment_and_case(monkeypatch, tmp_path):
    monkeypatch.setenv("CI_EFFORT", "HIGH   # tuned on dev")
    assert Settings.from_env(env_file=None).effort == "high"


@pytest.mark.parametrize("var,value", [("CI_EFFORT", "extreme"), ("CI_MAX_TOKENS", "lots"),
                                       ("CI_MAX_TOKENS", "10"), ("CI_REFUSAL_FALLBACK", "maybe")])
def test_invalid_values_raise(monkeypatch, var, value):
    monkeypatch.setenv(var, value)
    with pytest.raises(ConfigError):
        Settings.from_env(env_file=None)


def test_cost_calculation():
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000,
             "cache_read_input_tokens": 1_000_000, "cache_creation_input_tokens": 0}
    assert cost_usd("claude-opus-5-5", usage) == pytest.approx(4.00 + 2.00 + 0.20)


def test_unknown_model_cost_is_nan_not_zero():
    assert math.isnan(cost_usd("some-future-model", {"input_tokens": 10}))
