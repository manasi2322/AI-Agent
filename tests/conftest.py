from pathlib import Path

import pytest

from contract_investigator.config import Settings

REPO = Path(__file__).resolve().parents[1]
CONTRACTS = REPO / "eval" / "contracts"


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(log_dir=tmp_path / "logs")


@pytest.fixture
def saas_path() -> Path:
    return CONTRACTS / "saas_subscription_agreement.txt"
