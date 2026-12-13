"""Unit tests for the TrainingProvider strategy registry, .env loader, and Modal missing-credentials DevEx."""

from __future__ import annotations

import os

import pytest

from asyncwatchnet import cli
from asyncwatchnet.providers import (
    LocalProvider,
    ModalProvider,
    ProviderConfigError,
    TrainingConfig,
    get_provider,
    list_providers,
    load_env_file,
)
from asyncwatchnet.providers.base import is_placeholder_secret


def test_provider_registry_and_unknown_provider():
    assert TrainingConfig().parallel is False
    assert "local" in list_providers()
    assert "modal" in list_providers()
    assert isinstance(get_provider("local"), LocalProvider)
    assert isinstance(get_provider("modal"), ModalProvider)
    with pytest.raises(ProviderConfigError, match="Unknown training provider"):
        get_provider("nonexistent_cloud")


def test_load_env_file_parsing_and_shell_precedence(tmp_path, monkeypatch):
    env_p = tmp_path / ".env"
    env_p.write_text(
        '# comment line\n'
        'MODAL_TOKEN_ID="ak-from-file"\n'
        "export MODAL_TOKEN_SECRET='as-from-file'\n"
        "MODAL_GPU=A10G # inline comment\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MODAL_GPU", "H100")
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)

    found, parsed = load_env_file(str(env_p), override=False)
    assert found is True
    assert parsed["MODAL_TOKEN_ID"] == "ak-from-file"
    assert parsed["MODAL_TOKEN_SECRET"] == "as-from-file"
    assert parsed["MODAL_GPU"] == "A10G"
    # Exported shell env var takes precedence over .env
    assert os.environ["MODAL_GPU"] == "H100"
    assert os.environ["MODAL_TOKEN_ID"] == "ak-from-file"
    assert os.environ["MODAL_TOKEN_SECRET"] == "as-from-file"


def test_placeholder_detection_and_missing_env_devex(tmp_path, monkeypatch, capsys):
    assert is_placeholder_secret("ak-REPLACE_ME") is True
    assert is_placeholder_secret("as-REPLACE_ME") is True
    assert is_placeholder_secret("ak-real1234567890") is False

    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setattr("asyncwatchnet.providers.modal_provider._has_modal_toml", lambda: False)

    missing_env = str(tmp_path / "does_not_exist.env")
    rc = cli.main(["train", "--provider", "modal", "--env-file", missing_env])
    assert rc == 2
    err = capsys.readouterr().err
    assert "cp .env.example .env" in err
    assert "modal.com/settings/tokens" in err
    assert "make train-modal" in err

    # Also test placeholder .env file copied verbatim without editing
    placeholder_env = tmp_path / ".env"
    placeholder_env.write_text("MODAL_TOKEN_ID=ak-REPLACE_ME\nMODAL_TOKEN_SECRET=as-REPLACE_ME\n", encoding="utf-8")
    with pytest.raises(ProviderConfigError, match="placeholder"):
        ModalProvider().validate(TrainingConfig(env_file=str(placeholder_env)))
