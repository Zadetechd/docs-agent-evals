import pytest
from pydantic import ValidationError

from tests.conftest import make_settings


def test_defaults_use_mock_and_hash(settings):
    assert settings.llm_provider == "mock"
    assert settings.embedding_provider == "hash"
    assert settings.embedding_dim == 768


def test_gemini_without_key_is_rejected():
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        make_settings(llm_provider="gemini")


def test_gemini_embeddings_without_key_is_rejected():
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        make_settings(embedding_provider="gemini")


def test_blank_key_counts_as_missing():
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        make_settings(llm_provider="gemini", gemini_api_key="   ")


def test_claude_without_key_is_rejected():
    with pytest.raises(ValidationError, match="ANTHROPIC_API_KEY"):
        make_settings(llm_provider="claude")


def test_key_is_hidden_when_printed():
    s = make_settings(llm_provider="gemini", gemini_api_key="super-secret-value")
    assert "super-secret-value" not in repr(s)


def test_wrong_embedding_dim_is_rejected():
    with pytest.raises(ValidationError, match="EMBEDDING_DIM"):
        make_settings(embedding_dim=1536)


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP_WORDS"):
        make_settings(chunk_size_words=100, chunk_overlap_words=100)


def test_unknown_provider_is_rejected():
    with pytest.raises(ValidationError):
        make_settings(llm_provider="openai")


def test_chunk_set_default():
    assert make_settings().chunk_set == "w600"


@pytest.mark.parametrize("bad", ["", "W600", "a b", "a;b", "x" * 41, "../etc"])
def test_bad_chunk_set_is_rejected(bad):
    with pytest.raises(ValidationError, match="chunk_set"):
        make_settings(chunk_set=bad)


def test_embed_pacing_defaults(settings):
    assert settings.embed_batch_size == 20
    assert settings.embed_delay_seconds == 1.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"embed_batch_size": 0},
        {"embed_batch_size": 101},
        {"embed_delay_seconds": -0.1},
        {"embed_delay_seconds": 60.1},
    ],
)
def test_embed_pacing_out_of_range_is_rejected(overrides):
    with pytest.raises(ValidationError):
        make_settings(**overrides)


def test_embed_pacing_limits_are_allowed():
    assert make_settings(embed_batch_size=1, embed_delay_seconds=0).embed_batch_size == 1
    assert make_settings(embed_batch_size=100, embed_delay_seconds=60).embed_delay_seconds == 60


def test_prompt_version_defaults_to_v1(settings):
    assert settings.prompt_version == "v1.1"
    assert make_settings(prompt_version="v2.1").prompt_version == "v2.1"


@pytest.mark.parametrize("bad", ["", "v1", "v2", "v3.1", "V2.1", "2.1", "v2.1 "])
def test_invalid_prompt_version_is_rejected(bad):
    with pytest.raises(ValidationError, match="prompt_version"):
        make_settings(prompt_version=bad)


def test_prompt_version_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("PROMPT_VERSION", "v2.1")
    assert make_settings().prompt_version == "v2.1"
    monkeypatch.setenv("PROMPT_VERSION", "v9")
    with pytest.raises(ValidationError, match="prompt_version"):
        make_settings()


def test_force_final_step_defaults_to_off(settings, monkeypatch):
    assert settings.force_final_step is False
    monkeypatch.setenv("FORCE_FINAL_STEP", "true")
    assert make_settings().force_final_step is True
    monkeypatch.setenv("FORCE_FINAL_STEP", "sometimes")
    with pytest.raises(ValidationError, match="force_final_step"):
        make_settings()


def test_temperature_defaults_to_zero(settings):
    assert settings.gemini_temperature == 0.0
    assert settings.claude_temperature == 0.0


@pytest.mark.parametrize("name", ["gemini_temperature", "claude_temperature"])
@pytest.mark.parametrize("bad", [-0.1, 2.1, "warm", float("nan")])
def test_temperature_out_of_range_is_rejected(name, bad):
    with pytest.raises(ValidationError, match=name):
        make_settings(**{name: bad})


@pytest.mark.parametrize("name", ["gemini_temperature", "claude_temperature"])
def test_temperature_limits_are_allowed(name):
    assert getattr(make_settings(**{name: 0}), name) == 0
    assert getattr(make_settings(**{name: 2}), name) == 2
