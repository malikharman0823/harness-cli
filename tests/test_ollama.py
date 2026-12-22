from unittest.mock import patch

from ai.gateway import ModelGateway
from shared.config import HarnessConfig


def test_local_provider_ignores_cloud_secrets(tmp_path):
    with patch.dict(
        "os.environ",
        {"MODEL_PROVIDER": "ollama", "MODEL_API_KEY": "unused-cloud-key"},
        clear=True,
    ):
        config = HarnessConfig.from_env(tmp_path / "missing")
        assert config.model_name == "qwen3:4b"
        assert config.model_base_url == "http://127.0.0.1:11434/v1"
        assert not config.model_api_key
        gateway = ModelGateway(config)
        assert gateway.validate_config()[0]
        with patch("ai.gateway.ChatOpenAI") as client:
            gateway.initialize_model()
            assert client.call_args.kwargs["api_key"].get_secret_value() == "ollama"


def test_ollama_rejects_remote_endpoint(tmp_path):
    with patch.dict(
        "os.environ",
        {"MODEL_PROVIDER": "ollama", "MODEL_BASE_URL": "https://example.invalid/v1"},
        clear=True,
    ):
        assert not ModelGateway(
            HarnessConfig.from_env(tmp_path / "missing")
        ).validate_config()[0]
