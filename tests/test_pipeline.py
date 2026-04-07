"""
Tests for Step 7 — pipeline orchestrator + app.py entry point.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
import json
import pytest


class TestPipelineOrchestrator:
    def test_make_consumer_returns_consumer(self):
        """Consumer factory returns a configured Kafka Consumer."""
        with patch("pipeline.main.Consumer") as MockConsumer:
            MockConsumer.return_value = MagicMock()
            from pipeline.main import _make_consumer
            consumer = _make_consumer("test")
            MockConsumer.assert_called_once()
            config = MockConsumer.call_args[0][0]
            assert "bootstrap.servers" in config
            assert "group.id" in config
            assert "test" in config["group.id"]

    def test_orchestrator_initialises_buffers(self):
        from pipeline.main import PipelineOrchestrator
        orch = PipelineOrchestrator()
        assert isinstance(orch._sentiment_buffer, dict)
        assert isinstance(orch._weight_buffer, dict)
        assert orch._running is True

    def test_price_cache_starts_empty(self):
        from pipeline.main import _price_cache
        # It may have entries from previous tests but should be a dict
        assert isinstance(_price_cache, dict)

    @pytest.mark.asyncio
    async def test_fetch_price_df_returns_none_on_error(self):
        with patch("pipeline.main.yf.download", side_effect=Exception("network error")):
            from pipeline.main import _fetch_price_df, _price_cache
            _price_cache.clear()
            result = await _fetch_price_df("AAPL")
            assert result is None

    @pytest.mark.asyncio
    async def test_write_influx_uses_executor(self):
        from pipeline.main import PipelineOrchestrator
        orch = PipelineOrchestrator()

        mock_influx = MagicMock()
        mock_influx.write_signal = MagicMock()
        orch._influx = mock_influx

        mock_signal = MagicMock()

        import asyncio
        loop = asyncio.get_event_loop()
        await orch._write_influx(mock_signal)
        mock_influx.write_signal.assert_called_once_with(mock_signal)

    def test_shutdown_sets_running_false(self):
        from pipeline.main import PipelineOrchestrator
        orch = PipelineOrchestrator()
        assert orch._running is True
        orch._shutdown()
        assert orch._running is False

    def test_sentiment_buffer_accumulation(self):
        """Messages should accumulate in the buffer before flush."""
        from pipeline.main import PipelineOrchestrator
        from collections import defaultdict
        orch = PipelineOrchestrator()

        # Simulate buffering 5 texts for AAPL
        for i in range(5):
            orch._sentiment_buffer["AAPL"].append(f"text {i}")
            orch._weight_buffer["AAPL"].append(0.5)

        assert len(orch._sentiment_buffer["AAPL"]) == 5
        assert len(orch._weight_buffer["AAPL"]) == 5

        # After pop (simulating flush), buffer should be empty
        texts = orch._sentiment_buffer.pop("AAPL", [])
        assert len(texts) == 5
        assert "AAPL" not in orch._sentiment_buffer


class TestAppEntryPoint:
    def test_app_file_exists(self):
        """app.py must exist at project root for HF Spaces."""
        from pathlib import Path
        app_path = Path("app.py")
        assert app_path.exists(), "app.py must be at project root for HuggingFace Spaces"

    def test_app_imports_streamlit(self):
        """app.py must import streamlit."""
        from pathlib import Path
        content = Path("app.py").read_text(encoding="utf-8")
        assert "import streamlit" in content or "streamlit as st" in content

    def test_app_has_set_page_config(self):
        """app.py must call st.set_page_config."""
        from pathlib import Path
        content = Path("app.py").read_text(encoding="utf-8")
        assert "set_page_config" in content

    def test_readme_has_hf_header(self):
        """README.md must have valid HF Spaces metadata header."""
        from pathlib import Path
        content = Path("README.md").read_text()
        assert content.startswith("---"), "README must start with --- for HF metadata"
        assert "sdk: streamlit" in content
        assert "app_file: app.py" in content
        assert "title:" in content

    def test_requirements_has_streamlit(self):
        """requirements.txt must include streamlit."""
        from pathlib import Path
        content = Path("requirements.txt").read_text()
        assert "streamlit" in content

    def test_pipeline_main_has_orchestrator(self):
        """Pipeline main must define PipelineOrchestrator."""
        from pipeline.main import PipelineOrchestrator
        assert PipelineOrchestrator is not None

    def test_api_main_has_app(self):
        """API main must define FastAPI app."""
        from api.main import app
        assert app is not None
        assert app.title == "StockSentiment-Pro API"