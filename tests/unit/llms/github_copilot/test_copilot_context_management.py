"""
Tests for context_management translation in GithubCopilotConfig (commit 6).

Claude: moves context_management into extra_body (requires beta header).
GPT: converts Anthropic dict format to OpenAI Responses API array format.
"""

import os
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.abspath("../.."))

from litellm.llms.github_copilot.chat.transformation import GithubCopilotConfig


class TestContextManagementClaude:
    """Test context_management handling for Claude models."""

    def _map(self, model, non_default_params, optional_params=None):
        config = GithubCopilotConfig()
        return config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params or {},
            model=model,
            drop_params=False,
        )

    def test_claude_moves_cm_to_extra_body(self):
        """Claude models should move context_management into extra_body."""
        cm = {
            "edits": [
                {
                    "type": "compact_20260112",
                    "trigger": {"type": "input_tokens", "value": 150000},
                }
            ]
        }
        result = self._map("claude-sonnet-4", {"context_management": cm})
        assert "context_management" not in result
        assert "extra_body" in result
        assert result["extra_body"]["context_management"] == cm

    def test_claude_cm_not_present_no_extra_body(self):
        """No extra_body added when context_management is absent."""
        result = self._map("claude-sonnet-4", {})
        assert "extra_body" not in result


class TestContextManagementGPT:
    """Test context_management handling for GPT models."""

    def _map(self, model, non_default_params, optional_params=None):
        config = GithubCopilotConfig()
        return config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params or {},
            model=model,
            drop_params=False,
        )

    def test_gpt_converts_anthropic_cm_to_openai_format(self):
        """GPT models should convert Anthropic context_management to OpenAI array."""
        cm = {
            "edits": [
                {
                    "type": "compact_20260112",
                    "trigger": {"type": "input_tokens", "value": 150000},
                }
            ]
        }
        result = self._map("gpt-5", {"context_management": cm})
        assert "context_management" in result
        converted = result["context_management"]
        assert isinstance(converted, list)
        assert len(converted) == 1
        assert converted[0]["type"] == "compaction"
        assert converted[0]["compact_threshold"] == 150000

    def test_gpt_passthrough_openai_format(self):
        """GPT models should pass through already-OpenAI-format context_management."""
        cm = [{"type": "compaction", "compact_threshold": 200000}]
        result = self._map("gpt-5", {"context_management": cm})
        assert result["context_management"] == cm

    def test_gpt_no_cm_no_key(self):
        """No context_management key when not provided."""
        result = self._map("gpt-5", {})
        assert "context_management" not in result


class TestContextManagementSupported:
    """Test that context_management is in supported params."""

    def test_claude_supports_context_management(self):
        config = GithubCopilotConfig()
        params = config.get_supported_openai_params("claude-sonnet-4")
        assert "context_management" in params

    def test_gpt_supports_context_management(self):
        config = GithubCopilotConfig()
        params = config.get_supported_openai_params("gpt-5")
        assert "context_management" in params
