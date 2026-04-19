"""
Tests for _normalize_claude_model_name (commit 4).

Copilot sends model names like "claude-opus-4.6" but the registry
uses "claude-opus-4-6". The normalizer converts dot to hyphen
and strips -1m suffixes.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath("../.."))

from litellm.llms.github_copilot.chat.transformation import GithubCopilotConfig


class TestNormalizeClaudeModelName:
    """Test _normalize_claude_model_name static method."""

    @pytest.mark.parametrize(
        "input_name,expected",
        [
            # dot -> hyphen
            ("claude-sonnet-4.6", "claude-sonnet-4-6"),
            ("claude-opus-4.6", "claude-opus-4-6"),
            ("claude-opus-4.7", "claude-opus-4-7"),
            # -1m suffix stripped
            ("claude-opus-4.6-1m", "claude-opus-4-6"),
            ("claude-sonnet-4.6-1m", "claude-sonnet-4-6"),
            # already hyphenated (no-op beyond lowercasing)
            ("claude-opus-4-6", "claude-opus-4-6"),
            ("claude-sonnet-4-6", "claude-sonnet-4-6"),
            # uppercase input
            ("CLAUDE-OPUS-4.6", "claude-opus-4-6"),
            ("Claude-Sonnet-4.6-1m", "claude-sonnet-4-6"),
            # models without dot versions (unchanged)
            ("claude-sonnet-4", "claude-sonnet-4"),
            ("claude-3-7-sonnet-20250219", "claude-3-7-sonnet-20250219"),
        ],
    )
    def test_normalization(self, input_name, expected):
        result = GithubCopilotConfig._normalize_claude_model_name(input_name)
        assert result == expected

    def test_get_supported_openai_params_uses_normalization(self):
        """Verify that get_supported_openai_params normalizes the model
        name before checking for reasoning support."""
        config = GithubCopilotConfig()
        # claude-opus-4.6 should normalize to claude-opus-4-6 which
        # supports reasoning, so thinking should be in supported params
        params = config.get_supported_openai_params("claude-opus-4.6")
        assert "thinking" in params
        assert "reasoning_effort" in params

    def test_get_supported_openai_params_1m_suffix(self):
        """Model name with -1m suffix should still get thinking support."""
        config = GithubCopilotConfig()
        params = config.get_supported_openai_params("claude-opus-4.6-1m")
        assert "thinking" in params
        assert "reasoning_effort" in params
