"""
Tests for thinking -> reasoning_effort translation in GithubCopilotConfig.

Copilot's chat/completions path delegates the bucketing to the shared
DEFAULT_REASONING_EFFORT_*_THINKING_BUDGET thresholds, so the expectations are
expressed in terms of those constants rather than hard-coded budgets.

Also tests: disabled thinking, Claude passthrough (flattens dict to string),
and summary/auto-summary behavior.
"""

import os
import sys
from copy import deepcopy
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.abspath("../.."))

from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
)
from litellm.llms.github_copilot.chat.transformation import GithubCopilotConfig


class TestThinkingToReasoningEffort:
    """Test thinking -> reasoning_effort translation in map_openai_params."""

    def _map(self, model, non_default_params, optional_params=None):
        config = GithubCopilotConfig()
        return config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params or {},
            model=model,
            drop_params=False,
        )

    @pytest.mark.parametrize(
        "budget,expected_effort",
        [
            (DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET * 4, "high"),
            (DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET, "high"),
            (DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET - 1, "medium"),
            (DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET, "medium"),
            (DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET - 1, "low"),
            (DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET, "low"),
            (DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET - 1, "minimal"),
            (0, "minimal"),
        ],
    )
    @patch(
        "litellm.llms.anthropic.messages.utils.is_reasoning_auto_summary_enabled",
        return_value=False,
    )
    def test_budget_to_effort_mapping(self, mock_auto, budget, expected_effort):
        thinking = {"type": "enabled", "budget_tokens": budget}
        result = self._map("gpt-5", {"thinking": thinking})
        assert result["reasoning_effort"] == expected_effort

    @patch(
        "litellm.llms.anthropic.messages.utils.is_reasoning_auto_summary_enabled",
        return_value=False,
    )
    def test_thinking_disabled_maps_to_none(self, mock_auto):
        """Disabled thinking stays a plain string - there is no trace to summarize."""
        thinking = {"type": "disabled"}
        result = self._map("gpt-5", {"thinking": thinking})
        assert result["reasoning_effort"] == "none"

    @patch(
        "litellm.llms.anthropic.messages.utils.is_reasoning_auto_summary_enabled",
        return_value=False,
    )
    def test_thinking_with_summary(self, mock_auto):
        thinking = {
            "type": "enabled",
            "budget_tokens": 10000,
            "summary": "concise",
        }
        # GPT model keeps the dict form
        result = self._map("gpt-5", {"thinking": thinking})
        assert result["reasoning_effort"] == {
            "effort": "high",
            "summary": "concise",
        }

    @patch(
        "litellm.llms.anthropic.messages.utils.is_reasoning_auto_summary_enabled",
        return_value=True,
    )
    def test_auto_summary_injection(self, mock_auto):
        thinking = {"type": "enabled", "budget_tokens": 10000}
        # GPT model with auto_summary
        result = self._map("gpt-5", {"thinking": thinking})
        assert result["reasoning_effort"] == {
            "effort": "high",
            "summary": "detailed",
        }

    @patch(
        "litellm.llms.anthropic.messages.utils.is_reasoning_auto_summary_enabled",
        return_value=False,
    )
    def test_claude_flattens_dict_reasoning_effort(self, mock_auto):
        """Claude models flatten dict reasoning_effort to plain string."""
        thinking = {
            "type": "enabled",
            "budget_tokens": 10000,
            "summary": "detailed",
        }
        result = self._map("claude-sonnet-4", {"thinking": thinking})
        # Claude should flatten to just the effort string
        assert result["reasoning_effort"] == "high"

    def _transform(self, model, optional_params):
        return GithubCopilotConfig().transform_request(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            optional_params=optional_params,
            litellm_params={"custom_llm_provider": "github_copilot"},
            headers={},
        )

    @pytest.mark.parametrize("model", ["gemini-3.7-flash", "gemini-3.8-flash"])
    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_effort_string_is_preserved(self, model, effort):
        result = self._transform(model, {"reasoning_effort": effort})

        assert result["reasoning_effort"] == effort
        assert "extra_body" not in result

    @pytest.mark.parametrize("summary", ["auto", "concise", "detailed"])
    def test_dict_reasoning_adds_google_include_thoughts(self, summary):
        optional_params = {
            "reasoning_effort": {"effort": "high", "summary": summary},
            "extra_body": {
                "extra_body": {
                    "google": {
                        "thinking_config": {"thinking_budget": 123},
                        "safety_settings": [{"category": "test"}],
                    },
                    "other_provider": {"value": True},
                },
                "sdk_extension": "preserved",
            },
        }
        original = deepcopy(optional_params)

        result = self._transform("gemini-3.8-flash", optional_params)

        assert result["reasoning_effort"] == "high"
        assert result["extra_body"] == {
            "extra_body": {
                "google": {
                    "thinking_config": {
                        "thinking_budget": 123,
                        "include_thoughts": True,
                    },
                    "safety_settings": [{"category": "test"}],
                },
                "other_provider": {"value": True},
            },
            "sdk_extension": "preserved",
        }
        assert optional_params == original

    def test_summary_only_adds_include_thoughts_without_inventing_effort(self):
        result = self._transform(
            "gemini-3.7-flash",
            {"reasoning_effort": {"summary": "detailed"}},
        )

        assert "reasoning_effort" not in result
        assert result["extra_body"]["extra_body"]["google"]["thinking_config"]["include_thoughts"] is True

    @pytest.mark.parametrize("explicit_value", [False, True])
    def test_explicit_include_thoughts_wins(self, explicit_value):
        result = self._transform(
            "gemini-3.8-flash",
            {
                "reasoning_effort": {"effort": "medium", "summary": "detailed"},
                "extra_body": {
                    "extra_body": {
                        "google": {"thinking_config": {"include_thoughts": explicit_value}}
                    }
                },
            },
        )

        assert result["extra_body"]["extra_body"]["google"]["thinking_config"]["include_thoughts"] is explicit_value

    def test_flat_extra_body_is_not_relocated_or_inspected(self):
        optional_params = {
            "reasoning_effort": {"effort": "high", "summary": "detailed"},
            "extra_body": {
                "google": {"thinking_config": {"thinking_budget": 123}},
                "sdk_extension": "preserved",
            },
        }
        original = deepcopy(optional_params)

        result = self._transform("gemini-3.8-flash", optional_params)

        assert result["reasoning_effort"] == "high"
        assert result["extra_body"]["google"] == original["extra_body"]["google"]
        assert result["extra_body"]["sdk_extension"] == "preserved"
        assert result["extra_body"]["extra_body"] == {
            "google": {"thinking_config": {"include_thoughts": True}}
        }
        assert optional_params == original

    @pytest.mark.parametrize("reasoning_effort", [None, "none", "disable", "disabled"])
    @patch(
        "litellm.llms.anthropic.messages.utils.is_reasoning_auto_summary_enabled",
        return_value=True,
    )
    def test_auto_summary_does_not_inject_without_enabled_reasoning(self, mock_auto, reasoning_effort):
        optional_params = {} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}

        result = self._transform("gemini-3.8-flash", optional_params)

        assert "extra_body" not in result

    @patch(
        "litellm.llms.anthropic.messages.utils.is_reasoning_auto_summary_enabled",
        return_value=True,
    )
    def test_auto_summary_injects_for_explicit_enabled_reasoning(self, mock_auto):
        result = self._transform("gemini-3.8-flash", {"reasoning_effort": "low"})

        assert result["extra_body"]["extra_body"]["google"]["thinking_config"]["include_thoughts"] is True

    @patch(
        "litellm.llms.anthropic.messages.utils.is_reasoning_auto_summary_enabled",
        return_value=False,
    )
    def test_existing_reasoning_effort_not_overwritten(self, mock_auto):
        """If reasoning_effort is already set, thinking should not overwrite it."""
        result = self._map(
            "gpt-5",
            {
                "reasoning_effort": "medium",
                "thinking": {"type": "enabled", "budget_tokens": 20000},
            },
        )
        # The existing reasoning_effort should be preserved
        assert result["reasoning_effort"] == "medium"

    @patch(
        "litellm.llms.anthropic.messages.utils.is_reasoning_auto_summary_enabled",
        return_value=False,
    )
    def test_gpt_dict_reasoning_effort_normalized(self, mock_auto):
        """GPT models: dict reasoning_effort gets normalized to string by
        parent GPT5Config (which mutates non_default_params in place).
        The Copilot restore logic reads from non_default_params, but by
        then the dict has already been replaced with a string."""
        original_dict = {"effort": "high", "summary": "detailed"}
        result = self._map(
            "gpt-5",
            {"reasoning_effort": original_dict},
        )
        # GPT5Config normalizes dict to string for chat/completions API
        assert result["reasoning_effort"] == "high"
