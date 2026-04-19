"""
Tests for reasoning_text alias in _extract_reasoning_content (commit 2).

Copilot Claude returns `reasoning_text` instead of `reasoning_content`.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath("../.."))

from litellm.litellm_core_utils.prompt_templates.common_utils import (
    _extract_reasoning_content,
)


class TestReasoningTextAlias:
    """Test that reasoning_text is treated as a reasoning_content alias."""

    def test_reasoning_text_extracted(self):
        message = {
            "reasoning_text": "Let me think about this...",
            "content": "The answer is 42.",
        }
        reasoning, content = _extract_reasoning_content(message)
        assert reasoning == "Let me think about this..."
        assert content == "The answer is 42."

    def test_reasoning_content_still_works(self):
        """Ensure the original reasoning_content field still works."""
        message = {
            "reasoning_content": "Original reasoning",
            "content": "Answer",
        }
        reasoning, content = _extract_reasoning_content(message)
        assert reasoning == "Original reasoning"
        assert content == "Answer"

    def test_reasoning_content_takes_precedence(self):
        """If both reasoning_content and reasoning_text are present,
        reasoning_content should win (it's checked first)."""
        message = {
            "reasoning_content": "From reasoning_content",
            "reasoning_text": "From reasoning_text",
            "content": "Answer",
        }
        reasoning, content = _extract_reasoning_content(message)
        assert reasoning == "From reasoning_content"

    def test_reasoning_text_without_content(self):
        message = {"reasoning_text": "Thinking..."}
        reasoning, content = _extract_reasoning_content(message)
        assert reasoning == "Thinking..."
        assert content is None

    def test_no_reasoning_fields(self):
        message = {"content": "Just content"}
        reasoning, content = _extract_reasoning_content(message)
        assert reasoning is None
        assert content == "Just content"
