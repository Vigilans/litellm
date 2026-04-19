"""
Tests for Anthropic beta headers config for GitHub Copilot (commit 3).

Verifies the github_copilot provider entry exists in
anthropic_beta_headers_config.json with correct header mappings.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath("../.."))


@pytest.fixture(scope="module")
def beta_headers_config():
    """Load the anthropic_beta_headers_config.json."""
    json_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "..",
        "litellm",
        "anthropic_beta_headers_config.json",
    )
    with open(json_path) as f:
        return json.load(f)


class TestCopilotBetaHeadersConfig:
    """Test github_copilot provider entry in beta headers config."""

    def test_github_copilot_provider_exists(self, beta_headers_config):
        assert "github_copilot" in beta_headers_config

    @pytest.mark.parametrize(
        "header",
        [
            "context-management-2025-06-27",
            "interleaved-thinking-2025-05-14",
            "structured-outputs-2025-11-13",
            "effort-2025-11-24",
            "fast-mode-2026-02-01",
            "compact-2026-01-12",
            "advanced-tool-use-2025-11-20",
            "computer-use-2025-11-24",
        ],
    )
    def test_supported_headers_mapped(self, beta_headers_config, header):
        """Supported headers should map to themselves (non-null)."""
        copilot = beta_headers_config["github_copilot"]
        assert header in copilot, f"Header {header} missing from github_copilot config"
        assert copilot[header] is not None, f"Header {header} should be supported"

    @pytest.mark.parametrize(
        "header",
        [
            "web-search-2025-03-05",
            "web-fetch-2025-09-10",
            "files-api-2025-04-14",
            "mcp-client-2025-11-20",
            "mcp-client-2025-04-04",
            "code-execution-2025-08-25",
        ],
    )
    def test_unsupported_headers_null(self, beta_headers_config, header):
        """Unsupported headers should be null."""
        copilot = beta_headers_config["github_copilot"]
        assert header in copilot, f"Header {header} missing from github_copilot config"
        assert copilot[header] is None, f"Header {header} should be null (unsupported)"
