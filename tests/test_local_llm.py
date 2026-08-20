import unittest
from unittest import mock

from shorts_generator.local import llm


class GeminiProviderTests(unittest.TestCase):
    def test_auto_prefers_sdk_when_api_key_exists(self):
        with (
            mock.patch.object(llm, "GEMINI_PROVIDER", "auto"),
            mock.patch.object(llm, "GEMINI_API_KEY", "key"),
            mock.patch.object(llm, "find_antigravity_binary", return_value="/usr/bin/agy"),
        ):
            provider = llm.resolve_gemini_provider()

        self.assertEqual(provider["kind"], "sdk")
        self.assertEqual(provider["api_key"], "key")

    def test_auto_uses_cli_when_no_api_key_exists(self):
        with (
            mock.patch.object(llm, "GEMINI_PROVIDER", "auto"),
            mock.patch.object(llm, "GEMINI_API_KEY", ""),
            mock.patch.object(llm, "find_antigravity_binary", return_value="/usr/bin/agy"),
        ):
            provider = llm.resolve_gemini_provider()

        self.assertEqual(provider["kind"], "cli")
        self.assertEqual(provider["cli_bin"], "/usr/bin/agy")

    def test_sdk_then_cli_falls_back_on_retryable_sdk_error(self):
        provider = {
            "kind": "sdk_then_cli",
            "primary": {"kind": "sdk", "api_key": "key", "model": "gemini-test"},
            "fallback": {
                "kind": "cli",
                "cli_bin": "/usr/bin/agy",
                "cli_home": "/tmp",
                "model": "gemini-test",
            },
        }

        with (
            mock.patch.object(llm, "run_gemini_sdk", side_effect=RuntimeError("429 quota exhausted")),
            mock.patch.object(llm, "run_antigravity_cli", return_value='{"highlights": []}'),
        ):
            response = llm.run_sdk_then_cli(provider, "prompt")

        self.assertEqual(response, '{"highlights": []}')
        self.assertEqual(provider["result_kind"], "cli")
        self.assertEqual(provider["fallback_from_provider"], "sdk")

    def test_sdk_then_cli_does_not_mask_non_provider_error(self):
        provider = {
            "kind": "sdk_then_cli",
            "primary": {"kind": "sdk", "api_key": "key", "model": "gemini-test"},
            "fallback": {
                "kind": "cli",
                "cli_bin": "/usr/bin/agy",
                "cli_home": "/tmp",
                "model": "gemini-test",
            },
        }

        with (
            mock.patch.object(llm, "run_gemini_sdk", side_effect=RuntimeError("schema validation failed")),
            mock.patch.object(llm, "run_antigravity_cli") as cli_mock,
        ):
            with self.assertRaisesRegex(RuntimeError, "schema validation failed"):
                llm.run_sdk_then_cli(provider, "prompt")

        cli_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
