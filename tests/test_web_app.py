from pathlib import Path
import unittest

import web_app


class WebAppHelperTests(unittest.TestCase):
    def test_safe_filename_strips_path_and_unsafe_characters(self):
        self.assertEqual(web_app._safe_filename("../../my clip!.mp4"), "my_clip.mp4")

    def test_validate_aspect_ratio_accepts_width_height(self):
        self.assertEqual(web_app._validate_aspect_ratio("9:16"), "9:16")

    def test_validate_aspect_ratio_rejects_invalid_values(self):
        with self.assertRaisesRegex(ValueError, "WIDTH:HEIGHT"):
            web_app._validate_aspect_ratio("916")

    def test_build_command_matches_cli_flags(self):
        values = {
            "mode": "local",
            "aspect_ratio": "9:16",
            "num_clips": "4",
            "format": "1080",
            "language": "en",
        }
        cmd = web_app._build_command("/tmp/input.mp4", values, Path("/tmp/result.json"))

        self.assertIn(str(web_app.APP_ROOT / "main.py"), cmd)
        self.assertIn("/tmp/input.mp4", cmd)
        self.assertIn("--mode", cmd)
        self.assertIn("local", cmd)
        self.assertIn("--language", cmd)
        self.assertIn("en", cmd)
        self.assertIn("--output-json", cmd)
        self.assertIn("/tmp/result.json", cmd)

    def test_job_env_uses_isolated_output_dir_when_form_is_blank(self):
        values = {
            "local_output_dir": "",
            "llm_provider": "gemini",
            "gemini_provider": "cli",
            "openai_model": "",
            "gemini_model": "gemini-2.5-flash",
            "antigravity_cli_model": "gemini-2.5-flash",
            "antigravity_cli_fallback_model": "",
            "antigravity_cli_home": "",
            "antigravity_bin": "",
            "local_whisper_model": "base",
            "local_whisper_device": "auto",
            "muapi_api_key": "",
            "openai_api_key": "",
            "gemini_api_key": "",
        }
        env = web_app._job_env(values, Path("/tmp/web-output"))

        self.assertEqual(env["LOCAL_OUTPUT_DIR"], "/tmp/web-output")
        self.assertEqual(env["LLM_PROVIDER"], "gemini")
        self.assertEqual(env["GEMINI_PROVIDER"], "cli")


if __name__ == "__main__":
    unittest.main()
