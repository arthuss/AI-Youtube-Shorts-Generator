"""Local LLM backend: OpenAI, Gemini SDK, or Antigravity CLI."""
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional

from ..config import (
    ANTIGRAVITY_BIN,
    ANTIGRAVITY_CLI_FALLBACK_MODEL,
    ANTIGRAVITY_CLI_HOME,
    ANTIGRAVITY_CLI_MODEL,
    ANTIGRAVITY_CLI_TIMEOUT_SECONDS,
    GEMINI_MODEL,
    GEMINI_PROVIDER,
    GEMINI_SDK_MODEL,
    LLM_PROVIDER,
    OPENAI_MODEL,
    GEMINI_API_KEY,
    require_gemini_key,
    require_openai_key,
)


APP_ROOT = Path(__file__).resolve().parents[2]
ANTIGRAVITY_BINARY_CANDIDATES = ("agy", "antigravity", "antigravity-cli", "gcli")
ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def call_openai_llm(prompt: str) -> str:
    """OpenAI Chat Completions backend used by --mode local."""
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "openai is required for --mode local. Install it with:\n"
            "    pip install -r requirements-local.txt"
        ) from e

    client = OpenAI(api_key=require_openai_key())
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or ""


def normalize_gemini_model_name(model_name: Optional[str]) -> str:
    """Normalize a few human-friendly model aliases without hiding custom names."""
    if not model_name:
        return ""

    normalized = model_name.strip()
    aliases = {
        "gemini 3.5 flash": "gemini-3.5-flash",
        "gemini 3 pro preview": "gemini-3-pro-preview",
    }
    return aliases.get(normalized.lower(), normalized)


def find_antigravity_binary() -> Optional[str]:
    configured = ANTIGRAVITY_BIN.strip()
    candidates = (configured,) if configured else ANTIGRAVITY_BINARY_CANDIDATES
    for candidate in candidates:
        if not candidate:
            continue
        if "/" in candidate:
            path = Path(candidate).expanduser()
            if path.exists() and os.access(path, os.X_OK):
                return str(path)
            continue
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def build_sdk_provider(api_key: str, model: str) -> Dict[str, str]:
    return {
        "kind": "sdk",
        "api_key": api_key,
        "model": normalize_gemini_model_name(model),
    }


def build_cli_provider(cli_bin: str, cli_home: str, model: str) -> Dict[str, str]:
    return {
        "kind": "cli",
        "engine": "antigravity",
        "cli_bin": cli_bin,
        "cli_home": cli_home,
        "model": normalize_gemini_model_name(model),
    }


def build_sdk_then_cli_provider(
    api_key: str,
    cli_bin: str,
    cli_home: str,
    model: str,
) -> Dict[str, object]:
    normalized_model = normalize_gemini_model_name(model)
    return {
        "kind": "sdk_then_cli",
        "model": normalized_model,
        "primary": build_sdk_provider(api_key, normalized_model or GEMINI_SDK_MODEL),
        "fallback": build_cli_provider(cli_bin, cli_home, normalized_model or ANTIGRAVITY_CLI_MODEL),
    }


def _sdk_then_cli_provider_names() -> set[str]:
    return {
        "sdk_then_cli",
        "sdk-then-cli",
        "sdk_then_antigravity",
        "sdk-then-antigravity",
        "free_api_then_cli",
        "free-api-then-cli",
    }


def resolve_gemini_provider(
    provider_name: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, object]:
    """Resolve the configured Gemini transport for transcript-only prompts."""
    provider_name = (provider_name or GEMINI_PROVIDER or "auto").strip().lower()
    model_name = normalize_gemini_model_name(model_name or GEMINI_MODEL)
    cli_bin = find_antigravity_binary()
    api_key = GEMINI_API_KEY

    if provider_name == "auto":
        if api_key:
            return build_sdk_provider(api_key, model_name or GEMINI_SDK_MODEL)
        if cli_bin:
            return build_cli_provider(cli_bin, ANTIGRAVITY_CLI_HOME, model_name or ANTIGRAVITY_CLI_MODEL)
        raise RuntimeError(
            "No usable Gemini provider found. Set GEMINI_API_KEY for SDK mode, "
            "or install/authenticate Antigravity CLI and set GEMINI_PROVIDER=cli."
        )

    if provider_name in {"sdk", "api", "google-genai", "genai"}:
        return build_sdk_provider(require_gemini_key(), model_name or GEMINI_SDK_MODEL)

    if provider_name in {"cli", "antigravity", "antigravity-cli", "agy"}:
        if not cli_bin:
            raise RuntimeError(
                "Antigravity CLI binary not found. Install it and ensure `agy` is in PATH, "
                "or set ANTIGRAVITY_BIN to its absolute path."
            )
        return build_cli_provider(cli_bin, ANTIGRAVITY_CLI_HOME, model_name or ANTIGRAVITY_CLI_MODEL)

    if provider_name in _sdk_then_cli_provider_names():
        if not cli_bin:
            raise RuntimeError(
                "Antigravity CLI binary not found. Install it and ensure `agy` is in PATH, "
                "or set ANTIGRAVITY_BIN to its absolute path."
            )
        return build_sdk_then_cli_provider(require_gemini_key(), cli_bin, ANTIGRAVITY_CLI_HOME, model_name or GEMINI_SDK_MODEL)

    raise RuntimeError(
        "Unsupported GEMINI_PROVIDER. Use auto, sdk, cli, or sdk_then_cli."
    )


def _gemini_generation_config() -> Dict[str, object]:
    return {
        "temperature": 0.2,
        "response_mime_type": "application/json",
        "max_output_tokens": 8192,
    }


def run_gemini_sdk(provider: Dict[str, object], prompt: str) -> str:
    try:
        from google import genai  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "google-genai is required for LLM_PROVIDER=gemini. Install it with:\n"
            "    pip install -r requirements-local.txt"
        ) from e

    client = genai.Client(api_key=str(provider["api_key"]))
    response = client.models.generate_content(
        model=str(provider["model"] or GEMINI_MODEL),
        contents=prompt,
        config=_gemini_generation_config(),
    )
    if not response.text:
        raise RuntimeError("Gemini SDK returned an empty response.")
    return response.text


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def cli_environment(cli_home: str) -> Dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = cli_home
    env["ANTIGRAVITY_CLI_HOME"] = cli_home
    env["GEMINI_CLI_HOME"] = cli_home
    env.pop("GOOGLE_API_KEY", None)
    env.pop("GEMINI_API_KEY", None)
    env.setdefault("GOOGLE_GENAI_USE_GCA", "true")
    env["GEMINI_CLI_NO_RELAUNCH"] = "1"
    env["GEMINI_CLI_TRUST_WORKSPACE"] = "true"
    env["AGY_CLI_HIDE_ACCOUNT_INFO"] = env.get("AGY_CLI_HIDE_ACCOUNT_INFO", "true")
    env["NO_BROWSER"] = "true"
    env["AGY_CLI_NO_BROWSER"] = "true"
    return env


def build_antigravity_command(provider: Dict[str, object], prompt: str) -> list[str]:
    cmd = [str(provider["cli_bin"])]
    model = str(provider.get("model") or "")
    if model:
        cmd.extend(["--model", model])
    cmd.extend(["-p", prompt])
    extra_args = os.environ.get("ANTIGRAVITY_CLI_EXTRA_ARGS", "").strip()
    if extra_args:
        cmd.extend(shlex.split(extra_args))
    return cmd


def parse_cli_response(stdout: str, stderr: str) -> str:
    stdout = strip_ansi(stdout or "").strip()
    stderr = strip_ansi(stderr or "").strip()
    combined = f"{stdout}\n{stderr}".lower()
    if (
        "authentication required" in combined
        or "please visit the url to log in" in combined
        or "paste the authorization code" in combined
        or "authentication timed out" in combined
    ):
        raise RuntimeError(
            "Antigravity CLI is not authenticated yet. Run the Google OAuth flow in WSL and retry."
        )

    if stdout:
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            if payload.get("error"):
                error = payload["error"]
                if isinstance(error, dict):
                    raise RuntimeError(error.get("message", "Antigravity CLI request failed."))
                raise RuntimeError(str(error))
            for key in ("response", "text", "content"):
                if payload.get(key):
                    return str(payload[key]).strip()
        return stdout

    raise RuntimeError(stderr or "Antigravity CLI returned an empty response.")


def should_retry_with_fallback_model(error_message: str) -> bool:
    normalized = (error_message or "").lower()
    if any(marker in normalized for marker in ("authentication", "sign in", "oauth", "authorization code")):
        return False
    return any(
        marker in normalized
        for marker in (
            "model not found",
            "unsupported model",
            "model is not available",
            "model unavailable",
            "resource_exhausted",
            "resource exhausted",
            "quota",
            "rate limit",
            "capacity",
            "429",
        )
    )


def should_fallback_from_sdk(error_message: str) -> bool:
    normalized = (error_message or "").lower()
    return any(
        marker in normalized
        for marker in (
            "api key",
            "apikey",
            "authentication",
            "authorization",
            "billing",
            "blocked",
            "capacity",
            "deadline",
            "empty response",
            "forbidden",
            "internal error",
            "invalid_argument",
            "permission_denied",
            "quota",
            "rate limit",
            "resource_exhausted",
            "resource exhausted",
            "service unavailable",
            "timeout",
            "transport",
            "too many requests",
            "unauthenticated",
            "unavailable",
            "401",
            "403",
            "429",
            "500",
            "502",
            "503",
            "504",
        )
    )


def run_antigravity_command(
    provider: Dict[str, object],
    prompt: str,
    timeout_seconds: float,
) -> str:
    cmd = build_antigravity_command(provider, prompt)
    try:
        result = subprocess.run(
            cmd,
            cwd=str(APP_ROOT),
            env=cli_environment(str(provider["cli_home"])),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Antigravity CLI timed out.") from exc

    stdout = result.stdout or ""
    stderr = result.stderr or ""
    if result.returncode != 0:
        try:
            parse_cli_response(stdout, stderr)
        except RuntimeError:
            raise
        raise RuntimeError(
            strip_ansi(stderr).strip()
            or strip_ansi(stdout).strip()
            or f"Antigravity CLI exited with code {result.returncode}."
        )
    return parse_cli_response(stdout, stderr)


def run_antigravity_cli(
    provider: Dict[str, object],
    prompt: str,
    timeout_seconds: float = ANTIGRAVITY_CLI_TIMEOUT_SECONDS,
) -> str:
    try:
        return run_antigravity_command(provider, prompt, timeout_seconds)
    except RuntimeError as exc:
        fallback_model = normalize_gemini_model_name(ANTIGRAVITY_CLI_FALLBACK_MODEL)
        if (
            not fallback_model
            or provider.get("model") == fallback_model
            or not should_retry_with_fallback_model(str(exc))
        ):
            raise

        primary_model = str(provider.get("model") or "")
        fallback_provider = {**provider, "model": fallback_model}
        response = run_antigravity_command(fallback_provider, prompt, timeout_seconds)
        provider["model"] = fallback_model
        provider["fallback_from_model"] = primary_model
        return response


def run_sdk_then_cli(provider: Dict[str, object], prompt: str) -> str:
    primary = provider["primary"]
    fallback = provider["fallback"]
    try:
        response = run_gemini_sdk(primary, prompt)  # type: ignore[arg-type]
        provider["result_kind"] = primary["kind"]  # type: ignore[index]
        provider["result_model"] = primary["model"]  # type: ignore[index]
        return response
    except Exception as exc:
        if not should_fallback_from_sdk(str(exc)):
            raise
        provider["fallback_from_provider"] = "sdk"
        provider["fallback_reason"] = str(exc)
        response = run_antigravity_cli(fallback, prompt)  # type: ignore[arg-type]
        provider["result_kind"] = fallback["kind"]  # type: ignore[index]
        provider["result_model"] = fallback["model"]  # type: ignore[index]
        if fallback.get("fallback_from_model"):  # type: ignore[union-attr]
            provider["fallback_from_model"] = fallback["fallback_from_model"]  # type: ignore[index]
        return response


def run_gemini_provider(provider: Dict[str, object], prompt: str) -> str:
    if provider["kind"] == "cli":
        return run_antigravity_cli(provider, prompt)
    if provider["kind"] == "sdk_then_cli":
        return run_sdk_then_cli(provider, prompt)
    return run_gemini_sdk(provider, prompt)


def call_gemini_llm(prompt: str, provider_name: Optional[str] = None) -> str:
    """Gemini backend used by --mode local when LLM_PROVIDER=gemini."""
    provider = resolve_gemini_provider(provider_name=provider_name)
    return run_gemini_provider(provider, prompt)


def call_local_llm(prompt: str) -> str:
    """Dispatch to the configured local LLM provider."""
    provider = (LLM_PROVIDER or "openai").strip().lower()
    if provider == "openai":
        return call_openai_llm(prompt)
    if provider == "gemini":
        return call_gemini_llm(prompt)
    if provider in {"antigravity", "antigravity-cli", "agy"}:
        return call_gemini_llm(prompt, provider_name="cli")
    raise RuntimeError(
        f"Unknown LLM_PROVIDER={provider!r}. Use 'openai', 'gemini', or 'antigravity'."
    )
