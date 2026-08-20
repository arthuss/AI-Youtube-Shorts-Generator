"""Dependency-free local web UI for AI YouTube Shorts Generator."""
import argparse
import cgi
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from shorts_generator import config


APP_ROOT = Path(__file__).resolve().parent
RUNTIME_DIR = APP_ROOT / ".runtime" / "web"
UPLOAD_DIR = RUNTIME_DIR / "uploads"
JOB_DIR = RUNTIME_DIR / "jobs"
PROCESS_LOCK = threading.Lock()
JOBS = {}
JOBS_LOCK = threading.Lock()


def _now() -> float:
    return time.time()


def _safe_filename(filename: str) -> str:
    name = Path(filename or "upload.mp4").name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    path = Path(name or "upload.mp4")
    stem = path.stem.rstrip("_-.") or "upload"
    suffix = path.suffix if path.suffix else ".mp4"
    return f"{stem}{suffix}"[:160]


def _parse_int(value: str, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _validate_aspect_ratio(value: str) -> str:
    value = (value or "9:16").strip()
    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError("Aspect ratio must use WIDTH:HEIGHT, for example 9:16.")
    try:
        width = float(parts[0])
        height = float(parts[1])
    except ValueError as exc:
        raise ValueError("Aspect ratio must contain numbers, for example 9:16.") from exc
    if width <= 0 or height <= 0:
        raise ValueError("Aspect ratio values must be greater than zero.")
    return f"{parts[0].strip()}:{parts[1].strip()}"


def _job_snapshot(job_id: str) -> dict:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return {}
        return {
            "id": job["id"],
            "status": job["status"],
            "created_at": job["created_at"],
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
            "error": job.get("error"),
            "logs": list(job.get("logs", [])),
            "summary": job.get("summary"),
            "result_json": job.get("result_json"),
        }


def _update_job(job_id: str, **updates) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(updates)


def _append_log(job_id: str, line: str) -> None:
    line = (line or "").rstrip()
    if not line:
        return
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        logs = job.setdefault("logs", [])
        logs.append(line)
        if len(logs) > 500:
            del logs[: len(logs) - 500]


def _build_command(source: str, values: dict, result_json: Path) -> list[str]:
    mode = values["mode"]
    aspect_ratio = _validate_aspect_ratio(values["aspect_ratio"])
    num_clips = _parse_int(values["num_clips"], 3, 1, 12)
    download_format = values["format"] if values["format"] in {"360", "480", "720", "1080"} else "720"

    cmd = [
        sys.executable,
        str(APP_ROOT / "main.py"),
        source,
        "--mode",
        mode,
        "--num-clips",
        str(num_clips),
        "--aspect-ratio",
        aspect_ratio,
        "--format",
        download_format,
        "--output-json",
        str(result_json),
    ]
    language = values.get("language", "").strip()
    if language:
        cmd.extend(["--language", language])
    return cmd


def _job_env(values: dict, output_dir: Path) -> dict:
    env = os.environ.copy()
    env["LOCAL_OUTPUT_DIR"] = values.get("local_output_dir", "").strip() or str(output_dir)

    passthrough = {
        "LLM_PROVIDER": "llm_provider",
        "OPENAI_MODEL": "openai_model",
        "GEMINI_MODEL": "gemini_model",
        "GEMINI_PROVIDER": "gemini_provider",
        "GEMINI_SDK_MODEL": "gemini_model",
        "ANTIGRAVITY_CLI_MODEL": "antigravity_cli_model",
        "ANTIGRAVITY_CLI_FALLBACK_MODEL": "antigravity_cli_fallback_model",
        "ANTIGRAVITY_CLI_HOME": "antigravity_cli_home",
        "ANTIGRAVITY_BIN": "antigravity_bin",
        "LOCAL_WHISPER_MODEL": "local_whisper_model",
        "LOCAL_WHISPER_DEVICE": "local_whisper_device",
    }
    for env_name, field_name in passthrough.items():
        value = values.get(field_name, "").strip()
        if value:
            env[env_name] = value

    secrets = {
        "MUAPI_API_KEY": "muapi_api_key",
        "OPENAI_API_KEY": "openai_api_key",
        "GEMINI_API_KEY": "gemini_api_key",
    }
    for env_name, field_name in secrets.items():
        value = values.get(field_name, "").strip()
        if value:
            env[env_name] = value

    return env


def _summarize_result(result_json: Path) -> dict:
    payload = json.loads(result_json.read_text(encoding="utf-8"))
    shorts = []
    for short in payload.get("shorts", []):
        shorts.append(
            {
                "title": short.get("title"),
                "score": short.get("score"),
                "start_time": short.get("start_time"),
                "end_time": short.get("end_time"),
                "hook_sentence": short.get("hook_sentence"),
                "virality_reason": short.get("virality_reason"),
                "clip_url": short.get("clip_url"),
                "error": short.get("error"),
            }
        )
    return {
        "mode": payload.get("mode"),
        "source_video_url": payload.get("source_video_url"),
        "highlights_count": len(payload.get("highlights", [])),
        "shorts": shorts,
    }


def _run_job(job_id: str) -> None:
    snapshot = _job_snapshot(job_id)
    if not snapshot:
        return
    with JOBS_LOCK:
        job = JOBS[job_id]
        cmd = list(job["cmd"])
        env = dict(job["env"])
        result_json = Path(job["result_json"])

    _append_log(job_id, "Waiting for worker slot...")
    with PROCESS_LOCK:
        _update_job(job_id, status="running", started_at=_now())
        _append_log(job_id, "Running: " + " ".join(cmd))
        process = subprocess.Popen(
            cmd,
            cwd=str(APP_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert process.stdout is not None
        for line in process.stdout:
            _append_log(job_id, line)
        return_code = process.wait()

    if return_code != 0:
        _update_job(
            job_id,
            status="failed",
            finished_at=_now(),
            error=f"Generator exited with code {return_code}.",
        )
        return

    try:
        summary = _summarize_result(result_json)
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            finished_at=_now(),
            error=f"Could not read result JSON: {exc}",
        )
        return

    _update_job(job_id, status="completed", finished_at=_now(), summary=summary)


def _field_value(form: cgi.FieldStorage, name: str, default: str = "") -> str:
    value = form.getfirst(name, default)
    if value is None:
        return default
    return str(value)


def _create_job(form: cgi.FieldStorage) -> dict:
    job_id = uuid.uuid4().hex
    job_dir = JOB_DIR / job_id
    upload_dir = UPLOAD_DIR / job_id
    output_dir = job_dir / "output"
    job_dir.mkdir(parents=True, exist_ok=True)
    upload_dir.mkdir(parents=True, exist_ok=True)

    values = {
        "mode": _field_value(form, "mode", "local"),
        "url": _field_value(form, "url", "").strip(),
        "num_clips": _field_value(form, "num_clips", "3"),
        "aspect_ratio": _field_value(form, "custom_aspect_ratio", "").strip()
        or _field_value(form, "aspect_ratio", "9:16"),
        "format": _field_value(form, "format", "720"),
        "language": _field_value(form, "language", "").strip(),
        "llm_provider": _field_value(form, "llm_provider", config.LLM_PROVIDER),
        "openai_model": _field_value(form, "openai_model", config.OPENAI_MODEL),
        "gemini_model": _field_value(form, "gemini_model", config.GEMINI_MODEL),
        "gemini_provider": _field_value(form, "gemini_provider", config.GEMINI_PROVIDER),
        "antigravity_cli_model": _field_value(form, "antigravity_cli_model", config.ANTIGRAVITY_CLI_MODEL),
        "antigravity_cli_fallback_model": _field_value(
            form,
            "antigravity_cli_fallback_model",
            config.ANTIGRAVITY_CLI_FALLBACK_MODEL,
        ),
        "antigravity_cli_home": _field_value(form, "antigravity_cli_home", config.ANTIGRAVITY_CLI_HOME),
        "antigravity_bin": _field_value(form, "antigravity_bin", config.ANTIGRAVITY_BIN),
        "local_whisper_model": _field_value(form, "local_whisper_model", config.LOCAL_WHISPER_MODEL),
        "local_whisper_device": _field_value(form, "local_whisper_device", config.LOCAL_WHISPER_DEVICE),
        "local_output_dir": _field_value(form, "local_output_dir", "").strip(),
        "muapi_api_key": _field_value(form, "muapi_api_key", ""),
        "openai_api_key": _field_value(form, "openai_api_key", ""),
        "gemini_api_key": _field_value(form, "gemini_api_key", ""),
    }

    if values["mode"] not in {"api", "local"}:
        raise ValueError("Mode must be api or local.")
    _validate_aspect_ratio(values["aspect_ratio"])

    upload = form["video_file"] if "video_file" in form else None
    has_upload = bool(upload is not None and getattr(upload, "filename", ""))
    has_url = bool(values["url"])
    if has_upload and has_url:
        raise ValueError("Use either a video upload or a URL, not both.")
    if not has_upload and not has_url:
        raise ValueError("Add a YouTube URL or upload a local video.")
    if has_upload and values["mode"] != "local":
        raise ValueError("Uploaded files require local mode.")

    if has_upload:
        upload_name = _safe_filename(upload.filename)
        source_path = upload_dir / upload_name
        with source_path.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        source = str(source_path)
    else:
        source = values["url"]

    result_json = job_dir / "result.json"
    cmd = _build_command(source, values, result_json)
    env = _job_env(values, output_dir)

    job = {
        "id": job_id,
        "status": "queued",
        "created_at": _now(),
        "logs": [],
        "cmd": cmd,
        "env": env,
        "result_json": str(result_json),
    }
    with JOBS_LOCK:
        JOBS[job_id] = job

    thread = threading.Thread(target=_run_job, args=(job_id,), daemon=True)
    thread.start()
    return _job_snapshot(job_id)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_served_file(raw_path: str) -> Path:
    raw_path = raw_path or ""
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = APP_ROOT / path
    path = path.resolve()
    allowed_roots = (APP_ROOT.resolve(), Path("/tmp").resolve())
    if not any(_is_relative_to(path, root) for root in allowed_roots):
        raise PermissionError("File is outside the served workspace.")
    if not path.is_file():
        raise FileNotFoundError(raw_path)
    return path


def _defaults_json() -> str:
    values = {
        "mode": "local",
        "num_clips": 3,
        "aspect_ratio": "9:16",
        "format": "720",
        "llm_provider": config.LLM_PROVIDER,
        "openai_model": config.OPENAI_MODEL,
        "gemini_model": config.GEMINI_MODEL,
        "gemini_provider": config.GEMINI_PROVIDER,
        "antigravity_cli_model": config.ANTIGRAVITY_CLI_MODEL,
        "antigravity_cli_fallback_model": config.ANTIGRAVITY_CLI_FALLBACK_MODEL,
        "antigravity_cli_home": config.ANTIGRAVITY_CLI_HOME,
        "antigravity_bin": config.ANTIGRAVITY_BIN,
        "local_whisper_model": config.LOCAL_WHISPER_MODEL,
        "local_whisper_device": config.LOCAL_WHISPER_DEVICE,
    }
    return json.dumps(values, ensure_ascii=True)


def _render_index() -> str:
    return INDEX_HTML.replace("__DEFAULTS__", _defaults_json())


class WebHandler(BaseHTTPRequestHandler):
    server_version = "ShortsGeneratorWeb/0.1"

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            payload = _render_index().encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            return
        self.send_response(HTTPStatus.NOT_FOUND)
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(_render_index())
            return
        if parsed.path.startswith("/jobs/"):
            job_id = parsed.path.rsplit("/", 1)[-1]
            job = _job_snapshot(job_id)
            if not job:
                self._send_json({"error": "Job not found."}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(job)
            return
        if parsed.path == "/files":
            query = parse_qs(parsed.query)
            raw_path = query.get("path", [""])[0]
            try:
                path = _resolve_served_file(raw_path)
            except (FileNotFoundError, PermissionError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_file(path)
            return
        self._send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/jobs":
            self._send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)
            return
        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                    "CONTENT_LENGTH": self.headers.get("Content-Length", "0"),
                },
            )
            job = _create_job(form)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        self._send_json(job, status=HTTPStatus.CREATED)

    def log_message(self, fmt: str, *args) -> None:
        print(f"[web] {self.address_string()} - {fmt % args}", flush=True)

    def _send_html(self, body: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path) -> None:
        content_type, _ = mimetypes.guess_type(str(path))
        content_type = content_type or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Content-Disposition", f'inline; filename="{path.name}"')
        self.end_headers()
        with path.open("rb") as handle:
            shutil.copyfileobj(handle, self.wfile)


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI YouTube Shorts Generator</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --panel-strong: #f0f3f7;
      --text: #17202a;
      --muted: #5d6875;
      --line: #d7dde5;
      --accent: #0f766e;
      --accent-strong: #0b5f58;
      --danger: #b42318;
      --ok: #157347;
      --shadow: 0 14px 35px rgba(16, 24, 40, 0.08);
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 15px;
      line-height: 1.45;
    }

    header {
      border-bottom: 1px solid var(--line);
      background: #ffffff;
    }

    .topbar {
      width: min(1320px, calc(100vw - 32px));
      min-height: 68px;
      margin: 0 auto;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }

    h1 {
      margin: 0;
      font-size: 22px;
      line-height: 1.15;
      font-weight: 700;
      letter-spacing: 0;
    }

    .status-pill {
      min-width: 116px;
      min-height: 34px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border: 1px solid var(--line);
      border-radius: 999px;
      color: var(--muted);
      background: #fff;
      font-size: 13px;
      font-weight: 650;
      text-transform: uppercase;
    }

    main {
      width: min(1320px, calc(100vw - 32px));
      margin: 22px auto 34px;
      display: grid;
      grid-template-columns: minmax(380px, 520px) minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }

    form, .output {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }

    form {
      padding: 18px;
      display: grid;
      gap: 16px;
    }

    .section {
      display: grid;
      gap: 12px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--line);
    }

    .section:last-of-type {
      border-bottom: 0;
      padding-bottom: 0;
    }

    .section h2 {
      margin: 0;
      font-size: 13px;
      font-weight: 800;
      text-transform: uppercase;
      color: #344054;
      letter-spacing: 0;
    }

    .grid-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }

    label {
      display: grid;
      gap: 6px;
      color: #344054;
      font-size: 13px;
      font-weight: 650;
    }

    input, select {
      width: 100%;
      min-height: 40px;
      border: 1px solid #c9d2df;
      border-radius: 6px;
      padding: 8px 10px;
      background: #fff;
      color: var(--text);
      font: inherit;
      font-size: 14px;
      letter-spacing: 0;
    }

    input[type="file"] {
      padding: 7px;
    }

    input:focus, select:focus {
      outline: 2px solid rgba(15, 118, 110, 0.18);
      border-color: var(--accent);
    }

    .actions {
      display: flex;
      gap: 10px;
      align-items: center;
    }

    button {
      min-height: 42px;
      border: 1px solid transparent;
      border-radius: 6px;
      padding: 9px 14px;
      font: inherit;
      font-size: 14px;
      font-weight: 750;
      cursor: pointer;
      letter-spacing: 0;
    }

    button.primary {
      background: var(--accent);
      color: #fff;
    }

    button.primary:hover { background: var(--accent-strong); }

    button.secondary {
      background: #fff;
      border-color: var(--line);
      color: #344054;
    }

    button:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }

    .output {
      min-height: 720px;
      display: grid;
      grid-template-rows: auto auto 1fr;
      overflow: hidden;
    }

    .output-head {
      padding: 16px 18px;
      border-bottom: 1px solid var(--line);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }

    .output-head h2 {
      margin: 0;
      font-size: 18px;
      line-height: 1.2;
      letter-spacing: 0;
    }

    .summary {
      padding: 16px 18px;
      border-bottom: 1px solid var(--line);
      background: var(--panel-strong);
      display: none;
      gap: 12px;
    }

    .summary.active { display: grid; }

    .metrics {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
    }

    .metric {
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      padding: 10px;
      min-width: 0;
    }

    .metric span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
    }

    .metric strong {
      display: block;
      margin-top: 4px;
      overflow-wrap: anywhere;
      font-size: 15px;
    }

    .clips {
      display: grid;
      gap: 12px;
    }

    .clip-row {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: #fff;
      display: grid;
      grid-template-columns: minmax(220px, 320px) minmax(0, 1fr);
      gap: 12px;
      align-items: start;
    }

    video {
      width: 100%;
      aspect-ratio: 9 / 16;
      max-height: 420px;
      background: #101828;
      border-radius: 6px;
      display: block;
    }

    .clip-meta {
      min-width: 0;
      display: grid;
      gap: 7px;
    }

    .clip-title {
      font-weight: 800;
      font-size: 16px;
      overflow-wrap: anywhere;
    }

    .clip-line {
      color: #344054;
      overflow-wrap: anywhere;
    }

    a {
      color: var(--accent-strong);
      font-weight: 750;
      text-decoration: none;
    }

    a:hover { text-decoration: underline; }

    .logs {
      margin: 0;
      padding: 16px 18px;
      overflow: auto;
      background: #111827;
      color: #d1d5db;
      font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      white-space: pre-wrap;
      min-height: 360px;
    }

    .empty {
      color: var(--muted);
      padding: 16px 18px;
    }

    .error { color: var(--danger); font-weight: 750; }
    .success { color: var(--ok); font-weight: 750; }

    @media (max-width: 980px) {
      main { grid-template-columns: 1fr; }
      .output { min-height: 520px; }
      .clip-row { grid-template-columns: 1fr; }
      .metrics { grid-template-columns: 1fr; }
    }

    @media (max-width: 640px) {
      .topbar {
        width: min(100vw - 20px, 1320px);
        min-height: 64px;
        align-items: flex-start;
        flex-direction: column;
        justify-content: center;
        padding: 10px 0;
      }
      main {
        width: min(100vw - 20px, 1320px);
        margin-top: 14px;
      }
      .grid-2 { grid-template-columns: 1fr; }
      .actions { flex-direction: column; align-items: stretch; }
      button { width: 100%; }
    }
  </style>
</head>
<body>
  <header>
    <div class="topbar">
      <h1>AI YouTube Shorts Generator</h1>
      <div id="statusPill" class="status-pill">Idle</div>
    </div>
  </header>

  <main>
    <form id="jobForm">
      <section class="section">
        <h2>Source</h2>
        <label>
          YouTube URL
          <input name="url" type="url" placeholder="https://www.youtube.com/watch?v=...">
        </label>
        <label>
          Local video
          <input name="video_file" type="file" accept="video/*,.mp4,.mov,.mkv,.webm">
        </label>
        <label>
          Mode
          <select name="mode" data-default="mode">
            <option value="local">Local</option>
            <option value="api">API</option>
          </select>
        </label>
      </section>

      <section class="section">
        <h2>Clip Settings</h2>
        <div class="grid-2">
          <label>
            Clips
            <input name="num_clips" type="number" min="1" max="12" step="1" data-default="num_clips">
          </label>
          <label>
            Download
            <select name="format" data-default="format">
              <option value="360">360p</option>
              <option value="480">480p</option>
              <option value="720">720p</option>
              <option value="1080">1080p</option>
            </select>
          </label>
        </div>
        <div class="grid-2">
          <label>
            Aspect ratio
            <select name="aspect_ratio" data-default="aspect_ratio">
              <option value="9:16">9:16</option>
              <option value="1:1">1:1</option>
              <option value="4:5">4:5</option>
              <option value="16:9">16:9</option>
            </select>
          </label>
          <label>
            Custom ratio
            <input name="custom_aspect_ratio" type="text" placeholder="3:4">
          </label>
        </div>
        <label>
          Language
          <input name="language" type="text" maxlength="12" placeholder="auto">
        </label>
      </section>

      <section class="section">
        <h2>Local LLM</h2>
        <div class="grid-2">
          <label>
            Provider
            <select name="llm_provider" data-default="llm_provider">
              <option value="openai">OpenAI</option>
              <option value="gemini">Gemini</option>
              <option value="antigravity">Antigravity</option>
            </select>
          </label>
          <label>
            Gemini route
            <select name="gemini_provider" data-default="gemini_provider">
              <option value="auto">auto</option>
              <option value="sdk">sdk</option>
              <option value="cli">cli</option>
              <option value="sdk_then_cli">sdk_then_cli</option>
            </select>
          </label>
        </div>
        <label>
          OpenAI model
          <input name="openai_model" type="text" data-default="openai_model">
        </label>
        <label>
          Gemini model
          <input name="gemini_model" type="text" data-default="gemini_model">
        </label>
        <label>
          Antigravity model
          <input name="antigravity_cli_model" type="text" data-default="antigravity_cli_model">
        </label>
        <label>
          Antigravity fallback model
          <input name="antigravity_cli_fallback_model" type="text" data-default="antigravity_cli_fallback_model">
        </label>
      </section>

      <section class="section">
        <h2>Runtime</h2>
        <div class="grid-2">
          <label>
            Whisper model
            <select name="local_whisper_model" data-default="local_whisper_model">
              <option value="tiny">tiny</option>
              <option value="base">base</option>
              <option value="small">small</option>
              <option value="medium">medium</option>
              <option value="large-v3">large-v3</option>
            </select>
          </label>
          <label>
            Whisper device
            <select name="local_whisper_device" data-default="local_whisper_device">
              <option value="auto">auto</option>
              <option value="cpu">cpu</option>
              <option value="cuda">cuda</option>
            </select>
          </label>
        </div>
        <label>
          Output directory
          <input name="local_output_dir" type="text" placeholder="per-job runtime output">
        </label>
        <label>
          Antigravity home
          <input name="antigravity_cli_home" type="text" data-default="antigravity_cli_home">
        </label>
        <label>
          Antigravity binary
          <input name="antigravity_bin" type="text" data-default="antigravity_bin" placeholder="agy">
        </label>
      </section>

      <section class="section">
        <h2>Keys</h2>
        <label>
          MuAPI API key
          <input name="muapi_api_key" type="password" autocomplete="off" placeholder="from .env when blank">
        </label>
        <label>
          OpenAI API key
          <input name="openai_api_key" type="password" autocomplete="off" placeholder="from .env when blank">
        </label>
        <label>
          Gemini API key
          <input name="gemini_api_key" type="password" autocomplete="off" placeholder="from .env when blank">
        </label>
      </section>

      <div class="actions">
        <button id="runButton" class="primary" type="submit">Generate</button>
        <button class="secondary" type="reset">Reset</button>
      </div>
    </form>

    <section class="output">
      <div class="output-head">
        <h2>Job Output</h2>
        <span id="jobId"></span>
      </div>
      <div id="summary" class="summary"></div>
      <pre id="logs" class="logs">No job has run yet.</pre>
    </section>
  </main>

  <script>
    const DEFAULTS = __DEFAULTS__;
    const form = document.getElementById("jobForm");
    const runButton = document.getElementById("runButton");
    const statusPill = document.getElementById("statusPill");
    const logs = document.getElementById("logs");
    const summary = document.getElementById("summary");
    const jobId = document.getElementById("jobId");
    let pollTimer = null;

    function applyDefaults() {
      document.querySelectorAll("[data-default]").forEach((element) => {
        const key = element.dataset.default;
        if (Object.prototype.hasOwnProperty.call(DEFAULTS, key)) {
          element.value = DEFAULTS[key];
        }
      });
    }

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    function fileHref(path) {
      return `/files?path=${encodeURIComponent(path)}`;
    }

    function clipMarkup(short, index) {
      const clipUrl = short.clip_url || "";
      const isRemote = /^https?:\/\//i.test(clipUrl);
      const href = clipUrl ? (isRemote ? clipUrl : fileHref(clipUrl)) : "";
      const media = href && !short.error
        ? `<video controls preload="metadata" src="${escapeHtml(href)}"></video>`
        : `<div class="error">${escapeHtml(short.error || "Clip failed")}</div>`;
      const download = href ? `<a href="${escapeHtml(href)}" target="_blank" rel="noreferrer">Open clip</a>` : "";
      return `
        <div class="clip-row">
          ${media}
          <div class="clip-meta">
            <div class="clip-title">#${index + 1} ${escapeHtml(short.title || "Untitled")}</div>
            <div class="clip-line">Score ${escapeHtml(short.score)} | ${Number(short.start_time || 0).toFixed(1)}s to ${Number(short.end_time || 0).toFixed(1)}s</div>
            <div class="clip-line">${escapeHtml(short.hook_sentence || "")}</div>
            <div class="clip-line">${escapeHtml(short.virality_reason || "")}</div>
            <div>${download}</div>
          </div>
        </div>
      `;
    }

    function renderJob(job) {
      statusPill.textContent = job.status || "unknown";
      jobId.textContent = job.id ? `#${job.id.slice(0, 8)}` : "";
      logs.textContent = (job.logs && job.logs.length) ? job.logs.join("\n") : "Waiting for output...";
      logs.scrollTop = logs.scrollHeight;

      if (job.error) {
        summary.classList.add("active");
        summary.innerHTML = `<div class="error">${escapeHtml(job.error)}</div>`;
      }

      if (job.summary) {
        const resultHref = job.result_json ? fileHref(job.result_json) : "";
        const clips = job.summary.shorts || [];
        summary.classList.add("active");
        summary.innerHTML = `
          <div class="metrics">
            <div class="metric"><span>Mode</span><strong>${escapeHtml(job.summary.mode)}</strong></div>
            <div class="metric"><span>Highlights</span><strong>${escapeHtml(job.summary.highlights_count)}</strong></div>
            <div class="metric"><span>Result</span><strong>${resultHref ? `<a href="${escapeHtml(resultHref)}" target="_blank">JSON</a>` : ""}</strong></div>
          </div>
          <div class="metric"><span>Source</span><strong>${escapeHtml(job.summary.source_video_url)}</strong></div>
          <div class="clips">${clips.map(clipMarkup).join("")}</div>
        `;
      }

      if (["completed", "failed"].includes(job.status)) {
        runButton.disabled = false;
        if (pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
      }
    }

    async function pollJob(id) {
      const response = await fetch(`/jobs/${id}`);
      const job = await response.json();
      renderJob(job);
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      runButton.disabled = true;
      statusPill.textContent = "Submitting";
      summary.classList.remove("active");
      summary.innerHTML = "";
      logs.textContent = "Submitting job...";
      jobId.textContent = "";

      const data = new FormData(form);
      try {
        const response = await fetch("/jobs", { method: "POST", body: data });
        const payload = await response.json();
        if (!response.ok) {
          throw new Error(payload.error || "Request failed");
        }
        renderJob(payload);
        if (pollTimer) clearInterval(pollTimer);
        pollTimer = setInterval(() => pollJob(payload.id), 1500);
      } catch (error) {
        statusPill.textContent = "Failed";
        summary.classList.add("active");
        summary.innerHTML = `<div class="error">${escapeHtml(error.message)}</div>`;
        logs.textContent = "";
        runButton.disabled = false;
      }
    });

    form.addEventListener("reset", () => {
      setTimeout(applyDefaults, 0);
    });

    applyDefaults();
  </script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local web UI.")
    parser.add_argument("--host", default=os.environ.get("WEB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("WEB_PORT", "7860")))
    args = parser.parse_args()

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), WebHandler)
    print(f"Web UI running at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping web UI.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
