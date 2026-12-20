"""Pure helper utilities for ForgeAI's Streamlit UI (security, caching, formatting)."""

from __future__ import annotations

import hashlib
import io
import ipaddress
import logging
import os
import re
import secrets
import shutil
import socket
import time
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SECURITY_LOGGER = logging.getLogger("forgeai.security")

ALLOWED_BRIEF_EXTENSIONS = {".txt", ".md"}
ALLOWED_DOC_EXTENSIONS = {".pdf", ".csv", ".tsv", ".txt", ".md", ".docx", ".xlsx", ".json"}
MAX_UPLOAD_FILES = 20
MAX_SINGLE_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_TOTAL_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_BRIEF_CHARS = 20_000
MAX_CHAT_CHARS = 4_000

_SECRET_PATTERNS = (
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+=/:]+"),
    re.compile(r"\bnvapi-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bgsk_[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bghp_[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bAIza[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)\b(api[_-]?key|token|authorization)\s*[:=]\s*['\"]?([^\s,'\"]{6,})['\"]?"),
)


def redact_secrets(text: str) -> str:
    """Scrub API keys, bearer tokens, and known secret env values from logs/messages."""
    if not text:
        return ""
    cleaned = text
    for env_key in ("FORGEAI_API_KEY", "FORGEAI_JUDGE_API_KEY", "FORGEAI_ACCESS_TOKEN"):
        secret_val = (os.getenv(env_key) or "").strip()
        if len(secret_val) >= 8 and secret_val.lower() != "ollama":
            cleaned = cleaned.replace(secret_val, "[REDACTED]")
    cleaned = _SECRET_PATTERNS[0].sub("Bearer [REDACTED]", cleaned)
    for pat in _SECRET_PATTERNS[1:6]:
        cleaned = pat.sub("[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[6].sub(lambda m: f"{m.group(1)}=[REDACTED]", cleaned)
    return cleaned


def log_security_event(event: str, **details: Any) -> None:
    """Emit a structured, secret-redacted security warning event."""
    safe_details = " ".join(
        f"{k}={redact_secrets(str(v))[:200]!r}" for k, v in sorted(details.items())
    )
    SECURITY_LOGGER.warning("security_event=%s %s", event, safe_details)


def generate_session_id() -> str:
    """Generate an unguessable 96-bit CSPRNG session identifier."""
    return secrets.token_hex(12)


def validate_uploaded_files(
    uploaded_docs: list[Any],
    allowed_extensions: set[str] = ALLOWED_DOC_EXTENSIONS,
    max_files: int = MAX_UPLOAD_FILES,
    max_single_bytes: int = MAX_SINGLE_UPLOAD_BYTES,
    max_total_bytes: int = MAX_TOTAL_UPLOAD_BYTES,
) -> list[tuple[str, bytes]]:
    """Validate uploaded documents server-side for count, extensions, duplicates, and byte limits."""
    if not uploaded_docs:
        log_security_event("blocked_upload", reason="empty")
        raise ValueError("Upload at least one source document.")
    if len(uploaded_docs) > max_files:
        log_security_event("blocked_upload", reason="too_many_files", count=len(uploaded_docs))
        raise ValueError(f"Too many uploaded files ({len(uploaded_docs)}). Maximum allowed is {max_files}.")

    validated: list[tuple[str, bytes]] = []
    seen: set[str] = set()
    total_bytes = 0
    for upload in uploaded_docs:
        filename = safe_filename(upload.name)
        ext = Path(filename).suffix.lower()
        if ext not in allowed_extensions:
            log_security_event("blocked_upload", reason="disallowed_extension", filename=filename, ext=ext)
            raise ValueError(
                f"Unsupported file type '{ext or 'none'}' for '{filename}'. "
                f"Allowed: {', '.join(sorted(allowed_extensions))}."
            )
        if filename in seen:
            log_security_event("blocked_upload", reason="duplicate_filename", filename=filename)
            raise ValueError(f"Duplicate uploaded filename: {filename}")
        raw = upload.getvalue()
        size = len(raw)
        if size == 0:
            log_security_event("blocked_upload", reason="empty_file", filename=filename)
            raise ValueError(f"Uploaded file '{filename}' is empty.")
        if size > max_single_bytes:
            log_security_event("blocked_upload", reason="file_too_large", filename=filename, size=size)
            raise ValueError(
                f"File '{filename}' ({size / (1024 * 1024):.1f} MB) exceeds the "
                f"{max_single_bytes / (1024 * 1024):.0f} MB per-file limit."
            )
        total_bytes += size
        if total_bytes > max_total_bytes:
            log_security_event("blocked_upload", reason="total_too_large", total_bytes=total_bytes)
            raise ValueError(
                f"Total upload size exceeds the {max_total_bytes / (1024 * 1024):.0f} MB limit."
            )
        seen.add(filename)
        validated.append((filename, raw))
    return validated


def safe_filename(name: str) -> str:
    """Keep uploads as flat, safe filenames while retaining their extensions."""
    leaf = Path(name.replace("\\", "/")).name
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", leaf).strip("._")
    if not safe:
        raise ValueError("Uploaded file has an invalid filename.")
    return safe


def docs_signature(docs_dir: str) -> tuple[tuple[str, int], ...]:
    """Compute a recursive mtime signature for files in docs_dir for cache invalidation."""
    root = Path(docs_dir)
    if not root.exists():
        return ()
    return tuple(
        sorted(
            (str(p.relative_to(root)).replace("\\", "/"), p.stat().st_mtime_ns)
            for p in root.rglob("*")
            if p.is_file()
        )
    )


def compute_input_fingerprint(
    input_mode: str,
    brief_text: str,
    output_dir: str,
    uploaded_docs: list[Any] | None = None,
    local_docs_dir: str = "",
) -> str:
    """Fingerprint active build inputs so changing brief/files invalidates any pending checkpoint."""
    h = hashlib.sha256()
    h.update(input_mode.encode("utf-8"))
    h.update(b"\x00")
    h.update(brief_text.strip().encode("utf-8"))
    h.update(b"\x00")
    h.update(output_dir.strip().encode("utf-8"))
    h.update(b"\x00")
    if input_mode == "Upload files":
        entries: list[tuple[str, int, str]] = []
        for upload in uploaded_docs or []:
            raw = upload.getvalue()
            entries.append((upload.name, len(raw), hashlib.sha256(raw).hexdigest()))
        for name, size, digest in sorted(entries):
            h.update(f"{name}:{size}:{digest};".encode("utf-8"))
    else:
        resolved = str(Path(local_docs_dir).expanduser().resolve()) if local_docs_dir.strip() else ""
        h.update(resolved.encode("utf-8"))
        for fname, mtime_ns in docs_signature(resolved):
            h.update(f"{fname}:{mtime_ns};".encode("utf-8"))
    return h.hexdigest()


def format_chat_markdown(text: str) -> str:
    """Normalize raw LaTeX delimiters/operators and escape currency $ for clean Streamlit rendering."""
    cleaned = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    cleaned = cleaned.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "")
    for latex_op, symbol in (
        (r"\times", "×"),
        (r"\div", "÷"),
        (r"\cdot", "·"),
        (r"\pm", "±"),
        (r"\leq", "≤"),
        (r"\le", "≤"),
        (r"\geq", "≥"),
        (r"\ge", "≥"),
    ):
        cleaned = re.sub(re.escape(latex_op) + r"\b", symbol, cleaned)
    # Escape unescaped dollar signs so two currency values in one paragraph don't trigger KaTeX math mode
    cleaned = re.sub(r"(?<!\\)\$", r"\\$", cleaned)
    return cleaned


def is_hosted_mode() -> bool:
    """Return True when running on Streamlit Cloud or when FORGEAI_HOSTED_MODE is enabled."""
    val = os.getenv("FORGEAI_HOSTED_MODE", "").strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    return bool(os.getenv("STREAMLIT_SHARING_MODE")) or Path("/mount/src").exists()


def validate_safe_path(
    raw_path: str,
    allowed_roots: list[Path],
    must_exist: bool = False,
) -> Path:
    """Resolve raw_path and ensure it stays within one of allowed_roots."""
    if not raw_path or not raw_path.strip():
        raise ValueError("Path cannot be empty.")
    resolved = Path(raw_path).expanduser().resolve()
    roots = [r.expanduser().resolve() for r in allowed_roots]
    if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
        log_security_event("blocked_path", raw_path=raw_path)
        raise ValueError(f"Path '{raw_path}' is outside permitted directories.")
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path not found: {raw_path}")
    return resolved


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address belongs to private, loopback, link-local, or reserved ranges."""
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def validate_endpoint_url(url: str, hosted: bool = False, resolve_dns: bool = True) -> str:
    """Validate an OpenAI-compatible override URL, blocking SSRF targets in hosted mode."""
    cleaned = url.strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        log_security_event("blocked_endpoint_url", url=cleaned, reason="missing_hostname")
        raise ValueError("Endpoint URL must include a valid hostname.")
    if parsed.username or parsed.password:
        log_security_event("blocked_endpoint_url", url=cleaned, reason="embedded_credentials")
        raise ValueError("Endpoint URL must not contain embedded credentials.")

    if hosted:
        if scheme != "https":
            log_security_event("blocked_endpoint_url", url=cleaned, reason="non_https")
            raise ValueError("Hosted mode requires an https:// endpoint URL.")
        if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith((".local", ".internal")):
            log_security_event("blocked_endpoint_url", url=cleaned, reason="disallowed_host")
            raise ValueError(f"Host '{hostname}' is not permitted in hosted mode.")
        try:
            ip = ipaddress.ip_address(hostname)
        except ValueError:
            ip = None
        if ip is not None:
            if _is_disallowed_ip(ip):
                log_security_event("blocked_endpoint_url", url=cleaned, reason="disallowed_ip")
                raise ValueError(f"Private or loopback IP '{hostname}' is not permitted in hosted mode.")
        elif resolve_dns:
            try:
                infos = socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)
            except OSError:
                infos = []
            for info in infos:
                raw_addr = info[4][0].split("%", 1)[0]
                try:
                    resolved_ip = ipaddress.ip_address(raw_addr)
                except ValueError:
                    continue
                if _is_disallowed_ip(resolved_ip):
                    log_security_event("blocked_endpoint_url", url=cleaned, reason="dns_disallowed_ip")
                    raise ValueError(
                        f"Host '{hostname}' resolved to disallowed address '{raw_addr}' in hosted mode."
                    )
    else:
        if scheme not in {"http", "https"}:
            log_security_event("blocked_endpoint_url", url=cleaned, reason="invalid_scheme")
            raise ValueError("Endpoint URL must use http:// or https://.")

    return cleaned


_BUNDLE_FIXED_FILES = (
    "agent_config.json",
    "requirements.json",
    "corpus_manifest.json",
    "eval_set.json",
    "eval_set_raw.json",
    "eval_validation.json",
    "eval_generation_prompts.json",
    "coverage_matrix.json",
    "scorecard.json",
    "final_report.md",
    "regression_report.md",
    "baseline_comparison.md",
)
_BUNDLE_GLOB_PATTERNS = ("iteration_*.json", "regression_*.json", "baseline_*.json")


def build_artifact_bundle_zip(output_dir: Path) -> bytes:
    """Package generated ForgeAI artifacts from output_dir into an in-memory ZIP archive."""
    root = Path(output_dir)
    if not root.exists() or not root.is_dir():
        return b""

    files: dict[str, Path] = {}
    for name in _BUNDLE_FIXED_FILES:
        candidate = root / name
        if candidate.is_file():
            files[name] = candidate
    for pattern in _BUNDLE_GLOB_PATTERNS:
        for candidate in root.glob(pattern):
            if candidate.is_file():
                files[candidate.name] = candidate

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(files):
            zf.write(files[name], arcname=name)
    return buf.getvalue()


def _infer_docs_dir(output_dir: Path) -> str:
    """Infer the companion docs directory for a built agent's output directory."""
    sibling_docs = output_dir.parent / "docs"
    if sibling_docs.is_dir():
        return str(sibling_docs.resolve())
    input_docs = output_dir / "input_documents"
    if input_docs.is_dir():
        subdirs = sorted(
            (p for p in input_docs.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime_ns,
            reverse=True,
        )
        for sub in subdirs:
            if any(sub.rglob("*")):
                return str(sub.resolve())
        return str(input_docs.resolve())
    return ""


def discover_built_agents(roots: list[Path]) -> list[tuple[str, str, str]]:
    """Return sorted (label, config_path, inferred_docs_dir) entries for built agents under roots."""
    found: dict[Path, tuple[str, str, str]] = {}
    for root in roots:
        resolved_root = root.expanduser().resolve()
        if not resolved_root.exists() or not resolved_root.is_dir():
            continue
        for cfg_path in resolved_root.rglob("agent_config.json"):
            resolved_cfg = cfg_path.resolve()
            if resolved_cfg in found:
                continue
            parent_base = resolved_root.parent
            if resolved_cfg.is_relative_to(parent_base):
                label = resolved_cfg.parent.relative_to(parent_base).as_posix()
            else:
                label = resolved_cfg.parent.as_posix()
            docs_dir = _infer_docs_dir(resolved_cfg.parent)
            found[resolved_cfg] = (label, str(resolved_cfg), docs_dir)
    return sorted(found.values(), key=lambda item: item[0])


def prune_old_sessions(sessions_root: Path, max_age_hours: float = 24.0) -> int:
    """Remove session directories in sessions_root older than max_age_hours."""
    root = Path(sessions_root)
    if not root.exists() or not root.is_dir():
        return 0
    cutoff = time.time() - max_age_hours * 3600.0
    removed = 0
    for child in root.iterdir():
        if not child.is_dir():
            continue
        try:
            if child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def format_exception_message(exc: BaseException) -> str:
    """Return a non-empty, secret-redacted, user-readable description of an exception."""
    msg = str(exc).strip()
    name = type(exc).__name__
    if msg:
        return redact_secrets(msg)
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if cause is not None:
        cause_msg = str(cause).strip()
        if cause_msg:
            return redact_secrets(f"{name}: {cause_msg}")
        return f"{name} (caused by {type(cause).__name__})"
    return name
