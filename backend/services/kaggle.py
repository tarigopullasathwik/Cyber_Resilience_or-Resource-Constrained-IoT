"""Kaggle API client with token authentication.

Kaggle now issues *API tokens* (``KGAT_...``) from
``kaggle.com/settings/api``. Those tokens are OAuth-style bearer credentials:

    Authorization: Bearer KGAT_...

They are **not** interchangeable with the legacy ``username``/``key`` pair,
which is sent as HTTP Basic. This module implements the token method as the
preferred one and keeps the legacy pair only as an explicit fallback.

Credential resolution order
---------------------------
1. ``KAGGLE_API_TOKEN`` (raw token, or a path to a file holding it)
2. ``<KAGGLE_CONFIG_DIR>/access_token`` or ``~/.kaggle/access_token[.txt]``
3. ``KAGGLE_USERNAME`` + ``KAGGLE_KEY`` (legacy Basic auth)
4. ``<KAGGLE_CONFIG_DIR>/kaggle.json`` or ``~/.kaggle/kaggle.json`` (legacy)

Secrets never leave this module: callers only receive a boolean ``configured``
flag plus the method/source labels.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import socket
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .. import settings

API_ROOT = "https://www.kaggle.com/api/v1"
USER_AGENT = "EdgeGuardAI/2.0"
SLUG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}/[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")
SUPPORTED_SUFFIXES = {".csv", ".parquet"}

ProgressFn = Callable[[float, str], None]


class KaggleError(ValueError):
    """A Kaggle failure with an explicit HTTP status and machine-readable kind."""

    def __init__(self, message: str, status_code: int = 400, kind: str = "error") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.kind = kind


@dataclass(frozen=True)
class KaggleCredentials:
    method: str  # "api_token" | "legacy_key"
    source: str
    token: str = ""
    username: str = ""
    key: str = ""

    def authorization(self) -> str:
        if self.method == "api_token":
            return f"Bearer {self.token}"
        pair = f"{self.username}:{self.key}".encode("utf-8")
        return "Basic " + base64.b64encode(pair).decode("ascii")


def _read_secret_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _config_dirs() -> list[Path]:
    candidates: list[Path] = []
    if os.environ.get("KAGGLE_CONFIG_DIR"):
        candidates.append(Path(os.environ["KAGGLE_CONFIG_DIR"]))
    candidates.append(Path.home() / ".kaggle")
    return candidates


def resolve_credentials() -> KaggleCredentials | None:
    """Return the first usable credential source, or ``None``."""

    raw_token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if raw_token:
        if Path(raw_token).is_file():
            token = _read_secret_file(Path(raw_token))
            if token:
                return KaggleCredentials("api_token", "KAGGLE_API_TOKEN (file)", token=token)
        else:
            return KaggleCredentials("api_token", "KAGGLE_API_TOKEN", token=raw_token)

    for directory in _config_dirs():
        for name in ("access_token", "access_token.txt"):
            path = directory / name
            if path.is_file():
                token = _read_secret_file(path)
                if token:
                    return KaggleCredentials("api_token", str(path), token=token)

    username = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if username and key:
        return KaggleCredentials("legacy_key", "KAGGLE_USERNAME/KAGGLE_KEY", username=username, key=key)

    for directory in _config_dirs():
        path = directory / "kaggle.json"
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        token = str(payload.get("api_token") or payload.get("token") or "").strip()
        if token:
            return KaggleCredentials("api_token", str(path), token=token)
        username = str(payload.get("username") or "").strip()
        key = str(payload.get("key") or "").strip()
        if username and key:
            return KaggleCredentials("legacy_key", str(path), username=username, key=key)
    return None


def credential_status() -> dict[str, Any]:
    """Safe status payload. Contains no credential material."""

    credentials = resolve_credentials()
    if credentials is None:
        return {
            "configured": False,
            "method": None,
            "source": None,
            "hint": (
                "Set KAGGLE_API_TOKEN on the backend (Kaggle → Settings → API → Create New Token). "
                "KAGGLE_USERNAME/KAGGLE_KEY still work as a legacy fallback."
            ),
        }
    hints = {
        "api_token": "Using a Kaggle API token (Bearer authentication).",
        "legacy_key": "Using legacy Kaggle username/key (HTTP Basic). Prefer KAGGLE_API_TOKEN.",
    }
    return {
        "configured": True,
        "method": credentials.method,
        "source": credentials.source,
        "hint": hints[credentials.method],
    }


def _request_headers(credentials: KaggleCredentials) -> dict[str, str]:
    return {
        "Authorization": credentials.authorization(),
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }


def _open(url: str, credentials: KaggleCredentials, timeout: float, accept: str | None = None):
    headers = _request_headers(credentials)
    if accept:
        headers["Accept"] = accept
    request = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(request, timeout=timeout)


def _classify_http_error(exc: urllib.error.HTTPError, action: str) -> KaggleError:
    code = exc.code
    if code == 401:
        return KaggleError(
            "Kaggle rejected the credentials (HTTP 401). The API token may be expired or "
            "revoked; create a new token and update KAGGLE_API_TOKEN.",
            401,
            "invalid_credentials",
        )
    if code == 403:
        return KaggleError(
            "Kaggle refused access (HTTP 403). Accept the dataset rules on its Kaggle page "
            "with the token owner's account, or check that the dataset is public.",
            403,
            "access_restricted",
        )
    if code == 404:
        return KaggleError(
            "Kaggle dataset not found (HTTP 404). Check the owner/dataset-slug reference.", 404, "not_found"
        )
    if code == 429:
        retry_after = exc.headers.get("Retry-After") if exc.headers else None
        wait = f" Retry after {retry_after} seconds." if retry_after else ""
        return KaggleError(f"Kaggle rate limit reached (HTTP 429).{wait}", 429, "rate_limited")
    if code >= 500:
        return KaggleError(f"Kaggle is unavailable (HTTP {code}). Try again later.", 502, "upstream")
    return KaggleError(f"Kaggle {action} failed with HTTP {code}.", 400, "http_error")


def validate_slug(slug: str) -> str:
    cleaned = (slug or "").strip().strip("/")
    if cleaned.startswith("https://www.kaggle.com/datasets/"):
        cleaned = cleaned[len("https://www.kaggle.com/datasets/") :]
    cleaned = cleaned.split("?")[0].strip("/")
    parts = [part for part in cleaned.split("/") if part]
    if len(parts) > 2:
        parts = parts[:2]
    cleaned = "/".join(parts)
    if not SLUG_PATTERN.match(cleaned):
        raise KaggleError(
            "Kaggle dataset reference must look like 'owner/dataset-slug'.", 400, "invalid_slug"
        )
    return cleaned


def verify_credentials() -> dict[str, Any]:
    """Call a cheap authenticated endpoint to prove the credentials work."""

    status = credential_status()
    if not status["configured"]:
        return {**status, "ok": False, "detail": status["hint"]}
    credentials = resolve_credentials()
    assert credentials is not None
    url = f"{API_ROOT}/datasets/list?page=1&pageSize=1&sortBy=updated"
    started = time.perf_counter()
    try:
        with _open(url, credentials, timeout=min(15.0, settings.KAGGLE_TIMEOUT_SECONDS)) as response:
            response.read(2048)
            latency = round((time.perf_counter() - started) * 1000, 1)
            return {**status, "ok": True, "detail": "Kaggle accepted the credentials.",
                    "latency_ms": latency}
    except urllib.error.HTTPError as exc:
        error = _classify_http_error(exc, "credential check")
        return {**status, "ok": False, "detail": str(error), "kind": error.kind,
                "upstream_status": exc.code}
    except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
        return {**status, "ok": False, "detail": f"Could not reach Kaggle: {_network_reason(exc)}",
                "kind": "network"}


def _network_reason(exc: Exception) -> str:
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, (socket.timeout, TimeoutError)):
            return "the connection timed out"
        return str(reason)
    return "the connection timed out" if isinstance(exc, (socket.timeout, TimeoutError)) else str(exc)


def download_dataset(slug: str, progress: ProgressFn | None = None) -> Path:
    """Download a dataset archive into the Kaggle working directory.

    Raises :class:`KaggleError` for every documented failure mode instead of
    leaking urllib internals.
    """

    credentials = resolve_credentials()
    if credentials is None:
        raise KaggleError(
            "Kaggle credentials are not configured. Set KAGGLE_API_TOKEN on the backend "
            "(or the legacy KAGGLE_USERNAME/KAGGLE_KEY pair), then retry.",
            400,
            "not_configured",
        )
    reference = validate_slug(slug)
    target = settings.KAGGLE_DIR / f"{reference.replace('/', '__')}.zip"
    target.unlink(missing_ok=True)

    url = f"{API_ROOT}/datasets/download/{urllib.parse.quote(reference)}"
    if progress:
        progress(0.04, f"Requesting {reference} from Kaggle")

    total = 0
    try:
        with _open(url, credentials, timeout=settings.KAGGLE_TIMEOUT_SECONDS) as response, open(
            target, "wb"
        ) as handle:
            content_length = int(response.headers.get("Content-Length") or 0)
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > settings.MAX_KAGGLE_BYTES:
                    handle.close()
                    target.unlink(missing_ok=True)
                    raise KaggleError(
                        "The Kaggle archive exceeds the configured download limit "
                        f"({settings.MAX_KAGGLE_BYTES // (1024 * 1024)} MB).",
                        413,
                        "too_large",
                    )
                handle.write(chunk)
                if progress:
                    if content_length:
                        progress(
                            0.04 + 0.5 * min(total / content_length, 1.0),
                            f"Downloading archive ({total / (1024 * 1024):.1f} MB of "
                            f"{content_length / (1024 * 1024):.1f} MB)",
                        )
                    else:
                        progress(0.04, f"Downloading archive ({total / (1024 * 1024):.1f} MB)")
    except urllib.error.HTTPError as exc:
        target.unlink(missing_ok=True)
        raise _classify_http_error(exc, "download") from exc
    except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
        target.unlink(missing_ok=True)
        raise KaggleError(
            f"Could not download from Kaggle: {_network_reason(exc)}.", 504, "network"
        ) from exc
    except OSError as exc:
        target.unlink(missing_ok=True)
        raise KaggleError(f"Could not write the downloaded archive: {exc}", 500, "download_failed") from exc

    if total == 0 or not target.exists():
        target.unlink(missing_ok=True)
        raise KaggleError("Kaggle returned an empty archive.", 502, "empty_download")
    return target


def _archive_kind(path: Path) -> str:
    try:
        head = path.open("rb").read(512)
    except OSError as exc:
        raise KaggleError(f"Could not read the downloaded archive: {exc}", 500, "download_failed") from exc
    if head[:4] == b"PK\x03\x04":
        return "zip"
    if head[:2] == b"\x1f\x8b" or head[257:262] == b"ustar":
        return "tar"
    return "single"


def _safe_destination(destination: Path, name: str) -> Path:
    relative = Path(name.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise KaggleError(f"Archive member '{name}' has an unsafe path.", 400, "unsafe_archive")
    output = destination / relative.name
    counter = 1
    while output.exists():
        output = destination / f"{relative.stem}_{counter}{relative.suffix}"
        counter += 1
    return output


def extract(archive: Path, progress: ProgressFn | None = None) -> list[Path]:
    """Extract supported files, enforcing the extraction size limit."""

    destination = settings.KAGGLE_DIR / archive.stem
    destination.mkdir(parents=True, exist_ok=True)
    kind = _archive_kind(archive)
    extracted: list[Path] = []
    budget = 0
    try:
        if kind == "single":
            suffix = archive.suffix.lower()
            if suffix not in SUPPORTED_SUFFIXES:
                raise KaggleError(
                    "Kaggle returned a file that is not CSV or Parquet.", 415, "unsupported_format"
                )
            output = destination / archive.name
            if output.exists():
                output.unlink()
            shutil.move(str(archive), output)
            return [output]
        if kind == "zip":
            with zipfile.ZipFile(archive) as bundle:
                members = [info for info in bundle.infolist() if not info.is_dir()]
                declared = sum(info.file_size for info in members)
                if declared > settings.MAX_EXTRACT_BYTES:
                    raise KaggleError(
                        "The archive expands beyond the configured extraction limit "
                        f"({settings.MAX_EXTRACT_BYTES // (1024 * 1024)} MB).",
                        413,
                        "too_large",
                    )
                if len(members) > 5000:
                    raise KaggleError("The archive contains too many files.", 413, "too_many_files")
                for index, info in enumerate(members):
                    suffix = Path(info.filename).suffix.lower()
                    if suffix not in SUPPORTED_SUFFIXES or "__MACOSX" in info.filename:
                        continue
                    output = _safe_destination(destination, info.filename)
                    with bundle.open(info) as source, open(output, "wb") as handle:
                        copied = 0
                        while True:
                            chunk = source.read(1024 * 1024)
                            if not chunk:
                                break
                            copied += len(chunk)
                            budget += len(chunk)
                            if budget > settings.MAX_EXTRACT_BYTES:
                                handle.close()
                                output.unlink(missing_ok=True)
                                raise KaggleError(
                                    "Extraction exceeded the configured size limit.", 413, "too_large"
                                )
                            handle.write(chunk)
                    extracted.append(output)
                    if progress:
                        progress(0.6 + 0.35 * (index + 1) / max(len(members), 1),
                                 f"Extracted {output.name}")
        else:
            with tarfile.open(archive, "r:*") as bundle:
                for index, member in enumerate(bundle.getmembers()):
                    if not member.isfile():
                        continue
                    suffix = Path(member.name).suffix.lower()
                    if suffix not in SUPPORTED_SUFFIXES or ".." in Path(member.name).parts:
                        continue
                    budget += int(member.size)
                    if budget > settings.MAX_EXTRACT_BYTES:
                        raise KaggleError(
                            "The archive expands beyond the configured extraction limit.",
                            413,
                            "too_large",
                        )
                    output = _safe_destination(destination, member.name)
                    source = bundle.extractfile(member)
                    if source is None:
                        continue
                    with source, open(output, "wb") as handle:
                        shutil.copyfileobj(source, handle)
                    extracted.append(output)
                    if progress:
                        progress(0.6 + 0.35 * (index + 1) / max(len(bundle.getmembers()), 1),
                                 f"Extracted {output.name}")
    except zipfile.BadZipFile as exc:
        raise KaggleError("The downloaded archive is corrupt (bad zip file).", 422, "bad_archive") from exc
    except tarfile.TarError as exc:
        raise KaggleError("The downloaded archive is corrupt (bad tar file).", 422, "bad_archive") from exc
    except OSError as exc:
        raise KaggleError(f"Archive extraction failed: {exc}", 500, "extract_failed") from exc
    return extracted


def download_and_extract(slug: str, progress: ProgressFn | None = None) -> list[Path]:
    archive = download_dataset(slug, progress)
    if progress:
        progress(0.56, "Download complete, extracting")
    files = extract(archive, progress)
    if not files:
        raise KaggleError(
            "No CSV or Parquet files were found in the Kaggle archive.", 422, "no_data_files"
        )
    return files
