"""Google Photos Shared Album background sync for Hokku.

Why shared-album links instead of Google Photos Library API OAuth?
Google permanently removed the ``photoslibrary.readonly`` and
``photoslibrary.sharing`` OAuth scopes on March 31, 2025. The replacement
Picker API requires an interactive user selection session every time new
photos are added, which cannot passively auto-sync a family album to a wall
frame.

A Google Photos shared album link (``https://photos.app.goo.gl/...`` or
``https://photos.google.com/share/...``) requires zero Google Cloud / OAuth
setup, lets any family member add photos to the album, and can be polled
automatically over standard HTTPS.

Managed files are written atomically to ``upload_dir`` with the prefix
``gphotos_<16-hex>.jpg`` so optional pruning removes only photos deleted from
the shared album and never touches manually uploaded images.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import io
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, UnidentifiedImageError

if TYPE_CHECKING:
    from hokku.webserver.app_state import AppState

logger = logging.getLogger(__name__)

MANAGED_PREFIX = "gphotos_"
MANAGED_SUFFIX = ".jpg"

# Allowed hosts for SSRF-safe redirects and CDN downloads.
_ALLOWED_ALBUM_HOSTS = frozenset({
    "photos.app.goo.gl",
    "photos.google.com",
    "goo.gl",
})
_ALLOWED_MEDIA_HOST_SUFFIXES = (
    ".googleusercontent.com",
)

# Use a minimal User-Agent so photos.app.goo.gl (Firebase Durable Deep Links)
# returns a direct HTTP 302 redirect to photos.google.com/share/... instead of
# serving a client-side DurableDeepLinkUi JavaScript interstitial page.
_USER_AGENT = "Mozilla/5.0"

# Request photos scaled to fit within 2400x2400 (plenty for 1600x1200 Spectra 6;
# Google's CDN automatically applies EXIF orientation when serving =w...-h...).
_IMAGE_SIZE_SUFFIX = "=w2400-h2400"

# Safety caps.
_MAX_ALBUM_HTML_BYTES = 25 * 1024 * 1024  # 25 MB
_MAX_IMAGE_BYTES = 30 * 1024 * 1024  # 30 MB per photo
_MAX_PAGINATION_PAGES = 10
_MAX_PHOTOS_HARD_CAP = 500
_MIN_INTERVAL_MINUTES = 1
_MAX_INTERVAL_MINUTES = 1440  # 24 hours
_HTTP_TIMEOUT_SECONDS = 30

# Google Photos protobuf extension key for video metadata inside AF_initDataCallback.
# (Motion/Live photos use 139842850, NOT 76647426, so stills & Live Photos are kept.)
_VIDEO_METADATA_KEY = "76647426"

_LH3_PW_PREFIX = "https://lh3.googleusercontent.com/pw/"


class GooglePhotosSyncError(Exception):
    """Raised when an album URL is invalid or fetching/parsing fails."""


@dataclass(frozen=True)
class AlbumItem:
    """One media entry extracted from a Google Photos shared album."""

    media_id: str
    base_url: str
    width: int | None = None
    height: int | None = None
    is_video: bool = False


@dataclass(frozen=True)
class AlbumParseResult:
    """Parsed result of a shared album page."""

    title: str | None
    items: list[AlbumItem]
    next_page_token: str | None = None
    skipped_videos: int = 0


@dataclass
class GooglePhotosConfig:
    """Persisted user configuration for Google Photos album sync."""

    album_url: str = ""
    enabled: bool = False
    interval_minutes: int = 15
    prune_removed: bool = True
    max_photos: int = 0  # 0 = unlimited (up to _MAX_PHOTOS_HARD_CAP)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GooglePhotosConfig:
        album_url = str(raw.get("album_url") or "").strip()
        enabled = bool(raw.get("enabled", False))
        try:
            interval = int(raw.get("interval_minutes", 15))
        except (TypeError, ValueError):
            interval = 15
        interval = max(_MIN_INTERVAL_MINUTES, min(_MAX_INTERVAL_MINUTES, interval))
        prune_removed = bool(raw.get("prune_removed", True))
        try:
            max_photos = int(raw.get("max_photos", 0))
        except (TypeError, ValueError):
            max_photos = 0
        max_photos = max(0, min(_MAX_PHOTOS_HARD_CAP, max_photos))
        return cls(
            album_url=album_url,
            enabled=enabled,
            interval_minutes=interval,
            prune_removed=prune_removed,
            max_photos=max_photos,
        )


@dataclass
class GooglePhotosStatus:
    """Runtime status snapshot persisted alongside config for the Web UI."""

    syncing: bool = False
    last_sync_at: str | None = None
    last_ok_at: str | None = None
    last_error: str | None = None
    album_title: str | None = None
    album_photo_count: int = 0
    skipped_videos: int = 0
    synced_count: int = 0
    added_last_sync: int = 0
    removed_last_sync: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GooglePhotosStatus:
        return cls(
            syncing=False,  # never starts in-flight after restart
            last_sync_at=raw.get("last_sync_at"),
            last_ok_at=raw.get("last_ok_at"),
            last_error=raw.get("last_error"),
            album_title=raw.get("album_title"),
            album_photo_count=int(raw.get("album_photo_count") or 0),
            skipped_videos=int(raw.get("skipped_videos") or 0),
            synced_count=int(raw.get("synced_count") or 0),
            added_last_sync=int(raw.get("added_last_sync") or 0),
            removed_last_sync=int(raw.get("removed_last_sync") or 0),
        )


def normalize_album_url(raw_url: str) -> str:
    """Validate and normalize a Google Photos shared album link.

    Accepts ``https://photos.app.goo.gl/<token>`` or
    ``https://photos.google.com/share/<id>?key=<key>``.
    Returns empty string if ``raw_url`` is blank.
    Raises ``GooglePhotosSyncError`` for unsupported URLs.
    """
    url = raw_url.strip()
    if not url:
        return ""
    if url.startswith("http://"):
        url = "https://" + url[len("http://") :]
    if not url.startswith("https://"):
        url = "https://" + url

    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in _ALLOWED_ALBUM_HOSTS:
        raise GooglePhotosSyncError(
            "Please paste a Google Photos shared album link "
            "(https://photos.app.goo.gl/... or https://photos.google.com/share/...)."
        )
    if host == "photos.google.com" and not parsed.path.startswith("/share/"):
        raise GooglePhotosSyncError(
            "That looks like a private Google Photos URL. Open the album in Google Photos, "
            "tap Share -> Create link, and paste the shared link here."
        )
    if host in ("photos.app.goo.gl", "goo.gl") and len(parsed.path.strip("/")) < 4:
        raise GooglePhotosSyncError("Incomplete Google Photos share link.")
    return url


def _is_allowed_media_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    return (
        parsed.scheme == "https"
        and any(host.endswith(suffix) for suffix in _ALLOWED_MEDIA_HOST_SUFFIXES)
        and "/pw/" in parsed.path
    )


def managed_filename_for_id(media_id: str) -> str:
    """Deterministic, filesystem-safe filename for a synced Google Photos item."""
    digest = hashlib.sha256(media_id.encode("utf-8")).hexdigest()[:16]
    return f"{MANAGED_PREFIX}{digest}{MANAGED_SUFFIX}"


class _SafeAlbumRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Ensure redirects from photos.app.goo.gl stay on Google Photos domains."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        parsed = urllib.parse.urlparse(resolved)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or host not in _ALLOWED_ALBUM_HOSTS:
            raise GooglePhotosSyncError(
                f"Blocked unexpected redirect to {parsed.scheme}://{host or '?'}"
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _fetch_url_bytes(
    url: str,
    *,
    max_bytes: int,
    allow_album_redirects: bool = False,
    data: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: int = _HTTP_TIMEOUT_SECONDS,
) -> tuple[bytes, str]:
    """Fetch a URL and return ``(body_bytes, final_url)``."""
    headers = {
        "User-Agent": _USER_AGENT,
        "Accept-Language": "en-US,en;q=0.9",
    }
    if extra_headers:
        headers.update(extra_headers)

    req = urllib.request.Request(url, data=data, headers=headers)
    if allow_album_redirects:
        opener = urllib.request.build_opener(_SafeAlbumRedirectHandler())
    else:
        opener = urllib.request.build_opener()

    try:
        with opener.open(req, timeout=timeout) as resp:
            final_url = resp.geturl()
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise GooglePhotosSyncError(
                        f"Response exceeded safety limit ({max_bytes // (1024 * 1024)} MB)"
                    )
                chunks.append(chunk)
            return b"".join(chunks), final_url
    except GooglePhotosSyncError:
        raise
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise GooglePhotosSyncError(
                "Album not found (HTTP 404). Check that link sharing is still enabled."
            ) from exc
        if exc.code in (401, 403):
            raise GooglePhotosSyncError(
                f"Access denied (HTTP {exc.code}). Make sure the album is shared via a link."
            ) from exc
        raise GooglePhotosSyncError(f"Google Photos returned HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise GooglePhotosSyncError(f"Network error contacting Google Photos: {exc.reason}") from exc
    except TimeoutError as exc:
        raise GooglePhotosSyncError("Timed out contacting Google Photos") from exc


def _extract_title_from_html(page_html: str) -> str | None:
    """Extract a clean album title from og:title or <title>."""
    patterns = (
        r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:title["\']',
        r"<title>([^<]+)</title>",
    )
    for pat in patterns:
        m = re.search(pat, page_html, re.IGNORECASE)
        if m:
            title = html_lib.unescape(m.group(1)).strip()
            for suffix in (" - Google Photos", " – Google Photos", " | Google Photos"):
                if title.endswith(suffix):
                    title = title[: -len(suffix)].strip()
            if title and title.lower() not in ("google photos", "sign in", "shared album"):
                return title
    return None


def _extract_json_array_at(text: str, start_idx: int) -> tuple[Any, int] | None:
    """Decode a JSON array starting at ``start_idx`` using ``json.JSONDecoder.raw_decode``."""
    decoder = json.JSONDecoder()
    try:
        obj, end_idx = decoder.raw_decode(text, start_idx)
        return obj, end_idx
    except json.JSONDecodeError:
        return None


def _extract_callback_payloads(page_html: str) -> list[tuple[str | None, Any]]:
    """Extract decoded ``data`` payloads from all ``AF_initDataCallback(...)`` blocks."""
    results: list[tuple[str | None, Any]] = []
    for m in re.finditer(r"AF_initDataCallback\s*\(\s*\{", page_html):
        # Scan a window after the callback header for key and data:[...] or data:function(){return [...]}
        head_start = m.end()
        head_window = page_html[head_start : head_start + 500]
        key_match = re.search(r"""key\s*:\s*['"]([^'"]+)['"]""", head_window)
        cb_key = key_match.group(1) if key_match else None

        data_match = re.search(
            r"data\s*:\s*(?:function\s*\(\s*\)\s*\{\s*return\s*)?\[",
            head_window,
        )
        if not data_match:
            continue
        arr_start = head_start + data_match.end() - 1  # points at '['
        decoded = _extract_json_array_at(page_html, arr_start)
        if decoded is not None:
            payload, _ = decoded
            results.append((cb_key, payload))
    return results


def _has_video_metadata(node: Any) -> bool:
    """Return True if a media entry contains Google Photos video metadata."""
    if isinstance(node, dict):
        if _VIDEO_METADATA_KEY in node:
            return True
        return any(_has_video_metadata(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_video_metadata(v) for v in node)
    return False


def _clean_base_url(url: str) -> str:
    """Strip any sizing/query suffix after ``=`` on an lh3 /pw/ base URL."""
    # Base URLs look like https://lh3.googleusercontent.com/pw/<token>
    # Sometimes Google embeds =w... or =s...; strip to the clean base path.
    base = url.split("?", 1)[0]
    eq_idx = base.find("=", len(_LH3_PW_PREFIX))
    if eq_idx != -1:
        base = base[:eq_idx]
    return base


def _walk_structured_items(
    node: Any,
    items: list[AlbumItem],
    seen_ids: set[str],
    seen_urls: set[str],
) -> None:
    """Recursively collect media entries from a decoded AF_initDataCallback JSON tree.

    A standard Google Photos media entry looks like:
        [
            "AF1Qip...",                     # [0] stable media ID
            ["https://lh3.googleusercontent.com/pw/...", width, height, ...],
            timestamp_ms,
            ...,
            {"76647426": [...]}              # present on video items
        ]
    """
    if not isinstance(node, list):
        return

    if (
        len(node) >= 2
        and isinstance(node[0], str)
        and 8 <= len(node[0]) <= 160
        and isinstance(node[1], list)
        and len(node[1]) >= 1
        and isinstance(node[1][0], str)
        and node[1][0].startswith(_LH3_PW_PREFIX)
    ):
        media_id = node[0]
        base_url = _clean_base_url(node[1][0])
        if _is_allowed_media_url(base_url) and media_id not in seen_ids and base_url not in seen_urls:
            width = node[1][1] if len(node[1]) > 1 and isinstance(node[1][1], int) else None
            height = node[1][2] if len(node[1]) > 2 and isinstance(node[1][2], int) else None
            # Check remaining fields (index 2+) for video metadata dict {"76647426": ...}
            is_video = _has_video_metadata(node[2:])
            seen_ids.add(media_id)
            seen_urls.add(base_url)
            items.append(
                AlbumItem(
                    media_id=media_id,
                    base_url=base_url,
                    width=width,
                    height=height,
                    is_video=is_video,
                )
            )
        return

    for child in node:
        if isinstance(child, list):
            _walk_structured_items(child, items, seen_ids, seen_urls)


def _extract_pagination_token(payload: Any) -> str | None:
    """Best-effort extraction of the continuation token from a ds:1 payload."""
    # In Google Photos ds:1 album payloads, top-level structure is commonly:
    #   [None, [media_items...], "CAES...", [album_meta...]]
    # or:
    #   [[media_items...], "CAES...", [album_meta...]]
    if not isinstance(payload, list):
        return None
    for idx in (2, 1):
        if len(payload) > idx and isinstance(payload[idx], str):
            tok = payload[idx].strip()
            # Continuation tokens are base64/url-safe strings, not URLs and not short flags.
            if len(tok) >= 12 and not tok.startswith("http") and " " not in tok:
                return tok
    return None


def _extract_title_from_payload(payload: Any) -> str | None:
    """Best-effort album title extraction from ds:1 metadata (data[3][1])."""
    if isinstance(payload, list) and len(payload) > 3 and isinstance(payload[3], list):
        meta = payload[3]
        if len(meta) > 1 and isinstance(meta[1], str) and meta[1].strip():
            return meta[1].strip()
    return None


def parse_shared_album_html(page_html: str) -> AlbumParseResult:
    """Parse photos, album title, and optional pagination token from shared album HTML."""
    title = _extract_title_from_html(page_html)

    items: list[AlbumItem] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    next_page_token: str | None = None

    payloads = _extract_callback_payloads(page_html)
    # Prefer ds:1 first since it carries the canonical album list and pagination token.
    ordered_payloads = sorted(payloads, key=lambda pair: 0 if pair[0] == "ds:1" else 1)

    for cb_key, payload in ordered_payloads:
        before = len(items)
        _walk_structured_items(payload, items, seen_ids, seen_urls)
        if len(items) > before:
            if not title:
                title = _extract_title_from_payload(payload)
            if next_page_token is None and cb_key == "ds:1":
                next_page_token = _extract_pagination_token(payload)

    # Resilient regex fallback if Google changes the outer AF_initDataCallback JS wrapper.
    if not items:
        structured_re = re.compile(
            r'\["([A-Za-z0-9_\-]{8,160})",\s*\["(https://lh3\.googleusercontent\.com/pw/[A-Za-z0-9_\-]+)'
            r'(?:=[^"]*)?",\s*(\d+),\s*(\d+)'
        )
        for m in structured_re.finditer(page_html):
            media_id, raw_url, w_str, h_str = m.groups()
            base_url = _clean_base_url(raw_url)
            if _is_allowed_media_url(base_url) and media_id not in seen_ids and base_url not in seen_urls:
                seen_ids.add(media_id)
                seen_urls.add(base_url)
                items.append(
                    AlbumItem(
                        media_id=media_id,
                        base_url=base_url,
                        width=int(w_str),
                        height=int(h_str),
                        is_video=False,
                    )
                )

    if not items:
        # Last-resort fallback: bare /pw/ URLs inside script blocks (skip og:image meta tags).
        script_text = "\n".join(re.findall(r"<script[^>]*>(.*?)</script>", page_html, re.DOTALL | re.IGNORECASE))
        bare_re = re.compile(r'"(https://lh3\.googleusercontent\.com/pw/[A-Za-z0-9_\-]{20,})(?:=[^"]*)?"')
        for m in bare_re.finditer(script_text):
            base_url = _clean_base_url(m.group(1))
            if _is_allowed_media_url(base_url) and base_url not in seen_urls:
                seen_urls.add(base_url)
                stable_id = hashlib.sha256(base_url.encode("utf-8")).hexdigest()[:24]
                items.append(AlbumItem(media_id=stable_id, base_url=base_url))

    photos = [it for it in items if not it.is_video]
    skipped_videos = sum(1 for it in items if it.is_video)
    return AlbumParseResult(
        title=title,
        items=photos,
        next_page_token=next_page_token,
        skipped_videos=skipped_videos,
    )


def _extract_album_id_and_key(final_url: str) -> tuple[str | None, str | None]:
    """Extract ``(album_id, auth_key)`` from ``https://photos.google.com/share/<id>?key=<key>``."""
    parsed = urllib.parse.urlparse(final_url)
    m = re.match(r"^/share/([^/?#]+)", parsed.path)
    album_id = m.group(1) if m else None
    qs = urllib.parse.parse_qs(parsed.query)
    auth_key = qs.get("key", [None])[0]
    return album_id, auth_key


def _fetch_next_page_batchexecute(
    album_id: str,
    auth_key: str,
    page_token: str,
) -> tuple[list[AlbumItem], str | None, int]:
    """Best-effort fetch of a subsequent shared-album page via Google's public batchexecute RPC."""
    rpc_id = "snDAIC"
    inner = json.dumps([album_id, page_token, None, auth_key], separators=(",", ":"))
    envelope = json.dumps([[[rpc_id, inner, None, "generic"]]], separators=(",", ":"))
    body = urllib.parse.urlencode({"f.req": envelope}).encode("utf-8")
    url = f"https://photos.google.com/_/PhotosUi/data/batchexecute?rpcids={rpc_id}"
    raw, _ = _fetch_url_bytes(
        url,
        max_bytes=_MAX_ALBUM_HTML_BYTES,
        data=body,
        extra_headers={
            "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
            "Origin": "https://photos.google.com",
            "Referer": f"https://photos.google.com/share/{album_id}?key={auth_key}",
        },
    )
    text = raw.decode("utf-8", errors="replace")
    # Strip Google's anti-XSSI prefix )]}'
    if text.startswith(")]}'"):
        text = text.split("\n", 1)[-1]

    items: list[AlbumItem] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    next_token: str | None = None

    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("["):
            continue
        try:
            outer = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(outer, list):
            continue
        for entry in outer:
            if (
                isinstance(entry, list)
                and len(entry) >= 3
                and entry[0] == "wrb.fr"
                and isinstance(entry[2], str)
            ):
                try:
                    payload = json.loads(entry[2])
                except json.JSONDecodeError:
                    continue
                _walk_structured_items(payload, items, seen_ids, seen_urls)
                if next_token is None:
                    next_token = _extract_pagination_token(payload)

    photos = [it for it in items if not it.is_video]
    skipped = sum(1 for it in items if it.is_video)
    return photos, next_token, skipped


def fetch_shared_album(album_url: str) -> AlbumParseResult:
    """Fetch and parse a Google Photos shared album (including pagination when available)."""
    normalized = normalize_album_url(album_url)
    if not normalized:
        raise GooglePhotosSyncError("No Google Photos album URL configured.")

    raw_html, final_url = _fetch_url_bytes(
        normalized,
        max_bytes=_MAX_ALBUM_HTML_BYTES,
        allow_album_redirects=True,
        extra_headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
    )
    page_html = raw_html.decode("utf-8", errors="replace")

    # If photos.app.goo.gl ever serves the Firebase DurableDeepLinkUi JS shell
    # instead of redirecting, retry with a curl User-Agent to force a 302.
    if "DurableDeepLinkUi" in page_html and "lh3.googleusercontent.com/pw/" not in page_html:
        raw_html, final_url = _fetch_url_bytes(
            normalized,
            max_bytes=_MAX_ALBUM_HTML_BYTES,
            allow_album_redirects=True,
            extra_headers={
                "User-Agent": "curl/8.7.1",
                "Accept": "*/*",
            },
        )
        page_html = raw_html.decode("utf-8", errors="replace")

    # Detect login / sign-in redirect or consent wall that contains no album data.
    parsed_final = urllib.parse.urlparse(final_url)
    if (parsed_final.hostname or "").lower() == "accounts.google.com":
        raise GooglePhotosSyncError(
            "Google redirected to a sign-in page. Make sure the album has 'Link sharing' turned ON."
        )

    result = parse_shared_album_html(page_html)
    all_items = list(result.items)
    seen_ids = {it.media_id for it in all_items}
    seen_urls = {it.base_url for it in all_items}
    skipped_videos = result.skipped_videos

    # Try fetching additional pages for large albums (>100 items).
    album_id, auth_key = _extract_album_id_and_key(final_url)
    next_token = result.next_page_token
    pages_fetched = 1
    while (
        next_token
        and album_id
        and auth_key
        and pages_fetched < _MAX_PAGINATION_PAGES
        and len(all_items) < _MAX_PHOTOS_HARD_CAP
    ):
        try:
            more_photos, next_token, more_videos = _fetch_next_page_batchexecute(
                album_id, auth_key, next_token
            )
            added_any = False
            for it in more_photos:
                if it.media_id not in seen_ids and it.base_url not in seen_urls:
                    seen_ids.add(it.media_id)
                    seen_urls.add(it.base_url)
                    all_items.append(it)
                    added_any = True
            skipped_videos += more_videos
            pages_fetched += 1
            if not added_any:
                break
        except Exception as exc:
            logger.warning("Google Photos pagination stopped on page %d: %s", pages_fetched + 1, exc)
            break

    return AlbumParseResult(
        title=result.title,
        items=all_items[:_MAX_PHOTOS_HARD_CAP],
        next_page_token=None,
        skipped_videos=skipped_videos,
    )


def download_photo_to_jpg(item: AlbumItem, dest_path: Path) -> None:
    """Download a Google Photos image and atomically write a validated JPEG to ``dest_path``."""
    if not _is_allowed_media_url(item.base_url):
        raise GooglePhotosSyncError(f"Refusing to download from unexpected host: {item.base_url}")

    download_url = f"{item.base_url}{_IMAGE_SIZE_SUFFIX}"
    raw, _ = _fetch_url_bytes(
        download_url,
        max_bytes=_MAX_IMAGE_BYTES,
        allow_album_redirects=False,
        extra_headers={"Accept": "image/jpeg,image/webp,image/png,image/*;q=0.8"},
    )

    # Validate image integrity with Pillow before committing to upload_dir.
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img_format = (img.format or "").upper()
            if img_format == "JPEG":
                # Verify decode without re-compressing.
                img.verify()
                out_bytes = raw
            else:
                rgb = img.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=95, optimize=True)
                out_bytes = buf.getvalue()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise GooglePhotosSyncError(f"Downloaded photo {item.media_id} is not a valid image: {exc}") from exc

    # Write to a dot-prefixed .tmp file so Hokku's Watcher never observes a partial file.
    tmp_path = dest_path.parent / f".{dest_path.name}.tmp"
    try:
        tmp_path.write_bytes(out_bytes)
        os.replace(tmp_path, dest_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


class GooglePhotosSyncManager:
    """Background sync daemon + persisted config/status for Google Photos shared albums."""

    def __init__(
        self,
        state: AppState,
        state_path: Path,
        *,
        start_thread: bool = True,
        album_fetcher=fetch_shared_album,
        photo_downloader=download_photo_to_jpg,
    ) -> None:
        self._state = state
        self._state_path = state_path
        self._album_fetcher = album_fetcher
        self._photo_downloader = photo_downloader

        self._lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()

        self._config, self._status = self._load_state()
        self._status.synced_count = self._count_managed_files()

        self._thread: threading.Thread | None = None
        if start_thread:
            self._thread = threading.Thread(
                target=self._run_loop,
                name="gphotos-sync",
                daemon=True,
            )
            self._thread.start()

    def _upload_dir(self) -> Path:
        return Path(self._state.config.upload_dir)

    def _count_managed_files(self) -> int:
        upload_dir = self._upload_dir()
        if not upload_dir.is_dir():
            return 0
        return sum(
            1
            for p in upload_dir.iterdir()
            if p.is_file() and p.name.startswith(MANAGED_PREFIX) and p.name.endswith(MANAGED_SUFFIX)
        )

    def _load_state(self) -> tuple[GooglePhotosConfig, GooglePhotosStatus]:
        if not self._state_path.exists():
            return GooglePhotosConfig(), GooglePhotosStatus()
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            cfg = GooglePhotosConfig.from_dict(raw.get("config") or {})
            st = GooglePhotosStatus.from_dict(raw.get("status") or {})
            return cfg, st
        except Exception as exc:
            logger.warning("Could not load %s: %s (using defaults)", self._state_path, exc)
            return GooglePhotosConfig(), GooglePhotosStatus()

    def _save_state_locked(self) -> None:
        payload = {
            "config": self._config.to_dict(),
            "status": self._status.to_dict(),
        }
        tmp = self._state_path.with_suffix(".json.tmp")
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self._state_path)
        except OSError as exc:
            logger.warning("Failed to persist Google Photos sync state to %s: %s", self._state_path, exc)

    def snapshot(self) -> dict[str, Any]:
        """Thread-safe snapshot of ``{config, status}`` for API responses."""
        with self._lock:
            self._status.synced_count = self._count_managed_files()
            return {
                "config": self._config.to_dict(),
                "status": self._status.to_dict(),
            }

    def update_config(
        self,
        *,
        album_url: str | None = None,
        enabled: bool | None = None,
        interval_minutes: int | None = None,
        prune_removed: bool | None = None,
        max_photos: int | None = None,
    ) -> dict[str, Any]:
        """Validate and persist updated Google Photos sync settings."""
        with self._lock:
            new_url = self._config.album_url
            if album_url is not None:
                new_url = normalize_album_url(album_url)

            new_enabled = self._config.enabled if enabled is None else bool(enabled)
            if new_enabled and not new_url:
                raise GooglePhotosSyncError("Enter a Google Photos shared album link before enabling auto-sync.")

            new_interval = self._config.interval_minutes
            if interval_minutes is not None:
                if isinstance(interval_minutes, bool) or not isinstance(interval_minutes, int):
                    raise GooglePhotosSyncError("interval_minutes must be an integer")
                if not (_MIN_INTERVAL_MINUTES <= interval_minutes <= _MAX_INTERVAL_MINUTES):
                    raise GooglePhotosSyncError(
                        f"interval_minutes must be between {_MIN_INTERVAL_MINUTES} and {_MAX_INTERVAL_MINUTES}"
                    )
                new_interval = interval_minutes

            new_prune = self._config.prune_removed if prune_removed is None else bool(prune_removed)

            new_max = self._config.max_photos
            if max_photos is not None:
                if isinstance(max_photos, bool) or not isinstance(max_photos, int):
                    raise GooglePhotosSyncError("max_photos must be an integer")
                if not (0 <= max_photos <= _MAX_PHOTOS_HARD_CAP):
                    raise GooglePhotosSyncError(f"max_photos must be between 0 and {_MAX_PHOTOS_HARD_CAP}")
                new_max = max_photos

            url_changed = new_url != self._config.album_url
            self._config = GooglePhotosConfig(
                album_url=new_url,
                enabled=new_enabled,
                interval_minutes=new_interval,
                prune_removed=new_prune,
                max_photos=new_max,
            )
            if url_changed:
                self._status.last_error = None
                if not new_url:
                    self._status.album_title = None
                    self._status.album_photo_count = 0
                    self._status.skipped_videos = 0
            self._save_state_locked()
            should_wake = bool(new_enabled and new_url)
            snap = {
                "config": self._config.to_dict(),
                "status": self._status.to_dict(),
            }

        if should_wake:
            self._wake_event.set()
        return snap

    def trigger_sync_async(self) -> dict[str, Any]:
        """Trigger an immediate background sync without blocking the HTTP request."""
        with self._lock:
            if not self._config.album_url:
                raise GooglePhotosSyncError("No Google Photos shared album URL configured.")
            already_syncing = self._status.syncing
        if not already_syncing:
            t = threading.Thread(target=self.sync_once, name="gphotos-sync-now", daemon=True)
            t.start()
        return self.snapshot()

    def sync_once(self) -> dict[str, Any]:
        """Synchronously pull new photos (and optionally prune removed ones) once."""
        if not self._sync_lock.acquire(blocking=False):
            return self.snapshot()

        try:
            with self._lock:
                cfg = GooglePhotosConfig(**self._config.to_dict())
                if not cfg.album_url:
                    return {
                        "config": self._config.to_dict(),
                        "status": self._status.to_dict(),
                    }
                self._status.syncing = True
                self._status.last_error = None
                self._save_state_locked()

            now_iso = datetime.now().isoformat(timespec="seconds")
            try:
                album = self._album_fetcher(cfg.album_url)
                photos = album.items
                if cfg.max_photos > 0:
                    photos = photos[: cfg.max_photos]

                if not photos:
                    if album.skipped_videos > 0:
                        raise GooglePhotosSyncError(
                            f"Album contains only videos ({album.skipped_videos} skipped) and no still photos."
                        )
                    raise GooglePhotosSyncError(
                        "No photos found in that album link. Verify the link opens a shared Google Photos album."
                    )

                upload_dir = self._upload_dir()
                upload_dir.mkdir(parents=True, exist_ok=True)

                desired_files: set[str] = set()
                added = 0
                download_errors: list[str] = []

                for item in photos:
                    fname = managed_filename_for_id(item.media_id)
                    desired_files.add(fname)
                    dest = upload_dir / fname
                    if dest.exists() and dest.stat().st_size > 0:
                        continue
                    try:
                        self._photo_downloader(item, dest)
                        added += 1
                    except Exception as exc:
                        logger.warning("Google Photos download failed for %s: %s", item.media_id, exc)
                        download_errors.append(str(exc))

                removed = 0
                # Safety guard: only prune when we got a valid non-empty photo list cleanly.
                if cfg.prune_removed and desired_files:
                    for existing in upload_dir.iterdir():
                        if (
                            existing.is_file()
                            and existing.name.startswith(MANAGED_PREFIX)
                            and existing.name.endswith(MANAGED_SUFFIX)
                            and existing.name not in desired_files
                        ):
                            try:
                                existing.unlink()
                                removed += 1
                            except OSError as exc:
                                logger.warning("Could not prune %s: %s", existing.name, exc)

                if added > 0 or removed > 0:
                    logger.info(
                        "Google Photos sync (%s): +%d added, -%d removed (%d total in album)",
                        album.title or "album",
                        added,
                        removed,
                        len(photos),
                    )
                    if self._state.watcher is not None:
                        self._state.watcher.wake()
                    else:
                        self._state.manager.sync()

                err_msg: str | None = None
                if download_errors:
                    err_msg = (
                        f"{len(download_errors)} photo(s) failed to download "
                        f"(first error: {download_errors[0]})"
                    )

                with self._lock:
                    self._status.syncing = False
                    self._status.last_sync_at = now_iso
                    self._status.last_ok_at = now_iso
                    self._status.last_error = err_msg
                    self._status.album_title = album.title or self._status.album_title
                    self._status.album_photo_count = len(photos)
                    self._status.skipped_videos = album.skipped_videos
                    self._status.synced_count = self._count_managed_files()
                    self._status.added_last_sync = added
                    self._status.removed_last_sync = removed
                    self._save_state_locked()
            except Exception as exc:
                logger.warning("Google Photos sync failed: %s", exc)
                with self._lock:
                    self._status.syncing = False
                    self._status.last_sync_at = now_iso
                    self._status.last_error = str(exc)
                    self._status.synced_count = self._count_managed_files()
                    self._save_state_locked()
        finally:
            self._sync_lock.release()

        return self.snapshot()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)

    def _run_loop(self) -> None:
        # Small startup delay so Flask/Watcher finish booting cleanly first.
        if self._stop_event.wait(2.0):
            return

        next_due = 0.0
        while not self._stop_event.is_set():
            with self._lock:
                enabled = self._config.enabled and bool(self._config.album_url)
                interval_s = max(60, self._config.interval_minutes * 60)

            now = time.monotonic()
            if enabled and (now >= next_due or self._wake_event.is_set()):
                self._wake_event.clear()
                self.sync_once()
                next_due = time.monotonic() + interval_s
                continue

            if not enabled:
                self._wake_event.clear()
                self._wake_event.wait(timeout=30.0)
                if self._wake_event.is_set():
                    next_due = 0.0
            else:
                wait_s = max(1.0, min(30.0, next_due - time.monotonic()))
                self._wake_event.wait(timeout=wait_s)
