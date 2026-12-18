"""Unit tests for Google Photos shared album sync engine and Flask API."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

from hokku.webserver.app_config import AppConfig
from hokku.webserver.app_state import AppState
from hokku.webserver.flask_app import create_app
from hokku.webserver.gphotos_sync import (
    AlbumItem,
    AlbumParseResult,
    GooglePhotosSyncError,
    GooglePhotosSyncManager,
    managed_filename_for_id,
    normalize_album_url,
    parse_shared_album_html,
)
from hokku.webserver.image_classifier import ImageClassifier
from hokku.webserver.image_manager_single import SingleThreadedImageManager
from hokku.webserver.serve_scheduler import ServeScheduler


def _jpeg_bytes(color: tuple[int, int, int] = (200, 120, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_normalize_album_url_accepts_valid_links():
    assert normalize_album_url("") == ""
    assert normalize_album_url("   ") == ""
    assert (
        normalize_album_url("https://photos.app.goo.gl/AbCdEf123456")
        == "https://photos.app.goo.gl/AbCdEf123456"
    )
    assert (
        normalize_album_url("http://photos.app.goo.gl/AbCdEf123456")
        == "https://photos.app.goo.gl/AbCdEf123456"
    )
    assert (
        normalize_album_url("photos.google.com/share/AF1QipXYZ?key=SecretKey123")
        == "https://photos.google.com/share/AF1QipXYZ?key=SecretKey123"
    )


def test_normalize_album_url_rejects_private_or_external_urls():
    with pytest.raises(GooglePhotosSyncError, match="private Google Photos"):
        normalize_album_url("https://photos.google.com/album/AF1QipPrivate")
    with pytest.raises(GooglePhotosSyncError, match="shared album link"):
        normalize_album_url("https://example.com/share/123")
    with pytest.raises(GooglePhotosSyncError, match="Incomplete"):
        normalize_album_url("https://photos.app.goo.gl/ab")


def test_parse_shared_album_html_structured_photos_videos_and_pagination():
    photo1_url = "https://lh3.googleusercontent.com/pw/AP1GczPhotoOneToken1234567890"
    photo2_url = "https://lh3.googleusercontent.com/pw/AP1GczLivePhotoToken1234567890"
    video_url = "https://lh3.googleusercontent.com/pw/AP1GczVideoToken1234567890"
    avatar_url = "https://lh3.googleusercontent.com/a/ACg8ocAvatarUser123456"

    ds1_data = [
        None,
        [
            [
                "AF1QipPhotoOneId12345",
                [photo1_url, 4032, 3024, None],
                1700000000000,
                None,
                {},
            ],
            # Duplicate of photo1 (should be deduplicated)
            [
                "AF1QipPhotoOneId12345",
                [photo1_url + "=w800", 4032, 3024, None],
                1700000000000,
            ],
            # Motion/Live photo (key 139842850, NOT video key 76647426) -> should be KEPT
            [
                "AF1QipLivePhotoId12345",
                [photo2_url, 3024, 4032, None],
                1700000001000,
                None,
                {"139842850": [1, 2, 3]},
            ],
            # Pure video (key 76647426) -> should be SKIPPED
            [
                "AF1QipVideoItemId12345",
                [video_url, 1920, 1080, None],
                1700000002000,
                None,
                {"76647426": [12000, 1920, 1080]},
            ],
            # Profile avatar -> should be IGNORED
            [
                "UserAvatarId12345",
                [avatar_url, 64, 64],
            ],
        ],
        "CAESNextPageToken1234567890",
        ["AlbumIdXYZ", "Family Album", None, None, [photo1_url]],
    ]

    page_html = f"""<!doctype html>
    <html><head>
      <meta property="og:title" content="Family Album - Google Photos">
    </head><body>
      <script>
        AF_initDataCallback({{key: 'ds:0', hash: '1', data:function(){{return [["noise"]];}}}});
        AF_initDataCallback({{key: 'ds:1', hash: '2', data:{json.dumps(ds1_data)}, sideChannel: {{}}}});
      </script>
    </body></html>"""

    parsed = parse_shared_album_html(page_html)
    assert parsed.title == "Family Album"
    assert parsed.skipped_videos == 1
    assert parsed.next_page_token == "CAESNextPageToken1234567890"
    assert len(parsed.items) == 2
    assert parsed.items[0].media_id == "AF1QipPhotoOneId12345"
    assert parsed.items[0].base_url == photo1_url
    assert parsed.items[0].width == 4032
    assert parsed.items[0].height == 3024
    assert parsed.items[1].media_id == "AF1QipLivePhotoId12345"
    assert parsed.items[1].base_url == photo2_url


def test_parse_shared_album_html_regex_fallback():
    url1 = "https://lh3.googleusercontent.com/pw/AP1GczFallbackTokenAlpha1234567890"
    page_html = f"""<html><head><title>Vacation - Google Photos</title></head>
    <body><script>
      window.__CUSTOM_STATE__ = ["AF1QipFallbackId1234",["{url1}=w1200",1600,1200]];
    </script></body></html>"""

    parsed = parse_shared_album_html(page_html)
    assert parsed.title == "Vacation"
    assert len(parsed.items) == 1
    assert parsed.items[0].media_id == "AF1QipFallbackId1234"
    assert parsed.items[0].base_url == url1


def _make_state(tmp_path: Path) -> AppState:
    upload_dir = tmp_path / "images"
    cache_dir = tmp_path / "cache"
    upload_dir.mkdir()
    cache_dir.mkdir()
    cfg = AppConfig(upload_dir=str(upload_dir), cache_dir=str(cache_dir))
    classifier = ImageClassifier(cfg)
    manager = SingleThreadedImageManager(cfg, classifier)
    scheduler = ServeScheduler(manager)
    state = AppState(cfg, classifier, manager, scheduler)
    return state


def test_sync_manager_downloads_skips_prunes_and_preserves_manual_uploads(tmp_path: Path):
    state = _make_state(tmp_path)
    watcher = MagicMock()
    state.watcher = watcher

    upload_dir = Path(state.config.upload_dir)
    manual_file = upload_dir / "PXL_manual_upload.jpg"
    manual_file.write_bytes(_jpeg_bytes((10, 20, 30)))

    item_a = AlbumItem("AF1QipItemA123456", "https://lh3.googleusercontent.com/pw/TokenA1234567890")
    item_b = AlbumItem("AF1QipItemB123456", "https://lh3.googleusercontent.com/pw/TokenB1234567890")

    current_album = [AlbumParseResult(title="Family Pics", items=[item_a, item_b], skipped_videos=1)]
    downloaded_ids: list[str] = []

    def fake_fetch(_url: str) -> AlbumParseResult:
        res = current_album[0]
        if isinstance(res, Exception):
            raise res
        return res

    def fake_download(item: AlbumItem, dest: Path) -> None:
        downloaded_ids.append(item.media_id)
        dest.write_bytes(_jpeg_bytes((220, 180, 140)))

    mgr = GooglePhotosSyncManager(
        state,
        tmp_path / "gphotos_sync.json",
        start_thread=False,
        album_fetcher=fake_fetch,
        photo_downloader=fake_download,
    )
    mgr.update_config(album_url="https://photos.app.goo.gl/TestAlbum123", enabled=True, prune_removed=True)

    # First sync: downloads A and B, wakes watcher.
    snap1 = mgr.sync_once()
    assert downloaded_ids == ["AF1QipItemA123456", "AF1QipItemB123456"]
    assert snap1["status"]["album_title"] == "Family Pics"
    assert snap1["status"]["synced_count"] == 2
    assert snap1["status"]["added_last_sync"] == 2
    assert snap1["status"]["removed_last_sync"] == 0
    assert snap1["status"]["skipped_videos"] == 1
    assert snap1["status"]["last_error"] is None
    assert manual_file.exists()
    assert (upload_dir / managed_filename_for_id(item_a.media_id)).exists()
    assert (upload_dir / managed_filename_for_id(item_b.media_id)).exists()
    assert watcher.wake.call_count == 1

    # Second sync with same album: idempotent, zero downloads, watcher not woken unnecessarily.
    snap2 = mgr.sync_once()
    assert downloaded_ids == ["AF1QipItemA123456", "AF1QipItemB123456"]
    assert snap2["status"]["added_last_sync"] == 0
    assert snap2["status"]["removed_last_sync"] == 0
    assert watcher.wake.call_count == 1

    # Third sync: item_b removed from album -> pruned, item_a and manual upload preserved!
    current_album[0] = AlbumParseResult(title="Family Pics", items=[item_a], skipped_videos=0)
    snap3 = mgr.sync_once()
    assert snap3["status"]["removed_last_sync"] == 1
    assert snap3["status"]["synced_count"] == 1
    assert (upload_dir / managed_filename_for_id(item_a.media_id)).exists()
    assert not (upload_dir / managed_filename_for_id(item_b.media_id)).exists()
    assert manual_file.exists()
    assert watcher.wake.call_count == 2

    # Fourth sync: transient fetch error -> MUST NOT prune item_a or manual upload!
    current_album[0] = GooglePhotosSyncError("Network timeout")
    snap4 = mgr.sync_once()
    assert "Network timeout" in (snap4["status"]["last_error"] or "")
    assert (upload_dir / managed_filename_for_id(item_a.media_id)).exists()
    assert manual_file.exists()


def test_flask_gphotos_endpoints_and_ui(tmp_path: Path):
    state = _make_state(tmp_path)
    state.watcher = MagicMock()
    item = AlbumItem("AF1QipApiPhoto123", "https://lh3.googleusercontent.com/pw/ApiToken1234567890")

    state.gphotos_sync = GooglePhotosSyncManager(
        state,
        tmp_path / "gphotos_sync.json",
        start_thread=False,
        album_fetcher=lambda _u: AlbumParseResult(title="API Album", items=[item]),
        photo_downloader=lambda _it, dest: dest.write_bytes(_jpeg_bytes()),
    )

    app = create_app(state, config_path=tmp_path / "config.json")
    client = app.test_client()

    # Initial GET
    r = client.get("/hokku/api/gphotos")
    assert r.status_code == 200
    assert r.get_json()["config"]["album_url"] == ""

    # Reject invalid URL
    r = client.put("/hokku/api/gphotos", json={"album_url": "https://evil.example/foo"})
    assert r.status_code == 400

    # Save valid album URL
    r = client.put(
        "/hokku/api/gphotos",
        json={
            "album_url": "https://photos.app.goo.gl/MySharedAlbum99",
            "enabled": True,
            "interval_minutes": 10,
            "prune_removed": True,
        },
    )
    assert r.status_code == 200
    assert r.get_json()["config"]["enabled"] is True

    # Trigger synchronous sync
    r = client.post("/hokku/api/gphotos/sync?wait=1")
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"]["album_title"] == "API Album"
    assert body["status"]["synced_count"] == 1
    assert body["status"]["last_error"] is None

    # Status API embeds gphotos snapshot
    r = client.get("/hokku/api/status")
    assert r.status_code == 200
    assert r.get_json()["gphotos"]["status"]["album_title"] == "API Album"

    # Web UI renders the Google Photos Shared Album card
    r = client.get("/hokku/ui")
    assert r.status_code == 200
    assert b"Google Photos Shared Album" in r.data
    assert b"gphotos-url" in r.data
