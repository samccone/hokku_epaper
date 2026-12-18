//! Google Photos Shared Album background sync in pure Rust (`reqwest` + `rustls`).
//!
//! Uses `User-Agent: Mozilla/5.0` (with `curl/8.7.1` retry if `DurableDeepLinkUi` is
//! ever returned) so `photos.app.goo.gl/...` returns a direct HTTP 302 redirect to
//! `photos.google.com/share/...`. Parses `AF_initDataCallback` (`ds:1`), skips videos
//! (`76647426`), downloads `=w2400-h2400` atomically to `upload_dir/gphotos_<hash>.jpg`,
//! and safely prunes only managed `gphotos_*.jpg` files when removed from the album.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use chrono::Local;
use regex::Regex;
use reqwest::redirect::Policy;
use reqwest::Url;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::sync::{Mutex, Notify, RwLock};
use tracing::{info, warn};

use crate::config::hex_short;

pub const MANAGED_PREFIX: &str = "gphotos_";
pub const MANAGED_SUFFIX: &str = ".jpg";

const ALLOWED_ALBUM_HOSTS: &[&str] = &["photos.app.goo.gl", "photos.google.com", "goo.gl"];
const LH3_PW_PREFIX: &str = "https://lh3.googleusercontent.com/pw/";
const VIDEO_METADATA_KEY: &str = "76647426";
const IMAGE_SIZE_SUFFIX: &str = "=w2400-h2400";
const MAX_ALBUM_HTML_BYTES: usize = 25 * 1024 * 1024;
const MAX_IMAGE_BYTES: usize = 30 * 1024 * 1024;
const MAX_PAGINATION_PAGES: usize = 10;
const MAX_PHOTOS_HARD_CAP: usize = 500;
const MIN_INTERVAL_MINUTES: u64 = 1;
const MAX_INTERVAL_MINUTES: u64 = 1440;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlbumItem {
    pub media_id: String,
    pub base_url: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub is_video: bool,
}

#[derive(Debug, Clone)]
pub struct AlbumParseResult {
    pub title: Option<String>,
    pub items: Vec<AlbumItem>,
    pub next_page_token: Option<String>,
    pub skipped_videos: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GooglePhotosConfig {
    pub album_url: String,
    pub enabled: bool,
    pub interval_minutes: u64,
    pub prune_removed: bool,
    pub max_photos: usize,
}

impl Default for GooglePhotosConfig {
    fn default() -> Self {
        Self {
            album_url: String::new(),
            enabled: false,
            interval_minutes: 15,
            prune_removed: true,
            max_photos: 0,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GooglePhotosStatus {
    pub syncing: bool,
    pub last_sync_at: Option<String>,
    pub last_ok_at: Option<String>,
    pub last_error: Option<String>,
    pub album_title: Option<String>,
    pub album_photo_count: usize,
    pub skipped_videos: usize,
    pub synced_count: usize,
    pub added_last_sync: usize,
    pub removed_last_sync: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GooglePhotosSnapshot {
    pub config: GooglePhotosConfig,
    pub status: GooglePhotosStatus,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GooglePhotosUpdate {
    pub album_url: Option<String>,
    pub enabled: Option<bool>,
    pub interval_minutes: Option<u64>,
    pub prune_removed: Option<bool>,
    pub max_photos: Option<usize>,
    pub sync_now: Option<bool>,
}

pub fn normalize_album_url(raw: &str) -> Result<String, String> {
    let mut s = raw.trim().to_string();
    if s.is_empty() {
        return Ok(String::new());
    }
    if let Some(rest) = s.strip_prefix("http://") {
        s = format!("https://{rest}");
    }
    if !s.starts_with("https://") {
        s = format!("https://{s}");
    }
    let url = Url::parse(&s).map_err(|_| {
        "Please paste a Google Photos shared album link (https://photos.app.goo.gl/... or https://photos.google.com/share/...).".to_string()
    })?;
    let host = url.host_str().unwrap_or("").to_ascii_lowercase();
    if url.scheme() != "https" || !ALLOWED_ALBUM_HOSTS.contains(&host.as_str()) {
        return Err(
            "Please paste a Google Photos shared album link (https://photos.app.goo.gl/... or https://photos.google.com/share/...).".into(),
        );
    }
    if host == "photos.google.com" && !url.path().starts_with("/share/") {
        return Err(
            "That looks like a private Google Photos URL. Open the album in Google Photos, tap Share -> Create link, and paste the shared link here.".into(),
        );
    }
    if (host == "photos.app.goo.gl" || host == "goo.gl") && url.path().trim_matches('/').len() < 4 {
        return Err("Incomplete Google Photos share link.".into());
    }
    Ok(s)
}

pub fn managed_filename_for_id(media_id: &str) -> String {
    let hash = Sha256::digest(media_id.as_bytes());
    format!("{MANAGED_PREFIX}{}{MANAGED_SUFFIX}", hex_short(&hash, 16))
}

fn is_allowed_media_url(raw: &str) -> bool {
    let Ok(url) = Url::parse(raw) else {
        return false;
    };
    let host = url.host_str().unwrap_or("").to_ascii_lowercase();
    url.scheme() == "https"
        && host.ends_with(".googleusercontent.com")
        && url.path().contains("/pw/")
}

fn clean_base_url(raw: &str) -> String {
    let no_q = raw.split('?').next().unwrap_or(raw);
    if no_q.len() > LH3_PW_PREFIX.len() {
        if let Some(eq) = no_q[LH3_PW_PREFIX.len()..].find('=') {
            return no_q[..LH3_PW_PREFIX.len() + eq].to_string();
        }
    }
    no_q.to_string()
}

fn html_unescape(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
}

fn extract_title_from_html(html: &str) -> Option<String> {
    let patterns = [
        r#"(?i)<meta[^>]+property=["']og:title["'][^>]+content=["']([^"']+)["']"#,
        r#"(?i)<meta[^>]+content=["']([^"']+)["'][^>]+property=["']og:title["']"#,
        r"(?i)<title>([^<]+)</title>",
    ];
    for pat in patterns {
        let re = Regex::new(pat).ok()?;
        if let Some(cap) = re.captures(html) {
            let mut title = html_unescape(cap[1].trim());
            for suffix in [" - Google Photos", " – Google Photos", " | Google Photos"] {
                if let Some(stripped) = title.strip_suffix(suffix) {
                    title = stripped.trim().to_string();
                }
            }
            let lower = title.to_ascii_lowercase();
            if !title.is_empty() && !matches!(lower.as_str(), "google photos" | "sign in" | "shared album") {
                return Some(title);
            }
        }
    }
    None
}

fn extract_callback_payloads(html: &str) -> Vec<(Option<String>, Value)> {
    let cb_re = Regex::new(r"AF_initDataCallback\s*\(\s*\{").unwrap();
    let key_re = Regex::new(r#"key\s*:\s*['"]([^'"]+)['"]"#).unwrap();
    let data_re = Regex::new(r"data\s*:\s*(?:function\s*\(\s*\)\s*\{\s*return\s*)?\[").unwrap();

    let mut out = Vec::new();
    for m in cb_re.find_iter(html) {
        let head_start = m.end();
        let head_end = html.len().min(head_start + 500);
        // Ensure UTF-8 char boundary
        let mut safe_end = head_end;
        while safe_end > head_start && !html.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        let head = &html[head_start..safe_end];
        let cb_key = key_re.captures(head).map(|c| c[1].to_string());
        let Some(dm) = data_re.find(head) else {
            continue;
        };
        let arr_start = head_start + dm.end() - 1;
        let mut de = serde_json::Deserializer::from_str(&html[arr_start..]).into_iter::<Value>();
        if let Some(Ok(val)) = de.next() {
            out.push((cb_key, val));
        }
    }
    out
}

fn has_video_metadata(val: &Value) -> bool {
    match val {
        Value::Object(map) => {
            map.contains_key(VIDEO_METADATA_KEY) || map.values().any(has_video_metadata)
        }
        Value::Array(arr) => arr.iter().any(has_video_metadata),
        _ => false,
    }
}

fn walk_structured_items(
    node: &Value,
    items: &mut Vec<AlbumItem>,
    seen_ids: &mut HashSet<String>,
    seen_urls: &mut HashSet<String>,
) {
    let Some(arr) = node.as_array() else {
        return;
    };
    if arr.len() >= 2 {
        if let (Some(media_id), Some(sub)) = (arr[0].as_str(), arr[1].as_array()) {
            if (8..=160).contains(&media_id.len()) {
                if let Some(raw_url) = sub.first().and_then(Value::as_str) {
                    if raw_url.starts_with(LH3_PW_PREFIX) {
                        let base_url = clean_base_url(raw_url);
                        if is_allowed_media_url(&base_url)
                            && !seen_ids.contains(media_id)
                            && !seen_urls.contains(&base_url)
                        {
                            let width = sub.get(1).and_then(Value::as_u64).map(|v| v as u32);
                            let height = sub.get(2).and_then(Value::as_u64).map(|v| v as u32);
                            let is_video = arr[2..].iter().any(has_video_metadata);
                            seen_ids.insert(media_id.to_string());
                            seen_urls.insert(base_url.clone());
                            items.push(AlbumItem {
                                media_id: media_id.to_string(),
                                base_url,
                                width,
                                height,
                                is_video,
                            });
                        }
                        return;
                    }
                }
            }
        }
    }

    for child in arr {
        if child.is_array() {
            walk_structured_items(child, items, seen_ids, seen_urls);
        }
    }
}

fn extract_pagination_token(payload: &Value) -> Option<String> {
    let arr = payload.as_array()?;
    for idx in [2usize, 1usize] {
        if let Some(tok) = arr.get(idx).and_then(Value::as_str) {
            let t = tok.trim();
            if t.len() >= 12 && !t.starts_with("http") && !t.contains(' ') {
                return Some(t.to_string());
            }
        }
    }
    None
}

fn extract_title_from_payload(payload: &Value) -> Option<String> {
    let meta = payload.as_array()?.get(3)?.as_array()?;
    let title = meta.get(1)?.as_str()?.trim();
    if title.is_empty() {
        None
    } else {
        Some(title.to_string())
    }
}

pub fn parse_shared_album_html(html: &str) -> AlbumParseResult {
    let mut title = extract_title_from_html(html);
    let mut items = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut seen_urls = HashSet::new();
    let mut next_page_token = None;

    let mut payloads = extract_callback_payloads(html);
    payloads.sort_by_key(|(k, _)| if k.as_deref() == Some("ds:1") { 0 } else { 1 });

    for (cb_key, payload) in &payloads {
        let before = items.len();
        walk_structured_items(payload, &mut items, &mut seen_ids, &mut seen_urls);
        if items.len() > before {
            if title.is_none() {
                title = extract_title_from_payload(payload);
            }
            if next_page_token.is_none() && cb_key.as_deref() == Some("ds:1") {
                next_page_token = extract_pagination_token(payload);
            }
        }
    }

    // Regex fallback if Google changes the outer callback wrapper
    if items.is_empty() {
        let structured_re = Regex::new(
            r#"\["([A-Za-z0-9_\-]{8,160})",\s*\["(https://lh3\.googleusercontent\.com/pw/[A-Za-z0-9_\-]+)(?:=[^"]*)?",\s*(\d+),\s*(\d+)"#,
        )
        .unwrap();
        for cap in structured_re.captures_iter(html) {
            let media_id = cap[1].to_string();
            let base_url = clean_base_url(&cap[2]);
            if is_allowed_media_url(&base_url)
                && !seen_ids.contains(&media_id)
                && !seen_urls.contains(&base_url)
            {
                seen_ids.insert(media_id.clone());
                seen_urls.insert(base_url.clone());
                items.push(AlbumItem {
                    media_id,
                    base_url,
                    width: cap[3].parse().ok(),
                    height: cap[4].parse().ok(),
                    is_video: false,
                });
            }
        }
    }

    let skipped_videos = items.iter().filter(|it| it.is_video).count();
    let photos = items.into_iter().filter(|it| !it.is_video).collect();

    AlbumParseResult {
        title,
        items: photos,
        next_page_token,
        skipped_videos,
    }
}

fn build_album_client(user_agent: &str) -> Result<reqwest::Client, String> {
    let policy = Policy::custom(|attempt| {
        if attempt.previous().len() >= 10 {
            return attempt.error("too many redirects");
        }
        let host = attempt.url().host_str().unwrap_or("").to_ascii_lowercase();
        let url_str = attempt.url().to_string();
        if attempt.url().scheme() == "https" && ALLOWED_ALBUM_HOSTS.contains(&host.as_str()) {
            attempt.follow()
        } else {
            attempt.error(format!("blocked redirect to {url_str}"))
        }
    });

    reqwest::Client::builder()
        .user_agent(user_agent)
        .redirect(policy)
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| format!("failed to build HTTP client: {e}"))
}

async fn fetch_next_page_batchexecute(
    client: &reqwest::Client,
    album_id: &str,
    auth_key: &str,
    page_token: &str,
) -> Result<(Vec<AlbumItem>, Option<String>, usize), String> {
    let inner = serde_json::to_string(&serde_json::json!([album_id, page_token, null, auth_key]))
        .map_err(|e| e.to_string())?;
    let envelope = serde_json::to_string(&serde_json::json!([[["snDAIC", inner, null, "generic"]]]))
        .map_err(|e| e.to_string())?;

    let resp = client
        .post("https://photos.google.com/_/PhotosUi/data/batchexecute?rpcids=snDAIC")
        .header("Origin", "https://photos.google.com")
        .header("Referer", format!("https://photos.google.com/share/{album_id}?key={auth_key}"))
        .form(&[("f.req", envelope)])
        .send()
        .await
        .map_err(|e| format!("batchexecute request failed: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!("batchexecute HTTP {}", resp.status()));
    }
    let text = resp.text().await.map_err(|e| e.to_string())?;
    let body = text.strip_prefix(")]}'").unwrap_or(&text);

    let mut items = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut seen_urls = HashSet::new();
    let mut next_tok = None;

    for line in body.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('[') {
            continue;
        }
        let Ok(Value::Array(outer)) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        for entry in outer {
            if let Some(arr) = entry.as_array() {
                if arr.first().and_then(Value::as_str) == Some("wrb.fr") {
                    if let Some(inner_str) = arr.get(2).and_then(Value::as_str) {
                        if let Ok(payload) = serde_json::from_str::<Value>(inner_str) {
                            walk_structured_items(&payload, &mut items, &mut seen_ids, &mut seen_urls);
                            if next_tok.is_none() {
                                next_tok = extract_pagination_token(&payload);
                            }
                        }
                    }
                }
            }
        }
    }

    let skipped = items.iter().filter(|i| i.is_video).count();
    let photos = items.into_iter().filter(|i| !i.is_video).collect();
    Ok((photos, next_tok, skipped))
}

pub async fn fetch_shared_album(album_url: &str) -> Result<AlbumParseResult, String> {
    let normalized = normalize_album_url(album_url)?;
    if normalized.is_empty() {
        return Err("No Google Photos album URL configured.".into());
    }

    let client = build_album_client("Mozilla/5.0")?;
    let resp = client
        .get(&normalized)
        .header("Accept-Language", "en-US,en;q=0.9")
        .send()
        .await
        .map_err(|e| format!("Network error contacting Google Photos: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!("Google Photos returned HTTP {}", resp.status().as_u16()));
    }
    let mut final_url = resp.url().clone();
    let raw = resp.bytes().await.map_err(|e| format!("failed reading response: {e}"))?;
    if raw.len() > MAX_ALBUM_HTML_BYTES {
        return Err("Album HTML exceeded safety limit".into());
    }
    let mut html = String::from_utf8_lossy(&raw).into_owned();

    // Retry with curl UA if Google ever returns Firebase DurableDeepLinkUi shell
    if html.contains("DurableDeepLinkUi") && !html.contains(LH3_PW_PREFIX) {
        let fallback = build_album_client("curl/8.7.1")?;
        let resp2 = fallback
            .get(&normalized)
            .send()
            .await
            .map_err(|e| format!("Network error contacting Google Photos: {e}"))?;
        final_url = resp2.url().clone();
        let raw2 = resp2.bytes().await.map_err(|e| e.to_string())?;
        html = String::from_utf8_lossy(&raw2).into_owned();
    }

    let parsed = parse_shared_album_html(&html);
    let mut all_items = parsed.items;
    let mut seen_ids: HashSet<String> = all_items.iter().map(|i| i.media_id.clone()).collect();
    let mut seen_urls: HashSet<String> = all_items.iter().map(|i| i.base_url.clone()).collect();
    let mut skipped_videos = parsed.skipped_videos;

    // Pagination for albums > 100 photos
    let album_id = final_url
        .path()
        .strip_prefix("/share/")
        .map(|s| s.split('/').next().unwrap_or(s).to_string());
    let auth_key = final_url
        .query_pairs()
        .find(|(k, _)| k == "key")
        .map(|(_, v)| v.into_owned());

    let mut next_tok = parsed.next_page_token;
    let mut pages = 1usize;
    while let (Some(tok), Some(aid), Some(akey)) = (&next_tok, &album_id, &auth_key) {
        if pages >= MAX_PAGINATION_PAGES || all_items.len() >= MAX_PHOTOS_HARD_CAP {
            break;
        }
        match fetch_next_page_batchexecute(&client, aid, akey, tok).await {
            Ok((more, next, more_vid)) => {
                let mut added_any = false;
                for it in more {
                    if !seen_ids.contains(&it.media_id) && !seen_urls.contains(&it.base_url) {
                        seen_ids.insert(it.media_id.clone());
                        seen_urls.insert(it.base_url.clone());
                        all_items.push(it);
                        added_any = true;
                    }
                }
                skipped_videos += more_vid;
                next_tok = next;
                pages += 1;
                if !added_any {
                    break;
                }
            }
            Err(e) => {
                warn!("Google Photos pagination stopped on page {}: {e}", pages + 1);
                break;
            }
        }
    }

    all_items.truncate(MAX_PHOTOS_HARD_CAP);
    Ok(AlbumParseResult {
        title: parsed.title,
        items: all_items,
        next_page_token: None,
        skipped_videos,
    })
}

async fn download_photo_to_jpg(
    client: &reqwest::Client,
    item: &AlbumItem,
    dest_path: &Path,
) -> Result<(), String> {
    if !is_allowed_media_url(&item.base_url) {
        return Err(format!("refusing unexpected media host: {}", item.base_url));
    }
    let dl_url = format!("{}{IMAGE_SIZE_SUFFIX}", item.base_url);
    let resp = client
        .get(&dl_url)
        .send()
        .await
        .map_err(|e| format!("download failed for {}: {e}", item.media_id))?;
    if !resp.status().is_success() {
        return Err(format!("download HTTP {} for {}", resp.status(), item.media_id));
    }
    let bytes = resp.bytes().await.map_err(|e| e.to_string())?;
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Err(format!("invalid download size ({} bytes)", bytes.len()));
    }

    // Validate image decodability in blocking thread; re-encode only if not already JPEG
    let raw_vec = bytes.to_vec();
    let dest = dest_path.to_path_buf();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let format = image::guess_format(&raw_vec)
            .map_err(|e| format!("unrecognized image bytes: {e}"))?;
        let out_bytes = if format == image::ImageFormat::Jpeg {
            // Verify JPEG header/decode
            let _ = image::load_from_memory_with_format(&raw_vec, image::ImageFormat::Jpeg)
                .map_err(|e| format!("corrupt JPEG: {e}"))?;
            raw_vec
        } else {
            let dyn_img = image::load_from_memory(&raw_vec)
                .map_err(|e| format!("corrupt image: {e}"))?;
            let mut cursor = std::io::Cursor::new(Vec::new());
            dyn_img
                .to_rgb8()
                .write_to(&mut cursor, image::ImageFormat::Jpeg)
                .map_err(|e| format!("JPEG re-encode failed: {e}"))?;
            cursor.into_inner()
        };

        let tmp = dest.with_file_name(format!(
            ".{}.tmp",
            dest.file_name().unwrap_or_default().to_string_lossy()
        ));
        std::fs::write(&tmp, &out_bytes).map_err(|e| format!("write tmp failed: {e}"))?;
        std::fs::rename(&tmp, &dest).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("atomic commit failed: {e}")
        })?;
        Ok(())
    })
    .await
    .map_err(|e| format!("download task panicked: {e}"))?
}

pub struct GooglePhotosSync {
    state_path: PathBuf,
    upload_dir: RwLock<PathBuf>,
    inner: RwLock<GooglePhotosSnapshot>,
    sync_lock: Mutex<()>,
    wake_sync: Notify,
    wake_watcher: Arc<Notify>,
}

impl GooglePhotosSync {
    pub fn new(state_path: PathBuf, upload_dir: PathBuf, wake_watcher: Arc<Notify>) -> Arc<Self> {
        let mut snap = Self::load_from_disk(&state_path);
        snap.status.syncing = false;
        snap.status.synced_count = count_managed_files(&upload_dir);
        Arc::new(Self {
            state_path,
            upload_dir: RwLock::new(upload_dir),
            inner: RwLock::new(snap),
            sync_lock: Mutex::new(()),
            wake_sync: Notify::new(),
            wake_watcher,
        })
    }

    fn load_from_disk(path: &Path) -> GooglePhotosSnapshot {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return GooglePhotosSnapshot::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    fn persist_snapshot(&self, snap: &GooglePhotosSnapshot) {
        if let Some(parent) = self.state_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(snap) {
            let tmp = self.state_path.with_extension("json.tmp");
            if std::fs::write(&tmp, format!("{json}\n")).is_ok() {
                let _ = std::fs::rename(&tmp, &self.state_path);
            }
        }
    }

    pub async fn snapshot(&self) -> GooglePhotosSnapshot {
        let upload_dir = self.upload_dir.read().await.clone();
        let mut snap = self.inner.read().await.clone();
        snap.status.synced_count = count_managed_files(&upload_dir);
        snap
    }

    pub async fn update_config(&self, upd: GooglePhotosUpdate) -> Result<GooglePhotosSnapshot, String> {
        let should_wake;
        let snap = {
            let mut guard = self.inner.write().await;
            let old_url = guard.config.album_url.clone();
            if let Some(url) = upd.album_url {
                guard.config.album_url = normalize_album_url(&url)?;
            }
            if let Some(en) = upd.enabled {
                guard.config.enabled = en;
            }
            if guard.config.enabled && guard.config.album_url.is_empty() {
                return Err("Enter a Google Photos shared album link before enabling auto-sync.".into());
            }
            if let Some(interval) = upd.interval_minutes {
                if !(MIN_INTERVAL_MINUTES..=MAX_INTERVAL_MINUTES).contains(&interval) {
                    return Err(format!(
                        "interval_minutes must be between {MIN_INTERVAL_MINUTES} and {MAX_INTERVAL_MINUTES}"
                    ));
                }
                guard.config.interval_minutes = interval;
            }
            if let Some(prune) = upd.prune_removed {
                guard.config.prune_removed = prune;
            }
            if let Some(max_p) = upd.max_photos {
                if max_p > MAX_PHOTOS_HARD_CAP {
                    return Err(format!("max_photos must be <= {MAX_PHOTOS_HARD_CAP}"));
                }
                guard.config.max_photos = max_p;
            }
            if guard.config.album_url != old_url {
                guard.status.last_error = None;
                if guard.config.album_url.is_empty() {
                    guard.status.album_title = None;
                    guard.status.album_photo_count = 0;
                    guard.status.skipped_videos = 0;
                }
            }
            let upload_dir = self.upload_dir.read().await.clone();
            guard.status.synced_count = count_managed_files(&upload_dir);
            self.persist_snapshot(&guard);
            should_wake = guard.config.enabled && !guard.config.album_url.is_empty();
            guard.clone()
        };

        if should_wake {
            self.wake_sync.notify_one();
        }
        Ok(snap)
    }

    pub fn spawn_sync_now(self: &Arc<Self>) -> Result<(), String> {
        let me = Arc::clone(self);
        tokio::spawn(async move {
            let _ = me.sync_once().await;
        });
        Ok(())
    }

    pub async fn sync_once(&self) -> GooglePhotosSnapshot {
        let Ok(_sync_guard) = self.sync_lock.try_lock() else {
            return self.snapshot().await;
        };

        let cfg = {
            let mut guard = self.inner.write().await;
            if guard.config.album_url.is_empty() {
                return guard.clone();
            }
            guard.status.syncing = true;
            guard.status.last_error = None;
            self.persist_snapshot(&guard);
            guard.config.clone()
        };

        let now_iso = Local::now().format("%Y-%m-%dT%H:%M:%S").to_string();
        let upload_dir = self.upload_dir.read().await.clone();

        match fetch_shared_album(&cfg.album_url).await {
            Ok(album) => {
                let mut photos = album.items;
                if cfg.max_photos > 0 && photos.len() > cfg.max_photos {
                    photos.truncate(cfg.max_photos);
                }

                if photos.is_empty() {
                    let msg = if album.skipped_videos > 0 {
                        format!(
                            "Album contains only videos ({} skipped) and no still photos.",
                            album.skipped_videos
                        )
                    } else {
                        "No photos found in that album link. Verify the link opens a shared Google Photos album.".into()
                    };
                    let mut guard = self.inner.write().await;
                    guard.status.syncing = false;
                    guard.status.last_sync_at = Some(now_iso);
                    guard.status.last_error = Some(msg);
                    guard.status.synced_count = count_managed_files(&upload_dir);
                    self.persist_snapshot(&guard);
                    return guard.clone();
                }

                let _ = std::fs::create_dir_all(&upload_dir);
                let dl_client = reqwest::Client::builder()
                    .user_agent("Mozilla/5.0")
                    .timeout(Duration::from_secs(30))
                    .build()
                    .unwrap_or_default();

                let mut desired = HashSet::new();
                let mut added = 0usize;
                let mut dl_errors = Vec::new();

                for item in &photos {
                    let fname = managed_filename_for_id(&item.media_id);
                    desired.insert(fname.clone());
                    let dest = upload_dir.join(&fname);
                    if let Ok(meta) = std::fs::metadata(&dest) {
                        if meta.len() > 0 {
                            continue;
                        }
                    }
                    match download_photo_to_jpg(&dl_client, item, &dest).await {
                        Ok(()) => added += 1,
                        Err(e) => {
                            warn!("Google Photos download failed for {}: {e}", item.media_id);
                            dl_errors.push(e);
                        }
                    }
                }

                let mut removed = 0usize;
                if cfg.prune_removed && !desired.is_empty() {
                    if let Ok(entries) = std::fs::read_dir(&upload_dir) {
                        for entry in entries.flatten() {
                            let name = entry.file_name().to_string_lossy().into_owned();
                            if name.starts_with(MANAGED_PREFIX)
                                && name.ends_with(MANAGED_SUFFIX)
                                && !desired.contains(&name)
                            {
                                if std::fs::remove_file(entry.path()).is_ok() {
                                    removed += 1;
                                }
                            }
                        }
                    }
                }

                if added > 0 || removed > 0 {
                    info!(
                        "Google Photos sync ({}): +{added} added, -{removed} removed ({} total)",
                        album.title.as_deref().unwrap_or("album"),
                        photos.len()
                    );
                    self.wake_watcher.notify_one();
                }

                let err_msg = if dl_errors.is_empty() {
                    None
                } else {
                    Some(format!(
                        "{} photo(s) failed to download (first: {})",
                        dl_errors.len(),
                        dl_errors[0]
                    ))
                };

                let mut guard = self.inner.write().await;
                guard.status.syncing = false;
                guard.status.last_sync_at = Some(now_iso.clone());
                guard.status.last_ok_at = Some(now_iso);
                guard.status.last_error = err_msg;
                if album.title.is_some() {
                    guard.status.album_title = album.title;
                }
                guard.status.album_photo_count = photos.len();
                guard.status.skipped_videos = album.skipped_videos;
                guard.status.synced_count = count_managed_files(&upload_dir);
                guard.status.added_last_sync = added;
                guard.status.removed_last_sync = removed;
                self.persist_snapshot(&guard);
                guard.clone()
            }
            Err(e) => {
                warn!("Google Photos sync failed: {e}");
                let mut guard = self.inner.write().await;
                guard.status.syncing = false;
                guard.status.last_sync_at = Some(now_iso);
                guard.status.last_error = Some(e);
                guard.status.synced_count = count_managed_files(&upload_dir);
                self.persist_snapshot(&guard);
                guard.clone()
            }
        }
    }

    pub fn spawn_background_loop(self: Arc<Self>) {
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(2)).await;
            loop {
                let (enabled, interval_secs) = {
                    let guard = self.inner.read().await;
                    (
                        guard.config.enabled && !guard.config.album_url.is_empty(),
                        (guard.config.interval_minutes.max(1)) * 60,
                    )
                };

                if enabled {
                    let _ = self.sync_once().await;
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_secs(interval_secs)) => {}
                        _ = self.wake_sync.notified() => {}
                    }
                } else {
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_secs(30)) => {}
                        _ = self.wake_sync.notified() => {}
                    }
                }
            }
        });
    }
}

fn count_managed_files(upload_dir: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(upload_dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.starts_with(MANAGED_PREFIX) && name.ends_with(MANAGED_SUFFIX)
        })
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_validation() {
        assert_eq!(normalize_album_url("").unwrap(), "");
        assert_eq!(
            normalize_album_url("https://photos.app.goo.gl/ExampleAlbumToken123").unwrap(),
            "https://photos.app.goo.gl/ExampleAlbumToken123"
        );
        assert!(normalize_album_url("https://photos.google.com/album/private").is_err());
        assert!(normalize_album_url("https://example.com/foo").is_err());
    }

    #[test]
    fn parse_callback_skips_videos_and_extracts_photos() {
        let html = r#"<!doctype html><html><head>
          <meta property="og:title" content="Family Frame - Google Photos">
        </head><body><script>
          AF_initDataCallback({key: 'ds:1', hash: '1', data:[null,[
            ["AF1QipPhotoOne1234",["https://lh3.googleusercontent.com/pw/AP1GczAlphaToken123456",3064,4080],1700000,null,{}],
            ["AF1QipVideoOne1234",["https://lh3.googleusercontent.com/pw/AP1GczVideoToken123456",1920,1080],1700001,null,{"76647426":[5000]}]
          ],"",["AlbumId","Family Frame"]], sideChannel: {}});
        </script></body></html>"#;
        let parsed = parse_shared_album_html(html);
        assert_eq!(parsed.title.as_deref(), Some("Family Frame"));
        assert_eq!(parsed.items.len(), 1);
        assert_eq!(parsed.skipped_videos, 1);
        assert_eq!(parsed.items[0].media_id, "AF1QipPhotoOne1234");
    }
}
