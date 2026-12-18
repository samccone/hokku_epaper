//! Axum HTTP router: Hokku ESP32 `/hokku/screen/` protocol + Web UI + REST API.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{ConnectInfo, DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::routing::{delete, get, patch, post, put};
use axum::{Json, Router};
use chrono::Local;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::config::{AppConfig, DitherAlgorithm, Orientation};
use crate::gphotos::{GooglePhotosSync, GooglePhotosUpdate};
use crate::manager::{build_screen_status_map, ConvertStatus, LibraryManager};

const UI_HTML: &str = include_str!("ui.html");
const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;

#[derive(Clone)]
pub struct WebState {
    pub library: Arc<LibraryManager>,
    pub gphotos: Arc<GooglePhotosSync>,
}

pub fn build_router(state: WebState) -> Router {
    Router::new()
        .route("/", get(|| async { Redirect::temporary("/hokku/ui") }))
        .route("/hokku/ui", get(|| async { Html(UI_HTML) }))
        // ESP32 firmware protocol (both with and without trailing slash)
        .route("/hokku/screen/", get(serve_screen).post(serve_screen))
        .route("/hokku/screen", get(serve_screen).post(serve_screen))
        // Lightweight A/B OTA endpoints (active when data/ota/{version.txt,app.bin,nvs.bin} exist)
        .route("/hokku/firmware.bin", get(serve_firmware_bin))
        .route("/hokku/firmware-config", get(serve_firmware_config))
        // Status & Images
        .route("/hokku/api/status", get(api_status))
        .route(
            "/hokku/api/upload",
            post(api_upload).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route("/hokku/api/images/{name}", delete(api_delete_image))
        .route("/hokku/api/show_next/{name}", post(api_show_next))
        .route("/hokku/api/thumb/{name}", get(api_thumb))
        .route("/hokku/api/preview/{name}", get(api_preview))
        // Screens
        .route("/hokku/api/screens/{name}/config", patch(api_screen_config))
        .route("/hokku/api/screens/{name}", delete(api_screen_delete))
        // Google Photos
        .route("/hokku/api/gphotos", get(api_gphotos_get))
        .route("/hokku/api/gphotos", put(api_gphotos_put))
        .route("/hokku/api/gphotos/sync", post(api_gphotos_sync))
        // Config & cache
        .route("/hokku/api/config", get(api_config_get))
        .route("/hokku/api/config", put(api_config_put))
        .route("/hokku/api/clear_cache", post(api_clear_cache))
        .with_state(state)
}

fn header_str(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

async fn serve_screen(
    State(state): State<WebState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let raw_name = header_str(&headers, "X-Screen-Name").unwrap_or_else(|| "unnamed".into());
    let model = header_str(&headers, "X-Screen-Model").unwrap_or_else(|| "huessen_epf1301".into());
    let mac = header_str(&headers, "X-Screen-Mac").map(|m| m.to_ascii_lowercase());
    let fw_version = header_str(&headers, "X-Firmware-Version");
    let fw_build = header_str(&headers, "X-Firmware-Build");
    let battery_mv = header_str(&headers, "X-Battery-mV").and_then(|s| s.parse::<u32>().ok());
    let frame_state_json = header_str(&headers, "X-Frame-State")
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
    let cal_ppm = frame_state_json
        .as_ref()
        .and_then(|v| v.get("cal_ppm")?.as_i64())
        .map(|n| n as i32);
    let ota_capable = frame_state_json
        .as_ref()
        .and_then(|v| v.get("ota")?.as_i64())
        .map(|n| n != 0)
        .unwrap_or(false);
    let fw_version_for_ota = fw_version.clone();
    let log_body = if body.is_empty() {
        None
    } else {
        Some(String::from_utf8_lossy(&body).into_owned())
    };

    let res = state
        .library
        .handle_screen_request(
            &raw_name,
            addr.ip().to_string(),
            mac,
            model,
            battery_mv,
            fw_version,
            fw_build,
            cal_ppm,
            log_body,
        )
        .await;

    let status = StatusCode::from_u16(res.status_code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut response = if let Some(bin) = res.binary {
        let mut r = (status, bin).into_response();
        r.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/octet-stream"),
        );
        r.headers_mut().insert(
            header::CONTENT_DISPOSITION,
            HeaderValue::from_static("attachment; filename=hokku.bin"),
        );
        r
    } else {
        (status, res.message.unwrap_or_default()).into_response()
    };

    let h = response.headers_mut();
    if let Ok(v) = HeaderValue::from_str(&res.sleep_seconds.to_string()) {
        h.insert("X-Sleep-Seconds", v);
    }
    if let Ok(v) = HeaderValue::from_str(&res.server_time_epoch.to_string()) {
        h.insert("X-Server-Time-Epoch", v);
    }
    if let Ok(v) = HeaderValue::from_str(&res.cal_mean_ppm.to_string()) {
        h.insert("X-Sleep-Cal-PPM", v);
    }
    if let Ok(v) = HeaderValue::from_str(&res.cal_samples.to_string()) {
        h.insert("X-Sleep-Cal-N", v);
    }
    if let Ok(v) = HeaderValue::from_str(&res.screen_name) {
        h.insert("X-Screen-Name", v);
    }

    // Signal OTA upgrade when data/ota/{version.txt,app.bin,nvs.bin} exist and device is on an older version
    if ota_capable {
        if let Some(target_ver) = pending_ota_version(&state).await {
            if fw_version_for_ota.as_deref() != Some(target_ver.as_str()) {
                if let Ok(v) = HeaderValue::from_str(&target_ver) {
                    tracing::info!(
                        "Signalling OTA update to {} ({} -> {})",
                        res.screen_name,
                        fw_version_for_ota.as_deref().unwrap_or("?"),
                        target_ver
                    );
                    h.insert("X-Firmware-Update", v);
                }
            }
        }
    }

    response
}

async fn ota_dir(state: &WebState) -> std::path::PathBuf {
    let upload_dir = state.library.config.read().await.upload_dir.clone();
    upload_dir
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("ota")
}

async fn pending_ota_version(state: &WebState) -> Option<String> {
    let dir = ota_dir(state).await;
    if !dir.join("app.bin").is_file() || !dir.join("nvs.bin").is_file() {
        return None;
    }
    let ver = std::fs::read_to_string(dir.join("version.txt")).ok()?;
    let ver = ver.trim().to_string();
    if ver.is_empty() { None } else { Some(ver) }
}

async fn serve_firmware_bin(State(state): State<WebState>) -> Response {
    let path = ota_dir(&state).await.join("app.bin");
    match std::fs::read(&path) {
        Ok(bytes) => {
            let mut r = (StatusCode::OK, bytes).into_response();
            r.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            r.headers_mut().insert(
                header::CONTENT_DISPOSITION,
                HeaderValue::from_static("attachment; filename=hokku-app.bin"),
            );
            r
        }
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn serve_firmware_config(State(state): State<WebState>) -> Response {
    let path = ota_dir(&state).await.join("nvs.bin");
    match std::fs::read(&path) {
        Ok(bytes) => {
            let mut r = (StatusCode::OK, bytes).into_response();
            r.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            r.headers_mut().insert(
                header::CONTENT_DISPOSITION,
                HeaderValue::from_static("attachment; filename=hokku-nvs.bin"),
            );
            r
        }
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn api_status(State(state): State<WebState>) -> Json<Value> {
    let recs: Vec<_> = state.library.records.read().await.values().cloned().collect();
    let ready = recs.iter().filter(|r| r.status == ConvertStatus::Ok).count();
    let prog = state.library.progress.read().await.clone();
    let sched = state.library.scheduler.read().await.clone();
    let cfg = state.library.config.read().await.clone();
    let gphotos = state.gphotos.snapshot().await;

    Json(json!({
        "engine": "hokku-rs",
        "server_time": Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
        "upload_size": recs.len(),
        "pool_size": ready,
        "images": recs,
        "converting": if prog.converting { 1 } else { 0 },
        "converting_name": prog.current_name,
        "converting_done": prog.done,
        "converting_total": prog.total,
        "last_served": sched.last_served,
        "next_override": sched.next_override,
        "serve_stats": sched.serve_stats,
        "screens": build_screen_status_map(&sched),
        "pipeline_slug": cfg.render_slug(),
        "gphotos": gphotos,
    }))
}

fn sanitize_filename(raw: &str) -> String {
    let base = std::path::Path::new(raw)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("upload.jpg");
    let cleaned: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_start_matches('.');
    if trimmed.is_empty() {
        "upload.jpg".into()
    } else {
        trimmed.to_string()
    }
}

async fn api_upload(
    State(state): State<WebState>,
    mut multipart: Multipart,
) -> (StatusCode, Json<Value>) {
    let upload_dir = state.library.config.read().await.upload_dir.clone();
    let _ = std::fs::create_dir_all(&upload_dir);
    let mut uploaded = Vec::new();

    while let Ok(Some(field)) = multipart.next_field().await {
        let Some(fname) = field.file_name().map(sanitize_filename) else {
            continue;
        };
        let Ok(bytes) = field.bytes().await else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "failed reading uploaded file"})),
            );
        };
        if bytes.is_empty() || bytes.len() > MAX_UPLOAD_BYTES {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": format!("{fname}: invalid file size")})),
            );
        }
        if image::guess_format(&bytes).is_err() {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": format!("{fname}: unsupported image format")})),
            );
        }
        let dest = upload_dir.join(&fname);
        let tmp = upload_dir.join(format!(".{fname}.tmp"));
        if let Err(e) = std::fs::write(&tmp, &bytes).and_then(|_| std::fs::rename(&tmp, &dest)) {
            let _ = std::fs::remove_file(&tmp);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": format!("failed saving {fname}: {e}")})),
            );
        }
        uploaded.push(fname);
    }

    if uploaded.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "no image files uploaded"})),
        );
    }
    state.library.wake_watcher.notify_one();
    (StatusCode::OK, Json(json!({"ok": true, "uploaded": uploaded})))
}

async fn api_delete_image(
    State(state): State<WebState>,
    Path(name): Path<String>,
) -> (StatusCode, Json<Value>) {
    match state.library.delete_image(&name).await {
        Ok(()) => (StatusCode::OK, Json(json!({"ok": true}))),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))),
    }
}

async fn api_show_next(
    State(state): State<WebState>,
    Path(name): Path<String>,
) -> (StatusCode, Json<Value>) {
    match state.library.set_show_next(&name).await {
        Ok(()) => (StatusCode::OK, Json(json!({"ok": true, "next_image": name}))),
        Err(e) => (StatusCode::CONFLICT, Json(json!({"error": e}))),
    }
}

async fn api_thumb(State(state): State<WebState>, Path(name): Path<String>) -> Response {
    match state.library.get_thumb_jpg(&name).await {
        Some(bytes) => {
            let mut resp = (StatusCode::OK, bytes).into_response();
            resp.headers_mut()
                .insert(header::CONTENT_TYPE, HeaderValue::from_static("image/jpeg"));
            resp.headers_mut().insert(
                header::CACHE_CONTROL,
                HeaderValue::from_static("public, max-age=3600"),
            );
            resp
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

#[derive(Deserialize)]
struct PreviewQuery {
    orientation: Option<Orientation>,
}

async fn api_preview(
    State(state): State<WebState>,
    Path(name): Path<String>,
    Query(q): Query<PreviewQuery>,
) -> Response {
    match state.library.get_preview_png(&name, q.orientation).await {
        Some(bytes) => {
            let mut resp = (StatusCode::OK, bytes).into_response();
            resp.headers_mut()
                .insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
            resp
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

#[derive(Deserialize)]
struct ScreenConfigPatch {
    orientation: Option<Orientation>,
    filter_by_orientation: Option<bool>,
}

async fn api_screen_config(
    State(state): State<WebState>,
    Path(name): Path<String>,
    Json(patch): Json<ScreenConfigPatch>,
) -> (StatusCode, Json<Value>) {
    match state
        .library
        .update_screen_config(&name, patch.orientation, patch.filter_by_orientation)
        .await
    {
        Ok(cfg) => (StatusCode::OK, Json(json!({"ok": true, "config": cfg}))),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))),
    }
}

async fn api_screen_delete(
    State(state): State<WebState>,
    Path(name): Path<String>,
) -> Json<Value> {
    state.library.remove_screen(&name).await;
    Json(json!({"ok": true}))
}

async fn api_gphotos_get(State(state): State<WebState>) -> Json<Value> {
    let snap = state.gphotos.snapshot().await;
    Json(json!(snap))
}

async fn api_gphotos_put(
    State(state): State<WebState>,
    Json(upd): Json<GooglePhotosUpdate>,
) -> (StatusCode, Json<Value>) {
    let sync_now = upd.sync_now.unwrap_or(false);
    match state.gphotos.update_config(upd).await {
        Ok(snap) => {
            if sync_now && !snap.config.album_url.is_empty() {
                let _ = state.gphotos.spawn_sync_now();
            }
            (
                StatusCode::OK,
                Json(json!({"ok": true, "config": snap.config, "status": snap.status})),
            )
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))),
    }
}

#[derive(Deserialize)]
struct SyncQuery {
    wait: Option<String>,
}

async fn api_gphotos_sync(
    State(state): State<WebState>,
    Query(q): Query<SyncQuery>,
) -> (StatusCode, Json<Value>) {
    let snap = state.gphotos.snapshot().await;
    if snap.config.album_url.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "No Google Photos shared album URL configured."})),
        );
    }
    let out = if q.wait.as_deref() == Some("1") {
        state.gphotos.sync_once().await
    } else {
        let _ = state.gphotos.spawn_sync_now();
        state.gphotos.snapshot().await
    };
    (
        StatusCode::OK,
        Json(json!({"ok": true, "config": out.config, "status": out.status})),
    )
}

async fn api_config_get(State(state): State<WebState>) -> Json<AppConfig> {
    Json(state.library.config.read().await.clone())
}

#[derive(Deserialize)]
struct ConfigPatch {
    refresh_image_at_time: Option<Vec<String>>,
    debug_fast_refresh: Option<bool>,
    crop_to_fill_threshold: Option<f32>,
    dither_algorithm: Option<DitherAlgorithm>,
    bw_auto_detect: Option<bool>,
    dbs_max_passes: Option<usize>,
}

async fn api_config_put(
    State(state): State<WebState>,
    Json(patch): Json<ConfigPatch>,
) -> (StatusCode, Json<Value>) {
    let mut cfg = state.library.config.read().await.clone();
    if let Some(times) = patch.refresh_image_at_time {
        cfg.refresh_image_at_time = times;
    }
    if let Some(dbg) = patch.debug_fast_refresh {
        cfg.debug_fast_refresh = dbg;
    }
    if let Some(crop) = patch.crop_to_fill_threshold {
        cfg.crop_to_fill_threshold = crop.clamp(0.0, 1.0);
    }
    if let Some(alg) = patch.dither_algorithm {
        cfg.dither_algorithm = alg;
    }
    if let Some(bw) = patch.bw_auto_detect {
        cfg.bw_auto_detect = bw;
    }
    if let Some(passes) = patch.dbs_max_passes {
        cfg.dbs_max_passes = passes.clamp(1, 16);
    }
    match state.library.persist_config(cfg.clone()).await {
        Ok(()) => (StatusCode::OK, Json(json!({"ok": true, "config": cfg}))),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))),
    }
}

async fn api_clear_cache(State(state): State<WebState>) -> Json<Value> {
    let removed = state.library.clear_cache().await;
    Json(json!({"ok": true, "removed": removed}))
}
