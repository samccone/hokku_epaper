//! Image library manager, low-RAM serial render worker, thumbnail/preview cache,
//! and fair serve scheduler compatible with Hokku ESP32 firmware.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use chrono::{Duration as ChronoDuration, Local};
use image::imageops::FilterType;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::{Notify, RwLock};
use tracing::{info, warn};

use crate::config::{
    battery_mv_to_percent, calculate_sleep_seconds, hex_short, AppConfig, Orientation,
    SchedulerState, ScreenConfig, ScreenRecord,
};
use crate::dither::{load_source_image, render_palette_indices};
use crate::panel::{indices_to_panel_bytes, indices_to_preview_image, panel_bytes_to_indices};

const IMAGE_EXTS: &[&str] = &["jpg", "jpeg", "png", "webp", "bmp", "gif", "tiff", "tif"];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ConvertStatus {
    Pending,
    Ok,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageRecord {
    pub name: String,
    pub sha: String,
    pub size_bytes: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub native_orientation: Option<Orientation>,
    pub is_bw: Option<bool>,
    pub status: ConvertStatus,
    pub error: Option<String>,
    pub render_seconds: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ConversionProgress {
    pub converting: bool,
    pub current_name: Option<String>,
    pub done: usize,
    pub total: usize,
}

pub struct LibraryManager {
    config_path: PathBuf,
    scheduler_path: PathBuf,
    pub config: RwLock<AppConfig>,
    pub records: RwLock<BTreeMap<String, ImageRecord>>,
    pub scheduler: RwLock<SchedulerState>,
    pub progress: RwLock<ConversionProgress>,
    pub wake_watcher: Arc<Notify>,
}

impl LibraryManager {
    pub fn new(config_path: PathBuf, cfg: AppConfig) -> Arc<Self> {
        let scheduler_path = config_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("scheduler.json");
        let scheduler = std::fs::read_to_string(&scheduler_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let _ = std::fs::create_dir_all(&cfg.upload_dir);
        let _ = std::fs::create_dir_all(&cfg.cache_dir);

        Arc::new(Self {
            config_path,
            scheduler_path,
            config: RwLock::new(cfg),
            records: RwLock::new(BTreeMap::new()),
            scheduler: RwLock::new(scheduler),
            progress: RwLock::new(ConversionProgress::default()),
            wake_watcher: Arc::new(Notify::new()),
        })
    }

    pub async fn persist_config(&self, new_cfg: AppConfig) -> Result<(), String> {
        std::fs::create_dir_all(&new_cfg.upload_dir)
            .map_err(|e| format!("cannot create upload_dir: {e}"))?;
        std::fs::create_dir_all(&new_cfg.cache_dir)
            .map_err(|e| format!("cannot create cache_dir: {e}"))?;
        new_cfg.save(&self.config_path)?;
        *self.config.write().await = new_cfg;
        self.wake_watcher.notify_one();
        Ok(())
    }

    fn persist_scheduler(&self, sched: &SchedulerState) {
        if let Some(parent) = self.scheduler_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(sched) {
            let tmp = self.scheduler_path.with_extension("json.tmp");
            if std::fs::write(&tmp, format!("{json}\n")).is_ok() {
                let _ = std::fs::rename(&tmp, &self.scheduler_path);
            }
        }
    }

    pub fn panel_cache_path(cache_dir: &Path, sha: &str, slug: &str, orient: Orientation) -> PathBuf {
        cache_dir.join(format!("{sha}_{slug}_{}.bin", orient.as_str()))
    }

    pub fn thumb_cache_path(cache_dir: &Path, sha: &str) -> PathBuf {
        cache_dir.join(format!("{sha}_thumb.jpg"))
    }

    pub fn preview_cache_path(cache_dir: &Path, sha: &str, slug: &str, orient: Orientation) -> PathBuf {
        cache_dir.join(format!("{sha}_{slug}_{}_preview.png", orient.as_str()))
    }

    /// Which orientations are actively needed by connected screens (always at least Portrait & Landscape if none connected, or active screen orientations).
    async fn needed_orientations(&self) -> Vec<Orientation> {
        let sched = self.scheduler.read().await;
        if sched.screens.is_empty() {
            return vec![Orientation::Portrait];
        }
        let mut set = HashSet::new();
        for s in sched.screens.values() {
            set.insert(s.config.orientation);
        }
        let mut out: Vec<Orientation> = set.into_iter().collect();
        out.sort_by_key(|o| o.as_str());
        out
    }

    /// Reconcile `upload_dir` with in-memory records and render any missing panel binaries one at a time
    /// so peak RAM stays minimal on Raspberry Pi.
    pub async fn sync_once(&self) {
        let cfg = self.config.read().await.clone();
        let slug = cfg.render_slug();
        let needed_orients = self.needed_orientations().await;

        // Scan upload_dir on blocking pool
        let upload_dir = cfg.upload_dir.clone();
        let scanned: Vec<(String, PathBuf, u64, String)> = tokio::task::spawn_blocking(move || {
            let Ok(entries) = std::fs::read_dir(&upload_dir) else {
                return Vec::new();
            };
            let mut files = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') {
                    continue;
                }
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .unwrap_or_default();
                if !IMAGE_EXTS.contains(&ext.as_str()) {
                    continue;
                }
                let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
                if size_bytes == 0 {
                    continue;
                }
                let Ok(bytes) = std::fs::read(&path) else {
                    continue;
                };
                let sha = hex_short(&Sha256::digest(&bytes), 16);
                files.push((name, path, size_bytes, sha));
            }
            files.sort_by(|a, b| a.0.cmp(&b.0));
            files
        })
        .await
        .unwrap_or_default();

        let present: HashSet<String> = scanned.iter().map(|(n, _, _, _)| n.clone()).collect();
        let mut pending: Vec<(String, PathBuf, String)> = Vec::new();

        {
            let mut recs = self.records.write().await;
            recs.retain(|name, _| present.contains(name));

            for (name, path, size_bytes, sha) in scanned {
                let all_cached = needed_orients.iter().all(|&o| {
                    Self::panel_cache_path(&cfg.cache_dir, &sha, &slug, o).exists()
                }) && Self::thumb_cache_path(&cfg.cache_dir, &sha).exists();

                let existing = recs.get(&name).cloned();
                let same_sha = existing.as_ref().map(|r| r.sha == sha).unwrap_or(false);

                if same_sha && all_cached {
                    if let Some(rec) = recs.get_mut(&name) {
                        if rec.status != ConvertStatus::Ok {
                            rec.status = ConvertStatus::Ok;
                            rec.error = None;
                        }
                    }
                    continue;
                }

                // Skip retrying previously failed identical file unless cache cleared
                if same_sha
                    && existing
                        .as_ref()
                        .map(|r| r.status == ConvertStatus::Failed)
                        .unwrap_or(false)
                {
                    continue;
                }

                let mut rec = existing.unwrap_or(ImageRecord {
                    name: name.clone(),
                    sha: sha.clone(),
                    size_bytes,
                    width: None,
                    height: None,
                    native_orientation: None,
                    is_bw: None,
                    status: ConvertStatus::Pending,
                    error: None,
                    render_seconds: None,
                });
                rec.sha = sha.clone();
                rec.size_bytes = size_bytes;
                if all_cached {
                    // Populate metadata quickly if cache already exists on boot
                    rec.status = ConvertStatus::Ok;
                    recs.insert(name.clone(), rec);
                    continue;
                }
                rec.status = ConvertStatus::Pending;
                rec.error = None;
                recs.insert(name.clone(), rec);
                pending.push((name, path, sha));
            }
        }

        if pending.is_empty() {
            return;
        }

        let total = pending.len();
        *self.progress.write().await = ConversionProgress {
            converting: true,
            current_name: None,
            done: 0,
            total,
        };

        for (idx_i, (name, path, sha)) in pending.into_iter().enumerate() {
            {
                let mut prog = self.progress.write().await;
                prog.current_name = Some(name.clone());
                prog.done = idx_i;
            }

            let cfg_clone = cfg.clone();
            let slug_clone = slug.clone();
            let orients_clone = needed_orients.clone();
            let sha_clone = sha.clone();
            let name_clone = name.clone();

            let res = tokio::task::spawn_blocking(move || -> Result<(u32, u32, bool, f32), String> {
                let t0 = Instant::now();
                let decoded = load_source_image(&path)?;

                // Generate 400px thumbnail JPEG if missing
                let thumb_path = Self::thumb_cache_path(&cfg_clone.cache_dir, &sha_clone);
                if !thumb_path.exists() {
                    let scale = 400.0 / decoded.rgb.width().max(decoded.rgb.height()).max(1) as f64;
                    let tw = ((decoded.rgb.width() as f64 * scale).round() as u32).max(1);
                    let th = ((decoded.rgb.height() as f64 * scale).round() as u32).max(1);
                    let thumb = image::imageops::resize(&decoded.rgb, tw, th, FilterType::Triangle);
                    let tmp = thumb_path.with_extension("jpg.tmp");
                    thumb
                        .save_with_format(&tmp, image::ImageFormat::Jpeg)
                        .map_err(|e| format!("thumb save failed: {e}"))?;
                    let _ = std::fs::rename(&tmp, &thumb_path);
                }

                for orient in orients_clone {
                    let bin_path =
                        Self::panel_cache_path(&cfg_clone.cache_dir, &sha_clone, &slug_clone, orient);
                    if bin_path.exists() {
                        continue;
                    }
                    let indices =
                        render_palette_indices(&decoded.rgb, decoded.is_bw, orient, &cfg_clone);
                    let panel_bytes = indices_to_panel_bytes(&indices)?;
                    let tmp = bin_path.with_extension("bin.tmp");
                    std::fs::write(&tmp, &panel_bytes)
                        .map_err(|e| format!("failed to write panel bin: {e}"))?;
                    std::fs::rename(&tmp, &bin_path)
                        .map_err(|e| format!("failed to commit panel bin: {e}"))?;

                    // Save browser preview PNG alongside panel binary (scaled to <=800px long side)
                    let prev_img = indices_to_preview_image(&indices, orient);
                    let pscale = 800.0 / prev_img.width().max(prev_img.height()) as f64;
                    let pw = (prev_img.width() as f64 * pscale).round() as u32;
                    let ph = (prev_img.height() as f64 * pscale).round() as u32;
                    let prev_small = image::imageops::resize(&prev_img, pw, ph, FilterType::Triangle);
                    let prev_path = Self::preview_cache_path(
                        &cfg_clone.cache_dir,
                        &sha_clone,
                        &slug_clone,
                        orient,
                    );
                    let ptmp = prev_path.with_extension("png.tmp");
                    if prev_small
                        .save_with_format(&ptmp, image::ImageFormat::Png)
                        .is_ok()
                    {
                        let _ = std::fs::rename(&ptmp, &prev_path);
                    }
                }

                let secs = t0.elapsed().as_secs_f32();
                info!("Rendered {name_clone} ({}x{}, bw={}) in {secs:.2}s", decoded.orig_w, decoded.orig_h, decoded.is_bw);
                Ok((decoded.orig_w, decoded.orig_h, decoded.is_bw, secs))
            })
            .await;

            let mut recs = self.records.write().await;
            if let Some(rec) = recs.get_mut(&name) {
                match res {
                    Ok(Ok((w, h, is_bw, secs))) => {
                        rec.width = Some(w);
                        rec.height = Some(h);
                        rec.native_orientation = Some(if h >= w {
                            Orientation::Portrait
                        } else {
                            Orientation::Landscape
                        });
                        rec.is_bw = Some(is_bw);
                        rec.status = ConvertStatus::Ok;
                        rec.error = None;
                        rec.render_seconds = Some(secs);
                    }
                    Ok(Err(e)) => {
                        warn!("Failed rendering {name}: {e}");
                        rec.status = ConvertStatus::Failed;
                        rec.error = Some(e);
                    }
                    Err(e) => {
                        warn!("Render task panicked for {name}: {e}");
                        rec.status = ConvertStatus::Failed;
                        rec.error = Some(e.to_string());
                    }
                }
            }
        }

        *self.progress.write().await = ConversionProgress {
            converting: false,
            current_name: None,
            done: 0,
            total: 0,
        };
    }

    pub fn spawn_watcher_loop(self: Arc<Self>) {
        tokio::spawn(async move {
            loop {
                self.sync_once().await;
                let poll_secs = self.config.read().await.poll_interval_seconds.max(2);
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(poll_secs)) => {}
                    _ = self.wake_watcher.notified() => {}
                }
            }
        });
    }

    /// Clear all cached panel binaries and previews (keeps source images) and trigger re-render.
    pub async fn clear_cache(&self) -> usize {
        let cache_dir = self.config.read().await.cache_dir.clone();
        let mut removed = 0usize;
        if let Ok(entries) = std::fs::read_dir(&cache_dir) {
            for e in entries.flatten() {
                if e.path().is_file() && std::fs::remove_file(e.path()).is_ok() {
                    removed += 1;
                }
            }
        }
        {
            let mut recs = self.records.write().await;
            for r in recs.values_mut() {
                r.status = ConvertStatus::Pending;
                r.error = None;
            }
        }
        self.wake_watcher.notify_one();
        removed
    }

    pub async fn set_show_next(&self, name: &str) -> Result<(), String> {
        let recs = self.records.read().await;
        let rec = recs
            .get(name)
            .ok_or_else(|| format!("image '{name}' not found"))?;
        if rec.status != ConvertStatus::Ok {
            return Err(format!("image '{name}' is not ready yet"));
        }
        drop(recs);
        let mut sched = self.scheduler.write().await;
        sched.next_override = Some(name.to_string());
        self.persist_scheduler(&sched);
        Ok(())
    }

    pub async fn delete_image(&self, name: &str) -> Result<(), String> {
        if name.contains('/') || name.contains('\\') || name.contains("..") {
            return Err("invalid filename".into());
        }
        let upload_dir = self.config.read().await.upload_dir.clone();
        let path = upload_dir.join(name);
        if path.exists() {
            std::fs::remove_file(&path).map_err(|e| format!("failed to delete {name}: {e}"))?;
        }
        self.records.write().await.remove(name);
        self.wake_watcher.notify_one();
        Ok(())
    }

    pub async fn update_screen_config(
        &self,
        screen_name: &str,
        orientation: Option<Orientation>,
        filter_by_orientation: Option<bool>,
    ) -> Result<ScreenConfig, String> {
        let mut sched = self.scheduler.write().await;
        let entry = sched
            .screens
            .entry(screen_name.to_string())
            .or_insert_with(|| ScreenRecord {
                name: screen_name.to_string(),
                screen_model: "huessen_epf1301".into(),
                ..Default::default()
            });
        if let Some(o) = orientation {
            entry.config.orientation = o;
        }
        if let Some(f) = filter_by_orientation {
            entry.config.filter_by_orientation = f;
        }
        let out = entry.config.clone();
        self.persist_scheduler(&sched);
        drop(sched);
        self.wake_watcher.notify_one();
        Ok(out)
    }

    pub async fn remove_screen(&self, screen_name: &str) {
        let mut sched = self.scheduler.write().await;
        sched.screens.remove(screen_name);
        self.persist_scheduler(&sched);
    }

    /// Serve the next panel binary for an ESP32 screen poll (`GET/POST /hokku/screen/`).
    #[allow(clippy::too_many_arguments)]
    pub async fn handle_screen_request(
        &self,
        raw_name: &str,
        ip: String,
        mac: Option<String>,
        model: String,
        battery_mv: Option<u32>,
        fw_version: Option<String>,
        fw_build: Option<String>,
        cal_ppm: Option<i32>,
        log_body: Option<String>,
    ) -> ScreenServeResponse {
        let cfg = self.config.read().await.clone();
        let slug = cfg.render_slug();
        let now = Local::now();
        let now_iso = now.format("%Y-%m-%dT%H:%M:%S").to_string();
        let now_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        // Resolve canonical screen name (prefer MAC match if already known)
        let screen_name = {
            let sched = self.scheduler.read().await;
            if let Some(ref m) = mac {
                sched
                    .screens
                    .values()
                    .find(|s| s.mac.as_deref() == Some(m.as_str()))
                    .map(|s| s.name.clone())
                    .unwrap_or_else(|| raw_name.to_string())
            } else {
                raw_name.to_string()
            }
        };

        let screen_cfg = {
            let sched = self.scheduler.read().await;
            sched
                .screens
                .get(&screen_name)
                .map(|s| s.config.clone())
                .unwrap_or_default()
        };

        // Pick eligible image (respecting next_override, orientation filter, fair least-shown rotation)
        let chosen: Option<(String, PathBuf)> = {
            let recs = self.records.read().await;
            let sched = self.scheduler.read().await;

            let eligible: Vec<&ImageRecord> = recs
                .values()
                .filter(|r| {
                    if r.status != ConvertStatus::Ok {
                        return false;
                    }
                    if screen_cfg.filter_by_orientation {
                        if let Some(nat) = r.native_orientation {
                            if nat != screen_cfg.orientation {
                                return false;
                            }
                        }
                    }
                    Self::panel_cache_path(&cfg.cache_dir, &r.sha, &slug, screen_cfg.orientation)
                        .exists()
                })
                .collect();

            if eligible.is_empty() {
                None
            } else if let Some(ref ov) = sched.next_override {
                if let Some(r) = eligible.iter().find(|r| &r.name == ov) {
                    Some((
                        r.name.clone(),
                        Self::panel_cache_path(
                            &cfg.cache_dir,
                            &r.sha,
                            &slug,
                            screen_cfg.orientation,
                        ),
                    ))
                } else {
                    pick_fair(&eligible, &sched, &cfg.cache_dir, &slug, screen_cfg.orientation)
                }
            } else {
                pick_fair(&eligible, &sched, &cfg.cache_dir, &slug, screen_cfg.orientation)
            }
        };

        let normal_sleep = calculate_sleep_seconds(&cfg);
        let busy_sleep = normal_sleep.min(300);

        let (status_code, body_bytes, text_msg, served_name, sleep_secs) = match chosen {
            Some((name, bin_path)) => match std::fs::read(&bin_path) {
                Ok(bytes) => (200u16, Some(bytes), None, Some(name), normal_sleep),
                Err(_) => (
                    503,
                    None,
                    Some("Cached binary missing, try again shortly".into()),
                    None,
                    busy_sleep,
                ),
            },
            None => {
                let converting = self.progress.read().await.converting;
                if converting {
                    (
                        503,
                        None,
                        Some("Converting images, try again shortly".into()),
                        None,
                        busy_sleep,
                    )
                } else {
                    (
                        404,
                        None,
                        Some("No images ready yet".into()),
                        None,
                        busy_sleep,
                    )
                }
            }
        };

        // Record telemetry + serve stats + RTC drift mean
        let (cal_mean_ppm, cal_samples) = {
            let mut sched = self.scheduler.write().await;
            if let Some(ref sname) = served_name {
                if sched.next_override.as_deref() == Some(sname.as_str()) {
                    sched.next_override = None;
                }
                sched.last_served = Some(sname.clone());
                let stat = sched.serve_stats.entry(sname.clone()).or_default();
                stat.show_count += 1;
                stat.last_served_epoch = now_epoch;
                stat.last_served_iso = Some(now_iso.clone());
            }

            let rec = sched
                .screens
                .entry(screen_name.clone())
                .or_insert_with(|| ScreenRecord {
                    name: screen_name.clone(),
                    screen_model: model.clone(),
                    ..Default::default()
                });
            rec.ip = ip;
            if mac.is_some() {
                rec.mac = mac;
            }
            rec.screen_model = model;
            if fw_version.is_some() {
                rec.firmware_version = fw_version;
            }
            if fw_build.is_some() {
                rec.firmware_build = fw_build;
            }
            if let Some(mv) = battery_mv {
                rec.battery_mv = Some(mv);
                rec.battery_percent = Some(battery_mv_to_percent(mv));
            }
            if let Some(ppm) = cal_ppm {
                rec.cal_ppm = Some(ppm);
                let n = rec.cal_samples as f64;
                let prev = rec.cal_mean_ppm.unwrap_or(0.0);
                rec.cal_mean_ppm = Some((prev * n + ppm as f64) / (n + 1.0));
                rec.cal_samples += 1;
            }
            if let Some(log) = log_body {
                rec.last_log = Some(log);
            }
            rec.request_count += 1;
            rec.last_seen = Some(now_iso);
            rec.last_sleep_seconds = Some(sleep_secs);
            let next_dt = now + ChronoDuration::seconds(sleep_secs as i64);
            rec.next_update_at = Some(next_dt.format("%Y-%m-%dT%H:%M:%S").to_string());
            if served_name.is_some() {
                rec.last_served = served_name.clone();
            }

            let mean = rec.cal_mean_ppm.unwrap_or(0.0).round() as i32;
            let samples = rec.cal_samples;
            self.persist_scheduler(&sched);
            (mean, samples)
        };

        // Ensure orientation rendering kicks off if a new screen arrived with a different orientation
        if body_bytes.is_none() {
            self.wake_watcher.notify_one();
        }

        ScreenServeResponse {
            status_code,
            binary: body_bytes,
            message: text_msg,
            screen_name,
            sleep_seconds: sleep_secs,
            server_time_epoch: now_epoch,
            cal_mean_ppm,
            cal_samples,
        }
    }

    pub async fn get_preview_png(&self, name: &str, orient_override: Option<Orientation>) -> Option<Vec<u8>> {
        let cfg = self.config.read().await.clone();
        let slug = cfg.render_slug();
        let rec = self.records.read().await.get(name)?.clone();
        let orient = orient_override.unwrap_or_else(|| {
            rec.native_orientation.unwrap_or(Orientation::Portrait)
        });
        let prev_path = Self::preview_cache_path(&cfg.cache_dir, &rec.sha, &slug, orient);
        if let Ok(bytes) = std::fs::read(&prev_path) {
            return Some(bytes);
        }
        // Fallback: decode panel binary on demand if preview PNG wasn't cached yet
        let bin_path = Self::panel_cache_path(&cfg.cache_dir, &rec.sha, &slug, orient);
        let raw = std::fs::read(&bin_path).ok()?;
        let indices = panel_bytes_to_indices(&raw).ok()?;
        let img = indices_to_preview_image(&indices, orient);
        let mut cursor = std::io::Cursor::new(Vec::new());
        img.write_to(&mut cursor, image::ImageFormat::Png).ok()?;
        Some(cursor.into_inner())
    }

    pub async fn get_thumb_jpg(&self, name: &str) -> Option<Vec<u8>> {
        let cfg = self.config.read().await.clone();
        let rec = self.records.read().await.get(name)?.clone();
        let path = Self::thumb_cache_path(&cfg.cache_dir, &rec.sha);
        std::fs::read(&path).ok()
    }
}

fn pick_fair(
    eligible: &[&ImageRecord],
    sched: &SchedulerState,
    cache_dir: &Path,
    slug: &str,
    orient: Orientation,
) -> Option<(String, PathBuf)> {
    // Prefer least shown, tie-break by oldest last_served_epoch, avoiding immediate repeat if >1 image
    let mut ranked: Vec<(&ImageRecord, u64, u64, bool)> = eligible
        .iter()
        .map(|r| {
            let stat = sched.serve_stats.get(&r.name);
            let count = stat.map(|s| s.show_count).unwrap_or(0);
            let last = stat.map(|s| s.last_served_epoch).unwrap_or(0);
            let is_repeat = eligible.len() > 1 && sched.last_served.as_deref() == Some(r.name.as_str());
            (*r, count, last, is_repeat)
        })
        .collect();

    ranked.sort_by(|a, b| {
        a.3.cmp(&b.3)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.name.cmp(&b.0.name))
    });

    let winner = ranked.first()?.0;
    Some((
        winner.name.clone(),
        LibraryManager::panel_cache_path(cache_dir, &winner.sha, slug, orient),
    ))
}

pub struct ScreenServeResponse {
    pub status_code: u16,
    pub binary: Option<Vec<u8>>,
    pub message: Option<String>,
    pub screen_name: String,
    pub sleep_seconds: u64,
    pub server_time_epoch: u64,
    pub cal_mean_ppm: i32,
    pub cal_samples: u32,
}

pub fn build_screen_status_map(sched: &SchedulerState) -> HashMap<String, ScreenRecord> {
    sched.screens.clone()
}
