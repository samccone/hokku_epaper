//! Persistent configuration, screen settings/telemetry, and sleep scheduling.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use chrono::{Duration, Local, NaiveTime, TimeZone};
use serde::{Deserialize, Serialize};

pub const DEBUG_FAST_REFRESH_SECONDS: u64 = 180;
pub const EARLY_WAKE_GRACE_SECONDS: i64 = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Orientation {
    Landscape,
    Portrait,
}

impl Default for Orientation {
    fn default() -> Self {
        Self::Landscape
    }
}

impl Orientation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Landscape => "landscape",
            Self::Portrait => "portrait",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DitherAlgorithm {
    ColorDbs,
    MbvBlueNoise,
}

impl Default for DitherAlgorithm {
    fn default() -> Self {
        Self::ColorDbs
    }
}

impl DitherAlgorithm {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ColorDbs => "color_dbs",
            Self::MbvBlueNoise => "mbv_blue_noise",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub port: u16,
    pub upload_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub refresh_image_at_time: Vec<String>,
    pub debug_fast_refresh: bool,
    pub crop_to_fill_threshold: f32,
    pub dither_algorithm: DitherAlgorithm,
    pub bw_auto_detect: bool,
    pub prepare_contrast: f32,
    pub prepare_usm_radius: f32,
    pub prepare_usm_amount: f32,
    pub dbs_max_passes: usize,
    pub poll_interval_seconds: u64,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            port: 8088,
            upload_dir: PathBuf::from("data/images"),
            cache_dir: PathBuf::from("data/cache"),
            refresh_image_at_time: vec!["0600".into(), "1200".into(), "1800".into()],
            debug_fast_refresh: false,
            crop_to_fill_threshold: 0.25,
            dither_algorithm: DitherAlgorithm::ColorDbs,
            bw_auto_detect: true,
            prepare_contrast: 1.02,
            prepare_usm_radius: 1.0,
            prepare_usm_amount: 15.0,
            dbs_max_passes: 6,
            poll_interval_seconds: 10,
        }
    }
}

impl AppConfig {
    pub fn load_or_default(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read config {}: {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse config {}: {e}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create config dir: {e}"))?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("failed to serialize config: {e}"))?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, format!("{json}\n"))
            .map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("failed to commit {}: {e}", path.display()))?;
        Ok(())
    }

    /// Cache slug reflecting all settings that change rendered panel bytes.
    pub fn render_slug(&self) -> String {
        use sha2::{Digest, Sha256};
        let key = format!(
            "v2-yn138|{}|bw={}|crop={:.3}|con={:.3}|usmr={:.2}|usma={:.1}|p={}",
            self.dither_algorithm.as_str(),
            self.bw_auto_detect,
            self.crop_to_fill_threshold,
            self.prepare_contrast,
            self.prepare_usm_radius,
            self.prepare_usm_amount,
            self.dbs_max_passes,
        );
        let hash = Sha256::digest(key.as_bytes());
        hex_short(&hash, 12)
    }
}

pub fn hex_short(bytes: &[u8], chars: usize) -> String {
    let mut out = String::with_capacity(chars);
    for b in bytes {
        if out.len() >= chars {
            break;
        }
        out.push_str(&format!("{b:02x}"));
    }
    out.truncate(chars);
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ScreenConfig {
    pub orientation: Orientation,
    pub filter_by_orientation: bool,
}

impl Default for ScreenConfig {
    fn default() -> Self {
        Self {
            orientation: Orientation::Portrait,
            filter_by_orientation: false,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ScreenRecord {
    pub name: String,
    pub mac: Option<String>,
    pub ip: String,
    pub screen_model: String,
    pub firmware_version: Option<String>,
    pub firmware_build: Option<String>,
    pub battery_mv: Option<u32>,
    pub battery_percent: Option<u8>,
    pub request_count: u64,
    pub last_seen: Option<String>,
    pub last_sleep_seconds: Option<u64>,
    pub next_update_at: Option<String>,
    pub last_served: Option<String>,
    pub cal_ppm: Option<i32>,
    pub cal_mean_ppm: Option<f64>,
    pub cal_samples: u32,
    pub last_log: Option<String>,
    pub config: ScreenConfig,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ServeStat {
    pub show_count: u64,
    pub last_served_epoch: u64,
    pub last_served_iso: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SchedulerState {
    pub screens: HashMap<String, ScreenRecord>,
    pub serve_stats: HashMap<String, ServeStat>,
    pub next_override: Option<String>,
    pub last_served: Option<String>,
}

/// Convert Huessen LiPo battery voltage (mV) to approximate percentage.
pub fn battery_mv_to_percent(mv: u32) -> u8 {
    // Standard single-cell LiPo curve: 3300 mV (0%) .. 4200 mV (100%)
    if mv <= 3300 {
        0
    } else if mv >= 4200 {
        100
    } else {
        (((mv - 3300) as f64 / 900.0) * 100.0).round().clamp(0.0, 100.0) as u8
    }
}

/// Seconds until the next configured refresh slot in local time.
pub fn calculate_sleep_seconds(config: &AppConfig) -> u64 {
    if config.debug_fast_refresh {
        return DEBUG_FAST_REFRESH_SECONDS;
    }

    let mut wake_times: Vec<(u32, u32)> = config
        .refresh_image_at_time
        .iter()
        .filter_map(|raw| {
            let digits: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
            if digits.len() != 4 {
                return None;
            }
            let h: u32 = digits[0..2].parse().ok()?;
            let m: u32 = digits[2..4].parse().ok()?;
            if h < 24 && m < 60 {
                Some((h, m))
            } else {
                None
            }
        })
        .collect();

    if wake_times.is_empty() {
        return 21_600; // 6 hours default
    }
    wake_times.sort_unstable();
    wake_times.dedup();

    let now = Local::now();
    let earliest = now + Duration::seconds(EARLY_WAKE_GRACE_SECONDS);

    for day_offset in 0..=2 {
        let base_date = (now + Duration::days(day_offset)).date_naive();
        for &(h, m) in &wake_times {
            let Some(nt) = NaiveTime::from_hms_opt(h, m, 0) else {
                continue;
            };
            let ndt = base_date.and_time(nt);
            let candidate = Local
                .from_local_datetime(&ndt)
                .earliest()
                .or_else(|| Local.from_local_datetime(&ndt).latest());
            if let Some(cand) = candidate {
                if cand > earliest {
                    return (cand - now).num_seconds().max(60) as u64;
                }
            }
        }
    }

    21_600
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_seconds_debug_and_normal() {
        let mut cfg = AppConfig::default();
        cfg.debug_fast_refresh = true;
        assert_eq!(calculate_sleep_seconds(&cfg), DEBUG_FAST_REFRESH_SECONDS);

        cfg.debug_fast_refresh = false;
        let secs = calculate_sleep_seconds(&cfg);
        assert!(secs >= 60 && secs <= 24 * 3600 + 60);
    }

    #[test]
    fn battery_percent_bounds() {
        assert_eq!(battery_mv_to_percent(3200), 0);
        assert_eq!(battery_mv_to_percent(4245), 100);
        assert_eq!(battery_mv_to_percent(3750), 50);
    }
}
