//! hokku-rs — Lightweight Rust e-ink photo frame server for Raspberry Pi & macOS.

mod config;
mod dither;
mod gphotos;
mod manager;
mod panel;
mod web;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use tracing::info;
use tracing_subscriber::EnvFilter;

use crate::config::AppConfig;
use crate::gphotos::GooglePhotosSync;
use crate::manager::LibraryManager;
use crate::web::{build_router, WebState};

fn parse_args() -> (PathBuf, Option<u16>, Option<PathBuf>) {
    let mut args = std::env::args().skip(1);
    let mut config_path = PathBuf::from("data/config.json");
    let mut port_override: Option<u16> = None;
    let mut data_dir_override: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" | "-c" => {
                if let Some(p) = args.next() {
                    config_path = PathBuf::from(p);
                }
            }
            "--port" | "-p" => {
                if let Some(p) = args.next() {
                    port_override = p.parse().ok();
                }
            }
            "--data-dir" | "-d" => {
                if let Some(p) = args.next() {
                    data_dir_override = Some(PathBuf::from(p));
                }
            }
            "--help" | "-h" => {
                println!(
                    "hokku-rs — Lightweight Rust Hokku e-ink image server\n\n\
                     USAGE:\n  hokku-rs [--config PATH] [--data-dir DIR] [--port PORT]\n"
                );
                std::process::exit(0);
            }
            other if !other.starts_with('-') => {
                config_path = PathBuf::from(other);
            }
            _ => {}
        }
    }

    if let Some(ref dir) = data_dir_override {
        config_path = dir.join("config.json");
    }

    (config_path, port_override, data_dir_override)
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let (config_path, port_override, data_dir_override) = parse_args();
    let mut cfg = AppConfig::load_or_default(&config_path).unwrap_or_else(|e| {
        eprintln!("Config error: {e}");
        std::process::exit(1);
    });

    if let Some(dir) = data_dir_override {
        cfg.upload_dir = dir.join("images");
        cfg.cache_dir = dir.join("cache");
    }
    if let Some(p) = port_override {
        cfg.port = p;
    }

    // Ensure config file exists on first boot
    if !config_path.exists() {
        let _ = cfg.save(&config_path);
    }

    let port = cfg.port;
    let upload_dir = cfg.upload_dir.clone();
    let gphotos_path = config_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("gphotos_sync.json");

    info!("hokku-rs starting (config: {})", config_path.display());
    info!("Upload dir: {}", cfg.upload_dir.display());
    info!("Cache dir:  {}", cfg.cache_dir.display());
    info!("Dither:     {} (slug: {})", cfg.dither_algorithm.as_str(), cfg.render_slug());

    let library = LibraryManager::new(config_path, cfg);
    let gphotos = GooglePhotosSync::new(gphotos_path, upload_dir, Arc::clone(&library.wake_watcher));

    Arc::clone(&library).spawn_watcher_loop();
    Arc::clone(&gphotos).spawn_background_loop();

    let app = build_router(WebState { library, gphotos });
    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .unwrap_or_else(|e| {
            eprintln!("Failed to bind {addr}: {e}");
            std::process::exit(1);
        });

    info!("Serving on http://0.0.0.0:{port} (UI: /hokku/ui, Screen: /hokku/screen/)");

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
        info!("Shutting down cleanly");
    })
    .await
    .unwrap();
}
