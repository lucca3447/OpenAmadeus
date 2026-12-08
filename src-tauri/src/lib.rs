mod hotkeys;
mod overlay;
mod sidecar;
mod tray;

use overlay::{
    apply_always_on_top, apply_click_through, apply_floating_mode, InteractiveRect, OverlayState,
};
use sidecar::{
    allocate_backend_port, load_desktop_config, resolve_data_dir, shutdown_backend_sidecar,
    spawn_backend_sidecar, SidecarState,
};
use tauri::{Manager, WindowEvent};
use tauri_plugin_dialog::DialogExt;

#[tauri::command]
fn get_backend_port(state: tauri::State<'_, SidecarState>) -> u16 {
    state.port
}

#[tauri::command]
fn set_floating_mode(
    app: tauri::AppHandle,
    state: tauri::State<'_, OverlayState>,
    enabled: bool,
) -> bool {
    apply_floating_mode(&app, &state, enabled)
}

#[tauri::command]
fn set_always_on_top(
    app: tauri::AppHandle,
    state: tauri::State<'_, OverlayState>,
    enabled: bool,
) -> bool {
    apply_always_on_top(&app, &state, enabled)
}

#[tauri::command]
fn set_click_through(
    app: tauri::AppHandle,
    state: tauri::State<'_, OverlayState>,
    enabled: bool,
) -> bool {
    apply_click_through(&app, &state, enabled)
}

#[tauri::command]
fn update_interactive_rects(
    state: tauri::State<'_, OverlayState>,
    rects: Vec<InteractiveRect>,
) {
    if let Ok(mut guard) = state.interactive_rects.lock() {
        *guard = rects;
    }
}

#[tauri::command]
fn set_close_to_tray(state: tauri::State<'_, SidecarState>, enabled: bool) {
    let mut cfg = state
        .config
        .lock()
        .map(|c| c.clone())
        .unwrap_or_default();
    cfg.close_to_tray = enabled;
    state.save_config(cfg);
}

#[tauri::command]
fn set_global_ptt_shortcut(
    app: tauri::AppHandle,
    state: tauri::State<'_, SidecarState>,
    shortcut: String,
) -> Result<bool, String> {
    hotkeys::register_global_ptt(&app, &shortcut)?;
    let mut cfg = state
        .config
        .lock()
        .map(|c| c.clone())
        .unwrap_or_default();
    cfg.global_ptt_shortcut = Some(shortcut);
    state.save_config(cfg);
    Ok(true)
}

#[tauri::command]
async fn pick_folder_dialog(
    app: tauri::AppHandle,
    default_path: Option<String>,
) -> Option<String> {
    let mut builder = app.dialog().file();
    if let Some(p) = default_path {
        if !p.trim().is_empty() {
            builder = builder.set_directory(p);
        }
    }
    builder
        .blocking_pick_folder()
        .map(|fp| fp.to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let data_dir = resolve_data_dir();
    let cfg = load_desktop_config(&data_dir);
    let port = allocate_backend_port();
    let ptt_shortcut = cfg
        .global_ptt_shortcut
        .clone()
        .unwrap_or_else(|| hotkeys::DEFAULT_PTT_SHORTCUT.to_string());

    let sidecar_state = SidecarState::new(port, data_dir, cfg);

    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.show();
                let _ = win.unminimize();
                let _ = win.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .manage(sidecar_state)
        .manage(OverlayState::default())
        .invoke_handler(tauri::generate_handler![
            get_backend_port,
            set_floating_mode,
            set_always_on_top,
            set_click_through,
            update_interactive_rects,
            set_close_to_tray,
            set_global_ptt_shortcut,
            pick_folder_dialog,
        ])
        .setup(move |app| {
            let handle = app.handle().clone();
            let _ = tray::setup_system_tray(&handle);
            let _ = hotkeys::register_global_ptt(&handle, &ptt_shortcut);

            let boot_handle = handle.clone();
            std::thread::spawn(move || {
                let st = boot_handle.state::<SidecarState>();
                spawn_backend_sidecar(&boot_handle, &st);
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let app = window.app_handle();
                let sidecar = app.state::<SidecarState>();
                if sidecar.close_to_tray() {
                    api.prevent_close();
                    let _ = window.hide();
                } else {
                    shutdown_backend_sidecar(&sidecar);
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running OpenAmadeus Companion desktop shell");
}
