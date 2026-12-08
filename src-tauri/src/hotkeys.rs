use serde::Serialize;
use tauri::{AppHandle, Emitter};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

pub const DEFAULT_PTT_SHORTCUT: &str = "Ctrl+Shift+Space";

#[derive(Clone, Serialize)]
struct GlobalPttPayload {
    pressed: bool,
}

pub fn register_global_ptt(app: &AppHandle, shortcut_str: &str) -> Result<(), String> {
    let cleaned = shortcut_str.trim();
    if cleaned.is_empty() {
        return Err("Atalho Push-to-Talk vazio.".into());
    }
    let _ = app.global_shortcut().unregister_all();
    app.global_shortcut()
        .on_shortcut(cleaned, |app_handle, _shortcut, event| {
            let pressed = matches!(event.state(), ShortcutState::Pressed);
            let _ = app_handle.emit("amadeus://global-ptt", GlobalPttPayload { pressed });
        })
        .map_err(|e| format!("Falha ao registrar atalho global '{}': {}", cleaned, e))
}
