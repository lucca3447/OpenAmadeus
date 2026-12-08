use std::sync::atomic::Ordering;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager};

use crate::overlay::{apply_always_on_top, apply_click_through, apply_floating_mode, OverlayState};
use crate::sidecar::{send_local_post, shutdown_backend_sidecar, SidecarState};

pub fn setup_system_tray(app: &AppHandle) -> tauri::Result<()> {
    let open_item = MenuItem::with_id(app, "open", "Abrir Amadeus", true, None::<&str>)?;
    let floating_item = MenuItem::with_id(app, "floating", "Modo Mascote Flutuante", true, None::<&str>)?;
    let ontop_item = MenuItem::with_id(app, "ontop", "Sempre no Topo", true, None::<&str>)?;
    let clickthrough_item = MenuItem::with_id(app, "clickthrough", "Alternar Click-Through", true, None::<&str>)?;
    let vram_item = MenuItem::with_id(app, "unload_vram", "Liberar VRAM (GPU)", true, None::<&str>)?;
    let hide_item = MenuItem::with_id(app, "hide", "Ocultar para Bandeja", true, None::<&str>)?;
    let sep = PredefinedMenuItem::separator(app)?;
    let quit_item = MenuItem::with_id(app, "quit", "Sair", true, None::<&str>)?;

    let menu = Menu::with_items(
        app,
        &[
            &open_item,
            &floating_item,
            &ontop_item,
            &clickthrough_item,
            &vram_item,
            &hide_item,
            &sep,
            &quit_item,
        ],
    )?;

    let mut builder = TrayIconBuilder::new()
        .menu(&menu)
        .tooltip("OpenAmadeus Companion")
        .on_menu_event(|app, event| match event.id.as_ref() {
            "open" => {
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.show();
                    let _ = win.unminimize();
                    let _ = win.set_focus();
                }
            }
            "floating" => {
                let st = app.state::<OverlayState>();
                let next = !st.floating_mode.load(Ordering::SeqCst);
                apply_floating_mode(app, &st, next);
                let _ = app.emit("amadeus://floating-mode", next);
            }
            "ontop" => {
                let st = app.state::<OverlayState>();
                let next = !st.always_on_top.load(Ordering::SeqCst);
                apply_always_on_top(app, &st, next);
            }
            "clickthrough" => {
                let st = app.state::<OverlayState>();
                let next = !st.click_through.load(Ordering::SeqCst);
                apply_click_through(app, &st, next);
            }
            "unload_vram" => {
                let port = app.state::<SidecarState>().port;
                std::thread::spawn(move || {
                    send_local_post(port, "/api/voice/hub/unload-vram");
                });
            }
            "hide" => {
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.hide();
                }
            }
            "quit" => {
                let sidecar = app.state::<SidecarState>();
                shutdown_backend_sidecar(&sidecar);
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let app = tray.app_handle();
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.show();
                    let _ = win.unminimize();
                    let _ = win.set_focus();
                }
            }
        });

    if let Some(icon) = app.default_window_icon().cloned() {
        builder = builder.icon(icon);
    }

    let _ = builder.build(app)?;
    Ok(())
}
