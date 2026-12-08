use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, LogicalSize, Manager, Size};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InteractiveRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

pub struct OverlayState {
    pub floating_mode: AtomicBool,
    pub always_on_top: AtomicBool,
    pub click_through: AtomicBool,
    pub watchdog_running: AtomicBool,
    pub interactive_rects: Arc<Mutex<Vec<InteractiveRect>>>,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            floating_mode: AtomicBool::new(false),
            always_on_top: AtomicBool::new(false),
            click_through: AtomicBool::new(false),
            watchdog_running: AtomicBool::new(false),
            interactive_rects: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

pub fn apply_floating_mode(app: &AppHandle, state: &OverlayState, enabled: bool) -> bool {
    state.floating_mode.store(enabled, Ordering::SeqCst);
    state.always_on_top.store(enabled, Ordering::SeqCst);
    if !enabled {
        apply_click_through(app, state, false);
    }

    if let Some(window) = app.get_webview_window("main") {
        let _ = window.set_decorations(!enabled);
        let _ = window.set_always_on_top(enabled);
        let _ = window.set_shadow(!enabled);
        if enabled {
            let _ = window.set_size(Size::Logical(LogicalSize::new(420.0, 620.0)));
        } else {
            let _ = window.set_size(Size::Logical(LogicalSize::new(1280.0, 800.0)));
        }
        return true;
    }
    false
}

pub fn apply_always_on_top(app: &AppHandle, state: &OverlayState, enabled: bool) -> bool {
    state.always_on_top.store(enabled, Ordering::SeqCst);
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.set_always_on_top(enabled);
        return true;
    }
    false
}

pub fn apply_click_through(app: &AppHandle, state: &OverlayState, enabled: bool) -> bool {
    state.click_through.store(enabled, Ordering::SeqCst);
    let Some(window) = app.get_webview_window("main") else {
        return false;
    };

    if !enabled {
        let _ = window.set_ignore_cursor_events(false);
        return true;
    }

    let _ = window.set_ignore_cursor_events(true);

    // Lightweight Win32 GetCursorPos watchdog (~40ms) restores hit-testing over interactive UI rects
    // because WebView2 stops firing DOM mousemove events while ignore_cursor_events is true.
    #[cfg(windows)]
    {
        if !state.watchdog_running.swap(true, Ordering::SeqCst) {
            let app_clone = app.clone();
            let rects_arc = Arc::clone(&state.interactive_rects);
            std::thread::spawn(move || {
                use windows_sys::Win32::Foundation::POINT;
                use windows_sys::Win32::UI::WindowsAndMessaging::GetCursorPos;

                let mut last_ignoring = true;
                loop {
                    let st = app_clone.state::<OverlayState>();
                    if !st.click_through.load(Ordering::SeqCst) {
                        st.watchdog_running.store(false, Ordering::SeqCst);
                        if let Some(win) = app_clone.get_webview_window("main") {
                            let _ = win.set_ignore_cursor_events(false);
                        }
                        break;
                    }

                    if let Some(win) = app_clone.get_webview_window("main") {
                        let mut pt = POINT { x: 0, y: 0 };
                        let ok = unsafe { GetCursorPos(&mut pt) != 0 };
                        if ok {
                            if let (Ok(pos), Ok(scale)) = (win.outer_position(), win.scale_factor()) {
                                let rel_x = (pt.x as f64 - pos.x as f64) / scale;
                                let rel_y = (pt.y as f64 - pos.y as f64) / scale;
                                let inside = rects_arc
                                    .lock()
                                    .map(|rects| {
                                        rects.iter().any(|r| {
                                            rel_x >= r.x
                                                && rel_x <= (r.x + r.width)
                                                && rel_y >= r.y
                                                && rel_y <= (r.y + r.height)
                                        })
                                    })
                                    .unwrap_or(false);
                                let should_ignore = !inside;
                                if should_ignore != last_ignoring {
                                    let _ = win.set_ignore_cursor_events(should_ignore);
                                    last_ignoring = should_ignore;
                                }
                            }
                        }
                    }
                    std::thread::sleep(Duration::from_millis(40));
                }
            });
        }
    }

    true
}
