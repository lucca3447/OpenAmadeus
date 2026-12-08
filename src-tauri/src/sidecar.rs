use std::io::Write;
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager};

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DesktopConfig {
    pub weights_dir: Option<String>,
    #[serde(default)]
    pub close_to_tray: bool,
    pub global_ptt_shortcut: Option<String>,
}

#[cfg(windows)]
pub struct Win32JobObject {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for Win32JobObject {}
#[cfg(windows)]
unsafe impl Sync for Win32JobObject {}

#[cfg(windows)]
impl Win32JobObject {
    pub fn new() -> Option<Self> {
        use std::mem::size_of;
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        unsafe {
            let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if handle.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const _,
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                windows_sys::Win32::Foundation::CloseHandle(handle);
                return None;
            }
            Some(Self { handle })
        }
    }

    pub fn assign(&self, child: &Child) {
        use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;
        unsafe {
            let proc_handle = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
            let _ = AssignProcessToJobObject(self.handle, proc_handle);
        }
    }
}

#[cfg(windows)]
impl Drop for Win32JobObject {
    fn drop(&mut self) {
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.handle);
        }
    }
}

pub struct SidecarState {
    pub port: u16,
    pub data_dir: PathBuf,
    pub config: Mutex<DesktopConfig>,
    pub child: Mutex<Option<Child>>,
    #[cfg(windows)]
    pub job: Mutex<Option<Win32JobObject>>,
}

impl SidecarState {
    pub fn new(port: u16, data_dir: PathBuf, cfg: DesktopConfig) -> Self {
        Self {
            port,
            data_dir,
            config: Mutex::new(cfg),
            child: Mutex::new(None),
            #[cfg(windows)]
            job: Mutex::new(Win32JobObject::new()),
        }
    }

    pub fn save_config(&self, next: DesktopConfig) {
        if let Ok(mut guard) = self.config.lock() {
            *guard = next.clone();
        }
        let _ = std::fs::create_dir_all(&self.data_dir);
        let path = self.data_dir.join("desktop_config.json");
        if let Ok(json) = serde_json::to_string_pretty(&next) {
            let _ = std::fs::write(path, json);
        }
    }

    pub fn close_to_tray(&self) -> bool {
        self.config
            .lock()
            .map(|c| c.close_to_tray)
            .unwrap_or(false)
    }
}

pub fn resolve_data_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("AMADEUS_DATA_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local_app_data).join("OpenAmadeus");
    }
    std::env::temp_dir().join("OpenAmadeus")
}

pub fn load_desktop_config(data_dir: &Path) -> DesktopConfig {
    let path = data_dir.join("desktop_config.json");
    std::fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str::<DesktopConfig>(&raw).ok())
        .unwrap_or_default()
}

pub fn allocate_backend_port() -> u16 {
    if let Ok(listener) = std::net::TcpListener::bind("127.0.0.1:8000") {
        drop(listener);
        return 8000;
    }
    std::net::TcpListener::bind("127.0.0.1:0")
        .ok()
        .and_then(|l| l.local_addr().ok())
        .map(|a| a.port())
        .unwrap_or(8000)
}

fn find_server_dir(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(res_dir) = app.path().resource_dir() {
        let bundled = res_dir.join("server");
        if bundled.join("main.py").is_file() {
            return Some(bundled);
        }
    }
    // Walk up ancestors from executable path and current_dir (handles target/release/*.exe & dev mode)
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            roots.push(parent.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    for root in roots {
        for ancestor in root.ancestors().take(6) {
            let cand = ancestor.join("server");
            if cand.join("main.py").is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn resolve_python_for_server(app: &AppHandle, server_dir: &Path, runtime_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        runtime_dir.join(".venv").join("Scripts").join("python.exe"),
        runtime_dir.join(".venv").join("bin").join("python"),
        server_dir.join(".venv").join("Scripts").join("python.exe"),
        server_dir.join(".venv").join("bin").join("python"),
        server_dir.join("rvc_env").join("Scripts").join("python.exe"),
        server_dir.join("rvc_env").join("bin").join("python"),
    ];
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }

    // First-boot provisioning via bundled uv.exe when running as packaged installer
    let uv_bin = app
        .path()
        .resource_dir()
        .ok()
        .map(|r| r.join("uv.exe"))
        .filter(|p| p.is_file())
        .or_else(|| {
            let p = runtime_dir.join("uv.exe");
            p.is_file().then_some(p)
        });

    if let Some(uv) = uv_bin {
        let _ = app.emit("amadeus://boot-progress", "Preparando ambiente Python isolado (uv)...");
        let venv_dir = runtime_dir.join(".venv");
        let mut venv_cmd = Command::new(&uv);
        venv_cmd.args(["venv", &venv_dir.to_string_lossy(), "--python", "3.11"]);
        #[cfg(windows)]
        venv_cmd.creation_flags(CREATE_NO_WINDOW);
        let _ = venv_cmd.status();

        let py = venv_dir.join("Scripts").join("python.exe");
        let reqs = server_dir.join("requirements.txt");
        if py.is_file() && reqs.is_file() {
            let _ = app.emit("amadeus://boot-progress", "Instalando dependências do Amadeus Core...");
            let mut pip_cmd = Command::new(&uv);
            pip_cmd.args([
                "pip",
                "install",
                "--python",
                &py.to_string_lossy(),
                "-r",
                &reqs.to_string_lossy(),
            ]);
            #[cfg(windows)]
            pip_cmd.creation_flags(CREATE_NO_WINDOW);
            let _ = pip_cmd.status();
            return Some(py);
        }
    }

    Some(PathBuf::from("python"))
}

pub fn spawn_backend_sidecar(app: &AppHandle, state: &SidecarState) {
    let Some(server_dir) = find_server_dir(app) else {
        let _ = app.emit("amadeus://boot-progress", "Diretório server/ não encontrado.");
        return;
    };

    let runtime_dir = state.data_dir.join("runtime");
    let _ = std::fs::create_dir_all(&runtime_dir);

    let Some(py_exe) = resolve_python_for_server(app, &server_dir, &runtime_dir) else {
        return;
    };

    let _ = std::fs::create_dir_all(&state.data_dir);
    let log_path = state.data_dir.join("sidecar.log");
    let stdout_cfg = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());
    let stderr_cfg = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    let mut cmd = Command::new(py_exe);
    cmd.arg("main.py")
        .current_dir(&server_dir)
        .env("AMADEUS_HOST", "127.0.0.1")
        .env("AMADEUS_PORT", state.port.to_string())
        .env("AMADEUS_DESKTOP", "1")
        .env("AMADEUS_DATA_DIR", &state.data_dir)
        .env("AMADEUS_RUNTIME_DIR", &runtime_dir)
        .env("PYTHONUNBUFFERED", "1")
        .stdout(stdout_cfg)
        .stderr(stderr_cfg);

    if let Ok(cfg) = state.config.lock() {
        if let Some(ref wdir) = cfg.weights_dir {
            if !wdir.trim().is_empty() {
                cmd.env("AMADEUS_WEIGHTS_DIR", wdir.trim());
            }
        }
    }

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    if let Ok(child) = cmd.spawn() {
        #[cfg(windows)]
        if let Ok(job_guard) = state.job.lock() {
            if let Some(ref job) = *job_guard {
                job.assign(&child);
            }
        }
        if let Ok(mut guard) = state.child.lock() {
            *guard = Some(child);
        }
        let _ = app.emit("amadeus://boot-progress", "Amadeus Core iniciado.");
    }
}

pub fn send_local_post(port: u16, path: &str) {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(600)) {
        let _ = stream.set_write_timeout(Some(Duration::from_millis(600)));
        let req = format!(
            "POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}",
            path, port
        );
        let _ = stream.write_all(req.as_bytes());
    }
}

pub fn shutdown_backend_sidecar(state: &SidecarState) {
    send_local_post(state.port, "/api/system/shutdown");
    std::thread::sleep(Duration::from_millis(250));
    if let Ok(mut guard) = state.child.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    #[cfg(windows)]
    if let Ok(mut job_guard) = state.job.lock() {
        // Dropping the Job Object immediately terminates any descendant GPU/MCP processes
        let _ = job_guard.take();
    }
}
