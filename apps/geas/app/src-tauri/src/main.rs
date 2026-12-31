// Geas desktop app (built from Armature Studio's shell, moved into the Geas repo on 20 Dec 2026).
//
// Starts the local service (service/armature_service, bundled as a signed folder build) on a free port with a
// secret token, shows its page in the main window, opens each microDuck's own Studio in its own window, and
// stops hardware: one device at a time (each duck's E-STOP in its window), or all of it at once (Esc, the small
// Stop all control and the menu): the E-STOP in every duck window plus a stop for every arm (through the service).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod arms;
mod models;
#[cfg(unix)]
mod geas;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::Duration;

use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::utils::config::BackgroundThrottlingPolicy;
use tauri::window::Color;
use tauri::{AppHandle, Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};

const DUCK_PORT: u16 = 8000;
/// Painted before the page draws, so a window is never a blank grey rectangle (brand ink #111110).
const BACKGROUND: Color = Color(17, 17, 16, 255);

pub(crate) struct Service {
    child: Mutex<Option<Child>>,
    pub(crate) port: u16,
    pub(crate) token: String,
}

fn random_token() -> String {
    let mut b = [0u8; 24];
    getrandom::getrandom(&mut b).expect("no randomness available");
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").and_then(|l| l.local_addr()).map(|a| a.port()).unwrap_or(8770)
}

fn valid_host(host: &str) -> bool {
    !host.is_empty()
        && host.len() <= 253
        && !host.starts_with(['-', '.'])
        && host.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
}

/// The bundled service (resources/armature-service/armature-service), or Python on the source tree in development.
fn service_command(app: &AppHandle, port: u16, token: &str) -> Result<Command, String> {
    let res = app.path().resource_dir().map_err(|e| e.to_string())?;
    let exe = res.join("armature-service").join(if cfg!(windows) { "armature-service.exe" } else { "armature-service" });
    let ui = res.join("ui");
    let mut cmd = if exe.is_file() {
        let mut c = Command::new(exe);
        c.arg("--ui").arg(ui);
        c
    } else {
        let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("service");
        let py = if cfg!(windows) { "python" } else { "python3" };
        let mut c = Command::new(py);
        c.current_dir(src).args(["-m", "armature_service"]);
        c
    };
    cmd.args(["--port", &port.to_string()]);
    cmd.env("ARMATURE_STUDIO_TOKEN", token); // In the environment, not the arguments, so other processes can't read it from ps
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    Ok(cmd)
}

/// POST a JSON body to the local service with the app's token. Plain HTTP/1.0 over loopback, no extra crates.
/// One HTTP/1.0 request to the local service, with the app's token. GET when there is no body.
pub(crate) fn service_request(port: u16, token: &str, method: &str, path: &str, body: Option<&serde_json::Value>) -> Result<serde_json::Value, String> {
    let mut s = TcpStream::connect_timeout(&format!("127.0.0.1:{port}").parse().unwrap(), Duration::from_secs(2))
        .map_err(|e| e.to_string())?;
    s.set_read_timeout(Some(Duration::from_secs(6))).ok();
    let data = body.map(|b| b.to_string()).unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nX-Armature-Token: {token}\r\nContent-Length: {}\r\n\r\n{data}",
        data.len()
    );
    s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut buf = String::new();
    s.take(1 << 20).read_to_string(&mut buf).map_err(|e| e.to_string())?;
    let json = buf.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    serde_json::from_str(json).map_err(|e| format!("bad reply from the service: {e}"))
}

fn post_service(port: u16, token: &str, path: &str, body: &serde_json::Value) -> Result<serde_json::Value, String> {
    service_request(port, token, "POST", path, Some(body))
}

/// The duck's own E-STOP: its top-bar button, found by its stable data-armature-id.
const PRESS_ESTOP: &str = "(function(){var b=document.querySelector('[data-armature-id=\"topbar.estop\"]');\
    if(b&&!b.disabled){b.click();}})();";

fn press_estop(label: &str, win: &tauri::WebviewWindow) -> serde_json::Value {
    let ok = win.eval(PRESS_ESTOP).is_ok();
    let name = win.title().unwrap_or_else(|_| "microDuck".into());
    serde_json::json!({ "id": label, "name": name, "ok": ok,
        "result": if ok { "E-STOP pressed in its window" } else { "window did not respond" } })
}

/// Press the E-STOP in every open duck window.
fn stop_duck_windows(app: &AppHandle) -> Vec<serde_json::Value> {
    app.webview_windows()
        .into_iter()
        .filter(|(label, _)| label.starts_with("duck-"))
        .map(|(label, win)| press_estop(&label, &win))
        .collect()
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 40 && id.chars().all(|c| c.is_ascii_alphanumeric())
}

/// This app's version and the commit it was built from (set by build.rs).
#[tauri::command]
fn app_info() -> serde_json::Value {
    serde_json::json!({ "version": env!("CARGO_PKG_VERSION"), "commit": option_env!("ARMATURE_COMMIT") })
}

/// Open Geas's releases page in the default browser: one release by its tag, or the list. Only this
/// repository's own page, built here; the page never hands over a URL.
#[tauri::command]
fn open_releases(app: AppHandle, tag: Option<String>) -> Result<(), String> {
    use tauri_plugin_opener::OpenerExt;
    const RELEASES: &str = "https://github.com/armature-ai-labs/geas/releases";
    let url = match tag {
        Some(t) if valid_tag(&t) => format!("{RELEASES}/tag/{t}"),
        Some(_) => return Err("Not a release tag".into()),
        None => RELEASES.to_string(),
    };
    app.opener().open_url(url, None::<&str>).map_err(|e| e.to_string())
}

fn valid_tag(t: &str) -> bool {
    let rest = t.strip_prefix('v').unwrap_or("");
    let (core, pre) = match rest.split_once('-') {
        Some((_, "")) => return false,
        Some(parts) => parts,
        None => (rest, ""),
    };
    let parts: Vec<&str> = core.split('.').collect();
    parts.len() == 3
        && parts.iter().all(|p| !p.is_empty() && p.len() <= 5 && p.chars().all(|c| c.is_ascii_digit()))
        && pre.len() <= 40
        && pre.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
}

/// Ducks whose Studio is open in a window here: the ones this app can stop.
#[tauri::command]
fn open_ducks(app: AppHandle) -> Vec<String> {
    app.webview_windows().keys().filter_map(|l| l.strip_prefix("duck-").map(str::to_string)).collect()
}

/// Stop one duck: press the E-STOP in its window. Not a latch: the duck's own Studio shows its state.
#[tauri::command]
fn stop_duck(app: AppHandle, id: String) -> Result<serde_json::Value, String> {
    if !valid_id(&id) {
        return Err("Invalid duck".into());
    }
    let label = format!("duck-{id}");
    let win = app.get_webview_window(&label).ok_or("This duck's Studio is not open in Geas")?;
    Ok(press_estop(&label, &win))
}

#[tauri::command]
fn stop_all(app: AppHandle, source: Option<String>) -> Result<serde_json::Value, String> {
    // Arms first, straight from here (the service is told after): each stops, comes down slowly and lets go.
    let arms = app.state::<arms::Arms>().stop_all();
    let ducks = stop_duck_windows(&app);
    let svc = app.state::<Service>();
    let body = serde_json::json!({ "source": source.unwrap_or_else(|| "button".into()), "duck": ducks, "arms": arms });
    post_service(svc.port, &svc.token, "/api/estop", &body)
}

#[tauri::command]
fn open_duck(app: AppHandle, id: String, host: String, name: Option<String>) -> Result<(), String> {
    let host = host.trim().to_lowercase();
    if !valid_host(&host) || !valid_id(&id) {
        return Err("Invalid duck".into());
    }
    let label = format!("duck-{id}");
    if let Some(win) = app.get_webview_window(&label) {
        let _ = win.unminimize();
        let _ = win.set_focus();
        return Ok(());
    }
    let url: tauri::Url = format!("http://{host}:{DUCK_PORT}/").parse().map_err(|e| format!("{e}"))?;
    let title = format!("{} · {host}", name.unwrap_or_else(|| "microDuck".into()));
    // Runs on every page the duck serves in this window: Esc stops all hardware here too (not while a dialog is open).
    let init = "window.__ARMATURE_DESKTOP__ = true;\
        window.addEventListener('keydown', function (e) {\
          if (e.key !== 'Escape' || e.repeat || document.querySelector('dialog[open]')) return;\
          var t = window.__TAURI__ && window.__TAURI__.core; if (t) t.invoke('stop_all', { source: 'Esc (duck window)' });\
        }, true);";
    WebviewWindowBuilder::new(&app, &label, WebviewUrl::External(url))
        .title(title)
        .inner_size(1400.0, 900.0)
        .min_inner_size(960.0, 640.0)
        .background_color(BACKGROUND)
        .background_throttling(BackgroundThrottlingPolicy::Disabled) // keeps drawing, and E-STOP keeps working, while hidden
        .initialization_script(init)
        .build()
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn start_service(app: &AppHandle) -> Result<(), String> {
    let svc = app.state::<Service>();
    let mut child = service_command(app, svc.port, &svc.token)?.spawn().map_err(|e| format!("could not start: {e}"))?;
    let out = child.stdout.take().ok_or("no service output")?;
    let err = child.stderr.take();
    *svc.child.lock().unwrap() = Some(child);
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            if line.starts_with("ARMATURE_STUDIO_READY ") {
                let _ = tx.send(line["ARMATURE_STUDIO_READY ".len()..].trim().to_string());
            }
        }
    });
    let errlog = std::sync::Arc::new(Mutex::new(String::new()));
    if let Some(err) = err {
        let errlog = errlog.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                let mut s = errlog.lock().unwrap();
                if s.len() < 8000 {
                    s.push_str(&line);
                    s.push('\n');
                }
            }
        });
    }
    let handle = app.clone();
    std::thread::spawn(move || {
        let win = handle.get_webview_window("main");
        match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(url) => {
                if let (Some(win), Ok(u)) = (win, url.parse::<tauri::Url>()) {
                    let _ = win.navigate(u);
                }
            }
            Err(_) => {
                let msg = errlog.lock().unwrap().clone();
                if let Some(win) = win {
                    let text = serde_json::to_string(&format!("The service did not start within 30 s.\n{msg}")).unwrap();
                    let _ = win.eval(&format!("window.bootError && window.bootError({text})"));
                }
            }
        }
    });
    Ok(())
}

fn stop_service(app: &AppHandle) {
    if let Some(svc) = app.try_state::<Service>() {
        if let Some(mut child) = svc.child.lock().unwrap().take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

// ---------- SO-101 arms (arms.rs) ----------

/// Look for arms on USB, then list every arm with its joints.
#[tauri::command(async)]
fn arms_scan(arms: tauri::State<arms::Arms>) -> serde_json::Value {
    let found = arms.scan();
    serde_json::json!({ "found": found, "arms": arms.list(), "latched": arms.latched() })
}
#[tauri::command]
fn arms_list(arms: tauri::State<arms::Arms>) -> serde_json::Value {
    serde_json::json!({ "arms": arms.list(), "latched": arms.latched() })
}
// These wait for the arm, so they run off the main thread: Stop all must never queue behind them.
#[tauri::command(async)]
fn arm_torque(arms: tauri::State<arms::Arms>, id: String, on: bool) -> Result<(), String> {
    arms.torque(&id, on)
}
/// Stop one arm: it comes down slowly, then torque goes off. Again while it does: the power is cut.
#[tauri::command(async)]
fn arm_lower(arms: tauri::State<arms::Arms>, id: String) -> Result<String, String> {
    arms.lower(&id)
}
/// Move one joint a few degrees and back; answers with what the encoders measured.
#[tauri::command(async)]
fn arm_nudge(arms: tauri::State<arms::Arms>, id: String, joint: usize, deg: f64) -> Result<serde_json::Value, String> {
    arms.nudge(&id, joint, deg)
}
/// Swing these joints slowly and fit how each one really moves. About half a minute a joint.
#[tauri::command(async)]
fn arm_measure(arms: tauri::State<arms::Arms>, id: String, joints: Vec<usize>) -> Result<serde_json::Value, String> {
    arms.measure(&id, joints).map(|f| serde_json::json!(f))
}
/// Calibration by hand: "start", "finish" or "cancel".
#[tauri::command(async)]
fn arm_calibrate(arms: tauri::State<arms::Arms>, id: String, step: String) -> Result<(), String> {
    arms.calibrate(&id, &step)
}
#[tauri::command]
fn arm_rename(arms: tauri::State<arms::Arms>, id: String, nickname: String) -> Result<(), String> {
    arms.rename(&id, &nickname)
}
#[tauri::command]
fn arm_role(arms: tauri::State<arms::Arms>, id: String, role: Option<String>) -> Result<(), String> {
    arms.set_role(&id, role)
}
/// Stop all was reset in the app: arms may take torque again, when a button asks.
#[tauri::command]
fn arms_release(arms: tauri::State<arms::Arms>) {
    arms.release()
}

/// The app's commands. Training, runs and serving (geas.rs) drive the geas CLI, which runs on macOS and Linux.
#[cfg(unix)]
fn handlers() -> impl Fn(tauri::ipc::Invoke) -> bool + Send + Sync + 'static {
    tauri::generate_handler![
        stop_all, stop_duck, open_ducks, open_duck, app_info, open_releases,
        arms_scan, arms_list, arm_torque, arm_lower, arm_nudge, arm_measure, arm_calibrate, arm_rename, arm_role, arms_release,
        models::models_overview, models::models_route, models::models_key_set, models::models_key_clear,
        models::models_config_edit, models::models_config_check,
        geas::workspace_info, geas::set_workspace, geas::overview, geas::run_detail, geas::task_list, geas::start_run, geas::stop_run, geas::export_duck, geas::evaluate, geas::log_tail, geas::system_info, geas::cloud_status, geas::cloud_gpus, geas::cloud_login, geas::reveal, geas::serve_models, geas::serve_env, geas::serve_hold, geas::serve_start, geas::serve_status, geas::serve_stop, geas::serve_sim
    ]
}
#[cfg(not(unix))]
fn handlers() -> impl Fn(tauri::ipc::Invoke) -> bool + Send + Sync + 'static {
    tauri::generate_handler![
        stop_all, stop_duck, open_ducks, open_duck, app_info, open_releases,
        arms_scan, arms_list, arm_torque, arm_lower, arm_nudge, arm_measure, arm_calibrate, arm_rename, arm_role, arms_release,
        models::models_overview, models::models_route, models::models_key_set, models::models_key_clear,
        models::models_config_edit, models::models_config_check
    ]
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.set_focus();
            }
        }))
        .manage(Service { child: Mutex::new(None), port: free_port(), token: random_token() })
        .invoke_handler(handlers())
        .on_window_event(|win, event| {
            // Closing the main window quits Studio: duck windows close and the service stops.
            if let tauri::WindowEvent::CloseRequested { .. } = event {
                if win.label() == "main" {
                    win.app_handle().exit(0);
                }
            }
        })
        .setup(|app| {
            #[cfg(unix)]
            geas::allow_runs(app.handle());
            let data = app.path().app_data_dir().unwrap_or_else(|_| std::env::temp_dir().join("geas"));
            app.manage(arms::Arms::new(data));
            let stop = MenuItem::with_id(app, "stop-all", "Stop All Hardware", true, Some("CmdOrCtrl+."))?;
            let home = MenuItem::with_id(app, "home", "Home", true, Some("CmdOrCtrl+Shift+H"))?;
            let reload = MenuItem::with_id(app, "reload", "Reload", true, Some("CmdOrCtrl+R"))?;
            let app_menu = Submenu::with_items(app, "Geas", true, &[
                &PredefinedMenuItem::about(app, None, None)?,
                &PredefinedMenuItem::separator(app)?,
                &stop,
                &home,
                &reload,
                &PredefinedMenuItem::separator(app)?,
                &PredefinedMenuItem::quit(app, None)?,
            ])?;
            let edit_menu = Submenu::with_items(app, "Edit", true, &[
                &PredefinedMenuItem::undo(app, None)?,
                &PredefinedMenuItem::redo(app, None)?,
                &PredefinedMenuItem::separator(app)?,
                &PredefinedMenuItem::cut(app, None)?,
                &PredefinedMenuItem::copy(app, None)?,
                &PredefinedMenuItem::paste(app, None)?,
                &PredefinedMenuItem::select_all(app, None)?,
            ])?;
            app.set_menu(Menu::with_items(app, &[&app_menu, &edit_menu])?)?;
            app.on_menu_event(|app, event| match event.id().as_ref() {
                "stop-all" => {
                    let _ = stop_all(app.clone(), Some("menu".into()));
                }
                "home" => {
                    if let Some(win) = app.get_webview_window("main") {
                        let _ = win.eval("location.hash = '#/'");
                        let _ = win.set_focus();
                    }
                }
                "reload" => {
                    if let Some(win) = app.get_webview_window("main") {
                        let _ = win.eval("location.reload()");
                    }
                }
                _ => {}
            });
            WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("Geas")
                .inner_size(1440.0, 920.0)
                .min_inner_size(960.0, 640.0)
                .background_color(BACKGROUND)
                // Without this, macOS may not draw the page while the window is behind others or the app was
                // opened without coming to the front, and the window stays an empty grey rectangle.
                .background_throttling(BackgroundThrottlingPolicy::Disabled)
                .initialization_script("window.__ARMATURE_DESKTOP__ = true;")
                .build()?;
            if let Err(e) = start_service(app.handle()) {
                if let Some(win) = app.get_webview_window("main") {
                    let text = serde_json::to_string(&e).unwrap();
                    let _ = win.eval(&format!("window.bootError && window.bootError({text})"));
                }
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Geas");
    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            if let Some(a) = handle.try_state::<arms::Arms>() {
                a.shutdown(); // every arm comes down, then torque off
            }
            stop_service(handle);
        }
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn release_tags() {
        for ok in ["v0.2.0", "v1.10.3", "v0.3.0-beta.1", "v2.0.0-rc.2"] {
            assert!(super::valid_tag(ok), "{ok}");
        }
        for bad in ["0.2.0", "v0.2", "v0.2.0/../../x", "v0.2.0?x=1", "va.b.c", "v1.2.3-", ""] {
            assert!(!super::valid_tag(bad), "{bad}");
        }
    }
}
