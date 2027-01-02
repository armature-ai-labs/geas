// Geas desktop app (built from Armature Studio's shell, moved into the Geas repo on 20 Dec 2026).
//
// Runs the local service (service/, a Rust library) inside itself, on a free port with a secret token, shows its
// page in the main window, opens each microDuck's own Studio in its own window, and
// stops hardware: one device at a time (each duck's E-STOP in its window), or all of it at once (Esc, the small
// Stop all control and the menu): the E-STOP in every duck window plus a stop for every arm (through the service).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod arms;
mod models;
#[cfg(unix)]
mod geas;
#[cfg(unix)]
mod operate;

use std::path::{Path, PathBuf};

use geas_service::valid_host;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::utils::config::BackgroundThrottlingPolicy;
use tauri::window::Color;
use tauri::{AppHandle, Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};

const DUCK_PORT: u16 = 8000;
/// Painted before the page draws, so a window is never a blank grey rectangle (brand ink #111110).
const BACKGROUND: Color = Color(17, 17, 16, 255);

/// The local service, or why it did not start.
pub(crate) struct Local(pub(crate) Result<geas_service::Service, String>);

fn random_token() -> String {
    let mut b = [0u8; 24];
    getrandom::getrandom(&mut b).expect("no randomness available");
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn build() -> geas_service::Build {
    let set = |v: Option<&str>| v.filter(|v| !v.is_empty()).map(String::from);
    geas_service::Build {
        // Between releases, scripts/mac-app.sh gives each build its own number.
        version: set(option_env!("GEAS_VERSION")).unwrap_or_else(|| env!("CARGO_PKG_VERSION").into()),
        commit: set(option_env!("ARMATURE_COMMIT")),
        built: set(option_env!("ARMATURE_BUILT")),
        tag: set(option_env!("ARMATURE_RELEASE_TAG")),
    }
}

/// The app's screens: bundled beside the app, or the source tree in development.
fn ui_dir(resources: Option<&Path>) -> PathBuf {
    resources
        .map(|r| r.join("ui"))
        .filter(|u| u.join("index.html").is_file())
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ui"))
}

fn start_service(app: &AppHandle) -> Result<geas_service::Service, String> {
    let ui = ui_dir(app.path().resource_dir().ok().as_deref());
    let mut o = geas_service::Options::new(geas_service::default_data_dir(), ui, build());
    o.token = Some(random_token());
    geas_service::start(o)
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
    serde_json::json!({ "version": build().version, "commit": option_env!("ARMATURE_COMMIT") })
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

/// Open a page of the building guide's authors (videos, manual, 3D model) in the default browser. Only the pages the
/// guide itself lists; the page hands over a name, never a URL.
#[tauri::command]
fn open_guide_link(app: AppHandle, name: String) -> Result<(), String> {
    use tauri_plugin_opener::OpenerExt;
    let url = geas_service::guide_link(&name).ok_or("The guide has no such page")?;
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

/// Keep the latch and what each device answered. The hardware was told before this; without a service only the
/// record is missing.
fn record_stop(local: &Local, source: &str, devices: &[serde_json::Value], ducks: Vec<serde_json::Value>) -> serde_json::Value {
    match &local.0 {
        Ok(s) => s.keep_stop(source, devices, ducks),
        Err(_) => serde_json::json!({ "latched": !devices.is_empty(), "results": devices }),
    }
}

#[tauri::command]
fn stop_all(app: AppHandle, source: Option<String>) -> Result<serde_json::Value, String> {
    // Ducks first: that only sends, and what they confirm follows. Then the arms, straight from here: each stops,
    // comes down slowly and lets go.
    let linked = app.state::<Local>().0.as_ref().map(geas_service::Service::stop_ducks).unwrap_or_default();
    let arms = app.state::<arms::Arms>().stop_all();
    let ducks = stop_duck_windows(&app);
    #[cfg(unix)]
    app.state::<operate::Operate>().stop();
    let source = source.unwrap_or_else(|| "button".into());
    let devices: Vec<serde_json::Value> = ducks.into_iter().chain(arms).collect();
    Ok(record_stop(&app.state::<Local>(), &source, &devices, linked))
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
        stop_all, stop_duck, open_ducks, open_duck, app_info, open_releases, open_guide_link,
        arms_scan, arms_list, arm_torque, arm_lower, arm_nudge, arm_measure, arm_calibrate, arm_rename, arm_role, arms_release,
        models::models_overview, models::models_route, models::models_key_set, models::models_key_clear,
        models::models_config_edit, models::models_config_check,
        geas::workspace_info, geas::set_workspace, geas::overview, geas::run_detail, geas::task_list, geas::start_run, geas::stop_run, geas::export_duck, geas::evaluate, geas::log_tail, geas::system_info, geas::cloud_status, geas::cloud_gpus, geas::cloud_login, geas::reveal, geas::serve_models, geas::serve_env, geas::serve_hold, geas::serve_start, geas::serve_status, geas::serve_stop, geas::serve_sim,
        operate::operate_open, operate::operate_send
    ]
}
#[cfg(not(unix))]
fn handlers() -> impl Fn(tauri::ipc::Invoke) -> bool + Send + Sync + 'static {
    tauri::generate_handler![
        stop_all, stop_duck, open_ducks, open_duck, app_info, open_releases, open_guide_link,
        arms_scan, arms_list, arm_torque, arm_lower, arm_nudge, arm_measure, arm_calibrate, arm_rename, arm_role, arms_release,
        models::models_overview, models::models_route, models::models_key_set, models::models_key_clear,
        models::models_config_edit, models::models_config_check
    ]
}

fn main() {
    // For the release checks: does this very app hold everything it needs? Opens no window.
    if std::env::args().nth(1).as_deref() == Some("--smoke-test") {
        let exe = std::env::current_exe().ok();
        let bundled = exe.as_deref().and_then(Path::parent).map(|d| if cfg!(target_os = "macos") { d.join("../Resources") } else { d.to_path_buf() });
        let ui = std::env::args().nth(2).map_or_else(|| ui_dir(bundled.as_deref()), PathBuf::from);
        match geas_service::smoke_test(ui, build()) {
            Ok(m) => return println!("{m}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.set_focus();
            }
        }))
        .invoke_handler(handlers())
        .on_window_event(|win, event| {
            // Closing the main window quits Geas: duck windows close, and the service goes with the app.
            if let tauri::WindowEvent::CloseRequested { .. } = event {
                if win.label() == "main" {
                    win.app_handle().exit(0);
                }
            }
        })
        .setup(|app| {
            #[cfg(unix)]
            {
                geas::allow_runs(app.handle());
                app.manage(operate::Operate::default());
            }
            let data = app.path().app_data_dir().unwrap_or_else(|_| std::env::temp_dir().join("geas"));
            app.manage(arms::Arms::new(data));
            let service = start_service(app.handle());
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
            let page = match &service {
                Ok(s) => WebviewUrl::External(s.url().parse()?),
                Err(_) => WebviewUrl::App("index.html".into()),
            };
            let mut init = String::from("window.__ARMATURE_DESKTOP__ = true;");
            if let Err(e) = &service {
                init += &format!("window.__BOOT_ERROR__ = {};", serde_json::json!(e));
            }
            app.manage(Local(service));
            WebviewWindowBuilder::new(app, "main", page)
                .title("Geas")
                .inner_size(1440.0, 920.0)
                .min_inner_size(960.0, 640.0)
                .background_color(BACKGROUND)
                // Without this, macOS may not draw the page while the window is behind others or the app was
                // opened without coming to the front, and the window stays an empty grey rectangle.
                .background_throttling(BackgroundThrottlingPolicy::Disabled)
                .initialization_script(init)
                .build()?;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Geas");
    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            if let Some(a) = handle.try_state::<arms::Arms>() {
                a.shutdown(); // every arm comes down, then torque off
            }
            #[cfg(unix)]
            if let Some(o) = handle.try_state::<operate::Operate>() {
                o.close();
            }
        }
    });
}

#[cfg(test)]
mod tests {
    /// As stop_all does it: what the arms and the duck windows answered goes to the service, or stands on its own.
    #[test]
    fn a_stop_is_recorded_with_and_without_the_service() {
        let data = std::env::temp_dir().join(format!("geas-app-stop-{}", std::process::id()));
        let mut o = geas_service::Options::new(data.clone(), super::ui_dir(None), super::build());
        o.fetch = std::sync::Arc::new(|| Ok("[]".into()));
        let local = super::Local(geas_service::start(o));
        let arm = [serde_json::json!({ "id": "sim-1", "name": "Amber", "ok": true, "result": "coming down slowly" })];
        assert_eq!(super::record_stop(&local, "Esc", &[], vec![])["latched"], false);
        let st = super::record_stop(&local, "Esc", &arm, vec![]);
        assert_eq!((&st["latched"], &st["results"][0]["name"]), (&true.into(), &"Amber".into()));
        assert_eq!(local.0.as_ref().unwrap().estop()["latched"], true);
        let none = super::Local(Err("port in use".into()));
        assert_eq!(super::record_stop(&none, "Esc", &arm, vec![])["latched"], true);
        assert_eq!(super::record_stop(&none, "Esc", &[], vec![])["latched"], false);
        std::fs::remove_dir_all(data).unwrap();
    }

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
