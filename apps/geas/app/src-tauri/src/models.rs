//! The Models page: which AI model handles a robot request, where it runs and why, using Commutator's router
//! (through armature-core). Cloud API keys live in the system keychain (macOS Keychain, Windows Credential
//! Manager, the Secret Service on Linux): typed once, never written to a file, never sent back to the page. The
//! router only learns which providers have a key.

use armature_core::models::{self, Models};
use serde_json::{json, Value};
use tauri::{AppHandle, Manager};

use crate::{service_request, Service};

const KEYCHAIN_SERVICE: &str = "org.armaturelab.studio.models";

fn valid_provider(name: &str) -> bool {
    !name.is_empty() && name.len() <= 40 && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn entry(provider: &str) -> Result<keyring::Entry, String> {
    keyring::Entry::new(KEYCHAIN_SERVICE, provider).map_err(|e| format!("Keychain: {e}"))
}

fn has_key(provider: &str) -> bool {
    entry(provider).and_then(|e| e.get_password().map_err(|e| e.to_string())).is_ok_and(|k| !k.is_empty())
}

fn current() -> Models {
    Models::load(&models::user_config_path())
}

fn keyed(m: &Models) -> Vec<String> {
    m.config().providers.keys().filter(|p| has_key(p)).cloned().collect()
}

/// Whether Studio's stop is on (the service's latch). Unknown counts as stopped: never route to a model blind.
fn stopped(app: &AppHandle) -> bool {
    let svc = app.state::<Service>();
    service_request(svc.port, &svc.token, "GET", "/api/estop", None)
        .map(|st| st.get("latched").and_then(Value::as_bool).unwrap_or(true))
        .unwrap_or(true)
}

fn log(app: &AppHandle, message: &str, level: &str) {
    let svc = app.state::<Service>();
    let body = json!({ "message": message, "level": level, "device": "models", "source": "commutator" });
    let _ = service_request(svc.port, &svc.token, "POST", "/api/logs", Some(&body));
}

#[tauri::command]
pub fn models_overview() -> Value {
    let m = current();
    m.overview(has_key)
}

/// Route one request (or each stage of a task). `kind` is the Studio hardware kind it is for.
#[tauri::command]
pub fn models_route(app: AppHandle, request: Value, kind: Option<String>, task: Option<bool>) -> Result<Value, String> {
    let m = current();
    let stop = stopped(&app);
    let req = m.request(request, kind.as_deref(), stop, &keyed(&m))?;
    if task.unwrap_or(false) {
        let t = m.task(&req);
        let parts: Vec<String> = t.stages.iter().map(|(stage, r)| format!("{stage}: {}", r.model)).collect();
        log(&app, &format!("Task \"{}\": {}", req.instruction.chars().take(80).collect::<String>(), parts.join(", ")), "info");
        return Ok(json!({ "task": t.to_value(), "stopped": stop }));
    }
    let r = m.route(&req);
    log(&app, &models::summary(&req, &r), if req.estop { "warn" } else { "info" });
    Ok(json!({ "route": r, "stopped": stop, "embodiment": req.embodiment }))
}

/// Save a provider's API key in the system keychain.
#[tauri::command]
pub fn models_key_set(app: AppHandle, provider: String, key: String) -> Result<(), String> {
    if !valid_provider(&provider) {
        return Err("Unknown provider".into());
    }
    let key = key.trim();
    if key.len() < 8 || key.len() > 512 || key.chars().any(char::is_whitespace) {
        return Err("That doesn't look like an API key".into());
    }
    entry(&provider)?.set_password(key).map_err(|e| format!("Keychain: {e}"))?;
    log(&app, &format!("API key for {provider} saved in the system keychain"), "info");
    Ok(())
}

#[tauri::command]
pub fn models_key_clear(app: AppHandle, provider: String) -> Result<(), String> {
    if !valid_provider(&provider) {
        return Err("Unknown provider".into());
    }
    match entry(&provider)?.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => {}
        Err(e) => return Err(format!("Keychain: {e}")),
    }
    log(&app, &format!("API key for {provider} removed from the system keychain"), "info");
    Ok(())
}

/// Create an editable copy of Commutator's config (if there isn't one) and show it in the file manager.
#[tauri::command]
pub fn models_config_edit(app: AppHandle) -> Result<Value, String> {
    use tauri_plugin_opener::OpenerExt;
    let path = models::user_config_path();
    let created = Models::write_default(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if created {
        log(&app, &format!("Created an editable routing config at {}", path.display()), "info");
    }
    app.opener().reveal_item_in_dir(&path).map_err(|e| e.to_string())?;
    Ok(json!({ "path": path, "created": created }))
}

/// Check the user's config file and say what's wrong with it, in Commutator's words.
#[tauri::command]
pub fn models_config_check() -> Value {
    let path = models::user_config_path();
    if !path.is_file() {
        return json!({ "exists": false, "path": path });
    }
    match Models::check(&path) {
        Ok(n) => json!({ "exists": true, "path": path, "ok": true, "models": n }),
        Err(e) => json!({ "exists": true, "path": path, "ok": false, "error": e }),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn provider_names() {
        for ok in ["openai", "anthropic", "nebius", "my-provider_2"] {
            assert!(super::valid_provider(ok));
        }
        for bad in ["", "../x", "open ai", "a/b", &"x".repeat(41)] {
            assert!(!super::valid_provider(bad));
        }
    }
}
