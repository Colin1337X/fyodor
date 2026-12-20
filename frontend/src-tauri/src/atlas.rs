//! The packaged viewer owns the UI. A running checkout watcher may supply
//! updated graph data, never a replacement document or script.
use serde::Serialize;
use std::{
    env,
    fs::File,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    time::Duration,
};

const HEARTBEAT: &str = ".tools/function-atlas/live.css";
const DOCUMENT: &str = "fyodor-function-atlas.html";
const MAX_HTML: u64 = 16 * 1024 * 1024;

#[derive(Serialize)]
pub(crate) struct AtlasUpdate {
    version: String,
    phase: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    payload: Option<String>,
}

// Only fixed, regular files inside the canonical checkout are eligible. Reject
// links to resources elsewhere, including redirected cache directories.
fn local_file(root: &Path, name: &str) -> Option<PathBuf> {
    let path = root.join(name);
    (path.canonicalize().ok()? == path && path.is_file()).then_some(path)
}

fn checkout(path: &Path) -> Option<PathBuf> {
    if !path.is_absolute() {
        return None;
    }
    let root = path.canonicalize().ok()?;
    local_file(&root, "scripts/function_atlas/atlas.mjs")?;
    Some(root)
}

fn discover() -> Option<PathBuf> {
    if let Some(root) = env::var_os("FYODOR_ATLAS_ROOT") {
        return checkout(Path::new(&root));
    }
    env::current_exe()
        .ok()
        .into_iter()
        .chain(env::current_dir().ok())
        .find_map(|path| path.ancestors().find_map(checkout))
}

fn valid_version(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn heartbeat(css: &str) -> Option<AtlasUpdate> {
    let fields = css
        .trim()
        .strip_prefix(":root{--atlas-build:v")?
        .strip_suffix('}')?;
    let (version, fields) = fields.split_once(";--atlas-phase:")?;
    let (phase, time) = fields.split_once(";--atlas-time:")?;
    if !valid_version(version) || !matches!(phase, "ready" | "building" | "error" | "stopped") {
        return None;
    }
    time.parse::<u64>().ok()?;
    Some(AtlasUpdate {
        version: version.into(),
        phase: phase.into(),
        payload: None,
    })
}

fn graph(reader: impl BufRead, version: &str) -> Option<String> {
    let mut reader = reader.take(MAX_HTML);
    let marker =
        format!(r#"<script id="data" type="application/octet-stream" data-version="{version}">"#);
    // Stop at the data block. A partially published or mismatched version
    // will be retried on the next heartbeat.
    let mut buf = Vec::new();
    loop {
        buf.clear();
        if reader.read_until(b'>', &mut buf).ok()? == 0 {
            return None;
        }
        if buf.ends_with(marker.as_bytes()) {
            break;
        }
    }
    buf.clear();
    reader.read_until(b'<', &mut buf).ok()?;
    let mut end = [0; 8];
    reader.read_exact(&mut end).ok()?;
    if buf.pop() != Some(b'<') || &end != b"/script>" {
        return None;
    }
    let encoded = std::str::from_utf8(&buf).ok()?.trim();
    let body = encoded.trim_end_matches('=');
    if encoded.len() % 4 != 0 || encoded.len() - body.len() > 2
        || !encoded.starts_with("H4sI") // gzip magic and DEFLATE method
        || !body.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/'))
    {
        return None;
    }
    Some(encoded.to_owned())
}

fn update(root: &Path, version: &str) -> Result<Option<AtlasUpdate>, String> {
    let Some(status) = local_file(root, HEARTBEAT).and_then(|p| File::open(p).ok()) else {
        return Ok(None);
    };
    let age = status
        .metadata()
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok());
    if !age.is_some_and(|d| d < Duration::from_secs(15)) {
        return Ok(None);
    }
    let mut css = String::new();
    status
        .take(513)
        .read_to_string(&mut css)
        .map_err(|_| "Unreadable atlas status")?;
    if css.len() > 512 {
        return Err("Oversized atlas status".into());
    }
    let mut next = heartbeat(&css).ok_or("Invalid atlas status")?;
    if next.phase == "ready" && next.version != version {
        let payload = local_file(root, DOCUMENT)
            .and_then(|p| File::open(p).ok())
            .and_then(|file| graph(BufReader::new(file), &next.version))
            .ok_or("The atlas snapshot is unavailable or out of date")?;
        next.payload = Some(payload);
    }
    Ok(Some(next))
}

#[tauri::command]
pub(crate) async fn atlas_update(version: String) -> Result<Option<AtlasUpdate>, String> {
    if !version.is_empty() && !valid_version(&version) {
        return Err("Invalid atlas version".into());
    }
    tauri::async_runtime::spawn_blocking(move || match discover() {
        Some(root) => update(&root, &version),
        None => Ok(None),
    })
    .await
    .map_err(|_| "Unable to check the atlas watcher")?
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, time::SystemTime};

    const VERSION: &str = "0123456789abcdef";
    const PAYLOAD: &str = "H4sIAAAAAAAAA6uuBQBDv6ajAgAAAA==";

    fn document(data: &str) -> String {
        format!(
            r#"<html><script id="data" type="application/octet-stream" data-version="{VERSION}">
            {data}
            </script><script>never_send_this()</script></html>"#
        )
    }

    #[test]
    fn accepts_only_watcher_status_fields() {
        let css =
            format!(":root{{--atlas-build:v{VERSION};--atlas-phase:ready;--atlas-time:1234}}\n");
        for phase in ["ready", "building", "error", "stopped"] {
            let update = heartbeat(&css.replace("ready", phase)).unwrap();
            assert_eq!(update.version, VERSION);
            assert_eq!(update.phase, phase);
            assert!(update.payload.is_none());
        }
        assert!(heartbeat(&css.replace("ready", "other")).is_none());
        assert!(heartbeat(&css.replace(VERSION, "../outside")).is_none());
        assert!(heartbeat(&(css + "body{}")).is_none());
    }

    #[test]
    fn returns_only_matching_gzip_data() {
        let page = document(PAYLOAD);
        assert_eq!(graph(page.as_bytes(), VERSION).as_deref(), Some(PAYLOAD));
        assert!(graph(page.as_bytes(), "aaaaaaaaaaaaaaaa").is_none());
        assert!(graph(
            page.replace("id=\"data\"", "id=\"other\"").as_bytes(),
            VERSION
        )
        .is_none());
        for invalid in ["", "aGVsbG8=", "H4sI<>!!", "H4sI=ABC", "H4sI====", "H4sIA"] {
            assert!(graph(document(invalid).as_bytes(), VERSION).is_none());
        }
    }

    #[test]
    fn checkout_requires_fresh_status_and_sends_data_only_on_change() {
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("fyodor-atlas-{}-{now}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        assert!(checkout(&dir).is_none());
        assert!(checkout(Path::new(".")).is_none());
        fs::create_dir_all(dir.join("scripts/function_atlas")).unwrap();
        fs::write(dir.join("scripts/function_atlas/atlas.mjs"), "").unwrap();
        let root = checkout(&dir).unwrap();
        assert!(update(&root, "").unwrap().is_none());
        let status = root.join(HEARTBEAT);
        fs::create_dir_all(status.parent().unwrap()).unwrap();
        let css =
            format!(":root{{--atlas-build:v{VERSION};--atlas-phase:ready;--atlas-time:1234}}");
        fs::write(&status, css.replace("ready", "building")).unwrap();
        assert!(update(&root, "").unwrap().unwrap().payload.is_none());
        fs::write(&status, css).unwrap();
        assert!(update(&root, VERSION).unwrap().unwrap().payload.is_none());
        assert!(update(&root, "").is_err());
        fs::write(root.join(DOCUMENT), document(PAYLOAD)).unwrap();
        assert_eq!(
            update(&root, "").unwrap().unwrap().payload.as_deref(),
            Some(PAYLOAD)
        );
        File::options()
            .write(true)
            .open(status)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(20))
            .unwrap();
        assert!(update(&root, "").unwrap().is_none());
        fs::remove_dir_all(dir).unwrap();
    }
}
