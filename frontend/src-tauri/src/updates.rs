//! User-initiated GitHub Releases checks. No server URL, local path or
//! executable is accepted from the webview. Downloads are never executed.
use crate::background_command;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use tauri::Manager;

const CURRENT: &str = env!("CARGO_PKG_VERSION");
const LATEST: &str = "https://api.github.com/repos/Colin1337X/fyodor/releases/latest";
const DOWNLOAD: &str = "https://github.com/Colin1337X/fyodor/releases/download";
const MAX_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    draft: bool,
    prerelease: bool,
    assets: Vec<Asset>,
}
#[derive(Deserialize)]
struct Asset {
    name: String,
    size: u64,
    digest: Option<String>,
    state: String,
}
#[derive(Serialize, Debug)]
pub struct Update {
    version: String,
    available: bool,
    file: String,
    size: u64,
    #[serde(skip)]
    hash: String,
}

fn version(text: &str) -> Result<[u32; 3], String> {
    let invalid = "Expected a stable Fyodor version.";
    let mut fields = text.split('.');
    let mut result = [0; 3];
    for n in &mut result {
        let field = fields.next().ok_or(invalid)?;
        *n = field.parse().map_err(|_| invalid)?;
        if field != n.to_string() {
            return Err(invalid.into());
        }
    }
    if fields.next().is_some() {
        return Err(invalid.into());
    }
    Ok(result)
}

fn package(os: &str, cpu: &str, exe: &Path) -> Result<String, String> {
    let arch = match cpu {
        "aarch64" => "arm64",
        "x86_64" => "x64",
        _ => return Err("No release package for this processor.".into()),
    };
    let dir = exe.parent().ok_or("Missing application folder.")?;
    let source = dir
        .ancestors()
        .take(5)
        .any(|p| p.join(".fyodor-source-install").is_file());
    Ok(match os {
        "windows" if arch == "x64" => {
            if dir.join(".fyodor-install.manifest").is_file() {
                "windows-x64-installer.exe".into()
            } else {
                "windows-x64-portable.zip".into()
            }
        }
        "linux" if source => "linux-source-installer.sh".into(),
        "linux" if dir == Path::new("/usr/bin") => format!("linux-{arch}.deb"),
        "linux" => format!("linux-{arch}.tar.gz"),
        "macos" if source => "macos-source-installer.zip".into(),
        "macos" => format!("macos-{arch}.dmg"),
        _ => return Err("No release package for this system.".into()),
    })
}

fn select(release: Release, current: &str, suffix: &str) -> Result<Update, String> {
    let latest = release
        .tag_name
        .strip_prefix('v')
        .ok_or("Unexpected release tag.")?;
    if release.draft || release.prerelease {
        return Err("Expected a stable release.".into());
    }
    let available = version(latest)? > version(current)?;
    let file = format!("Fyodor-{latest}-{suffix}");
    let mut update = Update {
        version: latest.into(),
        available,
        file,
        size: 0,
        hash: String::new(),
    };
    if !available {
        return Ok(update);
    }
    let mut assets = release
        .assets
        .iter()
        .filter(|a| a.name == update.file && a.state == "uploaded");
    let asset = assets
        .next()
        .ok_or("This update package is not available yet.")?;
    if assets.next().is_some() || !(1..=MAX_BYTES).contains(&asset.size) {
        return Err("Unexpected release package.".into());
    }
    update.hash = asset
        .digest
        .as_deref()
        .and_then(|s| s.strip_prefix("sha256:"))
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or("The release does not provide a SHA-256 checksum.")?
        .to_ascii_lowercase();
    update.size = asset.size;
    Ok(update)
}

fn curl() -> Command {
    #[cfg(windows)]
    let program =
        PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into()))
            .join("System32")
            .join("curl.exe");
    #[cfg(not(windows))]
    let program = PathBuf::from("/usr/bin/curl");
    let mut cmd = background_command(&program);
    cmd.args([
        "--disable",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--silent",
        "--fail",
        "--location",
        "--max-redirs",
        "5",
        "--connect-timeout",
        "12",
        "--user-agent",
        concat!("Fyodor/", env!("CARGO_PKG_VERSION")),
    ])
    .stdin(Stdio::null())
    .stderr(Stdio::null());
    cmd
}

fn check() -> Result<Update, String> {
    let output = curl()
        .args(["--max-time", "30", "--max-filesize", "2097152", LATEST])
        .output()
        .map_err(|_| "Install system curl to check for updates.")?;
    if !output.status.success() {
        return Err(
            "Could not reach GitHub Releases. Check your connection or try again later.".into(),
        );
    }
    let release =
        serde_json::from_slice(&output.stdout).map_err(|_| "Unexpected GitHub release data.")?;
    let exe = std::env::current_exe().map_err(|_| "Cannot locate Fyodor.")?;
    let suffix = package(std::env::consts::OS, std::env::consts::ARCH, &exe)?;
    select(release, CURRENT, &suffix)
}

fn verify<R: Read, W: Write>(input: R, mut output: W, info: &Update) -> Result<(), String> {
    let mut input = input.take(info.size + 1);
    let mut hash = Sha256::new();
    let mut written = 0u64;
    let mut buffer = [0u8; 65536];
    loop {
        let n = input
            .read(&mut buffer)
            .map_err(|_| "Could not read the download.")?;
        if n == 0 {
            break;
        }
        written += n as u64;
        output
            .write_all(&buffer[..n])
            .map_err(|_| "Could not save the update. Check free space.")?;
        hash.update(&buffer[..n]);
    }
    if written != info.size || format!("{:x}", hash.finalize()) != info.hash {
        return Err("The package failed its size or SHA-256 check.".into());
    }
    Ok(())
}

fn save(info: &Update, folder: &Path) -> Result<PathBuf, String> {
    let path = folder.join(&info.file);
    if let Ok(meta) = fs::symlink_metadata(&path) {
        if meta.is_file() && meta.len() == info.size {
            if let Ok(file) = File::open(&path) {
                if verify(file, io::sink(), info).is_ok() {
                    return Ok(path);
                }
            }
        }
        return Err(
            "A different file with this name exists in Downloads. Move it and try again.".into(),
        );
    }
    // A private partial name and no-overwrite hard link keep partial downloads
    // out of the final path, including during two simultaneous checks.
    let tmp = folder.join(format!(".{}.{}.part", info.file, std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|_| "Cannot create a temporary file in Downloads.")?;
    let result = (|| {
        let mut child = curl()
            .args([
                "--max-time",
                "600",
                "--max-filesize",
                &info.size.to_string(),
            ])
            .arg(format!("{DOWNLOAD}/v{}/{}", info.version, info.file))
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|_| "Cannot start system curl.")?;
        let result = verify(
            child.stdout.take().ok_or("Missing download stream.")?,
            &mut file,
            info,
        );
        if result.is_err() {
            let _ = child.kill();
        }
        let status = child.wait().map_err(|_| "The download was interrupted.")?;
        result?;
        if !status.success() {
            return Err("The download was interrupted.".to_string());
        }
        file.sync_all()
            .map_err(|_| "Could not save the download.")?;
        drop(file);
        fs::hard_link(&tmp, &path).map_err(|_| "Cannot save the verified file in Downloads.")?;
        Ok(path)
    })();
    let _ = fs::remove_file(tmp);
    result
}

#[tauri::command]
pub async fn check_release() -> Result<Update, String> {
    tauri::async_runtime::spawn_blocking(check)
        .await
        .map_err(|_| "Update check interrupted.")?
}

#[tauri::command]
pub async fn download_release(app: tauri::AppHandle, version: String) -> Result<String, String> {
    let folder = app
        .path()
        .download_dir()
        .map_err(|_| "Cannot locate Downloads.")?;
    tauri::async_runtime::spawn_blocking(move || {
        let info = check()?;
        if !info.available || info.version != version {
            return Err("The release changed. Check for updates again.".into());
        }
        fs::create_dir_all(&folder).map_err(|_| "Cannot open Downloads.")?;
        let path = save(&info, &folder)?;
        // Only reveal the directory. Installation always remains a user action.
        #[cfg(windows)]
        let viewer =
            PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into()))
                .join("explorer.exe");
        #[cfg(target_os = "macos")]
        let viewer = PathBuf::from("/usr/bin/open");
        #[cfg(not(any(windows, target_os = "macos")))]
        let viewer = PathBuf::from("/usr/bin/xdg-open");
        let _ = background_command(&viewer).arg(&folder).spawn();
        Ok(path.to_string_lossy().into_owned())
    })
    .await
    .map_err(|_| "Update download interrupted.")?
}

#[cfg(test)]
mod tests {
    use super::*;
    fn release(tag: &str) -> Release {
        Release {
            tag_name: tag.into(),
            draft: false,
            prerelease: false,
            assets: vec![Asset {
                name: format!("Fyodor-{}-windows-x64-installer.exe", &tag[1..]),
                size: 3,
                digest: Some(format!("sha256:{:x}", Sha256::digest(b"abc"))),
                state: "uploaded".into(),
            }],
        }
    }
    #[test]
    fn stable_releases_and_checksums() {
        let target = "windows-x64-installer.exe";
        let update = select(release("v0.10.0"), "0.9.9", target).unwrap();
        assert!(update.available);
        assert!(verify(&b"abc"[..], io::sink(), &update).is_ok());
        for input in ["bad", "ab", "abcd"] {
            assert!(verify(input.as_bytes(), io::sink(), &update).is_err());
        }
        assert!(
            !select(release("v0.4.2"), "0.4.3", target)
                .unwrap()
                .available
        );
        assert!(select(release("v0.4.3"), "0.4.2", target).unwrap().available);
        for tag in ["v1.1.0-rc1", "v1.0", "v1.00.2", "v1.2.3/../x"] {
            assert!(select(release(tag), "0.1.1", target).is_err());
        }
        let mut bad = release("v1.0.0");
        bad.assets[0].digest = None;
        assert!(select(bad, "0.1.0", target).is_err());
        assert!(select(release("v1.0.0"), "0.1.0", "macos-arm64.dmg").is_err());
    }
    #[test]
    #[ignore = "downloads a public release asset into a temporary folder"]
    fn live_release_download() {
        let output = curl().args(["--max-time", "30", LATEST]).output().unwrap();
        assert!(output.status.success());
        let release = serde_json::from_slice(&output.stdout).unwrap();
        let info = select(release, "0.0.0", "function-atlas.html").unwrap();
        let dir = std::env::temp_dir().join(format!("fyodor-update-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = save(&info, &dir).unwrap();
        assert_eq!(save(&info, &dir).unwrap(), path);
        fs::write(&path, b"unrelated").unwrap();
        assert!(save(&info, &dir).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"unrelated");
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn platform_specific_assets() {
        let exe = Path::new("/usr/bin/fyodor-desktop");
        assert_eq!(package("linux", "x86_64", exe).unwrap(), "linux-x64.deb");
        assert_eq!(package("macos", "aarch64", exe).unwrap(), "macos-arm64.dmg");
        assert_eq!(
            package("windows", "x86_64", exe).unwrap(),
            "windows-x64-portable.zip"
        );
    }
}
