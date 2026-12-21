use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The desktop owns one local preference. The C server validates the module
/// and device before enabling it. A launcher's FYODOR_SPLIT always wins.
pub struct Preference {
    path: PathBuf,
    pub overridden: bool,
}

impl Preference {
    pub fn new(app_data: &Path, overridden: bool) -> Self {
        Self { path: app_data.join("taffy-split.json"), overridden }
    }

    pub fn enabled(&self) -> bool {
        let mut value = Vec::new();
        File::open(&self.path)
            .and_then(|f| f.take(6).read_to_end(&mut value))
            .is_ok() && value == b"true"
    }

    pub fn save(&self, enabled: bool) -> io::Result<()> {
        let temp = self.path.with_extension(format!("{}.tmp", std::process::id()));
        let mut output = OpenOptions::new().write(true).create_new(true).open(&temp)?;
        let result = (|| {
            output.write_all(if enabled { b"true" } else { b"false" })?;
            output.sync_all()?;
            drop(output);
            fs::rename(&temp, &self.path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result
    }

    pub fn configure(&self, command: &mut Command) {
        if !self.overridden && self.enabled() {
            command.env("FYODOR_TAFFY_PREFER_CUDA", "1");
        } else {
            command.env_remove("FYODOR_TAFFY_PREFER_CUDA");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_only_boolean_and_respects_explicit_policy() {
        let dir = std::env::temp_dir().join(format!("fyodor-split-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let preference = Preference::new(&dir, false);
        let requested = |p: &Preference| {
            let mut command = Command::new("fyodor-backend");
            p.configure(&mut command);
            command.get_envs().any(|(name, value)| {
                name == "FYODOR_TAFFY_PREFER_CUDA" && value == Some("1".as_ref())
            })
        };
        assert!(!preference.enabled() && !requested(&preference));
        preference.save(true).unwrap();
        assert_eq!(fs::read(&preference.path).unwrap(), b"true");
        assert!(preference.enabled() && requested(&preference));
        let overridden = Preference::new(&dir, true);
        assert!(!requested(&overridden));
        overridden.save(false).unwrap();
        assert_eq!(fs::read(&preference.path).unwrap(), b"false");
        assert!(!requested(&preference));
        fs::write(&preference.path, b"true-ish").unwrap();
        assert!(!preference.enabled());
        fs::remove_file(&preference.path).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
