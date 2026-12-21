use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{atomic::{AtomicBool, Ordering}, Arc, Mutex},
    time::Duration,
};
use tauri::{Manager, RunEvent};

mod atlas;
mod taffy_split;
mod updates;

type Logs = Arc<Mutex<VecDeque<String>>>;

// A GUI-owned sidecar still uses stdin/stdout pipes, but never creates a second
// console window on Windows. Running fyodor-backend directly keeps normal CLI
// console behavior, including --verbose diagnostics on stderr.
fn background_command(executable: &Path) -> Command {
    let mut command = Command::new(executable);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    command
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Connection {
    base_url: String,
    token: String,
}

struct Backend {
    connection: Connection,
    child: Mutex<Option<Child>>,
    split: taffy_split::Preference,
}

struct Trainer {
    executable: PathBuf,
    child: Mutex<Option<TrainingProcess>>,
    last_exit: Mutex<Option<i32>>,
    qlora_ready: AtomicBool,
    exit_waiter: AtomicBool,
    logs: Logs,
}

struct TrainingProcess {
    child: Child,
    stopping: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TrainArgs {
    #[serde(default = "default_training_backend")]
    backend: String,
    mode: String,
    data: String,
    output: String,
    base: Option<String>,
    checkpoint: Option<String>,
    resume: Option<String>,
    metrics: Option<String>,
    steps: u32,
    #[serde(default = "default_accumulation")]
    accumulate: u32,
    #[serde(default)]
    threads: u32,
    #[serde(default)]
    eval_data: Option<String>,
    #[serde(default = "default_eval_interval")]
    eval_every: u32,
    #[serde(default)]
    eval_records: u32,
    learning_rate: f32,
    rank: u32,
    beta: f32,
    context: u32,
    dimension: u32,
    feed_forward: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    seed: u32,
    memory_mib: u32,
    #[serde(default = "default_training_compute")]
    compute: String,
    #[serde(default = "default_device_memory")]
    device_memory_mib: u32,
    #[serde(default)]
    qlora: bool,
    #[serde(default)]
    qlora_gpu_mib: u32,
    #[serde(default)]
    qlora_cpu_mib: u32,
    #[serde(default)]
    qlora_recompute: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TrainStatus {
    running: bool,
    stopping: bool,
    exit_code: Option<i32>,
}

fn default_training_backend() -> String { "native".into() }
fn default_training_compute() -> String { "cpu".into() }
fn default_device_memory() -> u32 { 1024 }

fn default_accumulation() -> u32 {
    1
}

fn default_eval_interval() -> u32 { 10 }

#[cfg(test)]
mod training_tests {
    use super::*;

    #[test]
    fn trainer_safe_stop_and_failed_save() {
        let Some(executable) = std::env::var_os("FYODOR_TEST_TRAINER") else {
            eprintln!("Native process integration requires FYODOR_TEST_TRAINER");
            return;
        };
        let root = std::env::temp_dir().join(format!("fyodor-stop-test-\u{d55c}\u{ae00}-\u{1f43e}-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir(&root).unwrap();
        let data = root.join("corpus.txt");
        std::fs::write(&data, "abcabcabcabc").unwrap();
        for fail in [false, true] {
            let output = root.join(if fail { "existing.gguf" } else { "new.gguf" });
            let checkpoint = root.join(if fail { "failed-save.ckpt" } else { "saved.ckpt" });
            if fail { std::fs::write(&output, b"keep me").unwrap(); }
            let child = background_command(Path::new(&executable))
                .args(["--control-stdin", "1", "--steps", "100000", "--dimension", "16",
                    "--ff", "32", "--layers", "1", "--heads", "2", "--kv-heads", "1",
                    "--context", "16", "--accumulate", "3", "--data"])
                .arg(&data).arg("--output").arg(&output).arg("--checkpoint").arg(&checkpoint)
                .stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
            let trainer = Trainer {
                executable: PathBuf::from(&executable), child: Mutex::new(Some(TrainingProcess { child, stopping: false })),
                last_exit: Mutex::new(None), exit_waiter: AtomicBool::new(false),
                qlora_ready: AtomicBool::new(false),
                logs: Arc::new(Mutex::new(VecDeque::new())),
            };
            assert!(request_training_stop(&trainer).unwrap());
            request_training_stop(&trainer).unwrap(); // Duplicate requests never kill the child.
            let deadline = std::time::Instant::now() + Duration::from_secs(20);
            let status = loop {
                let status = collect_training_status(&trainer);
                if !status.running { break status; }
                assert!(status.stopping);
                if std::time::Instant::now() >= deadline {
                    if let Some(process) = trainer.child.lock().unwrap().as_mut() {
                        let _ = process.child.kill(); let _ = process.child.wait();
                    }
                    panic!("safe stop timed out");
                }
                std::thread::sleep(Duration::from_millis(10));
            };
            assert_eq!(status.exit_code, Some(if fail { 1 } else { 0 }));
            assert!(!status.stopping);
            assert!(!request_training_stop(&trainer).unwrap());
            assert!(std::fs::metadata(&checkpoint).unwrap().len() > 16);
            if fail { assert_eq!(std::fs::read(&output).unwrap(), b"keep me"); }
            else { assert!(std::fs::metadata(&output).unwrap().len() > 100); }
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn qlora_requires_cuda_and_respects_an_explicit_device_check() {
        for cuda in [true, false] {
            let old: TrainingCapabilities = serde_json::from_value(
                serde_json::json!({"cpu":true, "cuda":cuda})).unwrap();
            assert_eq!(old.supports_qlora(), cuda);
            assert!(serde_json::to_value(old).unwrap().get("qlora").is_none());
            for qlora in [true, false] {
                let current: TrainingCapabilities = serde_json::from_value(
                    serde_json::json!({"cpu":true, "cuda":cuda, "qlora":qlora})).unwrap();
                assert_eq!(current.supports_qlora(), cuda && qlora);
                assert_eq!(serde_json::to_value(current).unwrap()["qlora"], qlora);
            }
        }
    }

    #[test]
    fn bundled_training_capabilities() {
        if let Some(executable)=std::env::var_os("FYODOR_TEST_TRAINER") {
            let result=probe_training_capabilities(Path::new(&executable)).unwrap();assert!(result.cpu);
        }
    }

    #[test]
    fn native_cpu_trainer_accepts_desktop_arguments() {
        let Some(exe) = std::env::var_os("FYODOR_TEST_TRAINER") else { return };
        let root = std::env::temp_dir().join(format!("fyodor-train-雪-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir(&root).unwrap();
        let corpus = root.join("training text.txt");
        std::fs::write(&corpus, "a small corpus with two windows").unwrap();
        let model = root.join("native.gguf");
        let metrics = root.join("native.csv");
        let payload = serde_json::json!({
            "backend":"native", "mode":"pretrain", "data":corpus, "output":model,
            "steps":2, "learningRate":0.001, "rank":0, "beta":0.1, "threads":1,
            "context":16, "dimension":16, "feedForward":32, "layers":1,
            "heads":2, "kvHeads":1, "seed":42, "memoryMib":32, "metrics":metrics
        });
        let args = checked_training_args(serde_json::from_value(payload).unwrap()).unwrap();
        let mut child = background_command(Path::new(&exe)).args(args).stdin(Stdio::piped())
            .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        // Keep the desktop control channel open. EOF requests a graceful stop.
        let control = child.stdin.take().unwrap();
        let result = child.wait_with_output().unwrap();
        drop(control);
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        assert!(String::from_utf8_lossy(&result.stdout).contains("step=2 loss="));
        assert!(std::fs::read(model).unwrap().starts_with(b"GGUF"));
        assert_eq!(std::fs::read_to_string(metrics).unwrap().lines().count(), 3);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn native_training_and_qlora_cli_boundary() {
        let input = serde_json::json!({
            "mode":"pretrain", "data":"raw text.txt", "output":"weights.gguf",
            "steps":2, "learningRate":0.001, "rank":0, "beta":0.1,
            "context":16, "dimension":16, "feedForward":32, "layers":1,
            "heads":2, "kvHeads":1, "seed":42, "memoryMib":32,
            "checkpoint":"saved weights.ckpt", "resume":"previous.ckpt", "metrics":"metrics file.csv"
        });
        let parse = |value| checked_training_args(serde_json::from_value(value).unwrap());
        let native = parse(input.clone()).unwrap();
        assert_eq!(native[0], "--control-stdin");
        assert!(!native.contains(&"--backend".into()));
        for (key, value) in [("--metrics", "metrics file.csv"), ("--checkpoint", "saved weights.ckpt"),
                             ("--resume", "previous.ckpt"), ("--output", "weights.gguf")] {
            assert!(native.windows(2).any(|pair| pair == [key, value]));
        }
        for mode in ["cpt", "sft", "dpo"] {
            for compute in ["cpu", "cuda"] {
                for rank in [0, 16, 256] {
                    let mut tune = input.clone();
                    tune["backend"] = "native".into();
                    tune["mode"] = mode.into();
                    tune["compute"] = compute.into();
                    tune["rank"] = rank.into();
                    tune["base"] = "base model.gguf".into();
                    tune["deviceMemoryMib"] = 4096.into();
                    let args = parse(tune.clone()).unwrap();
                    assert!(!args.iter().any(|arg| arg.starts_with("--qlora") || arg == "--backend"));
                    let rank_text = rank.to_string();
                    for (key, value) in [("--mode", mode), ("--compute", compute),
                            ("--base", "base model.gguf"), ("--rank", rank_text.as_str()),
                            ("--device-memory-mib", "4096")] {
                        assert!(args.windows(2).any(|pair| pair == [key, value]));
                    }
                    tune["qlora"] = true.into();
                    tune["qloraGpuMib"] = 3072.into();
                    tune["qloraCpuMib"] = 10240.into();
                    if compute == "cuda" && rank > 0 {
                        let defaults = parse(tune.clone()).unwrap();
                        assert!(!defaults.iter().any(|arg| arg == "--qlora-recompute"));
                        tune["qloraRecompute"] = "auto".into();
                        assert_eq!(parse(tune.clone()).unwrap(), defaults);
                        for setting in ["on", "off"] {
                            tune["qloraRecompute"] = setting.into();
                            let options = parse(tune.clone()).unwrap();
                            assert!(!options.contains(&"--backend".into()));
                            assert_eq!(&options[options.len()-7..], &["--qlora", "--qlora-gpu-mib", "3072",
                                "--qlora-cpu-mib", "10240", "--qlora-recompute", setting]);
                        }
                        tune["qloraRecompute"] = "invalid".into();
                        assert!(parse(tune.clone()).is_err());
                        tune["qloraRecompute"] = "on".into();
                        tune["qloraGpuMib"] = 0.into();
                        assert!(parse(tune.clone()).is_err());
                        tune["qloraGpuMib"] = 4096.into();
                    }
                    assert!(parse(tune).is_err());
                }
            }
        }
        for (key, value) in [("backend","other"), ("mode","sft"), ("compute","auto"),
            ("checkpoint","x.npz"), ("resume","y.NPZ"), ("output","bad.npz"), ("base","model.gguf"),
            ("checkpoint","previous.ckpt"), ("metrics","weights.gguf"), ("checkpoint","raw text.txt")] {
            let mut bad = input.clone();
            bad[key] = value.into();
            assert!(parse(bad).is_err(), "accepted {key}");
        }
    }
    #[test]
    fn accumulation_deserialization_and_cli_boundary() {
        // Existing saved/UI arguments omit accumulation. Keep their meaning.
        let mut input = serde_json::json!({
            "mode":"pretrain", "data":"corpus.txt", "output":"model.gguf",
            "steps":10, "learningRate":0.001, "rank":0, "beta":0.1,
            "context":16, "dimension":16, "feedForward":32, "layers":1,
            "heads":2, "kvHeads":1, "seed":42, "memoryMib":32
        });
        let old: TrainArgs = serde_json::from_value(input.clone()).unwrap();
        assert_eq!(old.accumulate, 1);
        assert_eq!(old.threads, 0);
        assert_eq!(old.compute,"cpu");assert_eq!(old.device_memory_mib,1024);
        input["compute"]="cuda".into();input["deviceMemoryMib"]=2048.into();
        let gpu=checked_training_args(serde_json::from_value(input.clone()).unwrap()).unwrap();
        for (flag,value) in [("--compute","cuda"),("--device-memory-mib","2048")] {
            let at=gpu.iter().position(|s|s==flag).unwrap();assert_eq!(gpu[at+1],value);
        }
        input["compute"]="auto".into();assert!(checked_training_args(serde_json::from_value(input.clone()).unwrap()).is_err());
        input["compute"]="cuda".into();input["deviceMemoryMib"]=0.into();assert!(checked_training_args(serde_json::from_value(input.clone()).unwrap()).is_err());
        input["compute"]="cpu".into();input["deviceMemoryMib"]=1024.into();
        for count in [1, 7, 1024] {
            input["accumulate"] = count.into();
            let args = checked_training_args(serde_json::from_value(input.clone()).unwrap()).unwrap();
            let flag = args.iter().position(|s| s == "--accumulate").unwrap();
            assert_eq!(args[flag + 1], count.to_string());
            let control = args.iter().position(|s| s == "--control-stdin").unwrap();
            assert_eq!(args[control + 1], "1");
        }
        for count in [0, 1025] {
            input["accumulate"] = count.into();
            assert!(checked_training_args(serde_json::from_value(input.clone()).unwrap()).is_err());
        }
        for invalid in [serde_json::json!(-1), serde_json::json!(1.5)] {
            input["accumulate"] = invalid;
            assert!(serde_json::from_value::<TrainArgs>(input.clone()).is_err());
        }
        input["accumulate"] = 1.into();
        for threads in [0,1,6,64] {
            input["threads"] = threads.into();
            let args = checked_training_args(serde_json::from_value(input.clone()).unwrap()).unwrap();
            let flag = args.iter().position(|s| s == "--threads").unwrap();
            assert_eq!(args[flag+1],threads.to_string());
        }
        input["threads"] = 65.into();
        assert!(checked_training_args(serde_json::from_value(input.clone()).unwrap()).is_err());
        input["threads"] = serde_json::json!(-1);
        assert!(serde_json::from_value::<TrainArgs>(input.clone()).is_err());
        input["threads"] = 0.into();
        let old: TrainArgs = serde_json::from_value(input.clone()).unwrap();
        assert_eq!(old.eval_every,10); assert_eq!(old.eval_records,0); assert!(old.eval_data.is_none());
        assert!(!checked_training_args(old).unwrap().contains(&"--eval-data".into()));
        input["evalData"] = "validation data.tsv".into();
        input["evalEvery"] = 2.into(); input["evalRecords"] = 3.into();
        let args = checked_training_args(serde_json::from_value(input.clone()).unwrap()).unwrap();
        for (flag,value) in [("--eval-data","validation data.tsv"),("--eval-every","2"),("--eval-records","3")] {
            let i = args.iter().position(|s| s == flag).unwrap(); assert_eq!(args[i+1],value);
        }
        input["evalEvery"] = 0.into();
        assert!(checked_training_args(serde_json::from_value(input.clone()).unwrap()).is_err());
        input["evalEvery"] = serde_json::json!(-1);
        assert!(serde_json::from_value::<TrainArgs>(input).is_err());
    }
}

fn executable_name(stem: &str) -> String {
    format!("{}{}", stem, if cfg!(windows) { ".exe" } else { "" })
}

fn packaged_executable(app: &tauri::App, stem: &str) -> Option<PathBuf> {
    app.path()
        .resource_dir()
        .ok()
        .map(|p| p.join("backend").join(executable_name(stem)))
        .filter(|p| p.exists())
}

fn development_executable(stem: &str, env_name: &str) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(env_name)
        .map(PathBuf::from)
        .filter(|p| p.exists())
    {
        return Some(path);
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let name = executable_name(stem);
    [
        root.join("build-cuda").join(&name),
        root.join("build-cuda/Release").join(&name),
        root.join("build-vulkan").join(&name),
        root.join("build-cpu").join(&name),
        root.join("build-cpu/Release").join(&name),
    ]
    .into_iter()
    .find(|p| p.exists())
}

fn append_log(logs: &Logs, line: impl Into<String>) {
    if let Ok(mut entries) = logs.lock() {
        entries.push_back(line.into());
        while entries.len() > 1500 {
            entries.pop_front();
        }
    }
}

fn pipe_logs<R: std::io::Read + Send + 'static>(reader: R, logs: Logs, source: &'static str) {
    std::thread::spawn(move || {
        for line in BufReader::new(reader).lines().map_while(Result::ok) {
            append_log(&logs, format!("[{source}] {line}"));
        }
    });
}

fn spawn_backend(app: &tauri::App, logs: Logs) -> Result<Backend, String> {
    let exe = packaged_executable(app, "fyodor-backend")
        .or_else(|| development_executable("fyodor-backend", "FYODOR_BACKEND_BIN"))
        .ok_or("Fyodor backend executable was not bundled")?;
    let cwd = exe
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_default();
    let mut command = background_command(&exe);
    command.args(["--port", "0"]);
    // Shared native workspace: Rust supplies the location, C owns persistence.
    let workspace_dir = app.path().app_data_dir().map_err(|error| error.to_string())?;
    std::fs::create_dir_all(&workspace_dir).map_err(|error| error.to_string())?;
    command.env("FYODOR_STORE_PATH", workspace_dir.join("workspace.db"));
    let split = taffy_split::Preference::new(&workspace_dir, std::env::var_os("FYODOR_SPLIT").is_some());
    split.configure(&mut command);
    // CPU-only distribution builds must open the CPU provider so that
    // batched prefill is available. A runtime selection still takes priority.
    let default_compute = option_env!("FYODOR_DEFAULT_COMPUTE").unwrap_or("cuda");
    command.env(
        "NYA_COMPUTE",
        std::env::var("NYA_COMPUTE").unwrap_or_else(|_| default_compute.into()),
    );
    if std::env::args().any(|arg| arg == "--verbose")
        || std::env::var("FYODOR_VERBOSE").as_deref() == Ok("1")
    {
        command.arg("--verbose");
    }
    // Prefer the packaged compiler over a build-machine absolute path. Driver
    // loading remains the C provider's responsibility (system nvcuda.dll).
    if std::env::var_os("NYA_CUDA_NVRTC").is_none() {
        if let Some(parent) = exe.parent() {
            if let Ok(entries) = std::fs::read_dir(parent) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with("nvrtc64_") && name.ends_with(".dll") {
                        command.env("NYA_CUDA_NVRTC", entry.path());
                        break;
                    }
                }
            }
        }
    }
    let mut child = command
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Could not start {}: {e}", exe.display()))?;
    if let Some(stderr) = child.stderr.take() {
        pipe_logs(stderr, logs.clone(), "engine");
    }
    let stdout = child
        .stdout
        .take()
        .ok_or("Backend discovery pipe is unavailable")?;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let result = BufReader::new(stdout)
            .take(4096)
            .read_line(&mut line)
            .map(|_| line);
        let _ = tx.send(result);
    });
    // A cold CUDA companion may load hundreds of MiB of DLLs from disk
    // before the authenticated discovery pipe becomes ready.
    let bundled_cuda = exe.parent().is_some_and(|dir| {
        dir.join("taffy/taffy-cuda.dll").is_file() || dir.join("taffy/libtaffy-cuda.so").is_file()
    });
    let startup_seconds = match std::env::var("FYODOR_SPLIT").as_deref() {
        Ok(value) if !value.is_empty() && value != "0" => 60,
        _ if bundled_cuda || split.enabled() => 60,
        _ => 12,
    };
    let discovery = rx
        .recv_timeout(Duration::from_secs(startup_seconds))
        .map_err(|_| "Backend startup timed out".to_string())
        .and_then(|result| result.map_err(|e| e.to_string()));
    let line = match discovery {
        Ok(line) => line,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
    };
    let fields: Vec<_> = line.split_whitespace().collect();
    let valid_token = fields
        .get(3)
        .is_some_and(|token| token.len() == 64 && token.bytes().all(|c| c.is_ascii_hexdigit()));
    let port = fields
        .get(2)
        .and_then(|v| v.parse::<u16>().ok())
        .filter(|p| *p > 0);
    if fields.len() != 4
        || fields.first() != Some(&"FYODOR_READY")
        || fields.get(1) != Some(&"127.0.0.1")
        || port.is_none()
        || !valid_token
    {
        let _ = child.kill();
        let _ = child.wait();
        return Err("Backend returned an invalid discovery handshake".into());
    }
    let port = port.unwrap();
    append_log(&logs, format!("[desktop] engine ready on port {port}"));
    Ok(Backend {
        split,
        connection: Connection {
            base_url: format!("http://127.0.0.1:{port}"),
            token: fields[3].to_string(),
        },
        child: Mutex::new(Some(child)),
    })
}

#[tauri::command]
fn backend_connection(state: tauri::State<'_, Backend>) -> Connection {
    state.connection.clone()
}

#[derive(Serialize)]
struct TaffySplitPreference {
    enabled: bool,
    overridden: bool,
}

#[tauri::command]
fn taffy_split_preference(state: tauri::State<'_, Backend>) -> TaffySplitPreference {
    TaffySplitPreference { enabled: state.split.enabled(), overridden: state.split.overridden }
}

#[tauri::command]
fn set_taffy_split_preference(state: tauri::State<'_, Backend>, enabled: bool) -> Result<(), String> {
    state.split.save(enabled).map_err(|_| "Could not save the Taffy CUDA preference.".to_string())
}

#[derive(Deserialize)]
struct CompanionProvider {
    endpoint: String,
    model: String,
    token: String,
}

fn companion_profile(local: &Connection, hosted: Option<CompanionProvider>) -> Result<CompanionProvider, String> {
    let Some(profile) = hosted else {
        return Ok(CompanionProvider {
            endpoint: format!("{}/v1", local.base_url.trim_end_matches('/')),
            model: String::new(),
            token: local.token.clone(),
        });
    };
    let url = tauri::Url::parse(&profile.endpoint).map_err(|_| "Invalid Companion API URL")?;
    let host = url.host_str().unwrap_or_default();
    let loopback = host == "localhost" || host == "[::1]" ||
        host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
    if host.is_empty() || !(url.scheme() == "https" || (url.scheme() == "http" && loopback))
        || !url.username().is_empty() || url.password().is_some()
        || url.query().is_some() || url.fragment().is_some()
        || profile.model.trim().is_empty()
        || [&profile.endpoint, &profile.model, &profile.token].iter()
            .any(|s| s.len() > 8192 || s.chars().any(char::is_control))
    {
        return Err("Choose an HTTPS or loopback API base URL and a model in Settings.".into());
    }
    Ok(profile)
}

#[tauri::command]
fn launch_companion(
    state: tauri::State<'_, Backend>,
    trainer: tauri::State<'_, Trainer>,
    workspace: String,
    hosted: Option<CompanionProvider>,
) -> Result<(), String> {
    if !cfg!(windows) {
        return Err("Fyodor Companion needs Windows. Use fyodor agent for terminal access.".into());
    }
    let directory = Path::new(&workspace);
    if !directory.is_absolute() || !directory.is_dir() {
        return Err("Choose an existing workspace folder.".into());
    }
    let profile = companion_profile(&state.connection, hosted)?;
    let root = trainer.executable.parent().ok_or("Missing installation directory")?;
    let script = root.join("companions").join("Fyodor-Companion.ps1");
    let shell = PathBuf::from(std::env::var_os("SystemRoot").ok_or("Missing Windows system directory")?)
        .join("System32/WindowsPowerShell/v1.0/powershell.exe");
    if !script.is_file() || !shell.is_file() {
        return Err("The installed desktop does not include the Windows Companion launcher.".into());
    }
    // Only the packaged user interface can be launched here. Model requests
    // and action confirmations stay in the separate interactive process.
    let mut cmd = background_command(&shell);
    cmd.current_dir(root)
        .args(["-NoProfile", "-STA", "-File"]).arg(script)
        .arg("-Workspace").arg(directory)
        .env("FYODOR_API_BASE", profile.endpoint)
        .env("FYODOR_API_KEY", profile.token)
        .env("FYODOR_MODEL", profile.model)
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    let mut child = cmd.spawn().map_err(|_| "Unable to start Windows Companion")?;
    std::thread::spawn(move || { let _ = child.wait(); });
    Ok(())
}

#[test]
fn companion_profiles_keep_local_credentials_separate() {
    let local = Connection {base_url:"http://127.0.0.1:9001".into(),token:"local".into()};
    assert_eq!(companion_profile(&local,None).unwrap().endpoint,"http://127.0.0.1:9001/v1");
    let profile = |url:&str| Some(CompanionProvider {
        endpoint:url.into(), model:"test".into(), token:"remote".into(),
    });
    for url in ["https://example.org/v1","http://127.0.0.1:9090/v1"] {
        assert_eq!(companion_profile(&local,profile(url)).unwrap().token,"remote");
    }
    for url in ["http://example.org","file:///tmp","https://foo:bar@example.org","https://example.org/?token=a"] {
        assert!(companion_profile(&local,profile(url)).is_err());
    }
}

#[tauri::command]
fn runtime_logs(state: tauri::State<'_, Trainer>) -> Vec<String> {
    state
        .logs
        .lock()
        .map(|v| v.iter().cloned().collect())
        .unwrap_or_default()
}

#[tauri::command]
fn clear_runtime_logs(state: tauri::State<'_, Trainer>) {
    if let Ok(mut logs) = state.logs.lock() {
        logs.clear();
    }
}

fn checked_training_args(input: TrainArgs) -> Result<Vec<String>, String> {
    // Older clients omit this field. Explicit requests for another engine
    // must never be reinterpreted as native training.
    if input.backend != "native" {
        return Err("Only Native Fyodor training is supported".into());
    }
    if input.mode == "pretrain" && (input.rank != 0
        || input.base.as_deref().is_some_and(|s| !s.trim().is_empty())) {
        return Err("Pretraining from scratch requires rank 0 and no base model".into());
    }
    if !matches!(input.mode.as_str(), "pretrain" | "cpt" | "sft" | "dpo") {
        return Err("Unsupported training mode".into());
    }
    if input.data.trim().is_empty() || input.output.trim().is_empty() {
        return Err("Dataset and output paths are required".into());
    }
    if input.mode != "pretrain" && input.base.as_deref().unwrap_or("").trim().is_empty() {
        return Err("This training mode requires a base model".into());
    }
    if !input.output.to_ascii_lowercase().ends_with(".gguf")
        || [input.resume.as_deref(), input.checkpoint.as_deref()].into_iter().flatten()
            .any(|p| p.trim().to_ascii_lowercase().ends_with(".npz")) {
        return Err("Select a .gguf output and native Fyodor checkpoints (.ckpt)".into());
    }
    let inputs = [Some(input.data.as_str()), input.base.as_deref(), input.resume.as_deref(), input.eval_data.as_deref()];
    let outputs = [Some(input.output.as_str()), input.checkpoint.as_deref(), input.metrics.as_deref()];
    for (i, path) in outputs.iter().enumerate() {
        if let Some(path) = path.filter(|s| !s.trim().is_empty()) {
            if inputs.contains(&Some(path)) || outputs[..i].contains(&Some(path)) {
                return Err("Choose a new, separate path for each output, checkpoint and metrics file".into());
            }
        }
    }
    if input.steps == 0
        || !(1..=1024).contains(&input.accumulate)
        || input.threads > 64
        || input.eval_every == 0
        || input.rank > 256
        || input.memory_mib == 0
        || input.device_memory_mib == 0
        || !matches!(input.compute.as_str(), "cpu" | "cuda")
        || !input.learning_rate.is_finite()
        || input.learning_rate <= 0.0
        || !input.beta.is_finite()
        || input.beta <= 0.0
    {
        return Err("Training configuration is outside supported limits".into());
    }
    let mut args = Vec::<String>::new();
    if input.qlora && (input.compute != "cuda" ||
        input.rank == 0 || input.mode == "pretrain" ||
        input.qlora_gpu_mib == 0 || input.qlora_gpu_mib >= input.device_memory_mib) {
        return Err("QLoRA requires CUDA, a positive rank and a nonzero frozen GPU cache below the total GPU budget.".into());
    }
    args.extend([
        "--control-stdin".into(),
        "1".into(),
        "--mode".into(),
        input.mode,
        "--data".into(),
        input.data,
        "--output".into(),
        input.output,
        "--steps".into(),
        input.steps.to_string(),
        "--accumulate".into(),
        input.accumulate.to_string(),
        "--compute".into(),
        input.compute,
        "--device-memory-mib".into(),
        input.device_memory_mib.to_string(),
        "--threads".into(),
        input.threads.to_string(),
        "--lr".into(),
        input.learning_rate.to_string(),
        "--rank".into(),
        input.rank.to_string(),
        "--beta".into(),
        input.beta.to_string(),
        "--context".into(),
        input.context.to_string(),
        "--dimension".into(),
        input.dimension.to_string(),
        "--ff".into(),
        input.feed_forward.to_string(),
        "--layers".into(),
        input.layers.to_string(),
        "--heads".into(),
        input.heads.to_string(),
        "--kv-heads".into(),
        input.kv_heads.to_string(),
        "--seed".into(),
        input.seed.to_string(),
        "--memory-mib".into(),
        input.memory_mib.to_string(),
    ]);
    for (flag, value) in [
        ("--base", input.base),
        ("--checkpoint", input.checkpoint),
        ("--resume", input.resume),
        ("--metrics", input.metrics),
    ] {
        if let Some(value) = value.filter(|v| !v.trim().is_empty()) {
            args.extend([flag.into(), value]);
        }
    }
    if let Some(path) = input.eval_data.filter(|v| !v.trim().is_empty()) {
        args.extend(["--eval-data".into(), path, "--eval-every".into(), input.eval_every.to_string(),
                     "--eval-records".into(), input.eval_records.to_string()]);
    }
    if input.qlora {
        args.extend(["--qlora".into(),"--qlora-gpu-mib".into(),input.qlora_gpu_mib.to_string(),
                     "--qlora-cpu-mib".into(),input.qlora_cpu_mib.to_string()]);
        match input.qlora_recompute.as_deref() {
            None | Some("auto") => {}
            Some(setting @ ("on" | "off")) =>
                args.extend(["--qlora-recompute".into(), setting.into()]),
            _ => return Err("Invalid QLoRA activation setting.".into()),
        }
    }
    Ok(args)
}

#[derive(Deserialize, Serialize)]
struct TrainingCapabilities {
    cpu: bool,
    cuda: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    qlora: Option<bool>,
}

impl TrainingCapabilities {
    fn supports_qlora(&self) -> bool {
        self.cuda && self.qlora.unwrap_or(true)
    }
}

fn probe_training_capabilities(executable: &Path) -> Result<TrainingCapabilities, String> {
    let flag = "--capabilities";
    let mut child=background_command(executable).arg(flag)
        .stdout(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(|e|e.to_string())?;
    let deadline=std::time::Instant::now()+Duration::from_secs(30);
    let result=(|| {
        loop {
            if let Some(status)=child.try_wait().map_err(|e|e.to_string())? {
                if !status.success(){return Err(format!("Trainer query {flag} failed"));}
                let mut data=Vec::new();
                child.stdout.take().ok_or("Trainer response is missing")?.take(4097)
                    .read_to_end(&mut data).map_err(|e|e.to_string())?;
                if data.len()>4096{return Err("Trainer response is too large".into());}
                return serde_json::from_slice(&data).map_err(|_|"Trainer response is invalid".into());
            }
            if std::time::Instant::now()>=deadline{return Err(format!("Trainer query {flag} timed out"));}
            std::thread::sleep(Duration::from_millis(20));
        }
    })();
    if result.is_err(){let _=child.kill();let _=child.wait();}
    result
}

#[tauri::command]
async fn training_capabilities(state: tauri::State<'_, Trainer>) -> Result<TrainingCapabilities, String> {
    let executable=state.executable.clone();
    state.qlora_ready.store(false, Ordering::SeqCst);
    let devices=tauri::async_runtime::spawn_blocking(move ||probe_training_capabilities(&executable))
        .await.map_err(|e|e.to_string())??;
    state.qlora_ready.store(devices.supports_qlora(), Ordering::SeqCst);
    Ok(devices)
}

#[tauri::command]
fn start_training(state: tauri::State<'_, Trainer>, args: TrainArgs) -> Result<(), String> {
    if args.qlora && !state.qlora_ready.load(Ordering::SeqCst) {
        return Err("QLoRA is unavailable. Check devices for a compatible CUDA GPU and cuBLAS.".into());
    }
    let args = checked_training_args(args)?;
    let mut slot = state
        .child
        .lock()
        .map_err(|_| "Training state is unavailable")?;
    if slot
        .as_mut()
        .is_some_and(|process| process.child.try_wait().ok().flatten().is_none())
    {
        return Err("A training run is already active".into());
    }
    if state.exit_waiter.load(Ordering::SeqCst) {
        return Err("The app is waiting for training to save before closing".into());
    }
    append_log(
        &state.logs,
        format!("[trainer] starting {}", args.join(" ")),
    );
    let mut child = background_command(&state.executable)
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Could not start trainer: {e}"))?;
    if let Some(stdout) = child.stdout.take() {
        pipe_logs(stdout, state.logs.clone(), "trainer");
    }
    if let Some(stderr) = child.stderr.take() {
        pipe_logs(stderr, state.logs.clone(), "trainer");
    }
    *state
        .last_exit
        .lock()
        .map_err(|_| "Training state is unavailable")? = None;
    *slot = Some(TrainingProcess { child, stopping: false });
    Ok(())
}

#[tauri::command]
fn training_status(state: tauri::State<'_, Trainer>) -> TrainStatus {
    collect_training_status(&state)
}

fn collect_training_status(state: &Trainer) -> TrainStatus {
    let mut running = false;
    let mut stopping = false;
    if let Ok(mut slot) = state.child.lock() {
        if let Some(process) = slot.as_mut() {
            match process.child.try_wait() {
                Ok(None) => { running = true; stopping = process.stopping; },
                Ok(Some(status)) => {
                    let code = status.code().unwrap_or(-1);
                    if let Ok(mut exit) = state.last_exit.lock() {
                        *exit = Some(code);
                    }
                    append_log(&state.logs, format!("[trainer] exited with code {code}"));
                    *slot = None;
                }
                Err(error) => {
                    // A failed observation does not prove the child exited.
                    running = true;
                    stopping = process.stopping;
                    append_log(&state.logs, format!("[trainer] status error: {error}"));
                },
            }
        }
    } else {
        // Poisoned ownership is not evidence that it is safe to exit.
        running = true;
    }
    let exit_code = state.last_exit.lock().ok().and_then(|value| *value);
    TrainStatus { running, stopping, exit_code }
}

#[tauri::command]
fn stop_training(state: tauri::State<'_, Trainer>) -> Result<(), String> {
    request_training_stop(&state).map(|_| ())
}

fn request_training_stop(state: &Trainer) -> Result<bool, String> {
    let mut slot = state
        .child
        .lock()
        .map_err(|_| "Training state is unavailable")?;
    let Some(process) = slot.as_mut() else {
        return Ok(false);
    };
    if process.child.try_wait().map_err(|e| format!("Could not inspect trainer: {e}"))?.is_some() {
        return Ok(false);
    }
    if !process.stopping {
        let pipe = process.child.stdin.as_mut().ok_or("Trainer control pipe is unavailable")?;
        if let Err(error) = pipe.write_all(b"S") {
            // The child may finish between try_wait and the write.
            if process.child.try_wait().ok().flatten().is_some() { return Ok(false); }
            return Err(format!("Could not request a safe stop: {error}"));
        }
        process.stopping = true;
        append_log(&state.logs, "[trainer] stop requested; finishing the update and saving outputs");
    }
    Ok(true)
}

fn stop_backend(backend: &Backend) {
    if let Ok(mut stream) =
        TcpStream::connect(backend.connection.base_url.trim_start_matches("http://"))
    {
        let request = format!("POST /shutdown HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", backend.connection.token);
        let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
        let _ = stream.write_all(request.as_bytes());
    }
    if let Ok(mut guard) = backend.child.lock() {
        if let Some(mut child) = guard.take() {
            for _ in 0..20 {
                if child.try_wait().ok().flatten().is_some() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            atlas::atlas_update,
            updates::check_release,
            updates::download_release,
            backend_connection,
            taffy_split_preference,
            set_taffy_split_preference,
            launch_companion,
            runtime_logs,
            clear_runtime_logs,
            start_training,
            training_status,
            training_capabilities,
            stop_training
        ])
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if let Some(trainer) = window.app_handle().try_state::<Trainer>() {
                    if collect_training_status(&trainer).running {
                        // Keep the window and logs available during saving,
                        // including when saving fails. ExitRequested owns the
                        // single asynchronous waiter for the whole app.
                        api.prevent_close();
                        window.app_handle().exit(0);
                    }
                }
            }
        })
        .setup(|app| {
            let logs = Arc::new(Mutex::new(VecDeque::new()));
            let trainer = packaged_executable(app, "fyodor-train")
                .or_else(|| development_executable("fyodor-train", "FYODOR_TRAIN_BIN"))
                .ok_or_else(|| {
                    std::io::Error::other("Fyodor trainer executable was not bundled")
                })?;
            let backend = spawn_backend(app, logs.clone()).map_err(std::io::Error::other)?;
            app.manage(backend);
            app.manage(Trainer {
                executable: trainer,
                child: Mutex::new(None),
                last_exit: Mutex::new(None),
                qlora_ready: AtomicBool::new(false),
                exit_waiter: AtomicBool::new(false),
                logs,
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Fyodor");
    app.run(|handle, event| {
        if let RunEvent::ExitRequested { api, .. } = &event {
            if let Some(trainer) = handle.try_state::<Trainer>() {
                match request_training_stop(&trainer) {
                    Ok(true) => {
                        api.prevent_exit();
                        if !trainer.exit_waiter.swap(true, Ordering::SeqCst) {
                            let handle = handle.clone();
                            std::thread::spawn(move || {
                                let trainer = handle.state::<Trainer>();
                                let status = loop {
                                    let status = collect_training_status(&trainer);
                                    if !status.running { break status; }
                                    std::thread::sleep(Duration::from_millis(50));
                                };
                                if status.exit_code == Some(0) {
                                    handle.exit(0);
                                } else {
                                    trainer.exit_waiter.store(false, Ordering::SeqCst);
                                    append_log(&trainer.logs, "[trainer] app remains open because training/save failed; inspect the log");
                                }
                            });
                        }
                    },
                    Err(error) => {
                        api.prevent_exit();
                        append_log(&trainer.logs, format!("[trainer] close delayed: {error}"));
                    },
                    Ok(false) => {},
                }
            }
        }
        if matches!(event, RunEvent::Exit) {
            if let Some(backend) = handle.try_state::<Backend>() {
                stop_backend(&backend);
            }
        }
    })
}
