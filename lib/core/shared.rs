//! Shared helpers used by every joEdit area: running programs, reading arguments, the CLI,
//! FFmpeg (probe, frames in and out), pictures and Skia text with the built-in fonts, packs (local AI tools), AI
//! models, assets (downloaded tools), add-ons and setup, background jobs, updates and the brand kit.
//!
//! Areas use it with `use crate::core::shared::*;`, which also brings in anyhow's `Result`, `bail!`,
//! `anyhow!` and `Context`, serde's `Serialize`/`Deserialize`, serde_json's `json!`/`Value`/`Map`,
//! and `IndexMap` (a map that keeps insertion order, like a JavaScript object).
//!
//! Conventions (so ported code reads like the TypeScript it came from):
//! - File paths given by people (inputs, outputs) are `&str`/`String`; joEdit's own folders are `PathBuf`.
//! - A command answers with an `Answer` (a JSON object). Build one with `answer(value)` from any
//!   `Serialize` value (a struct, `json!({...})`, or `()` for "nothing to add").
//! - Optional fields that TypeScript left `undefined` are `Option` with
//!   `#[serde(skip_serializing_if = "Option::is_none")]`, so the JSON looks the same.
//! - Program arguments are `&[S]` where `S: AsRef<str>`; mix literals and values with `strings![...]`.

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command as Process, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub use anyhow::{Context, Error, Result, anyhow, bail};
pub use indexmap::IndexMap;
pub use serde::{Deserialize, Serialize};
pub use serde_json::{Map, Value, json};

use image::RgbaImage;
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use serde::de::DeserializeOwned;
use sha2::Digest;
use skia_safe::textlayout::{FontCollection, ParagraphBuilder, ParagraphStyle, TextShadow, TypefaceFontProvider};
use skia_safe::{Canvas, Color, FontMgr, FontStyle, Paint, Surface};

/// This joEdit's version (lib/Cargo.toml, the same as the release tag without the "v").
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The versions of the crates joEdit is built from, "anyhow 1.0.105,...,skia-safe 0.158.0,..." (Cargo.lock, by build.rs).
pub const CRATE_VERSIONS: &str = env!("JOEDIT_CRATE_VERSIONS");

/// The name people type to run joEdit (it used to be `node joedit.ts`). Messages say e.g. `joedit doctor`.
pub const CLI: &str = "joedit";

/// Strings from a mix of literals, Strings and numbers, for program arguments:
/// `ffmpeg(&strings!["-i", input, "-t", seconds, output])`. Numbers print like JavaScript's String(n) for
/// ordinary values (3.0 → "3", 0.5 → "0.5").
#[macro_export]
macro_rules! strings {
    ($($item:expr),* $(,)?) => { vec![$($item.to_string()),*] as Vec<String> };
}
pub use crate::strings;

// ---------- Folders ----------

/// The folder joEdit lives in (lib/ in a source checkout, the unpacked joEdit/ folder in a release):
/// $JOEDIT_HOME, or the first folder above the program that holds packs/joedit_pack.py.
pub static LIB: LazyLock<PathBuf> = LazyLock::new(find_lib);
/// Downloaded assets (`install <asset>`).
pub static ASSETS: LazyLock<PathBuf> = LazyLock::new(|| LIB.join(".assets"));
/// AI models (`install <model>`).
pub static MODELS: LazyLock<PathBuf> = LazyLock::new(|| LIB.join(".models"));
/// Add-ons (`joedit install <name>`, see ADD_ONS): libs/ffmpeg, libs/raylib, libs/three ... In a source checkout
/// lib/libs also holds the vendored raylib, three, fonts and gl-transitions, and the FFmpeg build.rs fetched.
pub static LIBS: LazyLock<PathBuf> = LazyLock::new(|| LIB.join("libs"));
/// joEdit's fonts as files, for what needs a path (HTML pages, Blender): written from the built-in fonts by
/// fonts_folder() (Skia and SVG pictures use the built-in bytes directly).
pub static FONTS: LazyLock<PathBuf> = LazyLock::new(|| LIBS.join("fonts"));
/// Written by `joedit setup` when it finished (it holds the version that ran it).
pub static SETUP_STAMP: LazyLock<PathBuf> = LazyLock::new(|| LIB.join(".joedit-setup"));

/// True in a source checkout (lib/, which has a Cargo.toml), false in a release folder.
pub fn is_source_checkout() -> bool {
    LIB.join("Cargo.toml").exists()
}

fn find_lib() -> PathBuf {
    if let Some(home) = std::env::var_os("JOEDIT_HOME").filter(|home| !home.is_empty()) {
        return PathBuf::from(home);
    }
    let mut exe = std::env::current_exe().unwrap_or_default();
    // A link to the program (e.g. in /usr/local/bin) counts from where the program really is.
    if cfg!(unix) {
        exe = exe.canonicalize().unwrap_or(exe);
    }
    for folder in exe.ancestors().skip(1) {
        if folder.join("packs").join("joedit_pack.py").exists() {
            return folder.to_path_buf();
        }
    }
    exe.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."))
}

/// True when two paths name the same existing file ("a.mp4", "sub/../a.mp4", a link to it, a hard link to it, or
/// other letter case on systems that ignore case).
pub fn same_file(a: &str, b: &str) -> bool {
    match (dunce::canonicalize(a), dunce::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y || file_identity(&x).is_some_and(|id| Some(id) == file_identity(&y)),
        _ => false,
    }
}

// What the file system knows a file by (device and file number), the same for every name of it (hard links too).
#[cfg(unix)]
fn file_identity(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::metadata(path).ok()?;
    Some((meta.dev(), meta.ino()))
}

#[cfg(windows)]
fn file_identity(path: &Path) -> Option<(u64, u64)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle};
    let file = fs::File::open(path).ok()?;
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: the handle is open for the whole call and `info` is a valid place to write.
    let worked = unsafe { GetFileInformationByHandle(file.as_raw_handle() as _, &mut info) };
    (worked != 0).then(|| (u64::from(info.dwVolumeSerialNumber), (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow)))
}

#[cfg(not(any(unix, windows)))]
fn file_identity(_path: &Path) -> Option<(u64, u64)> {
    None
}

/// A program's file name on this system ("ffmpeg" → "ffmpeg.exe" on Windows).
pub fn exe_name(name: &str) -> String {
    if cfg!(windows) { format!("{name}.exe") } else { name.to_string() }
}

/// The ffmpeg program: joEdit's full FFmpeg 8 (the ffmpeg add-on in libs/ffmpeg: x264/x265, VideoToolbox/NVENC,
/// libass, drawtext ...), or else one installed on this computer.
pub static FFMPEG: LazyLock<String> = LazyLock::new(|| bundled_program("ffmpeg"));
/// ffprobe, from the same FFmpeg build.
pub static FFPROBE: LazyLock<String> = LazyLock::new(|| bundled_program("ffprobe"));

// The add-on's program, or the one on the PATH. Before `joedit setup` has run in a release folder (an update from
// joEdit 3.0 leaves no ffmpeg add-on), the PATH is not used: the add-on's missing file is named, so running it
// fails with "run joedit setup" (not_installed) instead of quietly using another FFmpeg.
fn bundled_program(name: &str) -> String {
    let file = LIBS.join("ffmpeg").join(exe_name(name));
    if file.exists() || !(SETUP_STAMP.exists() || is_source_checkout()) { path_string(&file) } else { name.to_string() }
}

/// A path as a String (for program arguments and JSON).
pub fn path_string(path: impl AsRef<Path>) -> String {
    path.as_ref().to_string_lossy().into_owned()
}

/// A file in a folder, as a String: `file_in(&folder, "frame.png")`.
pub fn file_in(folder: impl AsRef<Path>, name: &str) -> String {
    path_string(folder.as_ref().join(name))
}

/// The lowercase extension of a file name, without the dot ("" if none): "Clip.MP4" → "mp4".
pub fn extension(path: &str) -> String {
    Path::new(path).extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

/// True if the file name ends in one of these extensions (lowercase, without dots).
pub fn has_extension(path: &str, extensions: &[&str]) -> bool {
    extensions.contains(&extension(path).as_str())
}

/// The system name the way Node said it (darwin, win32, linux), used in JSON and messages.
pub fn platform() -> &'static str {
    if cfg!(target_os = "macos") {
        "darwin"
    } else if cfg!(windows) {
        "win32"
    } else {
        std::env::consts::OS
    }
}

/// The processor kind the way Node said it (arm64, x64).
pub fn arch() -> &'static str {
    match std::env::consts::ARCH {
        "aarch64" => "arm64",
        "x86_64" => "x64",
        "x86" => "ia32",
        other => other,
    }
}

// ---------- Commands and answers ----------

/// Parsed command line: plain values go in `positional`, `--name value` pairs go in `flags` (in the order given).
#[derive(Debug, Clone, Default)]
pub struct Args {
    pub positional: Vec<String>,
    pub flags: IndexMap<String, String>,
}

impl Args {
    /// The n-th plain value, or "" when there is none (TypeScript's `a.positional[n]`, empty when missing).
    pub fn arg(&self, n: usize) -> &str {
        self.positional.get(n).map(String::as_str).unwrap_or("")
    }

    /// A flag's text, if it was given (a flag with no value is "true").
    pub fn flag(&self, name: &str) -> Option<&str> {
        self.flags.get(name).map(String::as_str)
    }

    /// True if the flag was given without a value or as "true" (TypeScript's `a.flags.x === "true"`).
    pub fn is_true(&self, name: &str) -> bool {
        self.flag(name) == Some("true")
    }

    /// A flag's text as an owned Option (for option structs).
    pub fn flag_string(&self, name: &str) -> Option<String> {
        self.flag(name).map(str::to_string)
    }

    /// An optional numeric flag: None when not given, an error when not a number.
    pub fn number(&self, name: &str) -> Result<Option<f64>> {
        if self.flags.contains_key(name) { number_flag(self, name).map(Some) } else { Ok(None) }
    }
}

/// Extra facts a command reports back (printed as JSON next to "ok": true).
pub type Answer = Map<String, Value>;

/// A CLI command: a short usage line and the function that runs it.
/// Every flag the command reads must appear in its usage (`run_cli` refuses the others).
#[derive(Clone)]
pub struct Command {
    pub usage: String,
    pub run: fn(&Args) -> Result<Answer>,
}

impl Command {
    pub fn new(usage: impl Into<String>, run: fn(&Args) -> Result<Answer>) -> Command {
        Command { usage: usage.into(), run }
    }
}

/// An area's commands by name, in the order they are listed.
pub type Commands = IndexMap<&'static str, Command>;

/// Turn any serializable value into a command's answer. A JSON object becomes the answer's fields;
/// `()` or null means nothing to add. Anything else is an error (answers are objects).
pub fn answer(value: impl Serialize) -> Result<Answer> {
    match serde_json::to_value(value)? {
        Value::Object(map) => Ok(map),
        Value::Null => Ok(Answer::new()),
        other => bail!("A command must answer with a JSON object, not {other}."),
    }
}

/// JSON text the way JavaScript's JSON.stringify writes it: whole numbers have no ".0" (5, not 5.0).
pub fn json_text(value: &impl Serialize) -> String {
    serde_json::to_string(&js_numbers(serde_json::to_value(value).unwrap_or(Value::Null))).unwrap_or_default()
}

/// The same, indented by 2 spaces (JSON.stringify(value, null, 2)).
pub fn json_pretty(value: &impl Serialize) -> String {
    serde_json::to_string_pretty(&js_numbers(serde_json::to_value(value).unwrap_or(Value::Null))).unwrap_or_default()
}

// Whole floating point numbers as integers, so JSON shows 5 and not 5.0 (JavaScript has one number type).
fn js_numbers(value: Value) -> Value {
    match value {
        Value::Number(n) if n.is_f64() => {
            let f = n.as_f64().unwrap_or(0.0);
            if f.fract() == 0.0 && f.abs() < 9.007_199_254_740_992e15 { Value::from(f as i64) } else { Value::Number(n) }
        }
        Value::Array(items) => Value::Array(items.into_iter().map(js_numbers).collect()),
        Value::Object(map) => Value::Object(map.into_iter().map(|(k, v)| (k, js_numbers(v))).collect()),
        other => other,
    }
}

// ---------- Running programs ----------

/// Run a program (ffmpeg, uv, blender ...) and return its stdout. "ffmpeg" and "ffprobe" mean joEdit's own.
/// Fails with an error containing stderr if the program fails.
pub fn run<S: AsRef<str>>(program: &str, args: &[S]) -> Result<String> {
    run_with(program, args, &[], None)
}

/// `run` with extra environment variables and a folder to run in (cwd lets ffmpeg filters use short
/// file names, with no "C:" to escape).
pub fn run_with<S: AsRef<str>>(program: &str, args: &[S], env: &[(&str, &str)], cwd: Option<&str>) -> Result<String> {
    run_output(program, args, env, cwd).map(|stdout| String::from_utf8_lossy(&stdout).into_owned())
}

/// Run a program and return its stdout as bytes (raw pixels, samples, encoded pictures).
pub fn run_bytes<S: AsRef<str>>(program: &str, args: &[S]) -> Result<Vec<u8>> {
    run_output(program, args, &[], None)
}

fn run_output<S: AsRef<str>>(program: &str, args: &[S], env: &[(&str, &str)], cwd: Option<&str>) -> Result<Vec<u8>> {
    run_and_listen(program, args, env, cwd).map(|(stdout, _)| stdout)
}

// What a program that succeeded wrote, and its messages (stderr).
fn run_and_listen<S: AsRef<str>>(program: &str, args: &[S], env: &[(&str, &str)], cwd: Option<&str>) -> Result<(Vec<u8>, String)> {
    let mut command = Process::new(program_path(program));
    command.args(args.iter().map(|a| a.as_ref())).envs(env.iter().copied()).stdin(Stdio::null());
    if let Some(cwd) = cwd {
        command.current_dir(cwd);
    }
    let output = output_safely(&mut command).map_err(|error| not_installed(program, error))?;
    let details = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if !output.status.success() {
        bail!("{program} failed: {}", if details.is_empty() { output.status.to_string() } else { details });
    }
    Ok((output.stdout, details))
}

/// Run a program and hand on its stdout line by line, so that a long answer is never held whole.
pub fn run_lines<S: AsRef<str>>(program: &str, args: &[S], mut each: impl FnMut(&str)) -> Result<()> {
    let (messages, stderr) = Messages::new()?;
    let mut command = Process::new(program_path(program));
    command.args(args.iter().map(|a| a.as_ref())).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(stderr);
    let mut child = spawn_safely(&mut command).map_err(|error| not_installed(program, error))?;
    let mut lines = std::io::BufReader::new(child.stdout.take().context("no pipe")?);
    let mut line = String::new();
    while lines.read_line(&mut line)? > 0 {
        each(line.trim_end());
        line.clear();
    }
    if !child.wait()?.success() {
        bail!("{program} failed: {}", messages.read().trim());
    }
    Ok(())
}

// ---------- Starting programs safely ----------
// macOS (and other systems without pipe2) cannot make a pipe and mark it private to this program in one step. A
// program started at that moment on another thread inherits the pipe's end and keeps it open, so whoever waits for
// the pipe to close (a frame reader, an encoder waiting for its last frame) waits for ever. So: every program with
// a pipe is started while holding one lock (`spawn_safely`), and messages (stderr) go to a file, not a pipe.

static SPAWNING: Mutex<()> = Mutex::new(());

/// Start a program that has pipes (stdin, stdout or stderr piped), one at a time across all threads (see above).
/// Every area that starts programs with pipes should use this instead of `Command::spawn`.
pub fn spawn_safely(command: &mut Process) -> std::io::Result<Child> {
    loop {
        let one_at_a_time = SPAWNING.lock().unwrap_or_else(|e| e.into_inner());
        if !STOPPING.load(std::sync::atomic::Ordering::SeqCst) {
            return command.spawn();
        }
        // joEdit is being stopped (see stop_now): it starts nothing new, or that would run on without it.
        drop(one_at_a_time);
        sleep_ms(1000);
    }
}

/// Start ffmpeg with a pipe for raw frames, into it or out of it (see `spawn_safely`). The command is used up, so this
/// program keeps no copy of ffmpeg's end open. On Windows the pipe holds 1 MB, not the usual 64 KB: 240 frames of 4K
/// came through in 2.5 s instead of 5.1.
pub fn spawn_with_frames(mut command: Process, into: bool) -> std::io::Result<(Child, fs::File)> {
    #[cfg(windows)]
    {
        use std::os::windows::io::{FromRawHandle, OwnedHandle};
        let (mut reader, mut writer) = (std::ptr::null_mut(), std::ptr::null_mut());
        if unsafe { windows_sys::Win32::System::Pipes::CreatePipe(&mut reader, &mut writer, std::ptr::null(), 1 << 20) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        let (reader, writer) = unsafe { (OwnedHandle::from_raw_handle(reader), OwnedHandle::from_raw_handle(writer)) };
        let ours = if into {
            command.stdin(reader);
            writer
        } else {
            command.stdout(writer);
            reader
        };
        Ok((spawn_safely(&mut command)?, fs::File::from(ours)))
    }
    #[cfg(unix)]
    {
        if into { command.stdin(Stdio::piped()) } else { command.stdout(Stdio::piped()) };
        let mut child = spawn_safely(&mut command)?;
        let ours: Option<std::os::fd::OwnedFd> = if into { child.stdin.take().map(Into::into) } else { child.stdout.take().map(Into::into) };
        Ok((child, fs::File::from(ours.ok_or_else(|| std::io::Error::other("no pipe"))?)))
    }
}

/// `Command::output()` made safe the same way: stdout through a pipe started with `spawn_safely`, stderr to a file.
pub fn output_safely(command: &mut Process) -> std::io::Result<std::process::Output> {
    let (messages, stderr) = Messages::new()?;
    let mut child = spawn_safely(command.stdout(Stdio::piped()).stderr(stderr))?;
    let mut stdout = Vec::new();
    if let Some(mut pipe) = child.stdout.take() {
        pipe.read_to_end(&mut stdout)?;
    }
    let status = child.wait()?;
    Ok(std::process::Output { status, stdout, stderr: messages.read().into_bytes() })
}

/// Where a program's messages (stderr) go: a temporary file, read once the program has ended, then deleted.
pub struct Messages {
    path: PathBuf,
}

impl Messages {
    /// A new messages file, and the Stdio to give the program as its stderr.
    pub fn new() -> std::io::Result<(Messages, Stdio)> {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("joedit-messages-{}-{n}-{}.log", std::process::id(), random_id(4)));
        let file = fs::File::create(&path)?;
        MESSAGE_FILES.lock().unwrap_or_else(|e| e.into_inner()).push(path.clone());
        Ok((Messages { path }, Stdio::from(file)))
    }

    /// What the program wrote so far.
    pub fn read(&self) -> String {
        fs::read_to_string(&self.path).unwrap_or_default()
    }
}

impl Drop for Messages {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        MESSAGE_FILES.lock().unwrap_or_else(|e| e.into_inner()).retain(|kept| *kept != self.path);
    }
}

// Messages files not deleted yet: deleted on Ctrl+C or `jobs cancel` too (see stop_now).
static MESSAGE_FILES: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Delete this half-made file when the program is stopped (Ctrl+C, `jobs cancel`).
pub fn delete_when_stopped(file: &Path) {
    MESSAGE_FILES.lock().unwrap_or_else(|e| e.into_inner()).push(file.to_path_buf());
}

fn program_path(program: &str) -> String {
    match program {
        "ffmpeg" => FFMPEG.clone(),
        "ffprobe" => FFPROBE.clone(),
        other => other.to_string(),
    }
}

pub fn not_installed(program: &str, error: std::io::Error) -> Error {
    if error.kind() == std::io::ErrorKind::NotFound && (program == "ffmpeg" || program == "ffprobe") {
        anyhow!("This needs the ffmpeg add-on (video, sound and most commands). Run: {CLI} setup")
    } else if error.kind() == std::io::ErrorKind::NotFound {
        anyhow!("\"{program}\" is not installed. Run: {CLI} doctor")
    } else {
        anyhow!("{program} failed: {error}")
    }
}

/// True if a program is in a folder on the PATH and may be run (on Windows also as .cmd, .bat ... from PATHEXT).
pub fn has_program(program: &str) -> bool {
    which::which(program).is_ok()
}

/// Run ffmpeg quietly, always overwriting the output.
pub fn ffmpeg<S: AsRef<str>>(args: &[S]) -> Result<()> {
    ffmpeg_in(args, None)
}

/// `ffmpeg` run in a folder (see `run_with`).
pub fn ffmpeg_in<S: AsRef<str>>(args: &[S], cwd: Option<&str>) -> Result<()> {
    has_frames(args, run_ffmpeg(args, cwd, None)?)
}

// Fails for a video with a picture track and nothing in it.
fn has_frames<S: AsRef<str>>(args: &[S], frames: Option<u64>) -> Result<()> {
    if frames == Some(0) && args.last().is_some_and(|output| has_extension(output.as_ref(), VIDEO_FILES)) {
        bail!("ffmpeg failed: no frame of the video came out.");
    }
    Ok(())
}

/// `ffmpeg_in` for a command that changes the time (it cuts, joins or plays faster): its picture lasts `seconds`, or the video
/// hardware failed. (For the other commands `frames_due` finds that out itself.)
pub fn ffmpeg_lasting<S: AsRef<str>>(args: &[S], cwd: Option<&str>, seconds: f64) -> Result<()> {
    has_frames(args, run_ffmpeg(args, cwd, Some(seconds))?)
}

/// `ffmpeg_in`, answering how many frames it wrote (None: no picture track), which may be none.
pub fn ffmpeg_counted<S: AsRef<str>>(args: &[S], cwd: Option<&str>) -> Result<Option<u64>> {
    run_ffmpeg(args, cwd, None)
}

// See ffmpeg_counted and ffmpeg_lasting.
fn run_ffmpeg<S: AsRef<str>>(args: &[S], cwd: Option<&str>, lasts: Option<f64>) -> Result<Option<u64>> {
    let mut all = counted_ffmpeg();
    all.extend(reading_alpha(&bt709(args)));
    let encoder = hardware_encoder(&all, &picture_of(&all)).filter(|_| lasts.map_or_else(|| says_its_end(&all), |seconds| seconds > 0.0));
    let by_hardware = encoder.as_ref().and_then(|args| ffmpeg_on_hardware(args, cwd, lasts).ok());
    let failed = encoder.is_some() && by_hardware.is_none();
    let done = by_hardware.map_or_else(|| run_and_listen("ffmpeg", &all, &[], cwd), Ok);
    if let Some(output) = args.last() {
        forget_probe(&Path::new(cwd.unwrap_or("")).join(output.as_ref()));
    }
    let (said, messages) = done?;
    // The processor could do it, so it was the hardware's fault.
    if failed {
        HARDWARE_FAILED.store(true, Ordering::SeqCst);
    }
    note_damage(args, &messages);
    Ok(written_frames(&String::from_utf8_lossy(&said)))
}

// ---------- Damaged and cut-off files ----------
// ffmpeg reads what it can of them, and says at most why it stopped.

// The first damaged file this command read. Its result never takes the place of the file (see run_cli).
static DAMAGED: Mutex<Option<String>> = Mutex::new(None);

/// Tell once that a file is damaged, and why.
pub fn note_damaged(file: &str, why: &str) {
    let mut damaged = DAMAGED.lock().unwrap_or_else(|e| e.into_inner());
    if damaged.is_none() {
        warn(&format!("\"{file}\" is damaged, and the result has only what could be read of it ({why})."));
        *damaged = Some(file.to_string());
    }
}

/// True when this command has read a damaged file: the result is shorter than that file says it is.
pub fn read_damaged() -> bool {
    DAMAGED.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

/// Tell about an input that ffmpeg could not read all of, from its messages: it starts those with the input's number, as
/// in "[in#0/matroska,webm @ ...] File ended prematurely" and "[vist#0:0/h264 @ ...] Decoding error: ..." ("aist": sound).
pub fn note_damage<S: AsRef<str>>(args: &[S], messages: &str) {
    for line in messages.lines() {
        let Some(rest) = ["[in#", "[vist#", "[aist#"].iter().find_map(|start| line.strip_prefix(start)) else { continue };
        let number: usize = rest.split(|c: char| !c.is_ascii_digit()).next().and_then(|digits| digits.parse().ok()).unwrap_or(0);
        if let Some(input) = args.windows(2).filter(|pair| pair[0].as_ref() == "-i").map(|pair| pair[1].as_ref()).nth(number) {
            // (A jump into an .mpg lands in the middle of a packet of its sound.)
            if has_extension(input, &["mpg", "mpeg", "vob"]) && args.iter().any(|arg| arg.as_ref() == "-ss") && line.contains("Error submitting packet") {
                continue;
            }
            note_damaged(input, line.rsplit("] ").next().unwrap_or(line).trim());
        }
    }
}

/// What a file really holds, whatever it says, in seconds from its start (0: it has none).
pub struct Held {
    /// When its picture begins and ends, and when its sound ends.
    pub begins: f64,
    pub picture: f64,
    pub sound: f64,
    /// When the last packet of each of its tracks ends (by the track's index), on the file's own clock, and when that begins.
    pub ends: BTreeMap<u32, f64>,
    pub start: f64,
    /// Every picture says when it is shown (in an .avi and in raw H.264 they may not).
    pub timed: bool,
    /// What ffmpeg says is wrong with it. (It can find fault with files that have nothing wrong.)
    pub complaint: String,
}

/// What a file holds: read packet by packet, without decoding (about a second for an hour of video), unless its pictures do
/// not say when they are shown.
pub fn held(input: &str, data: &Probe) -> Result<Held> {
    let mut held = packets_of(input, data)?;
    if !held.timed {
        // (ffprobe takes raw H.264 for 25 frames a second, whatever it is.) Where the last frame ends when it is decoded.
        // (The times would start again where the picture changes its size: see steady_size.)
        let (before, same_size) = data.video().and_then(steady_size).unwrap_or_default();
        let filters = [same_size, "setpts=PTS-STARTPTS".to_string()].into_iter().filter(|filter| !filter.is_empty()).collect::<Vec<_>>().join(",");
        let args = [counted_ffmpeg(), before, strings!["-i", input, "-map", "0:v:0", "-vf", filters, "-fps_mode", "passthrough", "-f", "null", "-"]].concat();
        held.picture = run("ffmpeg", &args)?.lines().rev().find_map(|line| line.strip_prefix("out_time_us=")).map_or(0.0, js_number) / 1e6;
    }
    Ok(held)
}

// `held`, without decoding anything: `picture` is right only when `timed` is true.
fn packets_of(input: &str, data: &Probe) -> Result<Held> {
    let entries = "packet=codec_type,stream_index,pts_time,dts_time,duration_time,flags:format=start_time";
    let output = output_safely(Process::new(FFPROBE.as_str()).args(["-v", "error", "-show_entries", entries, "-of", "csv", input]).stdin(Stdio::null()))?;
    let [video, audio] = [data.video(), data.audio()].map(|stream| stream.map(|s| s.index));
    let (mut begins, mut ends, mut start, mut timed) = (f64::INFINITY, BTreeMap::new(), 0.0, true);
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let fields: Vec<&str> = line.split(',').collect();
        let number = |n: usize| fields.get(n).map(|text| js_number(text)).filter(|n| n.is_finite());
        if fields[0] == "format" {
            start = number(1).unwrap_or(0.0);
            continue;
        }
        let track = fields.get(2).and_then(|text| text.parse::<u32>().ok());
        let in_picture = track.is_some() && track == video;
        timed &= !in_picture || number(3).is_some();
        // (D: a packet that is not shown.)
        let Some(time) = number(3).or(number(4)).filter(|_| !fields.get(6).is_some_and(|flags| flags.contains('D'))) else { continue };
        if in_picture {
            begins = begins.min(time);
        }
        let end = ends.entry(track.unwrap_or(0)).or_insert(0.0f64);
        *end = end.max(time + number(5).unwrap_or(0.0));
    }
    let [picture, sound] = [video, audio].map(|track| track.and_then(|track| ends.get(&track)).map_or(0.0, |end| (end - start).max(0.0)));
    let begins = if begins.is_finite() { (begins - start).max(0.0) } else { 0.0 };
    Ok(Held { begins, picture, sound, ends, start, timed, complaint: String::from_utf8_lossy(&output.stderr).trim().to_string() })
}

/// `held`, of a file that an edit puts together again: it is refused when it is cut off, before any work.
pub fn held_whole(input: &str) -> Result<Held> {
    let data = probe(input)?;
    let held = held(input, &data)?;
    if let Some(cut) = cut_off(input, &data, &held) {
        bail!("\"{input}\" is damaged: {cut}. {CLI} video convert <file> <new.mp4> keeps what can be read.");
    }
    Ok(held)
}

// How a file is cut off, or None. The one rule for all: ffmpeg finds fault with it, and one of its pictures or sounds is
// clearly shorter than the file says. Either alone is true of files with nothing wrong, and only told.
fn cut_off(input: &str, data: &Probe, held: &Held) -> Option<String> {
    // How long each track is, and says it is, from its own start (a sound can begin later than the picture).
    let mut tracks: Vec<(&str, f64, f64)> = Vec::new();
    for track in data.streams.iter().filter(|track| track.disposition.attached_pic == 0) {
        let name = if track.codec_type == "video" { "picture" } else { "sound" };
        if let Some(says) = track.duration.filter(|_| ["video", "audio"].contains(&track.codec_type.as_str())) {
            let end = held.ends.get(&track.index).copied().unwrap_or(0.0);
            tracks.push((name, (end - track.start_time.unwrap_or(held.start)).max(0.0), says.min(data.duration())));
        }
    }
    if tracks.is_empty() {
        // (Only the file says how long it is: that is for all its tracks together.)
        tracks.push(("video", held.ends.values().copied().fold(0.0, f64::max) - held.start, data.duration()));
    }
    let short = tracks.into_iter().find(|(_, there, says)| there + 0.25 < *says);
    let complaint = held.complaint.lines().last().map(|line| line.rsplit("] ").next().unwrap_or(line));
    match (short, complaint) {
        (Some((track, there, says)), Some(complaint)) => return Some(format!("its {track} is cut off after {} of {} seconds ({complaint})", round(there), round(says))),
        (Some((track, there, says)), None) => warn(&format!("\"{input}\" says that its {track} lasts {} seconds, and only {} are there: it may be cut off.", round(says), round(there))),
        (None, Some(complaint)) => warn(&format!("ffmpeg finds fault with \"{input}\", but all of its length is there ({complaint}).")),
        (None, None) => {}
    }
    None
}

// Fails when a video or sound that is about to be edited in place is cut off: the edit would take the place of what can
// perhaps still be saved.
fn may_be_replaced(file: &str) -> Result<()> {
    if let Some(cut) = how_cut_off(file)? {
        bail!("\"{file}\" is damaged: {cut}, so it is not replaced. {CLI} video convert <file> <new.mp4> keeps what can be read.");
    }
    Ok(())
}

/// How a video or sound is cut off (a download that stopped), or None when it is whole.
pub fn how_cut_off(file: &str) -> Result<Option<String>> {
    let Some(data) = probe(file).ok().filter(|data| data.duration() > 0.0 && (data.video().is_some() || data.audio().is_some())) else { return Ok(None) };
    Ok(cut_off(file, &data, &packets_of(file, &data)?))
}

/// Where the picture of a file really ends, whatever it says, in seconds from its start. That a file is cut off is told, as
/// other damage is.
pub fn real_picture_end(file: &str) -> Option<f64> {
    let data = probe(file).ok()?;
    let held = held(file, &data).ok()?;
    if let Some(cut) = cut_off(file, &data, &held) {
        note_damaged(file, &cut);
    }
    Some(held.picture).filter(|end| *end > 0.0)
}

/// The settings an ffmpeg command starts with that says only errors, and on its standard output how many frames it has
/// written (see `check_encoded`).
pub fn counted_ffmpeg() -> Vec<String> {
    strings!["-hide_banner", "-loglevel", "error", "-y", "-progress", "pipe:1", "-stats_period", "100000"]
}

// How many frames ffmpeg says it wrote. None: it wrote no picture track.
fn written_frames(said: &str) -> Option<u64> {
    said.lines().rev().find_map(|line| line.strip_prefix("frame="))?.trim().parse().ok()
}

/// ffmpeg has ended after encoding `frames` frames with these settings: fails unless every one of them is in the file.
/// Its exit code is not enough: an encoder can stop early, say why and still end as if all went well.
/// said: its standard output (see `counted_ffmpeg`).
pub fn check_encoded(args: &[String], succeeded: bool, said: &str, messages: &str, frames: u64) -> Result<()> {
    all_encoded(args, succeeded, said, messages, frames).inspect_err(|_| encoder_failed(args))
}

/// What ffmpeg made with these settings is not whole. When it was the video hardware, the processor does all that follows,
/// and run_command starts the command again.
pub fn encoder_failed(args: &[String]) {
    if is_hardware(encoder_name(args)) {
        HARDWARE_FAILED.store(true, Ordering::SeqCst);
    }
}

fn all_encoded(args: &[String], succeeded: bool, said: &str, messages: &str, frames: u64) -> Result<()> {
    let messages = messages.trim();
    if !succeeded {
        bail!("ffmpeg failed: {messages}");
    }
    let written = written_frames(said).unwrap_or(0);
    let encoder = encoder_name(args);
    // (The video hardware can also say what went wrong, and end well.)
    if written != frames || is_hardware(encoder) && messages.contains(encoder) {
        bail!("ffmpeg failed: {encoder} wrote {written} of {frames} frames. {messages}");
    }
    Ok(())
}

// Where the output's options begin in an ffmpeg command: after its last input. The ones before an input say how to read it
// (-c:v there is a decoder).
fn after_inputs(args: &[String]) -> usize {
    args.iter().rposition(|a| a == "-i").map_or(0, |at| at + 2).min(args.len())
}

fn encoder_name(args: &[String]) -> &str {
    args[after_inputs(args)..].windows(2).find(|pair| pair[0] == "-c:v").map_or("the encoder", |pair| pair[1].as_str())
}

fn is_hardware(encoder: &str) -> bool {
    encoder.ends_with("_nvenc") || encoder.ends_with("_videotoolbox")
}

const VIDEO_FILES: &[&str] = &["mp4", "m4v", "mov", "mkv", "webm", "avi"];

/// The H.264 speed preset and quality (CRF) of finished videos. Measured on 1080p footage: "faster" at CRF 17 looks
/// the same as "medium" at CRF 18 (SSIM and PSNR equal or better) and encodes 1.5 to 1.8 times faster, for 10% more bytes.
pub const FINAL_PRESET: &str = "faster";
pub const FINAL_CRF: &str = "17";

// ---------- Who encodes ----------
// Finished video is written by the computer's video hardware where there is some that is as good as x264 (FINAL_PRESET at
// FINAL_CRF) and x265: Apple's media engine (H.264) and NVIDIA's encoder (H.264, and the HEVC of films). All of joEdit's
// choices are in this section. Its rules:
//   - Everyone asks for x264; hardware_encoder puts the hardware in its place where that is better. (Only films choose for
//     themselves, with has_nvenc, nvenc_takes and nvenc: a part that NVIDIA's encoder made is another part in the cache.)
//   - The hardware may fail, but it may never cost a frame: ffmpeg_on_hardware and check_encoded count them. When it fails,
//     the processor does the same work from the start: `ffmpeg` runs its command again, and a command that hands over its
//     frames one by one runs again as a whole (run_command).
//   - The hardware never reads videos. Apple's gives other colors for interlaced ones, NVIDIA's gives frames twice when the
//     size changes on the way, and ffmpeg says nothing.
// JOEDIT_VIDEO_CPU=1 leaves all video to the processor.

// Set when the hardware failed in this run: from then on the processor does everything.
static HARDWARE_FAILED: AtomicBool = AtomicBool::new(false);

fn processor_only() -> bool {
    static ASKED: LazyLock<bool> = LazyLock::new(|| std::env::var("JOEDIT_VIDEO_CPU").is_ok_and(|v| !v.is_empty()));
    *ASKED || HARDWARE_FAILED.load(Ordering::SeqCst)
}

// The picture that is encoded, as far as it is known (0: not known).
#[derive(Default)]
struct ToEncode {
    width: u32,
    height: u32,
    pixels: f64, // of all its frames together
    drawn: bool, // see VideoOptions
    grain: f64,
}

// What an ffmpeg command makes: as big as its last scale or crop says (a side it leaves open, as in scale=-2:720, keeps the
// shape), or else as its first video; and as long as its videos together, or as its own -t says.
fn picture_of(args: &[String]) -> ToEncode {
    static SIZE: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"(?:scale|crop)=(-?\d+):(-?\d*)").expect("size pattern"));
    let filters = args[after_inputs(args)..].windows(2).find(|pair| pair[0] == "-vf").map_or("", |pair| pair[1].as_str());
    let inputs: Vec<VideoFacts> = args.windows(2).filter(|pair| pair[0] == "-i").map(|pair| video_facts(&pair[1])).collect();
    let (across, down) = inputs.iter().map(|input| (input.width, input.height)).find(|size| size.0 > 0).unwrap_or_default();
    let fitting = |side: u32, of: u32, by: u32| (f64::from(side) * f64::from(of) / f64::from(by.max(1))).round() as u32;
    let made = SIZE.captures_iter(filters).last().map(|size| (size[1].parse::<u32>().ok(), size[2].parse::<u32>().ok()));
    let (width, height) = match made {
        Some((Some(width), Some(height))) => (width, height),
        Some((Some(width), None)) => (width, fitting(width, down, across)),
        Some((None, Some(height))) => (fitting(height, across, down), height),
        _ => (across, down),
    };
    // A turned video gets its size before it is turned (see steady_size).
    let turned = SIZE.find_iter(filters).last().is_some_and(|size| filters[size.end()..].contains("transpose="));
    let (width, height) = if turned { (height, width) } else { (width, height) };
    let length = args[after_inputs(args)..].windows(2).find(|pair| pair[0] == "-t").and_then(|pair| pair[1].parse::<f64>().ok());
    let frames = match length {
        Some(seconds) => seconds * inputs.iter().map(|input| input.fps).find(|fps| *fps > 0.0).unwrap_or(0.0),
        None => inputs.iter().map(|input| input.fps * input.seconds).sum(),
    };
    ToEncode { width, height, pixels: f64::from(width) * f64::from(height) * frames, ..Default::default() }
}

// Is a side of a picture (0: not known) one that the hardware takes, and is quicker with?
fn within(side: u32, least: u32, most: u32) -> bool {
    side == 0 || (least..=most).contains(&side)
}

/// The same ffmpeg command with its finished H.264 (FINAL_PRESET, FINAL_CRF, yuv420p) written by the video hardware, or
/// None where the processor should do it: there is no hardware, the command writes something else, or x264 is quicker.
fn hardware_encoder(args: &[String], picture: &ToEncode) -> Option<Vec<String>> {
    let (inputs, output) = args.split_at(after_inputs(args));
    let has = |flag: &str, value: &str| output.windows(2).any(|pair| pair[0] == flag && pair[1] == value);
    let finished = has("-c:v", "libx264") && has("-preset", FINAL_PRESET) && has("-crf", FINAL_CRF) && has("-pix_fmt", "yuv420p");
    if !finished {
        return None;
    }
    let settings = if media_engine_takes(picture) && has_media_engine() {
        media_engine()
    } else if nvenc_is_quicker(picture) && has_nvenc("h264") {
        nvenc("h264", js_number(FINAL_CRF))
    } else {
        return None;
    };
    let mut changed = inputs.to_vec();
    let mut rest = output.iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "-c:v" => {
                rest.next();
                changed.extend(marked(settings.clone()));
            }
            // x264's own settings. (Its color tags are in `settings` too.)
            "-preset" | "-crf" | "-x264-params" => {
                rest.next();
            }
            _ => changed.push(arg.clone()),
        }
    }
    Some(changed)
}

/// For a command that starts ffmpeg itself and checks it with check_encoded: its settings, with the video hardware in them
/// where that is better. raw: the size and the number of the frames, where ffmpeg gets them bare and cannot tell.
pub fn best_encoder(args: Vec<String>, raw: Option<([u32; 2], u64)>) -> Vec<String> {
    let picture = match raw {
        Some(([width, height], frames)) => ToEncode { width, height, pixels: f64::from(width) * f64::from(height) * frames as f64, ..Default::default() },
        None => picture_of(&args),
    };
    hardware_encoder(&args, &picture).unwrap_or(args)
}

// Run an ffmpeg command that writes with the video hardware (see run_and_listen). It fails unless every frame the encoder
// should get is in the file. lasts: see ffmpeg_lasting.
fn ffmpeg_on_hardware(args: &[String], cwd: Option<&str>, lasts: Option<f64>) -> Result<(Vec<u8>, String)> {
    let (all, given) = count_given(args, "v", "{t}")?;
    let (said, messages) = run_and_listen("ffmpeg", &all, &[], cwd)?;
    all_encoded(args, true, &String::from_utf8_lossy(&said), &messages, frames_due(args, &given.read(), lasts))?;
    Ok((said, messages))
}

/// The same ffmpeg command, and a file that gets a line in this format (see FFmpeg's -stats_enc_pre_fmt) for every frame
/// that goes into its encoder of the picture ("v") or the sound ("a").
pub fn count_given(args: &[String], stream: &str, format: &str) -> Result<(Vec<String>, Messages)> {
    let given = Messages::new()?.0;
    let (output, settings) = args.split_last().context("no output")?;
    let mut all = settings.to_vec();
    all.extend(strings![format!("-stats_enc_pre:{stream}"), path_string(&given.path), format!("-stats_enc_pre_fmt:{stream}"), format, output]);
    Ok((all, given))
}

/// How many frames an ffmpeg command must write (see check_encoded) when they come from a video. given: the time of every
/// frame its encoder got, a line each (`count_given` with "{t}"). When the video hardware stops, ffmpeg may stop handing over
/// too: then there are as many more as fit before the time where the picture should end. A wrong guess of that costs only
/// time, as the processor then does the work again. lasts: see ffmpeg_lasting.
pub fn frames_due(args: &[String], given: &str, lasts: Option<f64>) -> u64 {
    let times: Vec<f64> = given.lines().map(js_number).collect();
    let count = times.len() as u64;
    if !is_hardware(encoder_name(args)) {
        return count;
    }
    let (first, last) = (times.first().copied().unwrap_or(0.0), times.last().copied().unwrap_or(0.0));
    let step = if count > 1 { (last - first) / (count - 1) as f64 } else { 1.0 / 30.0 };
    let missing = |due: f64| if due - last > 2.0 * step { js_round((due - last) / step) as u64 } else { 0 };
    count
        + match lasts {
            Some(seconds) => missing(seconds - step),
            // (What the file says may be the length of its sound. Then its last frame tells.)
            None if last_frame_due(args, step, false).map_or(0, missing) == 0 => 0,
            None => last_frame_due(args, step, true).map_or(0, missing),
        }
}

// When the last frame of an ffmpeg command's picture should come, in seconds: the last one of the video it is made from, or
// of the part of it that is read. step: from frame to frame. sure: found by reading that video, not by what the file says.
// None: not known (the filters change the time, or the picture is not that of one video).
fn last_frame_due(args: &[String], step: f64, sure: bool) -> Option<f64> {
    static OTHER_TIME: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"(^|[,\]])(setpts|select|trim|concat)=").expect("filter pattern"));
    let value = |args: &[String], flag: &str| args.windows(2).find(|pair| pair[0] == flag).map(|pair| pair[1].clone());
    let (before, output) = args.split_at(after_inputs(args));
    // Each input: its own options, and its file.
    let mut inputs = Vec::new();
    let mut from = 0;
    for at in (0..before.len()).filter(|at| before[*at] == "-i") {
        inputs.push((&before[from..at], before[at + 1].as_str()));
        from = at + 2;
    }
    // The picture comes from "-map 1:v:0" through one row of filters, or from the first input through a graph of them (from
    // "[0:v]", or "[hdr0_0]" where read_colors_right put its filter in front).
    let (source, filters) = if let Some(graph) = value(output, "-filter_complex") {
        let joined = graph.split(';').filter(|chain| chain.starts_with("[0:v") || chain.starts_with("[hdr0_") || chain.contains("]concat="));
        ("0".to_string(), joined.collect::<Vec<_>>().join(";"))
    } else {
        (value(output, "-map").unwrap_or("0".into()), value(output, "-vf").unwrap_or_default())
    };
    if OTHER_TIME.is_match(&filters) {
        return None;
    }
    let (options, file) = *inputs.get(source.split(':').next()?.parse::<usize>().ok()?)?;
    if ["-f", "-loop", "-stream_loop", "-itsoffset", "-framerate"].iter().any(|flag| options.iter().any(|option| option == flag)) {
        return None;
    }
    let mut last = if sure { held(file, &probe(file).ok()?).ok()?.picture } else { said_end(file)? } - step;
    for start in [value(options, "-ss"), value(output, "-ss")].into_iter().flatten() {
        last -= js_number(&start);
    }
    for length in [value(options, "-t"), value(output, "-t")].into_iter().flatten() {
        last = last.min(js_number(&length) - step);
    }
    if output.iter().any(|arg| arg == "-shortest") {
        for (_, file) in &inputs {
            last = last.min(Some(probe(file).ok()?.duration()).filter(|duration| *duration > 0.0)? - step);
        }
    }
    Some(last)
}

/// True when it is known how long the picture of an ffmpeg command must last. Only then can the video hardware have the work:
/// it may stop early and say nothing (see `frames_due`).
pub fn says_its_end(args: &[String]) -> bool {
    last_frame_due(args, 0.0, false).is_some()
}

// When the picture of a video ends, in seconds from the file's start, as the file says. None: it does not (a live recording).
fn said_end(file: &str) -> Option<f64> {
    let probed = probe(file).ok()?;
    let video = probed.video()?;
    video.duration.or(Some(probed.duration())).filter(|duration| *duration > 0.0).map(|duration| video.start + duration)
}

/// How long the picture of a video lasts, in seconds from the file's start: as the file says, or as its packets do (0: it has
/// no picture).
pub fn picture_end(file: &str) -> f64 {
    let Ok(probed) = probe(file) else { return 0.0 };
    let Some(video) = probed.video() else { return 0.0 };
    video.duration.map(|duration| video.start + duration).or_else(|| Some(held(file, &probed).ok()?.picture)).unwrap_or(0.0)
}

// The color tags of every video joEdit writes (see bt709), put into the stream: the hardware takes them from the frames,
// which often have none.
fn stream_tags(codec: &str) -> Vec<String> {
    strings!["-bsf:v", format!("{codec}_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1")]
}

// ----- Apple's media engine

/// True where there is a media engine: a Mac with Apple Silicon, but not a virtual machine.
fn has_media_engine() -> bool {
    static THERE: LazyLock<bool> = LazyLock::new(|| cfg!(all(target_os = "macos", target_arch = "aarch64")) && !is_virtual_mac());
    *THERE && !processor_only()
}

#[cfg(target_os = "macos")]
fn is_virtual_mac() -> bool {
    let (mut answer, mut size) = (0i32, size_of::<i32>());
    // SAFETY: `answer` is the 4 bytes that `size` says, and the name is a C string.
    let asked = unsafe { libc::sysctlbyname(c"kern.hv_vmm_present".as_ptr(), (&raw mut answer).cast(), &mut size, std::ptr::null_mut(), 0) };
    asked == 0 && answer == 1
}

#[cfg(not(target_os = "macos"))]
fn is_virtual_mac() -> bool {
    false
}

// Quality (0..100) 84 and up keeps the fine dither of soft gradients, which 83 turns into bands; there it scored at least
// as well as x264 on films, footage and drawings (PSNR, SSIM, XPSNR, mean and worst frame).
fn media_engine() -> Vec<String> {
    [strings!["-c:v", "h264_videotoolbox", "-q:v", "84", "-g", "60"], stream_tags("h264")].concat()
}

// Below this width x264 is faster, in files half as big (3,000 frames on an M5 Pro: 320 wide 0.7 against 1.4 s, 480 wide 1.1
// against 1.4, 640 wide 1.9 against 1.8, 1280 wide 7.7 against 5.2).
const MEDIA_ENGINE_FROM: u32 = 640;

// With moving grain x264's files are half as big. Strong grain it also writes faster, as good as the films here (13 s of
// 1080p full of grain: 3.1 against 4.2 s, SSIM 0.970 against 0.985). With less, the media engine wins from about 3 seconds
// of 1080p on (13 s of a film look: 1.7 against 2.5 s, SSIM 0.985 against 0.976); before that it takes longer to start than
// x264 does for the whole video (2 s of 640x360: 0.49 against 0.93 MB, and x264 is done first).
const MEDIA_ENGINE_GRAIN: f64 = 0.5;
const MEDIA_ENGINE_GRAIN_FROM: f64 = 150e6; // pixels of all frames together

fn media_engine_takes(picture: &ToEncode) -> bool {
    let grain = picture.grain == 0.0 || picture.grain < MEDIA_ENGINE_GRAIN && picture.pixels >= MEDIA_ENGINE_GRAIN_FROM;
    grain && !picture.drawn && within(picture.width, MEDIA_ENGINE_FROM, 4096) && within(picture.height, 2, 4096)
}

// ----- NVIDIA's encoder (NVENC)
// Measured on an RTX 4060 against a lossless 1080p render (clear, dark and grainy footage, gradients, text), these settings
// at QP = CRF + 1 have a better SSIM than x264 "faster" at 17 and x265 "fast" at 22 on every kind (a film: 0.9914 against
// 0.9902, HEVC 0.9888 against 0.9867), in files a third and two thirds bigger. What that took: spatial AQ (gradients, without which they fell behind), B-frames 3
// steps coarser, not ffmpeg's 5 or so (grain), and for HEVC finer colours and preset p6 (small coloured text).

/// True when NVIDIA's encoder makes this codec ("h264" or "hevc") on this computer: its driver is there and has encoded
/// a small test video (tried once, and remembered in .models/nvenc.json until the driver changes).
pub fn has_nvenc(codec: &str) -> bool {
    static READY: Mutex<Vec<(String, bool)>> = Mutex::new(Vec::new());
    if processor_only() {
        return false;
    }
    let mut ready = READY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, works)) = ready.iter().find(|(name, _)| name == codec) {
        return *works;
    }
    let works = nvidia_driver().is_some_and(|driver| {
        let file = MODELS.join("nvenc.json");
        let mut tried = read_json_quietly(&file).filter(Value::is_object).unwrap_or_else(|| json!({}));
        let stamp = format!("{driver}, ffmpeg {FFMPEG_RELEASE}");
        if tried[codec] == json!(stamp) {
            return true;
        }
        let mut args = strings!["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=320x180:d=0.2"];
        args.extend(nvenc(codec, 20.0));
        args.extend(strings!["-f", "null", "-"]);
        let works = run("ffmpeg", &args).is_ok();
        if works {
            tried[codec] = json!(stamp);
            let _ = fs::create_dir_all(&*MODELS).map(|()| write_json_file(file, &tried));
        }
        works
    });
    ready.push((codec.to_string(), works));
    works
}

// What tells one NVIDIA driver from the next (None: no driver with an encoder).
fn nvidia_driver() -> Option<String> {
    if cfg!(windows) {
        let library = Path::new(&std::env::var_os("SystemRoot")?).join("System32").join("nvEncodeAPI64.dll");
        let facts = fs::metadata(library).ok()?;
        let changed = facts.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
        return Some(format!("driver {} {}", facts.len(), changed.as_secs()));
    }
    let version = fs::read_to_string("/proc/driver/nvidia/version").ok()?;
    version.lines().next().map(str::to_string)
}

/// ffmpeg's settings for NVIDIA's encoder. codec: "h264" or "hevc" (see has_nvenc); quality: like x264's and x265's CRF.
pub fn nvenc(codec: &str, quality: f64) -> Vec<String> {
    let preset = if codec == "h264" { "p4" } else { "p6" };
    let mut args = strings!["-c:v", format!("{codec}_nvenc"), "-preset", preset, "-tune", "hq", "-rc", "constqp", "-qp", js_round(quality + 1.0).min(51.0)];
    args.extend(strings!["-spatial-aq", "1", "-bf", "3", "-b_ref_mode", "middle", "-b_qfactor", "1", "-b_qoffset", "3"]);
    args.extend(stream_tags(codec));
    if codec == "h264" {
        args.extend(strings!["-profile:v", "high"]);
    } else {
        args.extend(strings!["-qp_cb_offset", "-6", "-qp_cr_offset", "-6"]);
    }
    args
}

// Below this width x264 is faster than NVIDIA's encoder (14,400 frames: 160 wide 2.7 against 3.8 s, 240 wide 4.0 against
// 3.9, 320 wide 4.8 against 3.9). x265 never is.
const NVENC_FROM: u32 = 240;

/// The picture sizes NVIDIA's encoder is used for.
pub fn nvenc_takes(codec: &str, width: u32, height: u32) -> bool {
    let (least, most) = if codec == "h264" { (NVENC_FROM, 4096) } else { (146, 8192) };
    within(width, least, most) && within(height, 50, most)
}

// It takes 0.2 s longer to start than x264: too long for a few seconds of video, or of drawings, which compress easily
// (about 5 seconds of 1080p). Moving grain is always better here (54 frames of 1080p: 1.96 against 2.71 s, SSIM 0.971
// against 0.963). Where the length is not known (0: a list of files), 0.2 s is the most there is to lose.
fn nvenc_is_quicker(picture: &ToEncode) -> bool {
    let long = picture.grain > 0.0 || picture.pixels == 0.0 || picture.pixels >= if picture.drawn { 300e6 } else { 100e6 };
    long && nvenc_takes("h264", picture.width, picture.height)
}

/// swscale's flags (after its kernel) for colours that are rounded right between a video and RGB.
pub const EXACT_COLOURS: &str = "+accurate_rnd+full_chroma_int";

/// Every video joEdit writes is BT.709 SDR, the colors players assume for video, and says so in the file.
/// Given these tags, ffmpeg converts whatever comes in (BT.601, full-range phone video, RGB pictures and frames)
/// with the right math; without them, RGB became BT.601 and colors shifted by up to 35/255 when played.
/// HDR inputs (iPhone HLG, HDR10 PQ) are tone-mapped to SDR (`HDR_TO_SDR`) for every output with a picture,
/// stills included. H.264 is 8-bit 4:2:0 (yuv420p), which every player, phone and browser plays, unless the command
/// chose its own pixel format; .mp4/.mov start playing before they are fully downloaded (+faststart); and an H.264
/// encoder the command did not set up gets joEdit's settings (FINAL_PRESET, CRF 22: ffmpeg's medium CRF 23 quality,
/// about 1.4 times faster). Copies (-c:v copy) are left alone, and files that choose their own colors keep them.
/// Give it the whole command: the output's options alone look as if the first file among them brought the picture.
pub fn bt709<S: AsRef<str>>(args: &[S]) -> Vec<String> {
    let mut args: Vec<String> = args.iter().map(|a| a.as_ref().to_string()).collect();
    let output = args.last().cloned().unwrap_or_default();
    let options = &args[after_inputs(&args)..];
    let codec = options.windows(2).rfind(|pair| pair[0] == "-c:v" || pair[0] == "-c").map(|pair| pair[1].clone());
    let copy = codec.as_deref() == Some("copy");
    if copy || options.iter().any(|a| a == "-vn") || args.len() < 2 {
        return args;
    }
    let picture = has_extension(&output, &["gif", "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "avif"]);
    let exact = options.iter().any(|a| a == "-sws_flags");
    if picture || has_extension(&output, VIDEO_FILES) {
        read_colors_right(&mut args);
    }
    if picture && !exact {
        // swscale's quick way from a video's colours to a picture's RGB is up to 3 levels too dark on Intel and AMD.
        args.splice(args.len() - 1..args.len() - 1, strings!["-sws_flags", format!("bicubic{EXACT_COLOURS}")]);
    }
    if !has_extension(&output, VIDEO_FILES) {
        return args;
    }
    let ext = extension(&output);
    // H.264: chosen, or ffmpeg's default for these files.
    let implicit = codec.is_none() && matches!(ext.as_str(), "mp4" | "m4v" | "mov" | "mkv");
    let h264 = codec.as_deref() == Some("libx264") || implicit;
    let options = &args[after_inputs(&args)..];
    let output_has = |flag: &str| options.iter().any(|a| a == flag);
    let mut extra = Vec::new();
    if implicit {
        extra.extend(strings!["-c:v", "libx264"]);
        if !output_has("-crf") && !output_has("-b:v") && !output_has("-qp") {
            extra.extend(strings!["-crf", "22"]);
        }
    }
    if h264 && !output_has("-preset") {
        extra.extend(strings!["-preset", FINAL_PRESET]);
    }
    if h264 && !output_has("-pix_fmt") && !options.iter().any(|a| a.contains("format=yuva") || a.contains("format=yuv444")) {
        extra.extend(strings!["-pix_fmt", "yuv420p"]);
    }
    if matches!(ext.as_str(), "mp4" | "m4v" | "mov") && !output_has("-movflags") && !output_has("-f") {
        extra.extend(strings!["-movflags", "+faststart"]);
    }
    if !output_has("-colorspace") {
        extra.extend(strings!["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]);
        // H.264 also needs the tags inside the stream.
        if h264 && !output_has("-x264-params") {
            extra.extend(strings!["-x264-params", "colorprim=bt709:transfer=bt709"]);
        }
    }
    args.splice(args.len() - 1..args.len() - 1, extra);
    args
}

/// ffmpeg arguments that also read the transparency of VP8 and VP9 files (see `Stream::alpha_decoder`): the decoder
/// that can is named in front of each input that needs it. `ffmpeg` and `read_frames` do this themselves; a command
/// that starts FFMPEG on its own goes through here.
pub fn reading_alpha<S: AsRef<str>>(args: &[S]) -> Vec<String> {
    let mut all: Vec<String> = Vec::new();
    for (at, arg) in args.iter().map(AsRef::as_ref).enumerate() {
        if arg == "-i"
            && let Some(input) = args.get(at + 1).map(AsRef::as_ref).filter(|input| has_extension(input, &["webm", "mkv"]))
            && let Some(decoder) = video_facts(input).alpha_decoder
        {
            all.extend(strings!["-c:v", decoder]);
        }
        all.push(arg.to_string());
    }
    all
}

// What ffmpeg has to be told about an input, found by probing it (probe remembers every file it read).
#[derive(Debug, Clone, Default)]
struct VideoFacts {
    width: u32,
    height: u32,
    hdr: bool,
    alpha_decoder: Option<&'static str>,
    front: Option<String>, // see front_filter
    fps: f64,
    seconds: f64,
}

/// True if a file's (first) video is HDR (see `Stream::is_hdr`). Pictures, sounds and unreadable files are not.
pub fn is_hdr_file(path: &str) -> bool {
    video_facts(path).hdr
}

fn video_facts(path: &str) -> VideoFacts {
    let Ok(meta) = fs::metadata(path) else { return VideoFacts::default() };
    if !meta.is_file() || has_extension(path, &["png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff", "svg", "wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "txt", "json", "srt", "vtt", "ass", "cube"]) {
        return VideoFacts::default();
    }
    let facts = |p: Probe| {
        p.video().map(|v| VideoFacts {
            width: v.width,
            height: v.height,
            hdr: v.is_hdr(),
            alpha_decoder: v.alpha_decoder(),
            front: front_filter(v),
            fps: v.avg_fps(),
            seconds: p.duration(),
        })
    };
    probe(path).ok().and_then(facts).unwrap_or_default()
}

// The filter a video's picture goes through before any other, so its colors are read right: HDR becomes SDR, and ffmpeg is
// told the colors of a video that does not say them (it would take BT.601 for every one). `ffmpeg` and read_frames do this
// themselves; whoever starts ffmpeg another way puts it in front.
pub fn front_filter(video: &Stream) -> Option<String> {
    if video.is_hdr() {
        return Some(HDR_TO_SDR.to_string());
    }
    let yuv = video.pix_fmt.as_deref().is_some_and(|format| ["yuv", "nv", "p0"].iter().any(|start| format.starts_with(start)));
    (yuv && video.color_space.is_none()).then(|| format!("setparams=colorspace={}", video.matrix()))
}

// Put front_filter in front of the picture of every input of an ffmpeg command that needs it (see bt709). Inputs read with
// a format of their own (-f lavfi, concat lists, raw pipes) are joEdit's own. An HDR input whose picture the command
// converts itself (its filters start with zscale or tonemap) is left alone, each input on its own: an overlay of two HDR
// clips that converts only the first still gets the second converted.
fn read_colors_right(args: &mut Vec<String>) {
    let mut inputs: Vec<(usize, VideoFacts)> = Vec::new(); // (input number, facts) of each -i that needs a filter
    let mut number = 0;
    for at in 0..args.len() {
        if args[at] == "-i" && at + 1 < args.len() {
            let own_format = at >= 2 && args[at - 2] == "-f";
            let facts = if own_format { VideoFacts::default() } else { video_facts(&args[at + 1]) };
            if facts.front.is_some() {
                inputs.push((number, facts));
            }
            number += 1;
        }
    }
    if inputs.is_empty() {
        return;
    }
    let graph_at = args.iter().position(|a| a == "-filter_complex" || a == "-lavfi").map(|at| at + 1);
    if let Some(at) = graph_at.filter(|at| *at < args.len()) {
        for (n, facts) in inputs {
            if !(facts.hdr && converts_input(&args[at], n)) {
                args[at] = graph_after(&args[at], n, facts.front.as_deref().unwrap_or("null"));
            }
        }
        return;
    }
    // A plain picture: filter it if it comes from such an input (-map N:v, or else the first input).
    let output = after_inputs(args);
    let source = args[output..]
        .windows(2)
        .find(|pair| pair[0] == "-map" && !pair[1].contains(":a") && !pair[1].starts_with('['))
        .and_then(|pair| pair[1].split(':').next().and_then(|n| n.parse::<usize>().ok()))
        .unwrap_or(0);
    let Some(facts) = inputs.into_iter().find(|(n, _)| *n == source).map(|(_, facts)| facts) else { return };
    let front = facts.front.unwrap_or_default();
    match args[output..].iter().position(|a| a == "-vf" || a == "-filter:v").map(|at| output + at + 1) {
        Some(at) if at < args.len() => {
            if !(facts.hdr && (args[at].contains("tonemap") || args[at].contains("zscale"))) {
                args[at] = format!("{front},{}", args[at]);
            }
        }
        _ => {
            let end = args.len() - 1;
            args.splice(end..end, strings!["-vf", front]);
        }
    }
}

/// A filter graph with HDR_TO_SDR in front of the pictures of these inputs (see graph_after).
pub fn tone_map_graph(graph: &str, hdr_inputs: &[usize]) -> String {
    hdr_inputs.iter().fold(graph.to_string(), |graph, n| graph_after(&graph, *n, HDR_TO_SDR))
}

// A filter graph with a filter in front of input n's picture: [n:v], [n:v:0] and a bare [n] feeding a video filter read
// the filtered picture instead (split when it is used more than once).
fn graph_after(graph: &str, n: usize, filter: &str) -> String {
    let mut uses = 0;
    let mut rewritten = String::new();
    let mut rest = graph;
    while let Some(open) = rest.find('[') {
        let Some(close) = rest[open..].find(']').map(|c| open + c) else { break };
        let label = &rest[open + 1..close];
        let after = &rest[close + 1..];
        let video = label == format!("{n}:v") || label == format!("{n}:v:0") || (label == n.to_string() && !feeds_audio(after));
        rewritten.push_str(&rest[..open]);
        if video {
            rewritten.push_str(&format!("[hdr{n}_{uses}]"));
            uses += 1;
        } else {
            rewritten.push_str(&rest[open..=close]);
        }
        rest = after;
    }
    rewritten.push_str(rest);
    let outs: String = (0..uses).map(|u| format!("[hdr{n}_{u}]")).collect();
    match uses {
        0 => rewritten,
        1 => format!("[{n}:v]{filter}{outs};{rewritten}"),
        _ => format!("[{n}:v]{filter},split={uses}{outs};{rewritten}"),
    }
}

// True if a filter graph converts input n's colors itself: the filters right after its picture ([n:v], [n:v:0] or [n])
// include zscale or tonemap before the chain ends.
fn converts_input(graph: &str, n: usize) -> bool {
    [format!("[{n}:v]"), format!("[{n}:v:0]"), format!("[{n}]")].iter().any(|label| {
        graph.match_indices(label.as_str()).any(|(at, _)| {
            let chain = &graph[at + label.len()..];
            let chain = &chain[..chain.find([';', '[']).unwrap_or(chain.len())];
            chain.contains("zscale") || chain.contains("tonemap")
        })
    })
}

// True if the filter after a run of [labels] is a sound filter (atrim, amix, volume ...).
fn feeds_audio(after: &str) -> bool {
    let mut rest = after.trim_start();
    while rest.starts_with('[') {
        rest = rest.find(']').map(|c| &rest[c + 1..]).unwrap_or("").trim_start();
    }
    let name: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
    let video_a = ["alphamerge", "alphaextract", "amplify", "atadenoise", "avgblur"];
    (name.starts_with('a') && !video_a.contains(&name.as_str()))
        || ["volume", "pan", "loudnorm", "highpass", "lowpass", "equalizer", "dynaudnorm", "silenceremove", "showwaves", "showwavespic", "showspectrumpic", "ebur128", "silencedetect", "join", "channelsplit", "compand", "earwax", "extrastereo", "firequalizer", "rubberband", "sidechaincompress", "stereotools", "treble", "bass", "superequalizer", "speechnorm"].contains(&name.as_str())
}

/// Run an ffmpeg analysis filter over a file and return ffmpeg's log text.
/// Detection filters (silencedetect, blackdetect, ebur128, ...) report their findings in this log.
/// kind: "video" uses -vf, "audio" uses -af.
pub fn analyze(input: &str, kind: &str, filter: &str) -> Result<String> {
    require_file(input)?;
    // Only the stream being measured is decoded (-an / -vn): reading a big video's picture for a sound check is slow.
    let only = if kind == "video" { ["-an", "-vf"] } else { ["-vn", "-af"] };
    let mut command = Process::new(FFMPEG.as_str());
    command.args(["-hide_banner", "-nostats", "-i", input, only[0], only[1], filter, "-f", "null", "-"]).stdin(Stdio::null());
    let output = output_safely(&mut command).map_err(|error| not_installed("ffmpeg", error))?;
    let log = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        let lines: Vec<&str> = log.trim().split('\n').collect();
        bail!("ffmpeg failed: {}", lines[lines.len().saturating_sub(3)..].join(" "));
    }
    Ok(log)
}

/// Read a JSON file. A byte-order mark (Windows PowerShell adds one) is ignored, and a mistake names the file.
pub fn read_json(path: &str) -> Result<Value> {
    let bytes = fs::read(require_file(path)?)?;
    let text = String::from_utf8_lossy(&bytes);
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    serde_json::from_str(text).map_err(|error| anyhow!("{path} is not valid JSON ({error})."))
}

/// Read a JSON file into a type (a movie, a score, a design ...). Wrong fields name the file.
pub fn read_json_as<T: DeserializeOwned>(path: &str) -> Result<T> {
    serde_json::from_value(read_json(path)?).map_err(|error| anyhow!("{path}: {error}"))
}

/// Write a JSON file in one step (a reader never sees half of it). Every write has a temporary file of its own, so
/// threads and programs writing the same file at once never mix their text.
pub fn write_json_file(path: impl AsRef<Path>, data: &impl Serialize) -> Result<()> {
    write_text_file(path, &json_text(data))
}

/// Write a text file in one step, like write_json_file. As with any other write, a link stays a link (the file it points
/// at gets the text), the file keeps its permissions, and a read-only file is left alone.
pub fn write_text_file(path: impl AsRef<Path>, text: &str) -> Result<()> {
    let path = PathBuf::from(link_target(&path_string(path)));
    let failed = |error: std::io::Error| anyhow!("Could not write {}: {error}", path.display());
    let now = fs::metadata(&path).ok().map(|file| file.permissions());
    // Whether this user may write it only the system knows (its owner, groups, access lists), so it is asked first.
    if now.is_some() && fs::OpenOptions::new().write(true).open(&path).is_err_and(|error| error.kind() == std::io::ErrorKind::PermissionDenied) {
        bail!("Could not write {}: the file is read-only.", path.display());
    }
    let temporary = PathBuf::from(format!("{}.{}-{}.tmp", path.display(), std::process::id(), random_id(8)));
    let write = || {
        let mut file = fs::File::create(&temporary)?;
        if let Some(now) = &now {
            fs::set_permissions(&temporary, now.clone())?; // before the text, which not everyone may read
        }
        file.write_all(text.as_bytes())
    };
    match write() {
        Ok(()) => put_in_place(&temporary, &path).map_err(failed),
        // The folder takes no new files, but this one may be written.
        Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied && now.is_some() => fs::write(&path, text).map_err(failed),
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            Err(failed(error))
        }
    }
}

// Give a file written under a temporary name its real one. Windows refuses while another program (a virus scanner, say)
// reads either of them: try again for a second.
fn put_in_place(temporary: &Path, path: &Path) -> std::io::Result<()> {
    rename_when_free(temporary, path).inspect_err(|_| {
        let _ = fs::remove_file(temporary);
    })
}

// A file could not be moved or replaced: another program has it open (or it is locked).
fn in_use(error: &std::io::Error) -> bool {
    error.kind() == std::io::ErrorKind::PermissionDenied || cfg!(windows) && error.raw_os_error() == Some(32)
}

fn rename_when_free(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut tries = 0;
    loop {
        let Err(error) = fs::rename(from, to) else { return Ok(()) };
        if !in_use(&error) || tries == 50 {
            return Err(error);
        }
        tries += 1;
        sleep_ms(20);
    }
}

/// Give a finished file its name: a rename, or onto another drive a copy that gets its name when it is whole. On Windows
/// nobody can replace a file while a program has it open. When that is another joEdit that made the same thing, its file is
/// as good: `same` says whether the one that is there is. Otherwise this waits, for a few seconds. Answers whether the
/// file was put there; when not, the one that was there is used, and `from` is gone.
pub fn move_into_place(from: &str, to: &str, same: impl Fn() -> bool) -> Result<bool> {
    let mut part = from.to_string();
    let mut tries = 0;
    let put = loop {
        let Err(error) = rename_when_free(Path::new(&part), Path::new(to)) else { break Ok(true) };
        if error.kind() == std::io::ErrorKind::CrossesDevices && part == from {
            part = temporary_sibling(to);
            let copied = fs::File::create_new(&part).and_then(|mut copy| std::io::copy(&mut fs::File::open(from)?, &mut copy));
            if let Err(error) = copied {
                break Err(error);
            }
            continue;
        }
        if Path::new(to).is_file() && same() {
            break Ok(false);
        }
        tries += 1;
        if tries == 5 || !in_use(&error) {
            break Err(error);
        }
    };
    if part != from {
        let _ = fs::remove_file(&part); // (gone already when it got its name)
    }
    let put = put.map_err(|error| if in_use(&error) { anyhow!("Could not write {to}: {error}. Is it locked, or open in another program?") } else { anyhow!("Could not write {to}: {error}") })?;
    if part != from || !put {
        let _ = fs::remove_file(from);
    }
    Ok(put)
}

/// Whether two files hold the same bytes.
pub fn same_bytes(a: &str, b: &str) -> bool {
    let size = |file: &str| fs::metadata(file).map(|meta| meta.len()).ok();
    size(a).is_some() && size(a) == size(b) && matches!((sha256_of(Path::new(a)), sha256_of(Path::new(b))), (Ok(a), Ok(b)) if a == b)
}

/// Write a command's output with `write`, then give it and `others` (new file, its real name) their names together: all
/// of them or none, with the old files as they were when one can't be replaced (locked, or open in another program on
/// Windows).
pub fn replace_together(output: &str, write: impl FnOnce(&str) -> Result<()>, others: &[(PathBuf, PathBuf)]) -> Result<()> {
    let named = final_output(output);
    let real = link_target(&named);
    // run_cli already gave the command a temporary name for its output; called from Rust it gets one here.
    let new = if named == output { temporary_sibling(&real) } else { output.to_string() };
    let clean_up = |error: anyhow::Error| {
        let _ = fs::remove_file(&new);
        error
    };
    write(&new).map_err(clean_up)?;
    // Whoever stops the program now waits for this lock (see stop_now), so it never ends halfway.
    let _whole = TEMPORARY_OUTPUT.lock().unwrap_or_else(|e| e.into_inner());
    let mut all = vec![(PathBuf::from(&new), PathBuf::from(&real))];
    all.extend_from_slice(others);
    swap_in(&all).map_err(clean_up)?;
    forget_probe(Path::new(&real));
    Ok(())
}

// First every old file is moved aside, which shows that it can be replaced; then the new ones get their names.
fn swap_in(files: &[(PathBuf, PathBuf)]) -> Result<()> {
    let mut aside: Vec<(PathBuf, &PathBuf)> = Vec::new();
    let mut placed: Vec<&PathBuf> = Vec::new();
    let mut swap = || -> Result<()> {
        for (_, real) in files.iter().filter(|(_, real)| fs::symlink_metadata(real).is_ok()) {
            if real.is_dir() {
                bail!("Could not write {}: a folder has that name.", real.display());
            }
            let old = PathBuf::from(temporary_sibling(&path_string(real)));
            rename_when_free(real, &old).with_context(|| format!("Could not replace {} (is it locked, or open in another program?)", real.display()))?;
            aside.push((old, real));
        }
        for (new, real) in files {
            rename_when_free(new, real).with_context(|| format!("Could not write {}", real.display()))?;
            placed.push(real);
        }
        Ok(())
    };
    let Err(mut error) = swap() else {
        for (old, _) in &aside {
            let _ = fs::remove_file(old);
        }
        return Ok(());
    };
    for real in placed {
        let _ = fs::remove_file(real);
    }
    for (old, real) in &aside {
        if rename_when_free(old, real).is_err() {
            error = error.context(format!("The old {} could not get its name back: it is {}", real.display(), old.display()));
        }
    }
    Err(error)
}

/// Whether two paths, there or not, name the same file (upper and lower case count as the same: most disks see them so).
pub fn same_place(a: &Path, b: &Path) -> bool {
    let place = |path: &Path| {
        let folder = std::path::absolute(path).ok()?.parent().map(Path::to_path_buf)?;
        let folder = dunce::canonicalize(&folder).unwrap_or(folder);
        Some(path_string(folder.join(path.file_name()?)).to_lowercase())
    };
    place(a).is_some_and(|a| Some(a) == place(b)) || same_file(&path_string(a), &path_string(b))
}

fn read_json_quietly(path: impl AsRef<Path>) -> Option<Value> {
    // Missing, or being written this moment.
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// One line of an ffmpeg concat list. Quotes in the path are escaped, so "O'Brien/clip.mp4" works.
pub fn concat_line(path: &str) -> String {
    format!("file '{}'", path.replace('\'', "'\\''"))
}

/// Create a temporary folder, give it to `work`, and always delete it afterwards.
pub fn with_temp_dir<T>(work: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    with_temp_dir_in(&std::env::temp_dir(), "joedit-", work)
}

/// The same in a folder of your choice, so files made there get their real place in it without being copied.
pub fn with_temp_dir_in<T>(parent: &Path, prefix: &str, work: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    let folder = make_temp_dir_in(parent, prefix)?;
    let result = work(&folder);
    remove_folder(&folder);
    result
}

// Temporary folders this program made and has not deleted yet: deleted on Ctrl+C or `jobs cancel` too (see stop_now).
static TEMP_FOLDERS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// A new empty folder in the system's temporary folder (mkdtemp). The caller deletes it (with `remove_folder`);
/// if the program is stopped first, it is deleted then.
pub fn make_temp_dir(prefix: &str) -> Result<PathBuf> {
    make_temp_dir_in(&std::env::temp_dir(), prefix)
}

fn make_temp_dir_in(parent: &Path, prefix: &str) -> Result<PathBuf> {
    for _ in 0..20 {
        let folder = parent.join(format!("{prefix}{}", random_id(6)));
        match fs::create_dir(&folder) {
            Ok(()) => {
                TEMP_FOLDERS.lock().unwrap_or_else(|e| e.into_inner()).push(folder.clone());
                remember_temporary(&folder);
                return Ok(folder);
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
    bail!("Could not make a temporary folder.")
}

/// Delete a folder and everything in it, trying again for a moment (Windows keeps files locked briefly).
pub fn remove_folder(folder: &Path) {
    TEMP_FOLDERS.lock().unwrap_or_else(|e| e.into_inner()).retain(|kept| kept != folder);
    for _ in 0..6 {
        if fs::remove_dir_all(folder).is_ok() || !folder.exists() {
            return;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

// ---------- Numbers and time ----------

/// Seconds as a readable timestamp: 75.5 → "1:15.5".
pub fn format_time(seconds: f64) -> String {
    let minutes = (seconds / 60.0).floor();
    let rest = to_fixed(seconds - minutes * 60.0, 1);
    format!("{minutes}:{rest:0>4}")
}

/// A number with a fixed count of decimals, rounded like JavaScript's toFixed (1.25 → "1.3").
pub fn to_fixed(value: f64, decimals: i32) -> String {
    let factor = 10f64.powi(decimals);
    let rounded = (value.abs() * factor + 0.5).floor() / factor * value.signum();
    format!("{rounded:.0$}", decimals.max(0) as usize)
}

/// JavaScript's Math.round: halves go up (2.5 → 3, -2.5 → -2).
pub fn js_round(value: f64) -> f64 {
    (value + 0.5).floor()
}

/// Round a number to 2 decimals so JSON output stays short and readable.
pub fn round(value: f64) -> f64 {
    round_to(value, 2)
}

/// Round a number to a few decimals.
pub fn round_to(value: f64, decimals: i32) -> f64 {
    let factor = 10f64.powi(decimals);
    js_round(value * factor) / factor
}

/// The nearest even number (at least 2): video sizes must be even.
pub fn even(value: f64) -> u32 {
    (js_round(value / 2.0) * 2.0).max(2.0) as u32
}

/// Text as a number the way JavaScript's Number() reads it ("" → 0, " 12 " → 12, "0x10" → 16, "abc" → NaN).
pub fn js_number(text: &str) -> f64 {
    let text = text.trim();
    if text.is_empty() {
        return 0.0;
    }
    if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        return i64::from_str_radix(hex, 16).map(|n| n as f64).unwrap_or(f64::NAN);
    }
    match text {
        "Infinity" | "+Infinity" => f64::INFINITY,
        "-Infinity" => f64::NEG_INFINITY,
        _ if text.chars().any(|c| c.is_ascii_alphabetic() && c != 'e' && c != 'E') => f64::NAN,
        _ => text.parse().unwrap_or(f64::NAN),
    }
}

/// Milliseconds since 1970 (JavaScript's Date.now()).
pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// The time now as ISO 8601 in UTC, like JavaScript's new Date().toISOString(): "2026-12-04T13:55:41.123Z".
pub fn iso_now() -> String {
    iso_time(now_ms())
}

/// A moment (milliseconds since 1970) as ISO 8601 in UTC.
pub fn iso_time(ms: u64) -> String {
    let (days, rest) = ((ms / 86_400_000) as i64, ms % 86_400_000);
    // Days since 1970 to a calendar date (Howard Hinnant's civil_from_days).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let (h, m, s, milli) = (rest / 3_600_000, rest / 60_000 % 60, rest / 1000 % 60, rest % 1000);
    format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}.{milli:03}Z")
}

/// A random number (each program run gets a fresh random seed from the system).
pub fn random_u64() -> u64 {
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
    hasher.finish()
}

/// A number in base 36 (JavaScript's n.toString(36)).
pub fn base36(mut n: u64) -> String {
    let digits = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut out = Vec::new();
    loop {
        out.push(digits[(n % 36) as usize]);
        n /= 36;
        if n == 0 {
            break;
        }
    }
    out.reverse();
    String::from_utf8(out).unwrap_or_default()
}

/// Random letters and digits (like Math.random().toString(36).slice(2, 2 + length)).
pub fn random_id(length: usize) -> String {
    let mut id = String::new();
    while id.len() < length {
        id.push_str(&base36(random_u64()));
    }
    id[..length].to_string()
}

/// Wait a moment.
pub fn sleep_ms(ms: u64) {
    std::thread::sleep(Duration::from_millis(ms));
}

// ---------- Reading media files ----------

/// A media file's streams and format, in the same shape (and JSON) ffprobe prints, read by joEdit's ffprobe.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Probe {
    pub streams: Vec<Stream>,
    pub format: Format,
}

/// One stream of a media file. Width and height are as shown: a phone video recorded upright (rotated 90°)
/// reports a tall size, and `rotation` says how it was turned.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stream {
    pub index: u32,
    pub codec_type: String, // "video", "audio", "subtitle", "data", "attachment"
    pub codec_name: String, // "h264", "aac", "png" ...
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pix_fmt: Option<String>, // video only, e.g. "yuv420p"
    pub width: u32,
    pub height: u32,
    pub rotation: i32,
    pub r_frame_rate: String, // a fraction like "30000/1001"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<String>, // audio only, e.g. "48000"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channels: Option<u32>, // audio only
    /// Audio only: bits in a sample (16, 24, 32), for formats that keep whole samples (None: MP3, AAC ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bits: Option<u32>,
    /// Audio only: its speakers, as FFmpeg names them ("stereo", "quad", "5.1(side)"), when the file says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<String>,
    /// When it starts, in seconds after the first of the file's streams (a phone's sound can start after its picture).
    #[serde(default)]
    pub start: f64,
    pub disposition: Disposition,
    /// The average frame rate, a fraction like "30000/1001" (phone video with a changing rate: lower than r_frame_rate).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub avg_frame_rate: String,
    /// This stream's own length in seconds, when the file says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// When it starts in its file, in seconds (sound and picture can start apart).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_time: Option<f64>,
    /// The steps its times are counted in, in seconds (0.01 in a GIF).
    #[serde(skip)]
    pub time_step: f64,
    /// How many frames it has, when the file says (.mp4 and .mov do).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<u64>,
    /// The file has its picture turned or mirrored when it is shown.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub turned: bool,
    /// The ffmpeg filter that does that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upright: Option<String>,
    /// How the picture's light is stored: "bt709", "smpte2084" (HDR10, PQ), "arib-std-b67" (HLG: iPhone HDR) ...
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_transfer: Option<String>,
    /// The picture's color primaries: "bt709", "bt2020" ...
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_primaries: Option<String>,
    /// How its YUV is mixed from red, green and blue: "bt709", "smpte170m" (BT.601), "bt2020nc" ...
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_space: Option<String>,
    /// "tv" (black is 16) or "pc" (full range: black is 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_range: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Disposition {
    pub attached_pic: u8, // 1 = cover art inside a music file (not a real video)
    #[serde(default)]
    pub default: u8, // 1 = players take this track when a file has several
}

/// The ffmpeg filters that turn HDR video (PQ or HLG, BT.2020) into the SDR BT.709 picture every other step and
/// player expects: light is made linear with HDR reference white (203 nits) as 1.0, colors are moved into BT.709,
/// highlights above 70% are rolled off smoothly (mobius), and the result is 8-bit 4:2:0 BT.709.
pub const HDR_TO_SDR: &str = "zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=mobius:param=0.7:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Format {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>, // seconds (None for single pictures)
    pub format_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_time: Option<f64>, // when its first stream starts, in the file's own seconds
}

impl Probe {
    /// The first video stream (cover art counts too; check `disposition.attached_pic`).
    pub fn video(&self) -> Option<&Stream> {
        self.streams.iter().find(|s| s.codec_type == "video")
    }
    /// The first audio stream.
    pub fn audio(&self) -> Option<&Stream> {
        self.streams.iter().find(|s| s.codec_type == "audio")
    }
    /// The length in seconds (0 when unknown).
    pub fn duration(&self) -> f64 {
        self.format.duration.unwrap_or(0.0)
    }
}

impl Stream {
    /// Frames per second from r_frame_rate ("30000/1001" → 29.97; 0 when unknown).
    pub fn fps(&self) -> f64 {
        fraction(&self.r_frame_rate)
    }

    /// The average frames per second (avg_frame_rate; r_frame_rate's when unknown).
    pub fn avg_fps(&self) -> f64 {
        let average = fraction(&self.avg_frame_rate);
        if average > 0.0 { average } else { self.fps() }
    }

    /// True if the frame rate changes inside the video (phones do this): the average is clearly below the stated rate.
    pub fn is_vfr(&self) -> bool {
        let (rate, average) = (self.fps(), fraction(&self.avg_frame_rate));
        rate > 0.0 && average > 0.0 && (rate - average).abs() / rate > 0.01
    }

    /// True if the picture has see-through parts (or can have them): yuva420p, rgba, gbrap, ya8 ...
    pub fn has_alpha(&self) -> bool {
        let format = self.pix_fmt.as_deref().unwrap_or("");
        ["yuva", "gbrap", "ya", "rgba", "bgra", "argb", "abgr"].iter().any(|start| format.starts_with(start))
    }

    /// The decoder that reads this video's transparency, when ffmpeg's own does not: VP8 and VP9 keep it beside the
    /// picture, and only libvpx reads that.
    pub fn alpha_decoder(&self) -> Option<&'static str> {
        match self.codec_name.as_str() {
            "vp8" if self.has_alpha() => Some("libvpx"),
            "vp9" if self.has_alpha() => Some("libvpx-vp9"),
            _ => None,
        }
    }

    /// The matrix the video's colors were stored with, as ffprobe names it: what the file says, or else what players take:
    /// BT.2020 for HDR, BT.709 for HD, BT.601 for smaller video.
    pub fn matrix(&self) -> &str {
        let hd = self.width.max(self.height) >= 1280 || self.width.min(self.height) > 576;
        match &self.color_space {
            Some(told) => told,
            None if self.is_hdr() => "bt2020nc",
            None if hd => "bt709",
            None => "smpte170m",
        }
    }

    /// True when black is 0 and white the highest value, as in pictures.
    pub fn is_full_range(&self) -> bool {
        self.color_range.as_deref() == Some("pc") || self.pix_fmt.as_deref().is_some_and(|format| format.starts_with("yuvj"))
    }

    /// The layout of the frames that read_frames gives of this video with `yuv`: its own 4:2:0 colour, with 8 bits or more.
    /// (HDR is that after its tone-map.) None: it holds other colour, or see-through parts.
    pub fn yuv_frames(&self) -> Option<&'static str> {
        let kind = self.pix_fmt.as_deref()?;
        let deep = ["yuv420p9", "yuv420p1", "p010", "p012", "p016"].iter().any(|start| kind.starts_with(start));
        match kind {
            _ if self.has_alpha() => None,
            _ if self.is_hdr() => Some("yuv420p"),
            "yuv420p" | "yuvj420p" | "nv12" => Some("yuv420p"),
            _ => deep.then_some("yuv420p10le"),
        }
    }

    /// True for HDR video (PQ or HLG light): it needs `HDR_TO_SDR` before anything shows it as SDR.
    pub fn is_hdr(&self) -> bool {
        matches!(self.color_transfer.as_deref(), Some("smpte2084" | "arib-std-b67"))
    }
}

// "30000/1001" → 29.97 (0 when unknown).
fn fraction(text: &str) -> f64 {
    let mut parts = text.split('/').map(js_number);
    let (num, den) = (parts.next().unwrap_or(0.0), parts.next().unwrap_or(1.0));
    if den != 0.0 && num.is_finite() && den.is_finite() { num / den } else { 0.0 }
}

// Every file read by `probe` in this run, by its absolute path, with what the file was then.
static PROBED: LazyLock<Mutex<HashMap<PathBuf, (FileState, Probe)>>> = LazyLock::new(Default::default);

// Tells a file from another one at the same path, also when both have the same length and time: which file it is on the
// disk, and when it last changed in any way, which programs do not set back along with the time it was written.
#[derive(PartialEq)]
struct FileState {
    length: u64,
    written: Option<SystemTime>,
    identity: Option<(u64, u64)>,
    changed: (i64, i64),
}

fn file_state(path: &Path) -> Option<FileState> {
    let meta = fs::metadata(path).ok()?;
    #[cfg(unix)]
    let changed = (std::os::unix::fs::MetadataExt::ctime(&meta), std::os::unix::fs::MetadataExt::ctime_nsec(&meta));
    #[cfg(windows)]
    let changed = (change_time(path)?, 0); // (not known: the file is probed every time)
    Some(FileState { length: meta.len(), written: meta.modified().ok(), identity: file_identity(path), changed })
}

#[cfg(windows)]
fn change_time(path: &Path) -> Option<i64> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{FILE_BASIC_INFO, FileBasicInfo, GetFileInformationByHandleEx};
    let file = fs::File::open(path).ok()?;
    let mut info: FILE_BASIC_INFO = unsafe { std::mem::zeroed() };
    // SAFETY: the handle is open for the whole call, and `info` is a valid place to write as many bytes as are asked for.
    let worked = unsafe { GetFileInformationByHandleEx(file.as_raw_handle() as _, FileBasicInfo, (&raw mut info).cast(), size_of::<FILE_BASIC_INFO>() as u32) };
    (worked != 0 && info.ChangeTime != 0).then_some(info.ChangeTime)
}

/// Read a media file's streams and format. Every file is read once per run, and again when it changed or was replaced:
/// one command asks about the same file up to 60 times, and each time a program had to be started for it.
pub fn probe(input: &str) -> Result<Probe> {
    require_file(input)?;
    let path = std::path::absolute(input)?;
    let before = file_state(&path);
    if let Some((state, known)) = PROBED.lock().unwrap_or_else(|e| e.into_inner()).get(&path)
        && Some(state) == before.as_ref()
    {
        return Ok(known.clone());
    }
    let found = probe_now(input)?;
    // A file that changed while it was read (it is still being written) is read again the next time.
    if let Some(state) = before.filter(|state| file_state(&path).as_ref() == Some(state)) {
        PROBED.lock().unwrap_or_else(|e| e.into_inner()).insert(path, (state, found.clone()));
    }
    Ok(found)
}

// joEdit has just written this file: whatever was known about its path is old.
fn forget_probe(path: &Path) {
    if let Ok(path) = std::path::absolute(path) {
        PROBED.lock().unwrap_or_else(|e| e.into_inner()).remove(&path);
    }
}

fn probe_now(input: &str) -> Result<Probe> {
    let mut command = Process::new(FFPROBE.as_str());
    command.args(["-v", "error", "-print_format", "json", "-show_streams", "-show_format", input]).stdin(Stdio::null());
    let output = output_safely(&mut command).map_err(|error| not_installed("ffprobe", error))?;
    let data: Value = serde_json::from_slice(&output.stdout).unwrap_or(Value::Null);
    if !output.status.success() || data.get("format").is_none() {
        let why = String::from_utf8_lossy(&output.stderr).trim().to_string();
        bail!("Cannot read \"{input}\" as a picture, video or sound ({}).", why.trim_start_matches(&format!("{input}: ")));
    }
    let text = |value: &Value| value.as_str().map(str::to_string);
    let mut streams = Vec::new();
    for s in data["streams"].as_array().into_iter().flatten() {
        let codec_type = text(&s["codec_type"]).unwrap_or_default();
        // Rotation is stored as a display matrix; ffprobe gives its angle.
        let rotation = s["side_data_list"]
            .as_array()
            .into_iter()
            .flatten()
            .find_map(|side| side["rotation"].as_f64())
            .map(|angle| js_round(angle) as i32)
            .unwrap_or(0);
        let sideways = rotation.abs() % 180 == 90;
        let (width, height) = (s["width"].as_u64().unwrap_or(0) as u32, s["height"].as_u64().unwrap_or(0) as u32);
        // See-through VP8 and VP9: ffprobe says yuv420p, and only the file's alpha_mode tells (see alpha_decoder).
        let beside = s["tags"].as_object().is_some_and(|tags| tags.iter().any(|(name, value)| name.eq_ignore_ascii_case("alpha_mode") && value == "1"));
        let pix_fmt = text(&s["pix_fmt"]).map(|format| if beside && format.starts_with("yuv4") { format.replacen("yuv", "yuva", 1) } else { format });
        streams.push(Stream {
            index: s["index"].as_u64().unwrap_or(0) as u32,
            codec_name: text(&s["codec_name"]).unwrap_or_default(),
            pix_fmt: pix_fmt.filter(|_| codec_type == "video"),
            width: if sideways { height } else { width },
            height: if sideways { width } else { height },
            rotation,
            r_frame_rate: text(&s["r_frame_rate"]).unwrap_or_else(|| "0/1".to_string()),
            sample_rate: text(&s["sample_rate"]),
            channels: s["channels"].as_u64().map(|c| c as u32),
            bits: text(&s["bits_per_raw_sample"]).map(|b| js_number(&b) as u32).or(s["bits_per_sample"].as_u64().map(|b| b as u32)).filter(|b| *b > 0 && codec_type == "audio"),
            layout: text(&s["channel_layout"]).filter(|name| name != "unknown"),
            start: s["start_time"].as_str().zip(data["format"]["start_time"].as_str()).map_or(0.0, |(stream, file)| (js_number(stream) - js_number(file)).max(0.0)),
            disposition: Disposition { attached_pic: s["disposition"]["attached_pic"].as_u64().unwrap_or(0) as u8, default: s["disposition"]["default"].as_u64().unwrap_or(0) as u8 },
            avg_frame_rate: text(&s["avg_frame_rate"]).filter(|rate| rate != "0/0").unwrap_or_default(),
            duration: s["duration"].as_str().map(js_number).filter(|d| d.is_finite() && *d > 0.0),
            start_time: s["start_time"].as_str().map(js_number).filter(|start| start.is_finite()),
            time_step: fraction(s["time_base"].as_str().unwrap_or("0/1")),
            frames: s["nb_frames"].as_str().and_then(|frames| frames.parse().ok()),
            turned: s["side_data_list"].as_array().into_iter().flatten().any(|side| !side["displaymatrix"].is_null()),
            upright: s["side_data_list"].as_array().into_iter().flatten().find_map(|side| side["displaymatrix"].as_str()).and_then(upright_filter),
            color_transfer: text(&s["color_transfer"]).filter(|t| t != "unknown"),
            color_primaries: text(&s["color_primaries"]).filter(|p| p != "unknown"),
            color_space: text(&s["color_space"]).filter(|p| p != "unknown"),
            color_range: text(&s["color_range"]).filter(|p| p != "unknown"),
            codec_type,
        });
    }
    let duration = data["format"]["duration"].as_str().map(js_number).filter(|d| *d > 0.0);
    let start_time = data["format"]["start_time"].as_str().map(js_number).filter(|start| start.is_finite());
    Ok(Probe { streams, format: Format { duration, format_name: text(&data["format"]["format_name"]).unwrap_or_default(), start_time } })
}

// ---------- Frames: raw pixels in and out ----------
// Skia drawing, GPU effects and AI models work on raw RGBA pixels:
// 4 bytes per pixel (red, green, blue, alpha), row after row. ffmpeg turns video into those and back.

/// One video frame: RGBA pixels, `width * height * 4` bytes (or yuv: see FrameOptions).
#[derive(Debug, Clone)]
pub struct Frame {
    pub time: f64,
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// What `read_frames` reads. fps: this many frames per second (default: every frame). width: scale to this
/// width. width + height: exactly this size, filling the frame (the middle is kept, extra edges are cut).
/// start / duration / count: only part of the video (count = at most this many frames).
/// graph: an ffmpeg filter graph run first, from [0:v] to [pre] (e.g. a color grade); inputs: more files it uses ([1:v] ...).
/// on_screen (with start and fps): frame n is the one on screen at start + n / fps, also when it began before `start`
/// (normally the first frame is the first one that begins there). So a clip read in two goes gives the frames it gives
/// in one, and a clip shorter than a frame still gives its one picture.
/// pick (instead of fps): a filter that goes first and chooses the frames; those before `start` reach it too, at times
/// below 0.
/// yuv: the frames in 4:2:0 as the video holds them, not RGBA, for the graphics chip to read: `Stream::yuv_frames`, which only
/// some videos have. Width and height are even (an odd row or column of the video is left out).
/// whole: every frame to the end is needed (with fps): fails when ffmpeg stops early, or the file is cut off.
#[derive(Debug, Clone, Default)]
pub struct FrameOptions {
    pub fps: Option<f64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub start: Option<f64>,
    pub duration: Option<f64>,
    pub count: Option<u32>,
    pub graph: Option<String>,
    pub inputs: Vec<String>,
    pub on_screen: bool,
    pub pick: Option<String>,
    pub yuv: bool,
    pub whole: bool,
}

/// A video's frames as RGBA pixels, one at a time (memory stays small for long videos).
/// Stopping early (dropping the reader) stops ffmpeg too.
pub struct FrameReader {
    child: Child,
    stdout: fs::File,
    messages: Messages,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    // The bytes of one frame.
    size: usize,
    start: f64,
    index: u64,
    // The most frames ffmpeg will give (FrameOptions.count): after the last one the reader stops by itself, without
    // waiting for the pipe to close.
    limit: Option<u64>,
    // The file, and with FrameOptions.whole the seconds of video there should be.
    input: String,
    wanted: Option<f64>,
    finished: bool,
}

/// Raw H.264 or H.265: pictures without times. ffmpeg cannot jump in it or copy it into a file that has times; decoded, its
/// pictures get them.
pub fn is_raw(data: &Probe) -> bool {
    ["h264", "hevc"].contains(&data.format.format_name.as_str())
}

/// ffmpeg's fps filter from time 0 on, where each frame is the one on screen at that moment, up to the last that has
/// begun when the clip ends. (Left alone it takes the nearest frame, which may begin later, and drops the last frame of a
/// clip that ends in the first half of a frame.) A frame may begin a millisecond late: file times are rounded.
pub fn fps_on_screen(fps: f64) -> String {
    format!("settb=AVTB,setpts=PTS-1000,fps={fps}:start_time=0:round=up:eof_action=pass,trim=start=0")
}

// The filter that turns a picture as a display matrix says (ffprobe's text: three lines of "00000000:  0  65536  0").
fn upright_filter(matrix: &str) -> Option<String> {
    let numbers: Vec<i64> = matrix.lines().filter_map(|line| line.split_once(':')).flat_map(|(_, row)| row.split_whitespace().filter_map(|number| number.parse().ok())).collect();
    let [a, b, _, c, d, ..] = numbers[..] else { return None };
    // (a, b): where its right side goes; (c, d): where its bottom goes.
    let (across, down) = ((a as f64).hypot(c as f64), (b as f64).hypot(d as f64));
    let filter = match (a.signum(), b.signum(), c.signum(), d.signum()) {
        (1, 0, 0, 1) => "null",
        (-1, 0, 0, 1) => "hflip",
        (1, 0, 0, -1) => "vflip",
        (-1, 0, 0, -1) => "hflip,vflip",
        (0, 1, -1, 0) => "transpose=clock",
        (0, -1, 1, 0) => "transpose=cclock",
        (0, 1, 1, 0) => "transpose=cclock_flip",
        (0, -1, -1, 0) => "transpose=clock_flip",
        // Some other angle: the frame keeps its size.
        _ => return Some(format!("rotate={}", (b as f64 / down).atan2(a as f64 / across))),
    };
    Some(filter.to_string())
}

/// `same_size` for turned video too: ffmpeg's settings (before -i) and the first filters. ffmpeg would turn a turned video
/// before any filter, which fails when the size changes, so here it is turned after it has its one size. None: the file does
/// not say its pixel format.
pub fn steady_size(stream: &Stream) -> Option<(Vec<String>, String)> {
    let before = strings!["-reinit_filter:v", "0"]; // (sound that changes needs its filters started again)
    if !stream.turned {
        return Some((before, same_size(stream)?));
    }
    let upright = stream.upright.as_ref()?;
    let (width, height) = if upright.contains("transpose") { (stream.height, stream.width) } else { (stream.width, stream.height) };
    let as_stored = Stream { width, height, turned: false, ..stream.clone() };
    Some(([before, strings!["-noautorotate"]].concat(), format!("{},{upright}", same_size(&as_stored)?)))
}

/// Footage can change size on its way (a shared screen, joined clips). ffmpeg then starts its filters again, and frames are
/// repeated or lost where it does. So `-reinit_filter 0` (before -i) and this first filter: every frame at the size the
/// file says (frames that have it pass through untouched). None for turned video: see `steady_size`.
pub fn same_size(stream: &Stream) -> Option<String> {
    let format = stream.pix_fmt.as_ref().filter(|_| !stream.turned)?.replace("yuvj", "yuv");
    Some(format!("scale={}:{},format={format}", stream.width, stream.height))
}

/// Read a video's frames (see `FrameOptions`).
pub fn read_frames(input: &str, options: &FrameOptions) -> Result<FrameReader> {
    let probed = probe(input)?;
    let Some(video) = probed.video() else { bail!("\"{input}\" has no picture.") };
    let width = match options.width {
        Some(w) => (js_round(f64::from(w) / 2.0) * 2.0) as u32,
        None => video.width,
    };
    let height = match (options.height, options.width) {
        (Some(h), _) => h,
        (None, Some(_)) => (js_round(f64::from(video.height) * f64::from(width) / f64::from(video.width) / 2.0) * 2.0) as u32,
        (None, None) => video.height,
    };
    // A frame of 0 bytes would never use up ffmpeg's output: the reader would give empty frames forever.
    if width == 0 || height == 0 {
        bail!("Frames of {width}x{height} pixels from \"{input}\" hold no picture: ask for at least 2 pixels each way.");
    }
    let fps = options.fps.unwrap_or_else(|| {
        let fps = video.fps();
        if fps > 0.0 { fps } else { 30.0 }
    });
    // swscale's exact settings: rounded right. In a frame that keeps its size every 2x2 block gets the color the video keeps
    // for it, which write_video gathers again just as it was: frames that go out and back in lose no color. (Spread smoothly
    // the edges of small colored things went grey.) A resized one has its colors spread too, and is sharper with bicubic.
    let kernel = if (width, height) == (video.width, video.height) { "neighbor" } else { "bicubic" };
    let exact = format!(":flags={kernel}{EXACT_COLOURS}");
    let scale = if options.height.is_some() {
        format!("scale={width}:{height}:force_original_aspect_ratio=increase{exact},crop={width}:{height}")
    } else {
        format!("scale={width}:{height}{exact}")
    };
    let mut filters = Vec::new();
    let start = options.start.filter(|s| *s != 0.0);
    // ffmpeg cannot jump in a raw stream: it is read from its beginning.
    let from_beginning = start.is_some() && is_raw(&probed);
    if let Some(start) = start.filter(|_| from_beginning) {
        filters.push(format!("setpts=PTS-STARTPTS-{start}/TB"));
        if !options.on_screen && options.pick.is_none() {
            filters.push("trim=start=0".to_string());
        }
    }
    // The frames before `start` come along (from the key frame before it, at times below 0) until fps has used them.
    let on_screen = options.fps.filter(|_| options.on_screen);
    if let Some(f) = on_screen {
        filters.push(fps_on_screen(f));
    }
    filters.extend(options.pick.clone());
    if let Some(f) = options.fps.filter(|_| on_screen.is_none()) {
        filters.push(format!("fps={f}"));
    }
    // HDR video is tone-mapped to SDR, like every joEdit output (see bt709), and colors a video does not explain are read
    // like players do: before the frames are shrunk, since small lights and leaves get darker when HDR light is averaged.
    // Only 4K read at half its size or smaller is halved first, with all its colour: a third of the time, looks the same.
    let front = front_filter(video);
    let far_smaller = video.width * video.height > 1920 * 1200 && width * 2 <= video.width && height * 2 <= video.height;
    if options.graph.is_none() {
        if video.is_hdr() && far_smaller {
            filters.push(format!("scale=iw/2:ih/2:flags=bicubic+accurate_rnd,format=yuv444p10,{}", HDR_TO_SDR.replace("yuv420p", "yuv444p")));
        } else {
            filters.extend(front.clone());
        }
    }
    let yuv = if options.yuv { Some(video.yuv_frames().with_context(|| format!("\"{input}\" does not hold 4:2:0 colour."))?) } else { None };
    let own_size = (width, height) == (video.width & !1, video.height & !1);
    filters.push(if yuv.is_some() && own_size { format!("crop={width}:{height}:0:0") } else { scale }); // (crop touches no colour)
    if yuv.is_some() && video.is_full_range() {
        filters.push("scale=in_range=pc:out_range=pc".to_string());
    }
    filters.push(format!("format={}", yuv.unwrap_or("rgba")));
    let mut args = strings!["-hide_banner", "-loglevel", "error"];
    if on_screen.is_some() || options.pick.is_some() {
        args.push("-noaccurate_seek".to_string());
    }
    if let Some(start) = start.filter(|_| !from_beginning) {
        args.extend(strings!["-ss", start]);
    }
    let steady = steady_size(video).map(|(before, same_size)| {
        args.extend(before);
        same_size
    });
    args.extend(strings!["-i", input]);
    for file in &options.inputs {
        args.extend(strings!["-i", file]);
    }
    if let Some(duration) = options.duration.filter(|d| *d != 0.0) {
        args.extend(strings!["-t", duration]);
    }
    if let Some(count) = options.count.filter(|c| *c != 0) {
        args.extend(strings!["-frames:v", count]);
    }
    match &options.graph {
        Some(graph) => {
            let first: Vec<String> = steady.into_iter().chain(front).collect();
            let graph = if first.is_empty() { graph.clone() } else { graph_after(graph, 0, &first.join(",")) };
            args.extend(strings!["-filter_complex", format!("{graph};[pre]{}[out]", filters.join(",")), "-map", "[out]"]);
        }
        // The same video stream probe described (a file can hold several; ffmpeg alone might pick another).
        None => {
            filters.splice(0..0, steady);
            args.extend(strings!["-map", format!("0:{}", video.index), "-vf", filters.join(",")]);
        }
    }
    args.extend(strings!["-f", "rawvideo", "-"]);
    let (messages, stderr) = Messages::new()?;
    let mut command = Process::new(FFMPEG.as_str());
    command.args(reading_alpha(&args)).stdin(Stdio::null()).stderr(stderr);
    let (child, stdout) = spawn_with_frames(command, false).map_err(|error| not_installed("ffmpeg", error))?;
    let limit = options.count.filter(|c| *c != 0).map(u64::from);
    // (A file that does not say how long its picture is says how long it is in all.)
    let wanted = options.whole.then(|| video.duration.unwrap_or(probed.duration()) - options.start.unwrap_or(0.0));
    let area = width as usize * height as usize;
    let size = match yuv {
        Some("yuv420p") => area * 3 / 2,
        Some(_) => area * 3, // 2 bytes for every value
        None => area * 4,
    };
    Ok(FrameReader { child, stdout, messages, width, height, fps, size, start: options.start.unwrap_or(0.0), index: 0, limit, input: input.to_string(), wanted, finished: false })
}

impl FrameReader {
    /// Read the next frame into `pixels` (resized to one frame), reusing its memory: no new buffer per frame.
    /// Returns the frame's time in seconds, or None after the last frame.
    pub fn read_into(&mut self, pixels: &mut Vec<u8>) -> Result<Option<f64>> {
        if self.finished {
            return Ok(None);
        }
        if self.limit.is_some_and(|limit| self.index >= limit) {
            // Every frame asked for is here: ffmpeg ends by itself.
            self.finished = true;
            let status = self.child.wait()?;
            return if status.success() { Ok(None) } else { Err(anyhow!("ffmpeg failed: {}", self.messages.read().trim())) };
        }
        let size = self.size;
        pixels.resize(size, 0);
        let mut filled = 0;
        while filled < size {
            match self.stdout.read(&mut pixels[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    self.finished = true;
                    return Err(error.into());
                }
            }
        }
        if filled < size {
            // The end (a part-frame at the very end is dropped): report how ffmpeg finished.
            self.finished = true;
            return match self.child.wait() {
                Ok(status) if status.success() => self.check_whole().map(|()| None),
                _ => Err(anyhow!("ffmpeg failed: {}", self.messages.read().trim())),
            };
        }
        let time = self.start + self.index as f64 / self.fps;
        self.index += 1;
        Ok(Some(time))
    }

    // ffmpeg has ended well: is the whole video read? It ends well too when the file is cut off, and may say nothing.
    // A file that does not say how long it is: only what ffmpeg says counts.
    fn check_whole(&self) -> Result<()> {
        let Some(wanted) = self.wanted else { return Ok(()) };
        let few = 0.25f64.max(2.0 / self.fps);
        let read = self.index as f64 / self.fps;
        if read + few < wanted {
            // The picture may just end before the sound: look into the file.
            let held = held_whole(&self.input)?;
            if read + few < held.picture - held.begins.max(self.start) {
                bail!(
                    "ffmpeg failed: it read {} of {} seconds of \"{}\". If the file is damaged, {CLI} video convert <file> <new.mp4> keeps what can be read. {}",
                    round(read), round(wanted), self.input, self.messages.read().trim()
                );
            }
        }
        note_damage(&["-i", &self.input], &self.messages.read());
        Ok(())
    }

    /// Decode on another thread, up to `frames` frames ahead, so decoding overlaps your work on each frame (and the
    /// encoding, with `VideoWriter::behind`). Give finished frames' pixels back with `FramesAhead::recycle` to reuse
    /// their memory. Use it when the work per frame is real (GPU effects, drawing, AI); it changes nothing else.
    pub fn ahead(self, frames: usize) -> FramesAhead {
        let (width, height, fps) = (self.width, self.height, self.fps);
        let (send, receive) = std::sync::mpsc::sync_channel::<Result<Frame>>(frames.max(1));
        let (give_back, spares) = std::sync::mpsc::sync_channel::<Vec<u8>>(frames.max(1) + 2);
        let mut reader = self;
        std::thread::spawn(move || {
            loop {
                let mut pixels = spares.try_recv().unwrap_or_default();
                let frame = match reader.read_into(&mut pixels) {
                    Ok(Some(time)) => Ok(Frame { time, pixels, width, height }),
                    Ok(None) => break,
                    Err(error) => Err(error),
                };
                let failed = frame.is_err();
                if send.send(frame).is_err() || failed {
                    break; // nobody reads any more (the reader is dropped with ffmpeg), or ffmpeg failed
                }
            }
        });
        FramesAhead { frames: receive, spares: give_back, width, height, fps }
    }
}

impl Iterator for FrameReader {
    type Item = Result<Frame>;

    fn next(&mut self) -> Option<Result<Frame>> {
        let mut pixels = Vec::new();
        match self.read_into(&mut pixels) {
            Ok(Some(time)) => Some(Ok(Frame { time, pixels, width: self.width, height: self.height })),
            Ok(None) => None,
            Err(error) => Some(Err(error)),
        }
    }
}

/// Frames decoded ahead on another thread (see `FrameReader::ahead`). Iterate it like a FrameReader.
pub struct FramesAhead {
    frames: std::sync::mpsc::Receiver<Result<Frame>>,
    spares: std::sync::mpsc::SyncSender<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
}

impl FramesAhead {
    /// Hand a used frame's pixels back, so a later frame is decoded into the same memory.
    pub fn recycle(&self, pixels: Vec<u8>) {
        let _ = self.spares.try_send(pixels);
    }
}

impl Iterator for FramesAhead {
    type Item = Result<Frame>;

    fn next(&mut self) -> Option<Result<Frame>> {
        self.frames.recv().ok()
    }
}

impl Drop for FrameReader {
    fn drop(&mut self) {
        // Stopped early (only part of the frames were wanted): stop ffmpeg too, or it waits forever.
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// One frame of a video at `time` seconds, as RGBA pixels (None if there is no frame there).
pub fn grab_frame(input: &str, time: f64, width: Option<u32>) -> Result<Option<Frame>> {
    let options = FrameOptions { start: Some(time), width, count: Some(1), ..Default::default() };
    read_frames(input, &options)?.next().transpose()
}

/// How `write_video` writes. audio: a sound file to mux in. Every frame is kept, however short the sound is.
/// audio_end: where the sound stops, in seconds (None: it plays to its end). seconds: how long the picture will be, always
/// needed, because which encoder is best depends on it, and on what the frames are (see "Who encodes"): drawn (titles,
/// charts), or with moving grain added to them (0..1, like `video effects --grain`). The encoder settings come from the
/// output's extension (see `video_encoder`).
#[derive(Debug, Clone, Default)]
pub struct VideoOptions {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub audio: Option<String>,
    pub audio_end: Option<f64>,
    /// The sound is taken over as it is (only for a codec that the output can hold).
    pub audio_copy: bool,
    pub seconds: f64,
    pub transparent: bool,
    pub draft: bool,
    pub drawn: bool,
    pub grain: f64,
    /// The frames come as yuv420p in BT.709 (width * height * 3 / 2 bytes, both even), which the graphics chip makes
    /// (gpu's Format::video): ffmpeg then has no colours to convert, and gets less than half the bytes.
    pub yuv: bool,
    /// The frames come as JPEG pictures.
    pub jpeg: bool,
}

/// Writes RGBA frames into a video: `write(pixels)` for every frame, then `finish()`.
pub struct VideoWriter {
    child: Child,
    stdin: Option<fs::File>,
    messages: Messages,
    said: Messages, // its standard output: how many frames it wrote
    args: Vec<String>,
    frames: u64,      // given to it
    one_by_one: bool, // every frame becomes one in the file (not in a still picture)
}

/// Start writing a video.
pub fn write_video(output: &str, options: &VideoOptions) -> Result<VideoWriter> {
    let mut args = counted_ffmpeg();
    if options.jpeg {
        args.extend(strings!["-f", "image2pipe", "-c:v", "mjpeg", "-framerate", options.fps, "-i", "-"]);
    } else {
        args.extend(strings!["-f", "rawvideo"]);
        args.extend(if options.yuv { strings!["-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709"] } else { strings!["-pix_fmt", "rgba"] });
        args.extend(strings!["-s", format!("{}x{}", options.width, options.height), "-r", options.fps, "-i", "-"]);
    }
    if let Some(audio) = options.audio.as_ref().filter(|_| takes_audio(output)) {
        if let Some(end) = options.audio_end {
            args.extend(strings!["-t", end]);
        }
        // Only the first sound track (iPhones add a second, spatial one that other tools can't play).
        args.extend(strings!["-i", audio, "-map", "0:v", "-map", "1:a:0?"]);
        args.extend(if options.audio_copy { strings!["-c:a", "copy"] } else { audio_encoder(output, channels_of(audio)) });
    }
    let mut encoder = video_encoder(output, options.transparent, options.draft);
    if encoder.iter().any(|arg| arg == "prores_ks") && options.width.is_multiple_of(2) {
        // The same picture in the same size for a quarter of the work; it takes only even widths. A thread holds about
        // 60 MB in full HD, and more than 6 are hardly faster.
        encoder = strings!["-c:v", "prores_aw", "-profile:v", "4", "-pix_fmt", "yuva444p10le", "-threads", "6"];
    }
    args.extend(encoder);
    if !options.yuv {
        args.extend(strings!["-sws_flags", "area+accurate_rnd"]); // a 2x2 block's color is its average (see read_frames)
    }
    args.push(output.to_string());
    // (With the inputs: the file that brings the sound may have a picture of its own, whose colors are not those of the frames.)
    let args = bt709(&args);
    debug_assert!(options.seconds > 0.0, "write_video must know how long the video will be, to choose the best encoder");
    let pixels = f64::from(options.width) * f64::from(options.height) * options.fps * options.seconds;
    let picture = ToEncode { width: options.width, height: options.height, pixels, drawn: options.drawn, grain: options.grain };
    let args = hardware_encoder(&args, &picture).unwrap_or(args);
    let ((messages, stderr), (said, stdout)) = (Messages::new()?, Messages::new()?);
    let mut command = Process::new(FFMPEG.as_str());
    command.args(&args).stdout(stdout).stderr(stderr);
    let (child, stdin) = spawn_with_frames(command, true).map_err(|error| not_installed("ffmpeg", error))?;
    Ok(VideoWriter { child, stdin: Some(stdin), messages, said, args, frames: 0, one_by_one: !has_extension(output, STILL_FILES) })
}

impl VideoWriter {
    /// Add one frame (width * height * 4 bytes of RGBA).
    pub fn write(&mut self, pixels: &[u8]) -> Result<()> {
        self.frames += 1;
        if self.stdin.as_mut().is_some_and(|stdin| stdin.write_all(pixels).is_ok()) {
            return Ok(());
        }
        // The encoder stopped: say why.
        self.stdin = None;
        self.wait()?;
        bail!("ffmpeg failed: it stopped before frame {}. {}", self.frames, self.messages.read().trim())
    }

    /// Close the video and wait for the encoder to finish. Fails unless every frame is in the file.
    pub fn finish(mut self) -> Result<()> {
        self.stdin = None;
        self.wait()
    }

    fn wait(&mut self) -> Result<()> {
        let succeeded = self.child.wait()?.success();
        if let Some(output) = self.args.last() {
            forget_probe(Path::new(output));
        }
        let said = if self.one_by_one { self.said.read() } else { format!("frame={}", self.frames) };
        check_encoded(&self.args, succeeded, &said, &self.messages.read(), self.frames)
    }

    /// Encode on another thread: `write` hands a frame over and returns at once while up to `frames` frames wait,
    /// so making the next frame overlaps encoding this one. `spare` gives back memory of frames already written.
    pub fn behind(self, frames: usize) -> WriterBehind {
        let (send, receive) = std::sync::mpsc::sync_channel::<Vec<u8>>(frames.max(1));
        let (give_back, spares) = std::sync::mpsc::sync_channel::<Vec<u8>>(frames.max(1) + 2);
        let mut writer = self;
        let thread = std::thread::spawn(move || -> Result<()> {
            for pixels in receive {
                writer.write(&pixels)?;
                let _ = give_back.try_send(pixels);
            }
            writer.finish()
        });
        WriterBehind { frames: Some(send), spares, thread: Some(thread) }
    }
}

/// A VideoWriter encoding on its own thread (see `VideoWriter::behind`): `write` every frame, then `finish`.
pub struct WriterBehind {
    frames: Option<std::sync::mpsc::SyncSender<Vec<u8>>>,
    spares: std::sync::mpsc::Receiver<Vec<u8>>,
    thread: Option<JoinHandle<Result<()>>>,
}

impl WriterBehind {
    /// Add one frame (width * height * 4 bytes of RGBA). Fails with the encoder's reason if it stopped.
    pub fn write(&mut self, pixels: Vec<u8>) -> Result<()> {
        let sent = self.frames.as_ref().is_some_and(|frames| frames.send(pixels).is_ok());
        if !sent {
            self.frames = None;
            return self.wait();
        }
        Ok(())
    }

    /// Memory for the next frame: a written frame's pixels when one is free (its old content is left in it), or new.
    pub fn spare(&self, size: usize) -> Vec<u8> {
        let mut pixels = self.spares.try_recv().unwrap_or_default();
        pixels.resize(size, 0);
        pixels
    }

    /// Close the video and wait for the encoder to finish.
    pub fn finish(mut self) -> Result<()> {
        self.frames = None;
        self.wait()
    }

    fn wait(&mut self) -> Result<()> {
        match self.thread.take().map(JoinHandle::join) {
            Some(Ok(result)) => result,
            Some(Err(_)) => bail!("The video encoder thread crashed."),
            None => bail!("The video was already finished."),
        }
    }
}

impl Drop for WriterBehind {
    fn drop(&mut self) {
        self.frames = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for VideoWriter {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            self.stdin = None;
            let _ = self.child.wait();
        }
    }
}

/// How many channels a file's (first) sound has (0: none, or not known).
pub fn channels_of(file: &str) -> u32 {
    probe(file).ok().and_then(|probed| probed.audio()?.channels).unwrap_or(0)
}

/// True if an output file can hold sound next to its picture: video files can; .gif and still pictures cannot (an
/// ffmpeg command that maps sound into them fails), so leave the sound out for those (no -map of it, or -an).
pub fn takes_audio(output: &str) -> bool {
    has_extension(output, VIDEO_FILES)
}

/// The sound encoder for a video file, for a sound with this many channels: Opus for .webm (the only kind WebM takes besides
/// Vorbis), uncompressed for working copies (.mkv: the sound is compressed once, in the finished file), AAC for .mp4/.mov
/// and the rest.
pub fn audio_encoder(output: &str, channels: u32) -> Vec<String> {
    match extension(output).as_str() {
        "webm" => strings!["-c:a", "libopus", "-b:a", "160k"],
        "mkv" => strings!["-c:a", "pcm_s16le"],
        _ => aac(aac_kbps(channels), channels),
    }
}

/// How many kbit/s joEdit gives an AAC sound: 192 for mono and stereo, and as much for every two channels more.
pub fn aac_kbps(channels: u32) -> f64 {
    f64::from(channels.max(2)) * 96.0
}

/// joEdit's AAC settings, at `kbps` kbit/s for all channels. The "fast" search measured closer to the original than FFmpeg's
/// default ("twoloop") on music and speech, at 64 to 320 kbit/s, in half the time. At 96 to 128 kbit/s for each channel it
/// takes nothing above 18 kHz, where there are bits enough for 20 (more has 20 and up by itself). (Apple's encoder, aac_at, is closer still, but
/// it leaves a gap at the end of a loop, drops channels of some layouts and writes broken files at some bitrates.)
pub fn aac(kbps: f64, channels: u32) -> Vec<String> {
    let mut args = strings!["-c:a", "aac", "-aac_coder", "fast", "-b:a", format!("{kbps}k")];
    if (96.0..128.0).contains(&(kbps / f64::from(channels.max(1)))) {
        args.extend(strings!["-cutoff", 20000]);
    }
    args
}

/// Encoder settings for an output file. Transparent .mov is ProRes 4444, transparent .webm is VP9 with alpha;
/// .gif makes its own palette; everything else is H.264 (draft: fast and small; else high quality, for
/// which the video hardware may step in: see `hardware_encoder`).
/// .mkv is a working copy for more editing (movie render's scenes): near-lossless and about 6x faster to write.
pub fn video_encoder(output: &str, transparent: bool, draft: bool) -> Vec<String> {
    let kind = output.rsplit('.').next().unwrap_or("").to_lowercase();
    match kind.as_str() {
        "gif" => return strings!["-vf", "split[a][b];[a]palettegen[p];[b][p]paletteuse", "-loop", "0"],
        "mov" if transparent => return strings!["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"],
        // row-mt and cpu-used 4: libvpx's own defaults are its slowest (3.5x slower for the same size).
        "webm" => {
            let pix_fmt = if transparent { "yuva420p" } else { "yuv420p" };
            return strings!["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "30", "-row-mt", "1", "-cpu-used", "4", "-deadline", "good", "-pix_fmt", pix_fmt];
        }
        "png" => return strings!["-frames:v", "1"],
        _ => {}
    }
    let (preset, crf) = if draft { ("ultrafast", "28") } else if kind == "mkv" { ("ultrafast", "8") } else { (FINAL_PRESET, FINAL_CRF) };
    let mut h264 = strings!["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", preset, "-crf", crf];
    // faststart lets a video start playing on the web before it has fully downloaded.
    if matches!(kind.as_str(), "mp4" | "m4v" | "mov") {
        h264.extend(strings!["-movflags", "+faststart"]);
    }
    h264
}

// ---------- Pictures ----------
// A picture in memory is an `image::RgbaImage`: RGBA pixels, 4 bytes each, row after row (the same layout as frames).

const NOT_PICTURES: &[&str] = &["mp4", "mov", "m4v", "webm", "mkv", "avi", "mp3", "wav", "m4a", "aac", "flac", "ogg", "opus"];

/// Open a picture as RGBA, turned upright (phone photos store their rotation separately).
/// Formats the image library cannot read (iPhone .heic, some .avif ...) are decoded by ffmpeg first.
pub fn open_picture(input: &str) -> Result<RgbaImage> {
    require_file(input)?;
    if has_extension(input, NOT_PICTURES) {
        bail!(
            "\"{input}\" is a video or sound file, not a picture. Use the video commands (same names), or take a still first: {CLI} video frame <video> still.png --time S"
        );
    }
    // SVG drawings are drawn at their own size (relative pictures inside them load from the SVG's folder).
    if has_extension(input, &["svg", "svgz"]) {
        return svg_picture(&fs::read(input)?, Path::new(input).parent());
    }
    if !has_extension(input, &["heic", "heif"])
        && let Ok(picture) = decode_picture(input)
    {
        return Ok(picture);
    }
    // ffmpeg keeps the picture's color profile in the PNG it hands over, so its colors are converted too.
    let png = run_bytes("ffmpeg", &["-hide_banner", "-loglevel", "error", "-i", input, "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"])?;
    picture_from_bytes(&png)
}

/// True if these bytes are an SVG drawing (text starting with <svg or <?xml, or gzipped .svgz).
pub fn is_svg(bytes: &[u8]) -> bool {
    let text = String::from_utf8_lossy(&bytes[..bytes.len().min(512)]);
    let text = text.trim_start_matches('\u{feff}').trim_start();
    text.starts_with("<svg") || (text.starts_with("<?xml") && text.contains("<svg")) || bytes.starts_with(&[0x1f, 0x8b])
}

/// Draw an SVG at its own size (resvg). folder: where relative pictures inside it are. joEdit's fonts are
/// available to its text, with the system's.
pub fn svg_picture(bytes: &[u8], folder: Option<&Path>) -> Result<RgbaImage> {
    svg_picture_sized(bytes, folder, None)
}

/// Draw an SVG at a size of its own choosing, `Some((width, height))` in pixels: a vector stays sharp however big it
/// is drawn (scaling the picture of its own size up blurs it). The drawing is stretched to fill that size, so pass
/// a size with the SVG's own shape to keep it (`svg_size` gives it). None = its own size.
pub fn svg_picture_sized(bytes: &[u8], folder: Option<&Path>, size: Option<(u32, u32)>) -> Result<RgbaImage> {
    use resvg::{tiny_skia, usvg};
    static FONTS_FOR_SVG: LazyLock<Arc<usvg::fontdb::Database>> = LazyLock::new(|| {
        let mut fonts = usvg::fontdb::Database::new();
        fonts.load_system_fonts();
        for (file, _) in FONT_FAMILIES {
            fonts.load_font_data(font_bytes(file).unwrap_or_default().to_vec());
        }
        fonts.set_sans_serif_family("Inter");
        Arc::new(fonts)
    });
    let options = usvg::Options { resources_dir: folder.map(Path::to_path_buf), font_family: "Inter".into(), fontdb: FONTS_FOR_SVG.clone(), ..Default::default() };
    let tree = usvg::Tree::from_data(bytes, &options).map_err(|error| anyhow!("Could not read the SVG: {error}"))?;
    let own = tree.size();
    let (width, height) = size.unwrap_or((own.to_int_size().width(), own.to_int_size().height()));
    let mut pixmap = tiny_skia::Pixmap::new(width, height).context("The SVG has no size.")?;
    let scale = tiny_skia::Transform::from_scale(width as f32 / own.width(), height as f32 / own.height());
    resvg::render(&tree, scale, &mut pixmap.as_mut());
    // tiny-skia keeps premultiplied colors; pictures here are not premultiplied.
    let pixels = pixmap.pixels().iter().flat_map(|p| {
        let c = p.demultiply();
        [c.red(), c.green(), c.blue(), c.alpha()]
    });
    RgbaImage::from_raw(width, height, pixels.collect()).context("Could not read the SVG's pixels.")
}

/// An SVG's own size in pixels (rounded), without drawing it.
pub fn svg_size(bytes: &[u8]) -> Result<(u32, u32)> {
    let tree = resvg::usvg::Tree::from_data(bytes, &resvg::usvg::Options::default()).map_err(|error| anyhow!("Could not read the SVG: {error}"))?;
    let size = tree.size().to_int_size();
    Ok((size.width(), size.height()))
}

/// A picture from a file's bytes (PNG, JPEG, WebP, GIF, SVG ...), like `open_picture` for data in memory.
pub fn picture_from_bytes(bytes: &[u8]) -> Result<RgbaImage> {
    if is_svg(bytes) {
        return svg_picture(bytes, None);
    }
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    reader.no_limits();
    decode_upright_srgb(reader).map_err(|error| anyhow!("Could not read the picture: {error}"))
}

fn decode_picture(input: &str) -> Result<RgbaImage> {
    let mut reader = image::ImageReader::open(input)?.with_guessed_format()?;
    reader.no_limits();
    decode_upright_srgb(reader)
}

// Decode a picture, turned upright and with its colors in sRGB (see `to_srgb`).
fn decode_upright_srgb<R: std::io::BufRead + std::io::Seek>(reader: image::ImageReader<R>) -> Result<RgbaImage> {
    use image::ImageDecoder;
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation()?;
    let profile = decoder.icc_profile().ok().flatten();
    let mut picture = image::DynamicImage::from_decoder(decoder)?;
    picture.apply_orientation(orientation);
    let mut picture = picture.to_rgba8();
    if let Some(profile) = profile {
        to_srgb(&mut picture, &profile);
    }
    Ok(picture)
}

/// Convert a picture's colors from its embedded color profile (ICC: Display P3 from iPhones and newer cameras,
/// Adobe RGB, ProPhoto ...) to sRGB, the colors joEdit works in and saves (pictures are saved without a profile,
/// which every viewer reads as sRGB). sRGB pictures, and profiles that are not RGB (CMYK, gray), are left as they are.
pub fn to_srgb(picture: &mut RgbaImage, icc: &[u8]) {
    use moxcms::{ColorProfile, DataColorSpace, Layout, TransformOptions};
    let Ok(profile) = ColorProfile::new_from_slice(icc) else { return };
    if profile.color_space != DataColorSpace::Rgb {
        return;
    }
    let srgb = ColorProfile::new_srgb();
    let close = |a: moxcms::Xyzd, b: moxcms::Xyzd| (a.x - b.x).abs() < 0.002 && (a.y - b.y).abs() < 0.002 && (a.z - b.z).abs() < 0.002;
    let same_colors = close(profile.red_colorant, srgb.red_colorant) && close(profile.green_colorant, srgb.green_colorant) && close(profile.blue_colorant, srgb.blue_colorant);
    if same_colors && format!("{:?}", profile.description).contains("sRGB") {
        return;
    }
    let Ok(transform) = profile.create_transform_8bit(Layout::Rgba, &srgb, Layout::Rgba, TransformOptions::default()) else { return };
    let source = picture.as_raw().clone();
    let _ = transform.transform(&source, picture.as_mut());
}

/// Save a picture in the format of the output's extension. quality: 1..100 for jpg, webp and avif (0 = default).
/// Formats the image library cannot write well (lossy .webp, .bmp ...) are written by ffmpeg.
pub fn save_picture(picture: &RgbaImage, output: &str, quality: u32) -> Result<()> {
    use image::ImageEncoder;
    let kind = output.rsplit('.').next().unwrap_or("").to_lowercase();
    // In memory first, and then to the disk in one go: a write that fails (a full disk) is an error, never half a picture.
    let mut file = std::io::Cursor::new(Vec::new());
    let (width, height) = picture.dimensions();
    match kind.as_str() {
        "jpg" | "jpeg" => {
            // JPEG has no see-through: flatten onto white.
            let flat = image::RgbImage::from_fn(width, height, |x, y| {
                let [r, g, b, a] = picture.get_pixel(x, y).0;
                let over = |c: u8| ((u32::from(c) * u32::from(a) + 255 * (255 - u32::from(a)) + 127) / 255) as u8;
                image::Rgb([over(r), over(g), over(b)])
            });
            let quality = if quality == 0 { 90 } else { quality.min(100) } as u8;
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, quality).encode_image(&flat)?;
        }
        "png" => image::codecs::png::PngEncoder::new(&mut file).write_image(picture, width, height, image::ExtendedColorType::Rgba8)?,
        "avif" => {
            let quality = if quality == 0 { 60 } else { quality.min(100) } as u8;
            image::codecs::avif::AvifEncoder::new_with_speed_quality(&mut file, 6, quality).write_image(picture, width, height, image::ExtendedColorType::Rgba8)?;
        }
        "tif" | "tiff" => picture.write_to(&mut file, image::ImageFormat::Tiff)?,
        "gif" => picture.write_to(&mut file, image::ImageFormat::Gif)?,
        "webp" => return write_webp(picture, output, quality),
        _ => {
            return with_temp_dir(|folder| {
                let png = file_in(folder, "picture.png");
                save_picture(picture, &png, 0)?;
                ffmpeg(&strings!["-i", png, "-frames:v", 1, output])
            });
        }
    }
    // (A name like "still%d.png" gets no temporary name from run_cli: ffmpeg writes a row of pictures under it.)
    let written = if is_picture_row(output) { temporary_sibling(output) } else { output.to_string() };
    let saved = fs::write(&written, file.into_inner()).with_context(|| format!("Could not write {output}"));
    if written != output {
        if saved.is_err() {
            let _ = fs::remove_file(&written);
        } else {
            move_into_place(&written, output, || same_bytes(&written, output))?;
        }
    }
    saved
}

/// Save a picture as a lossy .webp with libwebp (the encoder and settings of `cwebp -q 90`, with its SIMD code,
/// about 20x faster than the bundled ffmpeg's). quality: 1..100 (0 = 90). See-through pictures keep their alpha.
pub fn write_webp(picture: &RgbaImage, output: &str, quality: u32) -> Result<()> {
    let (width, height) = picture.dimensions();
    let quality = if quality == 0 { 90 } else { quality.min(100) } as f32;
    let encoded = if picture.pixels().any(|p| p.0[3] < 255) {
        webp::Encoder::from_rgba(picture.as_raw(), width, height).encode(quality)
    } else {
        let rgb: Vec<u8> = picture.as_raw().chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        webp::Encoder::from_rgb(&rgb, width, height).encode(quality)
    };
    fs::write(output, &*encoded).with_context(|| format!("Could not write {output}."))
}

// ---------- Drawing (Skia) ----------
// Skia draws text, titles, captions and labels natively: fast, with color emoji, strokes and shadows.
// A canvas is a `skia_safe::Surface` (RGBA, premultiplied); draw on `surface.canvas()`.

/// The fonts built into joEdit (from lib/libs/fonts, SIL Open Font License), with their licenses: (file, bytes).
pub const FONT_FILES: &[(&str, &[u8])] = &[
    ("Inter.ttf", include_bytes!("../libs/fonts/Inter.ttf")),
    ("Montserrat.ttf", include_bytes!("../libs/fonts/Montserrat.ttf")),
    ("BebasNeue.ttf", include_bytes!("../libs/fonts/BebasNeue.ttf")),
    ("PlayfairDisplay.ttf", include_bytes!("../libs/fonts/PlayfairDisplay.ttf")),
    ("JetBrainsMono.ttf", include_bytes!("../libs/fonts/JetBrainsMono.ttf")),
    ("OFL-inter.txt", include_bytes!("../libs/fonts/OFL-inter.txt")),
    ("OFL-montserrat.txt", include_bytes!("../libs/fonts/OFL-montserrat.txt")),
    ("OFL-bebasneue.txt", include_bytes!("../libs/fonts/OFL-bebasneue.txt")),
    ("OFL-playfairdisplay.txt", include_bytes!("../libs/fonts/OFL-playfairdisplay.txt")),
    ("OFL-jetbrainsmono.txt", include_bytes!("../libs/fonts/OFL-jetbrainsmono.txt")),
];

/// A built-in font file's bytes ("Inter.ttf").
pub fn font_bytes(file: &str) -> Option<&'static [u8]> {
    FONT_FILES.iter().find(|(name, _)| *name == file).map(|(_, bytes)| *bytes)
}

/// joEdit's fonts as files (libs/fonts), for what needs a path: HTML pages and Blender. They are written from the
/// built-in fonts the first time (no download), and again if one is missing or changed.
pub fn fonts_folder() -> Result<PathBuf> {
    for (file, bytes) in FONT_FILES {
        write_if_changed(&FONTS.join(file), bytes)?;
    }
    Ok(FONTS.clone())
}

/// Write a file unless it already holds exactly these bytes (answers whether it wrote). It is written whole under
/// another name first, so nobody reading it ever sees half a file.
pub fn write_if_changed(path: &Path, bytes: &[u8]) -> Result<bool> {
    if fs::read(path).is_ok_and(|have| have == bytes) {
        return Ok(false);
    }
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    let part = with_suffix(path, &format!(".{}.part", random_id(6)));
    fs::write(&part, bytes)?;
    put_in_place(&part, path)?;
    Ok(true)
}

/// Font family names for the font files built into joEdit (FONT_FILES).
pub const FONT_FAMILIES: &[(&str, &str)] = &[
    ("Inter.ttf", "Inter"),
    ("Montserrat.ttf", "Montserrat"),
    ("BebasNeue.ttf", "Bebas Neue"),
    ("PlayfairDisplay.ttf", "Playfair Display"),
    ("JetBrainsMono.ttf", "JetBrains Mono"),
];

/// Inter's shapes for big text.
pub const INTER_DISPLAY: &str = "Inter Display";

thread_local! {
    // joEdit's fonts (and any a drawing registers), and the collection Skia's text looks fonts up in.
    static FONTS_IN_USE: (TypefaceFontProvider, FontCollection) = make_font_collection();
}

/// Skia's fonts: joEdit's fonts under their family names, then the system's (for emoji and other scripts).
pub fn font_collection() -> FontCollection {
    FONTS_IN_USE.with(|fonts| fonts.1.clone())
}

// Add a typeface under a family name. Variable fonts (Inter, Montserrat …) hold every weight in one file:
// they get one instance per weight, so weight 800 draws bold instead of the file's default weight. "Inter Display" is
// Inter in the shapes it has for big sizes (its optical size axis).
fn register_family(provider: &mut TypefaceFontProvider, typeface: skia_safe::Typeface, family: &str) {
    use skia_safe::font_arguments::variation_position::Coordinate;
    let weight = skia_safe::FourByteTag::from_chars('w', 'g', 'h', 't');
    let axes = typeface.variation_design_parameters().unwrap_or_default();
    let optical = axes.iter().find(|a| family == INTER_DISPLAY && a.tag == skia_safe::FourByteTag::from_chars('o', 'p', 's', 'z')).map(|a| Coordinate { axis: a.tag, value: a.max });
    let axis = axes.into_iter().find(|a| a.tag == weight);
    match axis {
        Some(axis) => {
            for w in (100..=900).step_by(100) {
                let value = (w as f32).clamp(axis.min, axis.max);
                let coordinates: Vec<Coordinate> = [Coordinate { axis: weight, value }].into_iter().chain(optical).collect();
                let position = skia_safe::font_arguments::VariationPosition { coordinates: &coordinates };
                let arguments = skia_safe::FontArguments::new().set_variation_design_position(position);
                if let Some(instance) = typeface.clone_with_arguments(&arguments) {
                    provider.register_typeface(instance, Some(family));
                }
            }
        }
        None => {
            provider.register_typeface(typeface, Some(family));
        }
    }
}

fn make_font_collection() -> (TypefaceFontProvider, FontCollection) {
    let system = FontMgr::new();
    let mut own = TypefaceFontProvider::new();
    for (file, family) in FONT_FAMILIES {
        if let Some(bytes) = font_bytes(file)
            && let Some(typeface) = system.new_from_data(skia_safe::Data::new_copy(bytes), None)
        {
            if *family == "Inter" {
                register_family(&mut own, typeface.clone(), INTER_DISPLAY);
            }
            register_family(&mut own, typeface, family);
        }
    }
    let mut collection = FontCollection::new();
    collection.set_asset_font_manager(Some(own.clone().into()));
    collection.set_default_font_manager(system, None);
    (own, collection)
}

/// Make a font (the bytes of a .ttf, .otf or .woff2 file) usable by Skia text under a family name
/// (default: the font's own name). Returns the family name.
pub fn register_font(bytes: &[u8], family: Option<&str>) -> Result<String> {
    let typeface = FontMgr::new().new_from_data(skia_safe::Data::new_copy(bytes), None).context("That is not a font file Skia can read.")?;
    let family = family.filter(|f| !f.is_empty()).map(str::to_string).unwrap_or_else(|| typeface.family_name());
    FONTS_IN_USE.with(|(provider, collection)| {
        register_family(&mut provider.clone(), typeface, &family);
        // The collection remembers what it looked up before: forget it, so the new font is found.
        collection.clone().clear_caches();
    });
    Ok(family)
}

/// True if Skia text can find this font family (joEdit's fonts, registered ones and the system's; the CSS generic
/// names count too). Skia quietly draws with its default font when a family is missing.
pub fn has_font(family: &str) -> bool {
    let wanted = family.trim().to_lowercase();
    if ["sans-serif", "serif", "monospace", "system-ui", "cursive", "fantasy"].contains(&wanted.as_str()) {
        return true;
    }
    static KNOWN: LazyLock<Mutex<HashMap<String, bool>>> = LazyLock::new(Default::default);
    if let Some(found) = KNOWN.lock().unwrap_or_else(|e| e.into_inner()).get(&wanted) {
        return *found;
    }
    let mut collection = font_collection();
    let found = collection.find_typefaces(&[family], FontStyle::normal()).into_iter().next();
    let fallback = collection.find_typefaces(&["joEdit no such font"], FontStyle::normal()).into_iter().next();
    let found = found.is_some_and(|found| found.family_name().to_lowercase() == wanted || fallback.is_none_or(|f| f.unique_id() != found.unique_id()));
    // Fonts registered later (canvas modules) are found then: only "found" is remembered for good.
    if found {
        KNOWN.lock().unwrap_or_else(|e| e.into_inner()).insert(wanted, true);
    }
    found
}

static WARNINGS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Tell the person something went differently than asked without failing (a missing font, a size rounded ...).
/// run_cli adds every warning to the command's answer under "warnings" (each one once), and it is printed on stderr.
pub fn warn(text: &str) {
    let mut warnings = WARNINGS.lock().unwrap_or_else(|e| e.into_inner());
    if !warnings.iter().any(|w| w == text) {
        eprintln!("Warning: {text}");
        warnings.push(text.to_string());
    }
}

/// A see-through canvas of this size.
pub fn new_surface(width: u32, height: u32) -> Result<Surface> {
    let info = skia_safe::ImageInfo::new((width as i32, height as i32), skia_safe::ColorType::RGBA8888, skia_safe::AlphaType::Premul, None);
    skia_safe::surfaces::raster(&info, None, None).with_context(|| format!("Could not make a {width}x{height} canvas."))
}

/// A canvas holding RGBA pixels (like putImageData).
pub fn surface_from_pixels(pixels: &[u8], width: u32, height: u32) -> Result<Surface> {
    let mut surface = new_surface(width, height)?;
    if pixels.len() != width as usize * height as usize * 4 {
        bail!("Wrong pixel count for the canvas.");
    }
    // Written straight in (Skia premultiplies on the way): no copy of the frame on the side.
    let info = skia_safe::ImageInfo::new((width as i32, height as i32), skia_safe::ColorType::RGBA8888, skia_safe::AlphaType::Unpremul, None);
    if !surface.canvas().write_pixels(&info, pixels, width as usize * 4, (0, 0)) {
        bail!("Could not put the pixels on the canvas.");
    }
    Ok(surface)
}

/// Draw on a frame's RGBA pixels in place (layers, labels, overlays on video). An opaque frame (every video frame)
/// is drawn on directly, with no copies; a see-through one goes through a canvas and back.
pub fn draw_on_frame(pixels: &mut [u8], width: u32, height: u32, draw: impl FnOnce(&Canvas)) -> Result<()> {
    if pixels.len() != width as usize * height as usize * 4 {
        bail!("Wrong pixel count for the frame.");
    }
    if pixels.chunks_exact(4).all(|p| p[3] == 255) {
        // Opaque pixels are the same premultiplied or not, so Skia can draw on them where they are.
        let info = skia_safe::ImageInfo::new((width as i32, height as i32), skia_safe::ColorType::RGBA8888, skia_safe::AlphaType::Premul, None);
        let mut surface = skia_safe::surfaces::wrap_pixels(&info, pixels, width as usize * 4, None).context("Could not draw on the frame.")?;
        draw(surface.canvas());
        return Ok(());
    }
    let mut surface = surface_from_pixels(pixels, width, height)?;
    draw(surface.canvas());
    let info = skia_safe::ImageInfo::new((width as i32, height as i32), skia_safe::ColorType::RGBA8888, skia_safe::AlphaType::Unpremul, None);
    surface.read_pixels(&info, pixels, width as usize * 4, (0, 0));
    Ok(())
}

/// A canvas's pixels as RGBA, not premultiplied (like getImageData).
pub fn surface_pixels(surface: &mut Surface) -> Vec<u8> {
    let (width, height) = (surface.width(), surface.height());
    let info = skia_safe::ImageInfo::new((width, height), skia_safe::ColorType::RGBA8888, skia_safe::AlphaType::Unpremul, None);
    let mut pixels = vec![0u8; width as usize * height as usize * 4];
    surface.read_pixels(&info, &mut pixels, width as usize * 4, (0, 0));
    pixels
}

/// A canvas holding a picture file (any format `open_picture` reads). Its size is surface.width()/height().
pub fn picture_canvas(input: &str) -> Result<Surface> {
    let picture = open_picture(input)?;
    surface_from_pixels(picture.as_raw(), picture.width(), picture.height())
}

/// A Skia image of a picture in memory (to draw it onto a canvas).
pub fn skia_image(picture: &RgbaImage) -> Result<skia_safe::Image> {
    let (width, height) = picture.dimensions();
    let info = skia_safe::ImageInfo::new((width as i32, height as i32), skia_safe::ColorType::RGBA8888, skia_safe::AlphaType::Unpremul, None);
    skia_safe::images::raster_from_data(&info, skia_safe::Data::new_copy(picture.as_raw()), width as usize * 4).context("Could not make a Skia image.")
}

/// Load a picture file as a Skia image (TypeScript's loadImage).
pub fn load_image(path: &str) -> Result<skia_safe::Image> {
    skia_image(&open_picture(path)?)
}

/// Save a canvas as a picture file (any format: png, jpg, webp, avif ...). quality: see `save_picture`.
pub fn save_canvas(surface: &mut Surface, output: &str, quality: u32) -> Result<()> {
    let (width, height) = (surface.width() as u32, surface.height() as u32);
    let picture = RgbaImage::from_raw(width, height, surface_pixels(surface)).context("Could not read the canvas.")?;
    save_picture(&picture, output, quality)
}

/// A font weight: a number (100..900) or a name ("bold", "normal").
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Weight {
    Number(f64),
    Name(String),
}

impl Weight {
    /// As a number: "bold" → 700, "normal" → 400, "600" → 600.
    pub fn value(&self) -> i32 {
        match self {
            Weight::Number(n) => *n as i32,
            Weight::Name(name) => match name.trim() {
                "bold" | "bolder" => 700,
                "normal" | "lighter" => 400,
                other => other.parse().unwrap_or(700),
            },
        }
    }
}

/// How text looks. Every field is optional (JSON uses the same camelCase names as before).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextStyle {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<f64>, // font size in pixels (default 48)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font: Option<String>, // font family, e.g. "Inter", "Bebas Neue", "Georgia" (default Inter)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight: Option<Weight>, // 100..900 or "bold" (default 700)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub italic: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<String>, // fill color (default white)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stroke: Option<String>, // outline color
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stroke_width: Option<f64>, // outline thickness in pixels (default size / 8)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shadow: Option<f64>, // soft shadow blur in pixels
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shadow_color: Option<String>, // default half-black
    #[serde(rename = "box", skip_serializing_if = "Option::is_none")]
    pub box_color: Option<String>, // color of a rounded box behind the text, e.g. "#000000AA"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub padding: Option<f64>, // space inside the box (default size / 3)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub align: Option<String>, // "left" | "center" | "right"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_width: Option<f64>, // wrap lines longer than this
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line_height: Option<f64>, // line spacing as a multiple of size (default 1.2)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub letter_spacing: Option<f64>, // extra pixels between letters
}

/// The text style flags of picture text and video text, and how they become a TextStyle.
pub const TEXT_FLAGS: &str = "[--size 32] [--color white] [--font Inter] [--weight 700] [--stroke black] [--stroke-width N] [--shadow N] [--box \"#000000AA\"] [--align left|center|right] [--max-width N]";

pub fn text_style(a: &Args, size: f64) -> Result<TextStyle> {
    Ok(TextStyle {
        size: Some(a.number("size")?.unwrap_or(size)),
        color: a.flag_string("color"),
        font: a.flag_string("font"),
        weight: a.flag_string("weight").map(Weight::Name),
        stroke: a.flag_string("stroke"),
        stroke_width: a.number("stroke-width")?,
        shadow: a.number("shadow")?,
        box_color: a.flag_string("box"),
        align: a.flag_string("align"),
        max_width: a.number("max-width")?,
        ..Default::default()
    })
}

/// A measured block of text: its size (with box padding) and its lines after wrapping.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct TextBlock {
    pub width: f64,
    pub height: f64,
    pub lines: Vec<String>,
}

/// The width and height of something drawn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Size {
    pub width: f64,
    pub height: f64,
}

// One line of text as a Skia paragraph in this style (paint: fill or stroke).
fn line_paragraph(text: &str, style: &TextStyle, paint: Option<&Paint>, shadow: Option<TextShadow>) -> skia_safe::textlayout::Paragraph {
    let mut text_style = skia_safe::textlayout::TextStyle::new();
    let family = style.font.clone().unwrap_or_else(|| "Inter".to_string());
    if !has_font(&family) {
        let own: Vec<&str> = FONT_FAMILIES.iter().map(|(_, name)| *name).collect();
        warn(&format!("The font \"{family}\" is not installed, so Inter was used. joEdit's fonts: {}.", own.join(", ")));
    }
    text_style.set_font_families(&[family.as_str(), "Inter"]);
    text_style.set_font_size(style.size.unwrap_or(48.0) as f32);
    let weight = style.weight.as_ref().map(Weight::value).unwrap_or(700);
    let slant = if style.italic == Some(true) { skia_safe::font_style::Slant::Italic } else { skia_safe::font_style::Slant::Upright };
    text_style.set_font_style(FontStyle::new(weight.into(), skia_safe::font_style::Width::NORMAL, slant));
    text_style.set_letter_spacing(style.letter_spacing.unwrap_or(0.0) as f32);
    if let Some(paint) = paint {
        text_style.set_foreground_paint(paint);
    }
    if let Some(shadow) = shadow {
        text_style.add_shadow(shadow);
    }
    let mut paragraph_style = ParagraphStyle::new();
    paragraph_style.set_text_style(&text_style);
    // Arabic, Hebrew ... read right to left: the words of a line go in that order. Lines are placed by joEdit, so
    // the paragraph itself stays left-aligned.
    if is_right_to_left(text) {
        paragraph_style.set_text_direction(skia_safe::textlayout::TextDirection::RTL);
    }
    paragraph_style.set_text_align(skia_safe::textlayout::TextAlign::Left);
    let mut builder = ParagraphBuilder::new(&paragraph_style, font_collection());
    builder.push_style(&text_style);
    builder.add_text(text);
    let mut paragraph = builder.build();
    paragraph.layout(f32::INFINITY);
    paragraph
}

/// How wide one line of text is in a style (TypeScript's setFont + ctx.measureText(text).width).
pub fn text_width(text: &str, style: &TextStyle) -> f64 {
    if text.is_empty() {
        return 0.0;
    }
    f64::from(line_paragraph(text, style, None, None).max_intrinsic_width())
}

/// True if text reads right to left: its first letter is Hebrew, Arabic, Syriac, Thaana or N'Ko.
pub fn is_right_to_left(text: &str) -> bool {
    text.chars()
        .find(|c| c.is_alphabetic())
        .is_some_and(|c| matches!(u32::from(c), 0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF | 0x10800..=0x10FFF | 0x1E800..=0x1EFFF))
}

// Split text into lines that fit maxWidth. Lines break between words; a word wider than maxWidth on its own (a long
// name, or Chinese and Japanese, written without spaces) is broken between letters.
fn wrap_lines(text: &str, style: &TextStyle) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.split('\n') {
        let Some(max_width) = style.max_width.filter(|w| *w != 0.0) else {
            lines.push(paragraph.to_string());
            continue;
        };
        let mut line = String::new();
        for word in paragraph.split(' ') {
            let next = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
            if text_width(&next, style) <= max_width {
                line = next;
                continue;
            }
            if !line.is_empty() {
                lines.push(std::mem::take(&mut line));
            }
            if text_width(word, style) <= max_width {
                line = word.to_string();
                continue;
            }
            // Too wide alone: as many letters per line as fit (at least one).
            for letter in word.chars() {
                let longer = format!("{line}{letter}");
                if !line.is_empty() && text_width(&longer, style) > max_width {
                    lines.push(std::mem::replace(&mut line, letter.to_string()));
                } else {
                    line = longer;
                }
            }
        }
        lines.push(line);
    }
    lines
}

/// The size of a block of text (with its box padding) before drawing it.
pub fn measure_text(text: &str, style: &TextStyle) -> TextBlock {
    let size = style.size.unwrap_or(48.0);
    let lines = wrap_lines(text, style);
    let pad = if style.box_color.is_some() { style.padding.unwrap_or(size / 3.0) } else { 0.0 };
    let stroke = if style.stroke.is_some() { style.stroke_width.unwrap_or(size / 8.0) } else { 0.0 };
    let widest = lines.iter().map(|line| text_width(line, style)).fold(f64::NEG_INFINITY, f64::max);
    let width = widest + 2.0 * pad + stroke;
    let height = (lines.len() as f64 - 1.0) * size * style.line_height.unwrap_or(1.2) + size * 1.15 + 2.0 * pad + stroke;
    TextBlock { width, height, lines }
}

/// Draw a block of text. (x, y) is the top of the block, and its left edge, centre or right edge
/// depending on align. Returns the block's size.
pub fn draw_text(canvas: &Canvas, text: &str, x: f64, y: f64, style: &TextStyle) -> Result<Size> {
    let size = style.size.unwrap_or(48.0);
    let align = style.align.as_deref().unwrap_or("left");
    let TextBlock { width, height, lines } = measure_text(text, style);
    let left = match align {
        "center" => x - width / 2.0,
        "right" => x - width,
        _ => x,
    };
    let pad = if style.box_color.is_some() { style.padding.unwrap_or(size / 3.0) } else { 0.0 };
    let stroke_width = if style.stroke.is_some() { style.stroke_width.unwrap_or(size / 8.0) } else { 0.0 };
    if let Some(box_color) = &style.box_color {
        let mut paint = Paint::default();
        paint.set_anti_alias(true).set_color(parse_color(box_color)?);
        let radius = pad.min(size / 3.0) as f32;
        let rect = skia_safe::Rect::from_xywh(left as f32, y as f32, width as f32, height as f32);
        canvas.draw_round_rect(rect, radius, radius, &paint);
    }
    let anchor = match align {
        "center" => left + width / 2.0,
        "right" => left + width - pad - stroke_width / 2.0,
        _ => left + pad + stroke_width / 2.0,
    };
    let fill = parse_color(style.color.as_deref().unwrap_or("#FFFFFF"))?;
    let shadow_color = parse_color(style.shadow_color.as_deref().unwrap_or("rgba(0,0,0,0.8)"))?;
    // A drop shadow a little below the text (about 4% of the size), dark enough to read on bright footage.
    // It goes with the first thing drawn only, so it is not doubled (canvas blur ≈ 2 × sigma).
    let drop = (size * 0.04).max(1.0) as f32;
    let shadow = style.shadow.filter(|s| *s > 0.0).map(|blur| TextShadow::new(shadow_color, (drop * 0.5, drop), blur / 2.0));
    for (n, line) in lines.iter().enumerate() {
        let line_y = y + pad + stroke_width / 2.0 + n as f64 * size * style.line_height.unwrap_or(1.2) + size * 0.05;
        let line_width = text_width(line, style);
        let line_x = match align {
            "center" => anchor - line_width / 2.0,
            "right" => anchor - line_width,
            _ => anchor,
        };
        let mut shadow = shadow;
        if stroke_width > 0.0 {
            let mut paint = Paint::default();
            paint.set_anti_alias(true).set_style(skia_safe::PaintStyle::Stroke).set_stroke_width(stroke_width as f32);
            paint.set_stroke_join(skia_safe::PaintJoin::Round).set_color(parse_color(style.stroke.as_deref().unwrap_or("black"))?);
            line_paragraph(line, style, Some(&paint), shadow.take()).paint(canvas, (line_x as f32, line_y as f32));
        }
        let mut paint = Paint::default();
        paint.set_anti_alias(true).set_color(fill);
        line_paragraph(line, style, Some(&paint), shadow).paint(canvas, (line_x as f32, line_y as f32));
    }
    Ok(Size { width, height })
}

/// A CSS color as RGBA bytes: a name ("white", "gold" ...), "#RGB", "#RGBA", "#RRGGBB", "#RRGGBBAA", "rgb(…)",
/// "rgba(…)", "hsl(…)", "transparent" and the rest of CSS Color 4.
pub fn color_rgba(text: &str) -> Result<[u8; 4]> {
    let text = text.trim().to_lowercase();
    let bad = || anyhow!("Unknown color \"{text}\". Use a name (white), #RRGGBB, #RRGGBBAA or rgba(r, g, b, a).");
    // Hex needs its "#" (as in CSS): "bad", "cafe" and "123" are not colors.
    if text.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(bad());
    }
    let color = csscolorparser::parse(&hsl_fractions(&text).unwrap_or_else(|| text.clone())).map_err(|_| bad())?;
    Ok(color.to_rgba8())
}

// joEdit reads hsl()'s plain saturation and lightness from 0 to 1 ("hsl(0, 1, 0.5)" is red), as before 3.2; CSS
// reads them from 0 to 100. So plain values from 0 to 1 become percents.
fn hsl_fractions(text: &str) -> Option<String> {
    let (name, inside) = text.split_once('(')?;
    if !matches!(name.trim(), "hsl" | "hsla") {
        return None;
    }
    let mut parts: Vec<String> = inside.trim_end_matches(')').split([',', ' ', '/']).filter(|p| !p.is_empty()).map(String::from).collect();
    for part in parts.iter_mut().skip(1).take(2) {
        if let Some(fraction) = part.parse::<f64>().ok().filter(|v| (0.0..=1.0).contains(v)) {
            *part = format!("{}%", fraction * 100.0);
        }
    }
    let alpha = parts.get(3).map(|a| format!(" / {a}")).unwrap_or_default();
    Some(format!("hsl({}{alpha})", parts.get(..3)?.join(" ")))
}

/// A CSS color as a Skia color (see `color_rgba`).
pub fn parse_color(text: &str) -> Result<Color> {
    let [r, g, b, a] = color_rgba(text)?;
    Ok(Color::from_argb(a, r, g, b))
}

// ---------- Arguments ----------

/// Turn ["a.png", "--width", "100"] into { positional: ["a.png"], flags: { width: "100" } }.
pub fn parse_args(argv: &[String]) -> Args {
    let mut args = Args::default();
    let mut i = 0;
    while i < argv.len() {
        let item = &argv[i];
        if let Some(flag) = item.strip_prefix("--") {
            if let Some((name, value)) = flag.split_once('=') {
                // --width=100 works the same as --width 100.
                args.flags.insert(name.to_string(), value.to_string());
            } else {
                // A flag with no value (or followed by another flag) counts as "true".
                match argv.get(i + 1) {
                    Some(next) if !next.starts_with("--") => {
                        args.flags.insert(flag.to_string(), next.clone());
                        i += 1;
                    }
                    _ => {
                        args.flags.insert(flag.to_string(), "true".to_string());
                    }
                }
            }
        } else {
            args.positional.push(item.clone());
        }
        i += 1;
    }
    args
}

/// Fail if the file does not exist; otherwise give its path back.
pub fn require_file(path: &str) -> Result<String> {
    if path.is_empty() {
        bail!("Missing file path.");
    }
    if !Path::new(path).exists() {
        bail!("File not found: {path}");
    }
    Ok(path.to_string())
}

/// The input and output paths (first two positional values).
pub fn in_out(args: &Args) -> Result<(String, String)> {
    let input = require_file(args.arg(0))?;
    let output = args.arg(1);
    if output.is_empty() {
        bail!("Missing output path.");
    }
    Ok((input, output.to_string()))
}

/// A required numeric flag.
pub fn number_flag(args: &Args, name: &str) -> Result<f64> {
    let Some(value) = args.flag(name) else { bail!("Missing --{name}.") };
    let number = js_number(value);
    if number.is_nan() {
        bail!("--{name} must be a number, got \"{value}\".");
    }
    Ok(number)
}

/// An optional numeric flag, `fallback` when it is not given.
pub fn optional_number_flag(args: &Args, name: &str, fallback: f64) -> Result<f64> {
    if args.flags.contains_key(name) { number_flag(args, name) } else { Ok(fallback) }
}

/// A required text flag.
pub fn string_flag(args: &Args, name: &str) -> Result<String> {
    match args.flag(name) {
        Some(value) if value != "true" => Ok(value.to_string()),
        _ => bail!("Missing --{name}."),
    }
}

/// The closest name to a typo ("trimm" → "trim"), or None when nothing is close.
pub fn closest(word: &str, names: &[&str]) -> Option<String> {
    // Edit distance: how many letters to add, remove or change to turn one word into the other.
    let word_lower = word.to_lowercase();
    let mut ranked: Vec<(usize, &str)> = names.iter().map(|name| (strsim::levenshtein(&word_lower, &name.to_lowercase()), *name)).collect();
    ranked.sort_by_key(|(d, _)| *d); // stable, like JavaScript's sort: the first of equals wins
    let limit = 2.max(word.chars().count() / 3);
    ranked.first().filter(|(d, _)| *d <= limit).map(|(_, name)| name.to_string())
}

// ---------- The CLI ----------

const MADE_FILES: &[&str] = &[
    "mp4", "mov", "m4v", "mkv", "webm", "gif", "avi", "mp3", "wav", "m4a", "aac", "flac", "ogg", "opus", "aif", "aiff", "png", "jpg", "jpeg", "webp", "avif", "tif",
    "tiff", "bmp",
];
const STILL_FILES: &[&str] = &["png", "jpg", "jpeg", "webp", "avif", "tif", "tiff", "bmp"];

/// Facts about a media file that was just made, so the result shows what came out without another command:
/// { duration, width, height, hasAudio, size: "12 KB" }.
pub fn describe_made(file: &str) -> Option<Answer> {
    if !has_extension(file, MADE_FILES) || !Path::new(file).is_file() {
        return None;
    }
    let mut made = Answer::new();
    // A still's size is in its first bytes (.avif: ffprobe reads it).
    let still = has_extension(file, STILL_FILES);
    if let Some((width, height)) = still.then(|| image::image_dimensions(file).ok()).flatten() {
        made.insert("width".into(), json!(width));
        made.insert("height".into(), json!(height));
    } else {
        let probed = probe(file).ok()?;
        if let Some(duration) = probed.format.duration.filter(|_| !still) {
            made.insert("duration".into(), json!(round(duration)));
        }
        if let Some(picture) = probed.video() {
            made.insert("width".into(), json!(picture.width));
            made.insert("height".into(), json!(picture.height));
        }
        if !still {
            made.insert("hasAudio".into(), json!(probed.audio().is_some()));
        }
    }
    let bytes = fs::metadata(file).ok()?.len() as f64;
    let size = if bytes < 1024.0 * 1024.0 { format!("{} KB", (bytes / 1024.0).ceil()) } else { format!("{} MB", round_to(bytes / 1024.0 / 1024.0, 1)) };
    made.insert("size".into(), json!(size));
    Some(made)
}

/// Run the command named in argv[0], or print help. Returns the exit code (1 on error).
/// On success it prints one line of JSON, e.g. {"ok":true,"output":"out.mp4","made":{"duration":8,...}}.
/// For commands whose usage has an <output...> argument (always the last file):
///   - "output" is added to the result, plus "made": the length, size and sound of the new file;
///   - missing folders in the output path are created;
///   - the output may be the same file as the input: the edit goes to a temporary file that then replaces it.
///
/// Flags not in the usage are refused (with a suggestion), so a typo never fails silently.
pub fn run_cli(title: &str, commands: &Commands, argv: &[String]) -> i32 {
    // A background job writes its own process id into its job file as it starts (see start_job).
    if std::env::var_os("JOEDIT_JOB").is_some() {
        let id = std::process::id();
        update_job(Answer::from_iter([("pid".to_string(), json!(id)), ("begun".to_string(), json!(begun(id)))]), &[]);
    }
    // Ctrl+C or `jobs cancel`: stop cleanly (temporary folders are deleted, pack work is called off).
    STOP_HANDLER.call_once(|| {
        let _ = ctrlc::set_handler(stop_now);
    });
    let name = argv.first().map(String::as_str);
    let given = argv.get(1..).unwrap_or_default();
    let Some(command) = name.and_then(|name| commands.get(name)) else {
        let unknown = name.filter(|name| !["help", "--help", "-h"].contains(name));
        if let Some(name) = unknown {
            let names: Vec<&str> = commands.keys().copied().collect();
            let guess = closest(name, &names).map(|g| format!(" Did you mean \"{g}\"?")).unwrap_or_default();
            eprintln!("Unknown command: {name}.{guess}\n");
        }
        println!("{title}\n\nCommands:");
        for command in commands.values() {
            println!("  {}", command.usage);
        }
        return i32::from(unknown.is_some());
    };
    // --background (anywhere, for any command) runs the command as a job and answers at once with its id.
    let (background, rest) = split_background(given, &command.usage);
    let mut args = parse_args(&rest);
    if args.flags.contains_key("help") {
        println!("Usage: {}", command.usage);
        return 0;
    }
    let produces_file = command.usage.contains("<output");
    let output = if produces_file { args.positional.last().cloned() } else { None };
    let mut temporary: Option<String> = None;
    *DAMAGED.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let mut attempt = || -> Result<()> {
        // Refuse flags this command does not have.
        let known = known_flags(&command.usage);
        for flag in args.flags.keys() {
            if known.contains(flag) {
                continue;
            }
            let names: Vec<&str> = known.iter().map(String::as_str).collect();
            let guess = closest(flag, &names).map(|g| format!(" Did you mean --{g}?")).unwrap_or_default();
            let all = if known.is_empty() {
                " This command has no flags.".to_string()
            } else {
                format!(" This command's flags: {}", known.iter().map(|k| format!("--{k}")).collect::<Vec<_>>().join(" "))
            };
            bail!("Unknown flag --{flag}.{guess}{all}");
        }
        // The output is always the last file: with one too few, an input would be taken for it.
        let files = files_of(&command.usage);
        if produces_file && !args.positional.is_empty() && args.positional.len() < files.len() {
            let what = if args.positional.len() + 1 == files.len() { "Missing output path" } else { "Missing files" };
            bail!("{what}: this command takes {}, and got only \"{}\".", files.join(" "), args.positional.join("\" \""));
        }
        // One too many, and the command would write over an input.
        if produces_file && args.positional.len() > files.len() && !command.usage.contains("[more inputs...]") {
            bail!("Too many files: this command takes {}, and got \"{}\".", files.join(" "), args.positional.join("\" \""));
        }
        // An output format joEdit cannot write: say so now, not after the work is done.
        if let Some(output) = &output {
            check_output_format(output, &command.usage)?;
        }
        if background {
            // The same command line again (area included, e.g. "music song ..."), without the job's --background.
            let all: Vec<String> = std::env::args().skip(1).collect();
            let mut again = if all.ends_with(given) { all[..all.len() - given.len()].to_vec() } else { argv[..1].to_vec() };
            again.extend(rest.iter().cloned());
            let mut answer = Answer::new();
            answer.insert("ok".into(), json!(true));
            answer.extend(start_job(&again)?);
            println!("{}", json_text(&answer));
            return Ok(());
        }
        // Where the output really goes: a symbolic link is followed, so the edit lands in the file it points at and
        // the link stays a link.
        let target = output.as_deref().map(link_target);
        let mut in_place = false;
        if let (Some(output), Some(target)) = (&output, &target) {
            let folder = std::path::absolute(target)?.parent().map(Path::to_path_buf).unwrap_or_default();
            fs::create_dir_all(&folder).with_context(|| format!("Could not make the folder {}", path_string(&folder)))?;
            // A single output file is written under a temporary name next to it and only gets its real name when the
            // command worked: a failed command never leaves a broken file and keeps the old one, and an in-place edit
            // (the output is one of the inputs, by any name or link) never reads a half-written input.
            let inputs = &args.positional[..args.positional.len() - 1];
            in_place = inputs.iter().any(|input| same_file(input, output));
            if in_place {
                may_be_replaced(output)?;
            }
            if in_place || writes_one_file(output) {
                let path = temporary_sibling(target);
                // A folder joEdit may not write in fails now, naming the folder (not after the work).
                fs::File::create(&path).with_context(|| format!("Cannot write in the folder {}", path_string(&folder)))?;
                let _ = fs::remove_file(&path);
                if let Some(last) = args.positional.last_mut() {
                    *last = path.clone();
                }
                *TEMPORARY_OUTPUT.lock().unwrap_or_else(|e| e.into_inner()) = Some((path.clone(), output.clone()));
                remember_temporary(Path::new(&path));
                temporary = Some(path);
            }
        }
        let mut result = run_command(command, &args)?;
        if let Some(damaged) = DAMAGED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().filter(|_| in_place) {
            bail!("\"{damaged}\" is damaged, so it was not replaced. Give the result another name to keep what could be read of it.");
        }
        if let (Some(temporary), Some(output), Some(target)) = (&temporary, &output, &target) {
            if Path::new(temporary).exists() {
                // The file keeps who may read and write it. (Windows keeps that with the folder.)
                if let Some(now) = fs::metadata(target).ok().filter(|_| cfg!(unix)) {
                    let _ = fs::set_permissions(temporary, now.permissions());
                }
                move_into_place(temporary, target, || same_bytes(temporary, target))?;
                forget_probe(Path::new(target));
            }
            // Files named after the output get the real name too: "voice.wav.consent.txt", "voice.words.json".
            let (folder, name) = (Path::new(temporary).parent().unwrap_or(Path::new("")), Path::new(temporary).file_name().unwrap_or_default().to_string_lossy());
            let shown = if folder.as_os_str().is_empty() { Path::new(".") } else { folder };
            let stem = without_extension(&name);
            for entry in fs::read_dir(shown).into_iter().flatten().flatten() {
                let other = entry.file_name().to_string_lossy().into_owned();
                if let Some(rest) = other.strip_prefix(stem).filter(|rest| rest.starts_with(['.', '-'])) {
                    let (from, to) = (path_string(entry.path()), format!("{}{rest}", without_extension(target)));
                    move_into_place(&from, &to, || same_bytes(&from, &to))?;
                }
            }
            *TEMPORARY_OUTPUT.lock().unwrap_or_else(|e| e.into_inner()) = None;
            // The answer speaks of the real file, never of its temporary name.
            for (_, value) in result.iter_mut() {
                rename_in(value, temporary, output);
                rename_in(value, without_extension(temporary), without_extension(output));
            }
        }
        let made = output.as_deref().and_then(describe_made);
        let mut answer = Answer::new();
        answer.insert("ok".into(), json!(true));
        if let Some(output) = &output {
            answer.insert("output".into(), json!(output));
        }
        answer.extend(result);
        let warned = std::mem::take(&mut *WARNINGS.lock().unwrap_or_else(|e| e.into_inner()));
        if !warned.is_empty() {
            let mut all: Vec<Value> = answer.get("warnings").and_then(Value::as_array).cloned().unwrap_or_default();
            all.extend(warned.into_iter().map(Value::String).filter(|w| !all.contains(w)).collect::<Vec<_>>());
            answer.insert("warnings".into(), Value::Array(all));
        }
        if let Some(made) = made {
            answer.insert("made".into(), Value::Object(made));
        }
        finish_job(Answer::from_iter([("state".to_string(), json!("done")), ("result".to_string(), Value::Object(answer.clone()))]));
        println!("{}", json_text(&answer));
        start_compressing(output.as_deref());
        Ok(())
    };
    match attempt() {
        Ok(()) => 0,
        Err(error) => {
            // Stopped (see stop_now): the work fails as the program ends, which is not a failed job.
            while STOPPING.load(std::sync::atomic::Ordering::SeqCst) {
                sleep_ms(1000);
            }
            let mut message = format!("{error:#}");
            if let (Some(temporary), Some(output)) = (&temporary, &output) {
                let _ = fs::remove_file(temporary);
                *TEMPORARY_OUTPUT.lock().unwrap_or_else(|e| e.into_inner()) = None;
                // The error speaks of the real file too.
                let mut text = Value::String(message);
                rename_in(&mut text, temporary, output);
                message = text.as_str().unwrap_or_default().to_string();
            }
            finish_job(Answer::from_iter([("state".to_string(), json!("failed")), ("error".to_string(), json!(message))]));
            eprintln!("Error: {message}");
            eprintln!("Usage: {}", command.usage);
            1
        }
    }
}

// The files a command takes, from its usage up to its output: ["<input>", "<output.png>"].
fn files_of(usage: &str) -> Vec<&str> {
    let mut files = Vec::new();
    let mut rest = usage;
    while let Some(start) = rest.find('<') {
        let Some(end) = rest[start..].find('>').map(|at| start + at + 1) else { break };
        files.push(&rest[start..end]);
        if rest[start..].starts_with("<output") {
            break;
        }
        rest = &rest[end..];
    }
    files
}

// Take the job flag out of a command line: (run as a background job?, the command's own arguments).
// A command with a `--background <color>` flag of its own (3d title, turntable) keeps `--background <value>`;
// a bare `--background` (last, or followed by another flag) is the job flag there.
fn split_background(given: &[String], usage: &str) -> (bool, Vec<String>) {
    let has_own = known_flags(usage).iter().any(|flag| flag == "background");
    let (mut background, mut rest) = (false, Vec::new());
    let mut i = 0;
    while i < given.len() {
        let item = &given[i];
        let value = given.get(i + 1).filter(|next| !next.starts_with("--"));
        if item == "--background" && !(has_own && value.is_some()) {
            background = true;
        } else if item == "--background" {
            rest.extend([item.clone(), value.cloned().unwrap_or_default()]);
            i += 1;
        } else {
            rest.push(item.clone());
        }
        i += 1;
    }
    (background, rest)
}

// Picture and document formats joEdit (and its ffmpeg) can open but not make.
const READ_ONLY_FORMATS: &[&str] = &["heic", "heif", "jxl", "psd", "svg", "svgz", "pdf", "dng", "cr2", "cr3", "nef", "arw", "raw"];

/// Every format a joEdit command can write, by extension: pictures, video, sound, and the data files some commands
/// make (transcripts, subtitles, scores, looks).
pub const WRITABLE_FORMATS: &[&str] = &[
    "png", "jpg", "jpeg", "webp", "avif", "tif", "tiff", "bmp", "gif", "mp4", "m4v", "mov", "mkv", "webm", "avi", "mp3", "wav", "m4a", "aac", "flac",
    "ogg", "opus", "aif", "aiff", "json", "srt", "vtt", "txt", "mid", "midi", "cube",
];

// Refuse an output whose extension joEdit cannot write (or that has none: the extension picks the format), before
// any work. Commands whose output is a folder (<output-folder>) are left alone.
fn check_output_format(output: &str, usage: &str) -> Result<()> {
    let placeholder = usage.rfind("<output").map(|at| &usage[at..]).and_then(|rest| rest.split('>').next()).unwrap_or("");
    if placeholder.contains("folder") {
        return Ok(());
    }
    let ext = extension(output);
    if ext.is_empty() {
        bail!("The output \"{output}\" has no extension, and the extension picks the format. Give one, e.g. .mp4, .png or .wav.");
    }
    if !WRITABLE_FORMATS.contains(&ext.as_str()) {
        let readable = if has_extension(output, READ_ONLY_FORMATS) { " (it can read them)" } else { "" };
        bail!("joEdit cannot write .{ext} files{readable}. Write .jpg, .png, .webp or .avif pictures, .mp4, .mov, .webm or .gif video, .wav, .mp3 or .m4a sound.");
    }
    Ok(())
}

// A single output file is written under a temporary name first (folders, and pictures in a row like frame-%04d.png, are not).
fn writes_one_file(output: &str) -> bool {
    !extension(output).is_empty() && !is_picture_row(output) && !Path::new(output).is_dir()
}

// Does ffmpeg number the pictures it writes here (%d, %04d)? In any other name a % is a % ("100%good.mp4").
fn is_picture_row(output: &str) -> bool {
    has_extension(output, &["png", "jpg", "jpeg", "webp", "avif", "tif", "tiff", "bmp", "gif"])
        && output.split('%').skip(1).any(|rest| rest.trim_start_matches(|c: char| c.is_ascii_digit()).starts_with('d'))
}

// The file a path names: a symbolic link is followed to the file it points at (even one not made yet).
pub fn link_target(path: &str) -> String {
    let mut at = PathBuf::from(path);
    for _ in 0..40 {
        let is_link = fs::symlink_metadata(&at).is_ok_and(|meta| meta.file_type().is_symlink());
        let Some(next) = is_link.then(|| fs::read_link(&at).ok()).flatten() else { break };
        at = if next.is_absolute() { next } else { at.parent().unwrap_or(Path::new("")).join(next) };
    }
    path_string(at)
}

// A path without its file's extension: "out/clip.mp4" → "out/clip" (a name with no extension stays as it is).
fn without_extension(path: &str) -> &str {
    let name_at = path.rfind(['/', '\\']).map_or(0, |at| at + 1);
    match path[name_at..].rfind('.') {
        Some(dot) if dot > 0 => &path[..name_at + dot],
        _ => path,
    }
}

/// The real name of the output a command is making. A command's output file is written under a temporary name and
/// gets its real name when the command worked (see run_cli): text that names the output (a consent record, a contact
/// sheet's title, metadata) should use `final_output(output)`. Any other path comes back as it is.
pub fn final_output(path: &str) -> String {
    match &*TEMPORARY_OUTPUT.lock().unwrap_or_else(|e| e.into_inner()) {
        Some((temporary, real)) if temporary == path => real.clone(),
        _ => path.to_string(),
    }
}

// A new name next to a file, with the same extension (so programs still know its format): "clip.mp4" →
// ".joedit-k3x9q2-clip.mp4".
pub fn temporary_sibling(output: &str) -> String {
    let folder = Path::new(output).parent().unwrap_or(Path::new(""));
    let name = Path::new(output).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    path_string(folder.join(format!(".joedit-{}-{name}", random_id(6))))
}

// Replace a path inside every text of an answer (as written, and as written inside JSON text).
fn rename_in(value: &mut Value, from: &str, to: &str) {
    match value {
        Value::String(text) => {
            let quoted = |path: &str| json_text(&path).trim_matches('"').to_string();
            if text.contains(from) {
                *text = text.replace(from, to);
            } else if text.contains(&quoted(from)) {
                *text = text.replace(&quoted(from), &quoted(to));
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|item| rename_in(item, from, to)),
        Value::Object(map) => map.iter_mut().for_each(|(_, item)| rename_in(item, from, to)),
        _ => {}
    }
}

// Every --flag named in a usage line.
fn known_flags(usage: &str) -> Vec<String> {
    static FLAG: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"--([A-Za-z][\w-]*)").expect("flag pattern"));
    let mut known: Vec<String> = Vec::new();
    for found in FLAG.captures_iter(usage) {
        if !known.contains(&found[1].to_string()) {
            known.push(found[1].to_string());
        }
    }
    known
}

// Run a command. When the video hardware fails after it has taken frames, which are gone then, the whole command runs again
// on the processor (nothing is in place yet); when an AI model fails on the GPU (out of memory), it runs again on the processor.
fn run_command(command: &Command, args: &Args) -> Result<Answer> {
    let failed_before = HARDWARE_FAILED.load(Ordering::SeqCst);
    let mut result = try_command(command, args);
    if result.is_err() && !failed_before && HARDWARE_FAILED.load(Ordering::SeqCst) {
        eprintln!("The computer's video hardware failed: starting again on the processor.");
        result = try_command(command, args);
    }
    let by_model = |error: &Error| ONNX_GPU_USED.load(std::sync::atomic::Ordering::Relaxed) && format!("{error:#}").contains("Non-zero status code");
    if result.as_ref().is_err_and(by_model) && !ONNX_GPU_OFF.swap(true, std::sync::atomic::Ordering::Relaxed) {
        ONNX_GPU_USED.store(false, std::sync::atomic::Ordering::Relaxed);
        LOADED_MODELS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        return try_command(command, args);
    }
    result
}

// A crash inside a command (a bug, or a part not written yet) becomes an ordinary error.
fn try_command(command: &Command, args: &Args) -> Result<Answer> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (command.run)(args))) {
        Ok(result) => result,
        Err(panic) => {
            let why = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            bail!("joEdit crashed ({why}). Please report this.")
        }
    }
}

// ---------- Smaller files later ----------
// The video hardware writes fast, and big. So that nobody waits for a small file, joEdit makes it afterwards:
//   - Every H.264 video the hardware writes carries HARDWARE_MARK in its first frame. x264 does not copy it, so a file says
//     itself whether it can still be made smaller, wherever it is moved, and is compressed only once.
//   - A command that made such a file notes it in .jobs/compress/ (run_cli), and starts one program (compress_waiting) that
//     waits until the file has been left alone for 10 minutes. It then writes the picture again with x264 as joEdit does
//     without the hardware (FINAL_PRESET, FINAL_CRF), and puts that in the file's place. With nothing left to do it ends.
//   - It never gets in the way: it has the lowest priority and half of the processor at most, holds still while any joEdit command works (WORKING), and waits
//     for the charger on a laptop. No command ever finds a file replaced under its hands.
//   - A file is replaced only by one that has every frame, looks the same and is clearly smaller.
//   - Films know their clips by size and time: before_compressed tells them what the file was.
// JOEDIT_COMPRESS=0 turns it off; another number is the minutes to wait.

const HARDWARE_MARK: &str = "joEdit video hardware";

/// An encoder's settings (see nvenc) that also put HARDWARE_MARK into the video. (HEVC cannot hold it.)
pub fn marked(mut settings: Vec<String>) -> Vec<String> {
    // The numbers are the mark's own id, which H.264 asks for.
    for filter in settings.iter_mut().filter(|setting| setting.starts_with("h264_metadata=")) {
        *filter += &format!(":sei_user_data=8f1d6b52-3c7e-4a95-b2d4-6e917a5c3f28+{HARDWARE_MARK}");
    }
    settings
}

/// Whether the video hardware wrote this video, and nobody made it smaller yet.
pub fn is_hardware_made(file: &str) -> bool {
    use std::io::{Seek, SeekFrom};
    let find = || -> std::io::Result<bool> {
        let mut video = fs::File::open(file)?;
        // An .mp4 or .mov is a row of boxes: a length and a name each. The frames are in "mdat".
        let mut at = 0;
        let mut head = [0u8; 16];
        while video.read_exact(&mut head).is_ok() && head[4..8].iter().all(u8::is_ascii_alphanumeric) && &head[4..8] != b"mdat" {
            let length = match u32::from_be_bytes([head[0], head[1], head[2], head[3]]) {
                1 => u64::from_be_bytes(head[8..].try_into().unwrap_or_default()),
                length => u64::from(length),
            };
            if length < 8 {
                break;
            }
            at += length;
            video.seek(SeekFrom::Start(at))?;
        }
        video.seek(SeekFrom::Start(at))?;
        let mut start = Vec::new();
        video.take(4 << 20).read_to_end(&mut start)?;
        Ok(start.windows(HARDWARE_MARK.len()).any(|bytes| bytes == HARDWARE_MARK.as_bytes()))
    };
    has_extension(file, SMALLER_FILES) && find().unwrap_or(false)
}

// The files a compressed picture can go back into.
const SMALLER_FILES: &[&str] = &["mp4", "m4v", "mov", "mkv"];

static COMPRESSING: LazyLock<PathBuf> = LazyLock::new(|| std::path::absolute(JOBS.join("compress")).unwrap_or_else(|_| JOBS.join("compress")));

// How long a file must be left alone (None: compressing later is turned off).
fn compress_after() -> Option<Duration> {
    let minutes = std::env::var("JOEDIT_COMPRESS").ok().and_then(|text| text.trim().parse::<f64>().ok()).unwrap_or(10.0);
    (minutes > 0.0).then(|| Duration::from_secs_f64((minutes * 60.0).min(1e6)))
}

// joEdit's note about a file. what: "waiting" (to be compressed) or "done".
fn compress_note(what: &str, file: &Path) -> PathBuf {
    COMPRESSING.join(format!("{what}-{}.json", &hex::encode(sha2::Sha256::digest(path_string(file)))[..16]))
}

fn compress_notes(what: &str) -> Vec<(PathBuf, Value)> {
    let notes = fs::read_dir(&*COMPRESSING).into_iter().flatten().flatten().map(|entry| entry.path());
    let notes = notes.filter(|path| path.file_name().is_some_and(|name| name.to_string_lossy().starts_with(what)) && has_extension(&path_string(path), &["json"]));
    notes.filter_map(|path| read_json_quietly(&path).map(|note| (path, note))).collect()
}

/// The files that will be made smaller later.
pub fn waiting_to_compress() -> Vec<String> {
    compress_notes("waiting").iter().filter_map(|(_, note)| note["file"].as_str().map(str::to_string)).collect()
}

static MADE_BESIDES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// A command made this finished video, and it is not its <output>: it can be made smaller later, too.
pub fn compress_later(file: &str) {
    MADE_BESIDES.lock().unwrap_or_else(|e| e.into_inner()).push(file.to_string());
}

// Note the files a command made, and see that a program waits for them.
fn start_compressing(output: Option<&str>) {
    if compress_after().is_none() {
        return;
    }
    let mut made = std::mem::take(&mut *MADE_BESIDES.lock().unwrap_or_else(|e| e.into_inner()));
    made.extend(output.map(str::to_string));
    for file in made.iter().filter(|file| is_hardware_made(file)) {
        // (A folder that cannot be written to: the file stays as it is.)
        if let Ok(file) = dunce::canonicalize(file) {
            let _ = fs::create_dir_all(&*COMPRESSING);
            let _ = write_json_file(compress_note("waiting", &file), &json!({ "file": path_string(&file), "since": now_ms() }));
        }
    }
    if waiting_to_compress().is_empty() || only_one("compressor").is_none() {
        return;
    }
    let Ok(program) = std::env::current_exe() else { return };
    let absolute = |path: &Path| std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut command = Process::new(program);
    // In a folder of its own: Windows keeps the folder a program works in from being moved or deleted.
    command.arg(COMPRESS_WAITING).current_dir(&*COMPRESSING).env("JOEDIT_HOME", absolute(&LIB)).env("JOEDIT_JOBS", absolute(&JOBS)).env_remove("JOEDIT_JOB");
    let _ = spawn_detached(command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()));
}

// A lock that one program at a time can have. None: another one has it.
fn only_one(name: &str) -> Option<fs::File> {
    let lock = compress_lock(name)?;
    lock.try_lock().is_ok().then_some(lock)
}

fn compress_lock(name: &str) -> Option<fs::File> {
    fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(COMPRESSING.join(format!("{name}.lock"))).ok()
}

/// Held by a command while it works: meanwhile no file is compressed, and none is replaced.
pub fn working() -> Option<fs::File> {
    compress_after()?;
    fs::create_dir_all(&*COMPRESSING).ok()?;
    let lock = compress_lock(WORKING)?;
    lock.lock_shared().ok()?;
    Some(lock)
}

const WORKING: &str = "working";

/// What a compressed file was before: its size, and its contents' SHA-256. None: it was not compressed, or changed since.
pub fn before_compressed(file: &str) -> Option<(u64, String)> {
    let file = dunce::canonicalize(file).ok()?;
    let note = read_json_quietly(compress_note("done", &file))?;
    is_as_noted(&file, &note).then(|| Some((note["was"].as_u64()?, note["sha256"].as_str()?.to_string())))?
}

// Is the file the one that was put there, as far as its size and time tell?
fn is_as_noted(file: &Path, note: &Value) -> bool {
    fs::metadata(file).is_ok_and(|now| note["size"] == json!(now.len()) && note["time"] == json!(modified_ns(&now)))
}

fn modified_ns(facts: &fs::Metadata) -> String {
    facts.modified().ok().and_then(|time| time.duration_since(SystemTime::UNIX_EPOCH).ok()).map_or_else(String::new, |time| time.as_nanos().to_string())
}

/// The argument that makes joEdit the program that waits and compresses (see start_compressing).
pub const COMPRESS_WAITING: &str = "--compress-waiting";

/// Make the noted files smaller, one after the other, each when it has been left alone long enough. Ends when none is left,
/// or when an hour went by without work (on battery, say): the next command that makes a video starts it again.
pub fn compress_waiting() {
    let Some(rest) = compress_after() else { return };
    STOP_HANDLER.call_once(|| {
        let _ = ctrlc::set_handler(stop_now);
    });
    lowest_priority();
    // (A file noted while the last program was ending found the lock taken: look again after letting go of it.)
    while let Some(_only) = only_one("compressor").filter(|_| !compress_notes("waiting").is_empty()) {
        clean_compressing();
        let mut worked = Instant::now();
        loop {
            let waiting = compress_notes("waiting");
            if waiting.is_empty() {
                break;
            }
            if worked.elapsed() > rest + Duration::from_secs(3600) {
                return;
            }
            let ready = waiting.into_iter().find(|(_, note)| is_left_alone(note, rest));
            let Some((path, note)) = ready.filter(|_| !is_working() && on_charger()) else {
                std::thread::sleep(rest.min(Duration::from_secs(10)));
                continue;
            };
            let file = note["file"].as_str().unwrap_or_default();
            // Whatever comes of it, it is tried once: a file that fails stays as it is. One that changed is waited for again
            // (the command that changed it may have noted it already).
            let changed = matches!(make_smaller(file, "h264", true), Ok(Smaller::Changed));
            if changed && is_hardware_made(file) {
                let _ = write_json_file(&path, &json!({ "file": file, "since": now_ms() }));
            } else if read_json_quietly(&path).is_none_or(|now| now == note) {
                let _ = fs::remove_file(&path);
            }
            worked = Instant::now();
        }
    }
}

// Files a stopped program left, and notes about files that are gone or were changed.
fn clean_compressing() {
    for entry in fs::read_dir(&*COMPRESSING).into_iter().flatten().flatten().filter(|entry| entry.file_name().to_string_lossy().starts_with("part-")) {
        let _ = fs::remove_file(entry.path());
    }
    for (path, note) in compress_notes("done") {
        if !is_as_noted(Path::new(note["file"].as_str().unwrap_or_default()), &note) {
            let _ = fs::remove_file(path);
        }
    }
}

// Has nobody written this file for so long, and has no program it open? (One that is gone is ready: ready to be forgotten.)
fn is_left_alone(note: &Value, rest: Duration) -> bool {
    let file = note["file"].as_str().unwrap_or_default();
    let noted = Duration::from_millis(now_ms().saturating_sub(note["since"].as_u64().unwrap_or(0)));
    let written = fs::metadata(file).and_then(|facts| facts.modified()).ok().and_then(|time| time.elapsed().ok());
    noted >= rest && written.is_none_or(|age| age >= rest) && !is_open(file)
}

// Only Windows can say so, and only there it matters: elsewhere a program that reads the old file keeps it to its end.
#[cfg(windows)]
fn is_open(file: &str) -> bool {
    use std::os::windows::fs::OpenOptionsExt;
    fs::OpenOptions::new().read(true).share_mode(0).open(file).is_err_and(|error| in_use(&error))
}

#[cfg(not(windows))]
fn is_open(_file: &str) -> bool {
    false
}

// Does a joEdit command work now?
fn is_working() -> bool {
    only_one(WORKING).is_none()
}

/// What came of making a file smaller.
pub enum Smaller {
    Done { was: u64, size: u64 },
    /// The file stays as it is, and why.
    Kept(&'static str),
    /// The file was edited or replaced in the meantime, or (on Windows) another program has it open.
    Changed,
}

/// Write a video the hardware made again with x264 (or codec: "hevc", "av1"), and put it in its place. behind: this is the
/// program that works behind the others, and holds still while they work.
pub fn make_smaller(file: &str, codec: &str, behind: bool) -> Result<Smaller> {
    let real = link_target(file);
    let path = Path::new(&real);
    let Some(before) = file_state(path) else { return Ok(Smaller::Changed) };
    fs::create_dir_all(&*COMPRESSING)?;
    let part = path_string(COMPRESSING.join(format!("part-{}.{}", random_id(8), extension(&real))));
    // On Windows a file moved here would bring the access rights of the folder it comes from. A copy gets those of this one.
    let ready = if cfg!(windows) { temporary_sibling(&real) } else { part.clone() };
    let result = (|| -> Result<Smaller> {
        compress(&real, &part, codec, behind)?;
        let size = fs::metadata(&part)?.len();
        if size as f64 > before.length as f64 * 0.9 {
            return Ok(Smaller::Kept("it would not get clearly smaller"));
        }
        if !looks_the_same(&part, &real, behind)? {
            return Ok(Smaller::Kept("it would look different"));
        }
        let sum = sha256_of(path)?;
        let facts = fs::metadata(path)?;
        if ready != part {
            fs::copy(&part, &ready)?;
        }
        // No command may start while the file is replaced, and none may be working.
        let mut nobody = behind.then(|| only_one(WORKING));
        while matches!(nobody, Some(None)) {
            sleep_ms(250);
            nobody = Some(only_one(WORKING));
        }
        if file_state(path).as_ref() != Some(&before) {
            return Ok(Smaller::Changed);
        }
        if cfg!(unix) {
            fs::set_permissions(&part, facts.permissions())?;
        }
        if let Err(error) = move_into_place(&ready, &real, || false) {
            return if behind && is_open(&real) { Ok(Smaller::Changed) } else { Err(error) };
        }
        // It is the same video: it keeps its time, and those who know it by its size are told.
        let _ = fs::OpenOptions::new().write(true).open(path).and_then(|file| file.set_modified(facts.modified()?));
        forget_probe(path);
        let named = dunce::canonicalize(path)?;
        let note = json!({ "file": path_string(&named), "size": size, "time": modified_ns(&fs::metadata(path)?), "was": before.length, "sha256": sum });
        write_json_file(compress_note("done", &named), &note)?;
        Ok(Smaller::Done { was: before.length, size })
    })();
    let _ = (fs::remove_file(&part), fs::remove_file(&ready));
    // Edited while it was read: then whatever was found is not about the file that is there now.
    let done = matches!(result, Ok(Smaller::Done { .. }));
    if !done && file_state(path).as_ref() != Some(&before) { Ok(Smaller::Changed) } else { result }
}

/// Write a video smaller, with its sound, subtitles and frame times as they are. codec: h264, hevc or av1.
pub fn compress(input: &str, output: &str, codec: &str, behind: bool) -> Result<()> {
    let picture = match codec {
        "h264" => strings!["-c:v", "libx264", "-preset", FINAL_PRESET, "-crf", FINAL_CRF],
        "hevc" => strings!["-c:v", "libx265", "-preset", "fast", "-crf", "22", "-tag:v", "hvc1", "-x265-params", "log-level=error"],
        "av1" => strings!["-c:v", "libsvtav1", "-preset", "6", "-crf", "24"],
        other => bail!("--codec is h264, hevc or av1 (not \"{other}\")."),
    };
    let (reading, writing) = if behind { (part_of_processor(6), part_of_processor(3)) } else { (0, 0) };
    let mut args = [counted_ffmpeg(), strings!["-threads", reading, "-i", input, "-map", "0:v:0", "-map", "0:a?", "-map", "0:s?", "-c", "copy"], picture].concat();
    args.extend(strings!["-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-enc_time_base:v", "demux", "-threads", writing, output]);
    let args = bt709(&args);
    let count = strings!["-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "default=nk=1:nw=1", input];
    let (counted, frames, messages) = run_behind(&FFPROBE, &count, input, behind)?;
    if !counted {
        bail!("ffprobe failed: {}", messages.trim());
    }
    let (succeeded, said, messages) = run_behind(&FFMPEG, &args, input, behind)?;
    all_encoded(&args, succeeded, &said, &messages, js_number(frames.lines().next().unwrap_or("")) as u64)
}

// How many threads are this part of the processor (3: a third). Behind, ffmpeg gets about half in all: somebody may be
// playing a game.
fn part_of_processor(part: usize) -> usize {
    std::thread::available_parallelism().map_or(1, |cores| cores.get().div_ceil(part))
}

// Does every frame of the new video look like the old one's? The new ones have an SSIM of 0.94 (heavy moving grain) to 0.99;
// a broken frame falls far below.
fn looks_the_same(new: &str, old: &str, behind: bool) -> Result<bool> {
    const LEAST: f64 = 0.85;
    let frames = "settb=1/1000,setpts=N,format=yuv420p"; // the first with the first, and so on
    let compare = format!("[0:v:0]{frames}[new];[1:v:0]{frames}[old];[new][old]ssim=stats_file=-");
    // (Two videos are read and compared at the same time: a share for each.)
    let threads = if behind { part_of_processor(6) } else { 0 };
    let read = |file: &str| strings!["-threads", threads, "-i", file];
    let args = [strings!["-hide_banner", "-loglevel", "error", "-filter_complex_threads", threads], read(new), read(old), strings!["-lavfi", compare, "-f", "null", "-"]].concat();
    let (succeeded, said, messages) = run_behind(&FFMPEG, &args, old, behind)?;
    if !succeeded {
        bail!("ffmpeg failed: {}", messages.trim());
    }
    let mut alike = said.lines().filter_map(|line| line.split("All:").nth(1)).map(|text| js_number(text.split(' ').next().unwrap_or(""))).peekable();
    Ok(alike.peek().is_some() && alike.all(|ssim| ssim >= LEAST))
}

// Run ffmpeg or ffprobe: whether it worked, what it wrote, and its messages. behind: hold it still while a joEdit command works, and
// open `file`, the video it reads, for it: on Windows nobody could edit, move or delete a file that ffmpeg opened itself.
fn run_behind(program: &str, args: &[String], file: &str, behind: bool) -> Result<(bool, String, String)> {
    let ((messages, stderr), (said, stdout)) = (Messages::new()?, Messages::new()?);
    let mut command = Process::new(program);
    if behind {
        // "fd:" is its standard input, read as a file.
        command.args(args.iter().map(|arg| if arg == file { "fd:" } else { arg })).stdin(fs::File::open(file)?);
    } else {
        command.args(args).stdin(Stdio::null());
    }
    let mut child = spawn_safely(command.stdout(stdout).stderr(stderr)).map_err(|error| not_installed("ffmpeg", error))?;
    let mut held = false;
    let ended = loop {
        if let Some(ended) = child.try_wait()? {
            break ended;
        }
        if behind && held != is_working() {
            held = !held;
            hold_still(&child, held);
        }
        sleep_ms(if behind { 250 } else { 20 });
    };
    Ok((ended.success(), said.read(), messages.read()))
}

// Stop a program where it is, or let it go on.
#[cfg(unix)]
fn hold_still(child: &Child, still: bool) {
    // SAFETY: a plain system call with numbers, on a program this one started and has not waited for.
    unsafe { libc::kill(child.id() as i32, if still { libc::SIGSTOP } else { libc::SIGCONT }) };
}

#[cfg(windows)]
fn hold_still(child: &Child, still: bool) {
    use std::os::windows::io::AsRawHandle;
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtSuspendProcess(process: *mut std::ffi::c_void) -> i32;
        fn NtResumeProcess(process: *mut std::ffi::c_void) -> i32;
    }
    // SAFETY: the handle is this program's own, of a program it started, and open as long as `child` is.
    unsafe { if still { NtSuspendProcess(child.as_raw_handle()) } else { NtResumeProcess(child.as_raw_handle()) } };
}

// This program, and those it starts, only get what no other program wants (on a Mac, the cores that take little power).
fn lowest_priority() {
    // SAFETY (all): plain system calls with numbers, about this program.
    #[cfg(target_os = "macos")]
    unsafe {
        libc::setpriority(libc::PRIO_DARWIN_PROCESS, 0, libc::PRIO_DARWIN_BG);
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
    }
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, IDLE_PRIORITY_CLASS, SetPriorityClass};
        SetPriorityClass(GetCurrentProcess(), IDLE_PRIORITY_CLASS);
    }
}

// False on a laptop that runs on its battery (JOEDIT_COMPRESS_ON_BATTERY=1: that does not matter).
fn on_charger() -> bool {
    if std::env::var("JOEDIT_COMPRESS_ON_BATTERY").is_ok_and(|v| !v.is_empty()) {
        return true;
    }
    #[cfg(target_os = "macos")]
    return !run("pmset", &["-g", "batt"]).is_ok_and(|said| said.contains("'Battery Power'"));
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
        // SAFETY: all zeros is a valid value, and the call only fills it in.
        let mut power: SYSTEM_POWER_STATUS = unsafe { std::mem::zeroed() };
        let asked = unsafe { GetSystemPowerStatus(&mut power) };
        asked == 0 || power.ACLineStatus != 0
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        // (scope "Device": the battery of a mouse or a headset.)
        let says = |supply: &Path, what: &str| fs::read_to_string(supply.join(what)).unwrap_or_default().trim().to_string();
        let supplies = fs::read_dir("/sys/class/power_supply").into_iter().flatten().flatten().map(|entry| entry.path());
        !supplies.into_iter().any(|supply| says(&supply, "status") == "Discharging" && says(&supply, "scope") != "Device")
    }
}

// ---------- Background jobs ----------
// A command run with --background starts again as its own program (with JOEDIT_JOB set) and answers at once.
// Each job is a file in .jobs/<id>.json: { id, command, state: running | done | failed | cancelled, started,
// finished, result (the command's JSON answer), error, pid }, and what it prints to stderr goes to .jobs/<id>.log.
// `jobs list | wait | cancel` read them: a running job's progress is the last line of its log.

/// The jobs folder: .jobs in joEdit's folder, or $JOEDIT_JOBS (the tests keep their jobs apart this way).
pub static JOBS: LazyLock<PathBuf> = LazyLock::new(|| match std::env::var_os("JOEDIT_JOBS").filter(|jobs| !jobs.is_empty()) {
    Some(jobs) => PathBuf::from(jobs),
    None => LIB.join(".jobs"),
});

fn job_file(id: &str) -> PathBuf {
    JOBS.join(format!("{id}.json"))
}

// One change to a job's file at a time: the job's own threads (parallel scenes all note temporary folders) take
// turns through JOB_RECORD, and programs (the job, `jobs cancel`) through the system's lock on <id>.lock, which the
// system lets go of even when a program is stopped by force. `change` edits the job and says whether to save it.
static JOB_RECORD: Mutex<()> = Mutex::new(());

fn change_job(id: &str, change: impl FnOnce(&mut Map<String, Value>) -> bool) -> Result<()> {
    let _one_thread = JOB_RECORD.lock().unwrap_or_else(|e| e.into_inner());
    let lock = fs::OpenOptions::new().create(true).truncate(false).write(true).open(JOBS.join(format!("{id}.lock")))?;
    let _ = lock.lock(); // a folder whose system cannot lock files still works, one program at a time
    let Some(Value::Object(mut job)) = read_json_quietly(job_file(id)) else { return Ok(()) };
    if change(&mut job) {
        write_json_file(job_file(id), &job)?;
    }
    Ok(())
    // `lock` is let go here
}

// Start a command (its joedit arguments) as a background job.
fn start_job(args: &[String]) -> Result<Answer> {
    fs::create_dir_all(&*JOBS)?;
    // Jobs finished over a week ago are forgotten.
    for entry in fs::read_dir(&*JOBS)?.flatten() {
        let old = entry.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
        if old.is_some_and(|age| age > Duration::from_secs(7 * 24 * 3600)) {
            let _ = fs::remove_file(entry.path());
        }
    }
    let id = format!("{}-{}", &iso_now()[..10], random_id(5));
    let log = fs::File::create(JOBS.join(format!("{id}.log")))?;
    let mut command = Process::new(std::env::current_exe()?);
    command.args(args).stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log).env("JOEDIT_JOB", &id);
    // The job file comes first, so even a command that finishes at once finds it. The job adds its own pid when it
    // starts (pid 0 until then).
    write_json_file(job_file(&id), &json!({ "id": id, "command": args.join(" "), "state": "running", "started": iso_now(), "pid": 0 }))?;
    if let Err(error) = spawn_detached(&mut command) {
        let _ = fs::remove_file(job_file(&id));
        return Err(error.into());
    }
    answer(json!({ "job": id, "state": "running", "next": format!("{CLI} jobs wait {id}") }))
}

/// Start a program that keeps running after this one ends (its own process group, no window on Windows).
/// Returns its process id. The child is not waited for.
pub fn spawn_detached(command: &mut Process) -> std::io::Result<u32> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
        // Windows gives a new program every handle marked inheritable, and this program's own stdin, stdout and stderr
        // are when whoever started it gave it pipes (an agent reading the answer). A job or pack worker holding them
        // kept that reader waiting until the job ended. Unmarked, they stay this program's: programs started with
        // inherited stdio get copies made for them, so nothing else changes.
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::{HANDLE_FLAG_INHERIT, SetHandleInformation};
        for handle in [std::io::stdin().as_raw_handle(), std::io::stdout().as_raw_handle(), std::io::stderr().as_raw_handle()] {
            if !handle.is_null() {
                // SAFETY: a plain call on this program's own standard handles; a failure only leaves the mark.
                unsafe { SetHandleInformation(handle as _, HANDLE_FLAG_INHERIT, 0) };
            }
        }
    }
    let child = spawn_safely(command)?;
    Ok(child.id())
}

// The job this program is (when it was started with --background), while it is running: change its file.
fn update_running_job(change: impl FnOnce(&mut Map<String, Value>)) {
    let Ok(id) = std::env::var("JOEDIT_JOB") else { return };
    let changed = change_job(&id, |job| {
        if job.get("state") != Some(&json!("running")) {
            return false; // cancelled meanwhile
        }
        change(job);
        true
    });
    if let Err(error) = changed {
        eprintln!("Warning: could not update the job's file: {error:#}");
    }
}

// Merge `change` into this job's file and drop the `remove` fields.
fn update_job(change: Answer, remove: &[&str]) {
    update_running_job(|job| {
        job.extend(change);
        for key in remove {
            job.shift_remove(*key);
        }
    });
}

// A background job notes its temporary files and folders in its job file, so `jobs cancel` can delete them even
// when the job had to be stopped by force.
fn remember_temporary(path: &Path) {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    update_running_job(|job| {
        let known = job.entry("temporary").or_insert_with(|| json!([]));
        if let Value::Array(known) = known {
            known.push(json!(path_string(absolute)));
        }
    });
}

fn finish_job(mut change: Answer) {
    change.insert("finished".into(), json!(iso_now()));
    update_job(change, &["temporary"]);
}

static PROGRESS_SAID: Mutex<Option<(Instant, String)>> = Mutex::new(None);

/// What a background job is doing now, e.g. "song: making 40/100, about 20 s left": a line in its log (stderr),
/// which `jobs list` shows. A new line at most once a second; nothing outside a job.
pub fn job_progress(text: &str) {
    if std::env::var_os("JOEDIT_JOB").is_none() {
        return;
    }
    let mut said = PROGRESS_SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.as_ref().is_some_and(|(at, before)| before == text || at.elapsed() < Duration::from_secs(1)) {
        return;
    }
    eprintln!("{text}");
    *said = Some((Instant::now(), text.to_string()));
}

/// A progress line as JSON: { line, fraction (from "3/8" or "40 of 100"), secondsLeft (from "about 20 s left" or
/// "about 2 min left") }, the last two when the line says.
pub fn progress_of(line: &str) -> Value {
    static FRACTION: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"(\d+(?:\.\d+)?)\s*(?:/|of)\s*(\d+(?:\.\d+)?)").expect("pattern"));
    static LEFT: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"about (\d+(?:\.\d+)?) (s|min) left").expect("pattern"));
    let mut progress = json!({ "line": line });
    let fraction = FRACTION.captures(line).map(|m| js_number(&m[1]) / js_number(&m[2])).filter(|f| (0.0..=1.0).contains(f));
    if let Some(fraction) = fraction {
        progress["fraction"] = json!(round_to(fraction, 3));
    }
    if let Some(left) = LEFT.captures(line) {
        progress["secondsLeft"] = json!(js_number(&left[1]) * if &left[2] == "min" { 60.0 } else { 1.0 });
    }
    progress
}

// A running job's progress: the last line its program printed to stderr (warnings aside).
fn job_log_progress(id: &str) -> Option<Value> {
    use std::io::{Seek, SeekFrom};
    let mut log = fs::File::open(JOBS.join(format!("{id}.log"))).ok()?;
    let length = log.metadata().ok()?.len();
    log.seek(SeekFrom::Start(length.saturating_sub(4096))).ok()?;
    let mut tail = Vec::new();
    log.read_to_end(&mut tail).ok()?;
    let tail = String::from_utf8_lossy(&tail);
    let line = tail.split(['\n', '\r']).map(str::trim).rfind(|line| !line.is_empty() && !line.starts_with("Warning:"))?;
    Some(progress_of(line))
}

/// Every job, newest first. A job whose program is gone without finishing is reported as failed.
pub fn list_jobs() -> Vec<Value> {
    let Ok(entries) = fs::read_dir(&*JOBS) else { return Vec::new() };
    let mut jobs: Vec<Value> = entries
        .flatten()
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(".json"))
        .filter_map(|entry| read_json_quietly(entry.path()))
        .filter(|job| job.is_object())
        .map(|mut job| {
            // pid 0: the job's program is still starting (given a minute before it counts as failed).
            let starting = job["pid"] == 0 && fs::metadata(entry_path(&job)).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age < Duration::from_secs(60));
            if job["state"] == "running" && !starting && !is_job_running(&job) {
                // It may have finished between reading its file and looking for its program: read it once more.
                match read_json_quietly(entry_path(&job)) {
                    Some(done) if done["state"] != "running" => job = done,
                    _ => {
                        job["state"] = json!("failed");
                        job["error"] = json!("it stopped without finishing (see its .log)");
                    }
                }
            }
            if job["state"] == "running"
                && let Some(progress) = job_log_progress(job["id"].as_str().unwrap_or_default())
            {
                job["progress"] = progress;
            }
            job
        })
        .collect();
    let started = |job: &Value| match &job["started"] {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    jobs.sort_by_key(|job| std::cmp::Reverse(started(job)));
    jobs
}

// Whether a job's own program still runs. The system gives the id of a program that has ended to a new one: one that began
// at another time is a stranger, which `jobs cancel` must not stop.
fn is_job_running(job: &Value) -> bool {
    let Some(pid) = job["pid"].as_u64().filter(|_| is_running(&job["pid"])) else { return false };
    match job["begun"].as_u64() {
        Some(then) => begun(pid as u32).abs_diff(then) <= 2,
        // (A job of joEdit 4.0 does not say when its program began: soon after the job did.)
        None => job["started"].as_str().is_none_or(|started| iso_time(begun(pid as u32).saturating_sub(60) * 1000).as_str() <= started),
    }
}

// When a program began, in seconds since 1970 (0: it is gone).
fn begun(pid: u32) -> u64 {
    let pid = sysinfo::Pid::from_u32(pid);
    let mut system = sysinfo::System::new();
    system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    system.process(pid).map_or(0, |program| program.start_time())
}

// A job's file, from its id.
fn entry_path(job: &Value) -> PathBuf {
    job_file(job["id"].as_str().unwrap_or_default())
}

/// One job by id.
pub fn get_job(id: &str) -> Result<Value> {
    list_jobs().into_iter().find(|job| job["id"] == id).ok_or_else(|| anyhow!("No job \"{id}\". See: {CLI} jobs list"))
}

/// Wait until a job finishes (or `timeout` seconds pass) and return it.
pub fn wait_job(id: &str, timeout: f64) -> Result<Value> {
    let until = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
    loop {
        let job = get_job(id)?;
        if job["state"] != "running" || Instant::now() > until {
            return Ok(job);
        }
        sleep_ms(500);
    }
}

/// Stop a job: its program, and any pack work it handed to a worker.
pub fn cancel_job(id: &str) -> Result<Value> {
    let job = get_job(id)?;
    if job["state"] != "running" {
        return Ok(job);
    }
    let pid = job["pid"].as_u64().unwrap_or(0);
    if let Ok(entries) = fs::read_dir(&*QUEUE) {
        // Pack jobs carry the id of the program that asked for them: tell the worker to stop, or drop a waiting request.
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.contains(&format!("-{pid}-")) {
                continue;
            }
            if let Some(base) = name.strip_suffix(".running") {
                let _ = fs::write(QUEUE.join(format!("{base}.cancel")), "");
            } else if name.ends_with(".json") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
    // The job and everything it started (ffmpeg, Blender ...), but not the shared pack workers.
    kill_tree(pid as u32);
    // The message files of the programs it ran (named after it, see Messages): a forced stop (Windows) leaves them.
    if let Ok(entries) = fs::read_dir(std::env::temp_dir()) {
        let prefix = format!("joedit-messages-{pid}-");
        for entry in entries.flatten().filter(|e| e.file_name().to_string_lossy().starts_with(&prefix)) {
            remove_file_patiently(&entry.path());
        }
    }
    // Then its file, in one turn (see change_job): the job is stopped, so the temporary places it lists are final.
    let mut cancelled = job;
    change_job(id, |record| {
        // What it was making in temporary places (a forced stop cannot clean up after itself).
        for path in record.get("temporary").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
            if Path::new(path).is_dir() {
                remove_folder(Path::new(path));
            } else {
                remove_file_patiently(Path::new(path));
            }
        }
        let running = record.get("state") == Some(&json!("running")); // else it finished in the meantime
        if running {
            record.insert("state".into(), json!("cancelled"));
            record.insert("finished".into(), json!(iso_now()));
            record.shift_remove("temporary");
        }
        cancelled = Value::Object(record.clone());
        running
    })?;
    Ok(cancelled)
}

// Delete a file, trying again for a moment (Windows keeps a file a program just had open locked briefly).
fn remove_file_patiently(file: &Path) {
    for _ in 0..10 {
        if fs::remove_file(file).is_ok() || !file.exists() {
            return;
        }
        sleep_ms(100);
    }
}

// The pack workers, and the uv that started each.
fn worker_pids() -> Vec<sysinfo::Pid> {
    let workers = list_packs().into_iter().filter_map(|pack| read_json_quietly(PACK_ENVIRONMENTS.join(&pack.name).join("worker.json")));
    workers.flat_map(|w| [w["pid"].as_u64(), w["starter"].as_u64()]).flatten().map(|p| sysinfo::Pid::from_u32(p as u32)).collect()
}

/// Stop a program and every program it started (ffmpeg, Blender, uv ...), and wait until they are gone (asked
/// politely first, then forced after 5 seconds). Pack workers among them are left running: they are shared by
/// every joEdit, and stop their own job when asked (a .cancel file). Returns false if the program was not found.
pub fn kill_tree(pid: u32) -> bool {
    end_tree(pid, true)
}

/// A running program: its id, its parent's, and when it started (seconds).
pub struct Program {
    pub id: u32,
    pub parent: Option<u32>,
    pub started: u64,
}

/// This program and all it started, parents first. Windows keeps a parent's id after the parent has ended, and gives the
/// id to another program soon: one that started before its "parent" is a stranger's.
pub fn with_descendants(root: u32, programs: &[Program]) -> Vec<u32> {
    let started = |id: u32| programs.iter().find(|p| p.id == id).map_or(0, |p| p.started);
    let mut tree = vec![root];
    let mut at = 0;
    while at < tree.len() {
        let (parent, since) = (tree[at], started(tree[at]));
        let children = programs.iter().filter(|p| p.parent == Some(parent) && p.started >= since && !tree.contains(&p.id));
        let children: Vec<u32> = children.map(|p| p.id).collect();
        tree.extend(children);
        at += 1;
    }
    tree
}

// with_root: false leaves the program itself running (it is this one, about to stop).
fn end_tree(pid: u32, with_root: bool) -> bool {
    if pid == 0 {
        return false;
    }
    let mut system = sysinfo::System::new();
    system.refresh_processes(sysinfo::ProcessesToUpdate::All, true);
    let root = sysinfo::Pid::from_u32(pid);
    if system.process(root).is_none() {
        return false;
    }
    // The program and its descendants (Linux lists a program's threads too: those are the program itself).
    let programs = system.processes().iter().filter(|(_, p)| p.thread_kind().is_none());
    let programs: Vec<Program> = programs.map(|(id, p)| Program { id: id.as_u32(), parent: p.parent().map(|q| q.as_u32()), started: p.start_time() }).collect();
    let tree: Vec<sysinfo::Pid> = with_descendants(pid, &programs).into_iter().map(sysinfo::Pid::from_u32).collect();
    // Pack workers (and the uv that started them) are spared, with everything below them.
    let workers = worker_pids();
    let spared = |p: &sysinfo::Pid| {
        let mut up = Some(*p);
        while let Some(at) = up {
            if workers.contains(&at) {
                return true;
            }
            up = system.process(at).and_then(|q| q.parent()).filter(|q| *q != root);
        }
        // An ancestor of a worker (the uv that runs it) stays too.
        workers.iter().any(|w| {
            let mut up = system.process(*w).and_then(|q| q.parent());
            while let Some(at) = up.filter(|q| *q != root) {
                if at == *p {
                    return true;
                }
                up = system.process(at).and_then(|q| q.parent());
            }
            false
        })
    };
    let doomed: Vec<sysinfo::Pid> = tree.into_iter().filter(|p| if *p == root { with_root } else { !spared(p) }).collect();
    let signal = |p: &sysinfo::Pid, force: bool| {
        if let Some(process) = system.process(*p) {
            if force { process.kill() } else { process.kill_with(sysinfo::Signal::Term).unwrap_or_else(|| process.kill()) };
        }
    };
    // The deepest first, so a parent does not start something new in the meantime. Windows has no polite stop (every
    // program is ended at once): there the program itself goes first, or it noted its ended ffmpeg as a failure
    // before `jobs cancel` could note the job as cancelled. Ended, it starts nothing new either.
    let mut order: Vec<&sysinfo::Pid> = doomed.iter().rev().collect();
    if cfg!(windows) {
        order.sort_by_key(|p| **p != root);
    }
    for p in order {
        signal(p, false);
    }
    // A background job leads its own process group: whatever it started that left the tree is still in it.
    // SAFETY (both): plain system calls with numbers.
    #[cfg(unix)]
    let leader = with_root && unsafe { libc::getpgid(pid as i32) } == pid as i32;
    #[cfg(unix)]
    let group = |signal: i32| {
        if leader {
            unsafe { libc::kill(-(pid as i32), signal) };
        }
    };
    #[cfg(unix)]
    group(libc::SIGTERM);
    let until = Instant::now() + Duration::from_secs(5);
    let alive = |p: &sysinfo::Pid| is_running(&json!(p.as_u32()));
    while doomed.iter().any(alive) && Instant::now() < until {
        sleep_ms(100);
    }
    for p in doomed.iter().filter(|p| alive(p)) {
        signal(p, true);
    }
    #[cfg(unix)]
    group(libc::SIGKILL);
    true
}

/// True if a program with this process id (a JSON number) is running.
pub fn is_running(pid: &Value) -> bool {
    let Some(pid) = pid.as_u64().filter(|p| *p > 0) else { return false };
    let pid = sysinfo::Pid::from_u32(pid as u32);
    let mut system = sysinfo::System::new();
    system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    // A finished child this program never waited for lingers as a "zombie": it is not running.
    system.process(pid).is_some_and(|p| !matches!(p.status(), sysinfo::ProcessStatus::Zombie | sysinfo::ProcessStatus::Dead))
}

// ---------- Packs ----------
// Packs are optional AI tools (open models) that run on this computer, no API keys needed.
// Each pack's recipe is a pyproject.toml (its Python needs), a uv.lock and a run.py (prints JSON). The recipes are
// built into the program (PACK_FILES) and written to packs/<name>/ when the pack is installed or run.
// `uv` installs each pack into its own private environment in .packs/<name>, so packs never clash.

include!(concat!(env!("OUT_DIR"), "/pack_files.rs"));

/// Where pack recipes are written (packs/joedit_pack.py, the pack runtime, comes with every release).
pub static PACK_RECIPES: LazyLock<PathBuf> = LazyLock::new(|| LIB.join("packs"));
/// Installed packs (created by `install`).
pub static PACK_ENVIRONMENTS: LazyLock<PathBuf> = LazyLock::new(|| LIB.join(".packs"));

#[derive(Debug, Clone, Serialize)]
pub struct PackInfo {
    pub name: String,
    pub description: String,
    pub installed: bool,
    /// False when the pack cannot run on this system (its pyproject.toml's environments leave it out).
    pub supported: bool,
}

/// A file of the built-in pack recipes, by its path inside packs/ ("song/uv.lock").
pub fn pack_file(path: &str) -> Option<&'static [u8]> {
    PACK_FILES.iter().find(|(name, _)| *name == path).map(|(_, bytes)| *bytes)
}

// The pack's built-in pyproject.toml, as text ("" for a name that is not a pack).
fn pack_toml(name: &str) -> String {
    String::from_utf8_lossy(pack_file(&format!("{name}/pyproject.toml")).unwrap_or_default()).into_owned()
}

/// The names of joEdit's packs (from the built-in recipes), sorted.
pub fn pack_names() -> Vec<String> {
    PACK_FILES.iter().filter_map(|(path, _)| path.strip_suffix("/pyproject.toml")).map(str::to_string).collect()
}

/// Every available pack, and whether it is installed.
pub fn list_packs() -> Vec<PackInfo> {
    static DESCRIPTION: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r#"(?m)^description\s*=\s*"(.*)""#).expect("pattern"));
    pack_names()
        .into_iter()
        .map(|name| {
            let toml = pack_toml(&name);
            let description = DESCRIPTION.captures(&toml).map(|c| c[1].to_string()).unwrap_or_default();
            let installed = is_pack_installed(&name);
            let supported = pack_runs_here(&toml);
            PackInfo { name, description, installed, supported }
        })
        .collect()
}

// True if a pack can be installed on this system: its pyproject.toml's `environments` (uv's list of the systems
// it is made for, like "sys_platform == 'linux' and platform_machine == 'x86_64'") include this one, or it has none.
fn pack_runs_here(toml: &str) -> bool {
    static LIST: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"(?s)\benvironments\s*=\s*\[(.*?)\]").expect("pattern"));
    static ITEM: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r#""([^"]*)"|'([^']*)'"#).expect("pattern"));
    let Some(list) = LIST.captures(toml) else { return true };
    let markers: Vec<&str> = ITEM.captures_iter(&list[1]).filter_map(|m| m.get(1).or(m.get(2)).map(|v| v.as_str())).collect();
    markers.is_empty() || markers.iter().any(|marker| marker_matches(marker))
}

/// True if a Python environment marker ("sys_platform == 'darwin' and platform_machine == 'arm64'") fits this
/// system. Knows and/or, == and != on sys_platform, platform_machine, platform_system and os_name.
pub fn marker_matches(marker: &str) -> bool {
    let value = |name: &str| -> Option<&'static str> {
        Some(match name {
            "sys_platform" => platform(),
            "os_name" => {
                if cfg!(windows) {
                    "nt"
                } else {
                    "posix"
                }
            }
            "platform_system" => match std::env::consts::OS {
                "macos" => "Darwin",
                "windows" => "Windows",
                "linux" => "Linux",
                other => other,
            },
            // What Python's platform.machine() says on each system.
            "platform_machine" => match (std::env::consts::OS, std::env::consts::ARCH) {
                ("windows", "x86_64") => "AMD64",
                ("windows", "aarch64") => "ARM64",
                ("macos", "aarch64") => "arm64",
                (_, arch) => arch,
            },
            _ => return None,
        })
    };
    let clause = |text: &str| -> bool {
        let text = text.trim().trim_matches(['(', ')']).trim();
        let (name, wanted, equal) = match (text.split_once("!="), text.split_once("==")) {
            (Some((name, wanted)), _) => (name, wanted, false),
            (None, Some((name, wanted))) => (name, wanted, true),
            _ => return true, // a test this does not know: assume it fits
        };
        let wanted = wanted.trim().trim_matches(['\'', '"']);
        value(name.trim()).is_none_or(|have| (have == wanted) == equal)
    };
    marker.split(" or ").any(|either| either.split(" and ").all(clause))
}

/// Installed = its Python environment is set up and its models were added (marked by models-ready).
pub fn is_pack_installed(name: &str) -> bool {
    let home = PACK_ENVIRONMENTS.join(name);
    home.join("pyvenv.cfg").exists() && home.join("models-ready").exists()
}

/// Is this model of a pack on disk whole: every file its recipe pins for this system (packs/<pack>/models.json, see
/// joedit_pack.py), at its full size.
pub fn has_pack_model(pack: &str, model: &str) -> bool {
    let system = if cfg!(target_os = "macos") { "mac" } else { "other" };
    let pinned = read_json_quietly(PACK_RECIPES.join(pack).join("models.json")).unwrap_or_default();
    has_pinned_files(&PACK_ENVIRONMENTS.join(pack).join("models").join("hub"), &pinned[system][model])
}

/// Are all files of these pinned repos ([{ "repo", "revision", "files": { path: size } }]) in this Hugging Face folder.
pub fn has_pinned_files(hub: &Path, repos: &Value) -> bool {
    repos.as_array().is_some_and(|repos| !repos.is_empty() && repos.iter().all(|repo| {
        let text = |name: &str| repo[name].as_str().unwrap_or_default();
        let folder = hub.join(format!("models--{}", text("repo").replace('/', "--"))).join("snapshots").join(text("revision"));
        let size = |file: &str| fs::metadata(file.split('/').fold(folder.clone(), |path, part| path.join(part))).ok().map(|m| m.len());
        repo["files"].as_object().is_some_and(|files| files.iter().all(|(file, bytes)| bytes.is_u64() && size(file) == bytes.as_u64()))
    }))
}

// The pack's recipe folder, written from the built-in recipe (write_pack_files). Fails with a helpful error for
// unknown names.
fn pack_recipe(name: &str) -> Result<PathBuf> {
    if name.is_empty() || pack_file(&format!("{name}/pyproject.toml")).is_none() {
        bail!("Unknown pack \"{name}\". Available packs: {}", pack_names().join(", "));
    }
    write_pack_files(name)
}

/// The stamp joEdit keeps in a recipe folder it wrote: one "file sha256" line per file, as written.
const RECIPE_STAMP: &str = ".joedit-recipe";

/// Write a recipe's built-in files ("song": packs/song/; "blender": packs/blender/run.py and kit.py) and answer the
/// folder. A recipe joEdit wrote (its stamp says so) is kept up to date. One that is not joEdit's is left alone
/// (your own run.py, or a test's stand-in): it only gets the stamp once every file matches the built-in one
/// (a joEdit 3.0 folder). A recipe that is not there is written whole. packs/joedit_pack.py is written if missing.
pub fn write_pack_files(name: &str) -> Result<PathBuf> {
    let folder = PACK_RECIPES.join(name);
    let prefix = format!("{name}/");
    let files: Vec<(&str, &[u8])> = PACK_FILES.iter().filter_map(|(path, bytes)| Some((path.strip_prefix(&prefix)?, *bytes))).collect();
    if files.is_empty() {
        bail!("joEdit has no recipe called \"{name}\".");
    }
    let place = |file: &str| file.split('/').fold(folder.clone(), |path, part| path.join(part));
    let sha = |bytes: &[u8]| hex::encode(sha2::Sha256::digest(bytes));
    let stamp_file = folder.join(RECIPE_STAMP);
    let stamp = fs::read_to_string(&stamp_file).unwrap_or_default();
    let written: HashMap<&str, &str> = stamp.lines().filter_map(|line| line.split_once(' ')).collect();
    let on_disk: Vec<Option<Vec<u8>>> = files.iter().map(|(file, _)| fs::read(place(file)).ok()).collect();
    let fresh = on_disk.iter().all(Option::is_none);
    // The same file with Windows line endings counts as the same (joEdit 3.0's Windows zip had them).
    let same = |have: &[u8], bytes: &[u8]| have == bytes || have.iter().filter(|b| **b != b'\r').eq(bytes.iter().filter(|b| **b != b'\r'));
    let ours = !written.is_empty() || fresh || files.iter().zip(&on_disk).all(|((_, bytes), have)| have.as_deref().is_some_and(|have| same(have, bytes)));
    if ours {
        let mut lines = Vec::new();
        for ((file, bytes), have) in files.iter().zip(&on_disk) {
            // A file changed by hand since joEdit wrote it stays as it is.
            let changed_by_hand = have.as_ref().is_some_and(|have| written.get(file).is_some_and(|sum| *sum != sha(have)) && have != bytes);
            if !changed_by_hand {
                write_if_changed(&place(file), bytes)?;
            }
            lines.push(format!("{file} {}", sha(bytes)));
        }
        let stamp_text = lines.join("\n") + "\n";
        if stamp != stamp_text {
            fs::write(&stamp_file, stamp_text)?;
        }
    }
    let runtime = PACK_RECIPES.join("joedit_pack.py");
    if !runtime.exists()
        && let Some(bytes) = pack_file("joedit_pack.py")
    {
        write_if_changed(&runtime, bytes)?;
    }
    Ok(folder)
}

// The SHA-256 of a pack's built-in uv.lock: kept in .packs/<name>/recipe-lock when it is installed, so setup can
// tell when its Python needs changed.
fn pack_lock_sum(name: &str) -> String {
    hex::encode(sha2::Sha256::digest(pack_file(&format!("{name}/uv.lock")).unwrap_or_default()))
}

// The pack's environment lives in .packs/<name>, and its models in .packs/<name>/models (not in a cache elsewhere).
// Packs also get this computer's memory (JOEDIT_VRAM_GB, JOEDIT_RAM_GB) to pick their settings from.
fn pack_environment(name: &str) -> Vec<(String, String)> {
    let home = PACK_ENVIRONMENTS.join(name);
    let models = path_string(home.join("models"));
    let h = hardware();
    vec![
        ("UV_PROJECT_ENVIRONMENT".into(), path_string(&home)),
        ("HF_HOME".into(), models.clone()),
        ("TORCH_HOME".into(), models),
        ("JOEDIT_VRAM_GB".into(), h.vram_gb.to_string()),
        ("JOEDIT_RAM_GB".into(), h.ram_gb.to_string()),
    ]
}

// ---------- Hardware ----------

/// What this computer has for AI work.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hardware {
    pub gpu: String,
    #[serde(rename = "vramGB")]
    pub vram_gb: f64,
    #[serde(rename = "freeVramGB", skip_serializing_if = "Option::is_none")]
    pub free_vram_gb: Option<f64>,
    pub unified: bool,
    /// How many NVIDIA cards there are; gpu and vram_gb are the first one's.
    #[serde(skip)]
    pub cards: usize,
    #[serde(rename = "ramGB")]
    pub ram_gb: f64,
    #[serde(rename = "freeRamGB", skip_serializing_if = "Option::is_none")]
    pub free_ram_gb: Option<f64>,
    #[serde(rename = "diskFreeGB")]
    pub disk_free_gb: f64,
}

static HARDWARE: LazyLock<Hardware> = LazyLock::new(find_hardware);

/// What this computer has for AI work: the graphics chip and its memory, RAM, and free disk where joEdit lives.
/// vram_gb is 0 without a usable GPU. On Apple Silicon the GPU shares the RAM (unified), so vram_gb is the RAM.
/// RAM matters as much as GPU memory: models wait in RAM while parts of them run on a small GPU.
pub fn hardware() -> Hardware {
    HARDWARE.clone()
}

fn find_hardware() -> Hardware {
    let gb = |bytes: f64| round_to(bytes / 1024f64.powi(3), 1);
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    let ram_gb = gb(system.total_memory() as f64);
    // Free RAM is left out on macOS, where it counts only never-used memory (the system frees cache as needed).
    let free_ram_gb = if cfg!(target_os = "macos") { None } else { Some(gb(system.available_memory() as f64)) };
    let lib = dunce::canonicalize(&*LIB).unwrap_or_else(|_| LIB.clone());
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let disk = disks.list().iter().filter(|d| lib.starts_with(d.mount_point())).max_by_key(|d| d.mount_point().as_os_str().len());
    let disk_free_gb = gb(disk.map(|d| d.available_space()).unwrap_or(0) as f64);
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Hardware { gpu: "Apple Silicon".into(), vram_gb: ram_gb, free_vram_gb: None, unified: true, cards: 0, ram_gb, free_ram_gb, disk_free_gb };
    }
    // NVIDIA: "NVIDIA GeForce RTX 4060, 8188, 7421" (name, total MiB, free MiB) for the first GPU.
    let list = run("nvidia-smi", &["--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"]).unwrap_or_default(); // empty: no NVIDIA GPU (or its driver)
    let cards = list.trim().lines().count();
    let parts: Vec<&str> = list.trim().lines().next().unwrap_or("").split(',').map(str::trim).collect();
    let total = js_number(parts.get(1).copied().unwrap_or(""));
    if !parts[0].is_empty() && total > 0.0 {
        let free = js_number(parts.get(2).copied().unwrap_or(""));
        let mib = 1024f64.powi(2);
        return Hardware { gpu: parts[0].into(), vram_gb: gb(total * mib), free_vram_gb: Some(gb(free * mib)), unified: false, cards, ram_gb, free_ram_gb, disk_free_gb };
    }
    Hardware { gpu: "none found".into(), vram_gb: 0.0, free_vram_gb: None, unified: false, cards: 0, ram_gb, free_ram_gb, disk_free_gb }
}

/// How to install uv on this system.
pub const UV_INSTALL: &str = if cfg!(windows) {
    "winget install astral-sh.uv"
} else if cfg!(target_os = "macos") {
    "brew install uv   (or: curl -LsSf https://astral.sh/uv/install.sh | sh)"
} else {
    "curl -LsSf https://astral.sh/uv/install.sh | sh"
};

/// Install a pack: its Python libraries, then its models (`run.py --download`). This is the only time it goes online.
/// The first install can take a while (libraries and models are big).
/// extra: optional models the pack adds on request (e.g. the song pack's "sft,xl"), passed as JOEDIT_EXTRA.
pub fn install_pack(name: &str, extra: &str) -> Result<Answer> {
    let folder = pack_recipe(name)?;
    let recipe = folder.join("pyproject.toml");
    if !pack_runs_here(&pack_toml(name)) {
        bail!("The \"{name}\" pack does not run on {} {} yet (see the environments in {}).", platform(), arch(), path_string(&recipe));
    }
    if !has_program("uv") {
        bail!("Packs need uv (a Python installer). Install it with: {UV_INSTALL}");
    }
    let mut env = pack_environment(name);
    env.push(("JOEDIT_EXTRA".into(), extra.to_string()));
    // Two packs installed at the same moment share the big downloads (PyTorch is 3 GB): the second waits for the first,
    // where uv would give up after 5 minutes.
    env.push(("UV_LOCK_TIMEOUT".into(), "7200".into()));
    let project = path_string(&folder);
    let script = path_string(folder.join("run.py"));
    // Progress is shown on stderr so the person waiting can see something is happening.
    // (Python's libraries are compiled here, 10 to 25 s: else the pack's first start does it, half a minute longer.)
    let steps: [Vec<String>; 2] = [strings!["sync", "--project", project, "--compile-bytecode"], strings!["run", "--project", project, "--no-sync", "python", script, "--download"]];
    for step in steps {
        let mut uv = Process::new("uv");
        uv.args(&step).envs(env.iter().map(|(k, v)| (k, v))).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::inherit());
        let status = spawn_safely(&mut uv).and_then(|mut child| child.wait());
        if !status.is_ok_and(|s| s.success()) {
            bail!("Installing the \"{name}\" pack failed. See the messages above.");
        }
    }
    fs::write(PACK_ENVIRONMENTS.join(name).join("recipe-lock"), pack_lock_sum(name))?;
    fs::write(PACK_ENVIRONMENTS.join(name).join("models-ready"), iso_now())?;
    answer(json!({ "pack": name, "installed": true }))
}

// ---------- Pack workers ----------
// A pack runs as a worker (packs/joedit_pack.py): it loads its models once and keeps them for 10 minutes,
// so the next song or picture skips the loading. run_pack hands it a job through files in .packs/queue/ and waits.
// Only one pack's models use the GPU at a time: a worker waiting for another pack's GPU starts after it leaves.

static QUEUE: LazyLock<PathBuf> = LazyLock::new(|| PACK_ENVIRONMENTS.join("queue"));

/// The pack's worker: { pid, state ("waiting for the GPU", "loading", "ready", "working"), loadSeconds }, if one is running.
/// While it starts, only the id of the program that starts it (uv) is known: { starter, state: "starting" }.
pub fn pack_worker(name: &str) -> Option<Value> {
    let home = PACK_ENVIRONMENTS.join(name);
    let file = home.join("worker.json");
    let worker = read_json_quietly(&file).filter(Value::is_object);
    if let Some(worker) = worker.as_ref().filter(|worker| worker["pid"].is_null() && wrote_it(&worker["starter"], &file)) {
        return Some(worker.clone());
    }
    // The worker holds worker.lock for as long as it runs (joedit_pack.py): that is the final word. (An id in a file left
    // by a worker that crashed may be another program's by now.)
    let held = fs::OpenOptions::new().write(true).open(home.join("worker.lock")).is_ok_and(|lock| lock.try_lock().is_err());
    if !held {
        return None;
    }
    if let Some(worker) = worker.as_ref().filter(|worker| is_running(&worker["pid"])) {
        return Some(worker.clone());
    }
    let pid = fs::read_to_string(home.join("worker.pid")).ok().and_then(|text| text.trim().parse::<u64>().ok());
    let mut found = worker.unwrap_or_else(|| json!({ "state": "working" }));
    found["pid"] = json!(pid);
    Some(found)
}

// The program with this id runs, and did when the file naming it was written: one started later (5 s of doubt, clocks
// are not exact) only got the same id again.
fn wrote_it(pid: &Value, file: &Path) -> bool {
    let Some(id) = pid.as_u64().filter(|_| is_running(pid)) else { return false };
    let written = fs::metadata(file).and_then(|m| m.modified()).ok().and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok());
    let id = sysinfo::Pid::from_u32(id as u32);
    let mut system = sysinfo::System::new();
    system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[id]), true);
    written.zip(system.process(id)).is_some_and(|(written, program)| program.start_time() <= written.as_secs() + 5)
}

// What a worker runs: a sum of its recipe's program and of joedit_pack.py.
fn recipe_sum(folder: &Path) -> String {
    let files = [folder.join("run.py"), PACK_RECIPES.join("joedit_pack.py")];
    files.iter().map(|file| sha256_of(file).unwrap_or_default()).collect::<Vec<_>>().join(" ")
}

// A worker that still runs an older recipe (from before an update) does not know today's jobs: it finishes what it is
// doing and is stopped, and a new one takes its place.
fn retire_old_worker(name: &str, folder: &Path) {
    while let Some(worker) = pack_worker(name).filter(|worker| worker["recipe"] != recipe_sum(folder)) {
        if worker["state"] != "working" {
            stop_worker(name);
            return;
        }
        job_progress(&format!("{name}: waiting for a worker from before the update to finish"));
        sleep_ms(1000);
    }
}

// Start the pack's worker unless one is running. Its messages go to .packs/<name>/worker.log.
fn start_worker(name: &str) -> Result<()> {
    let folder = pack_recipe(name)?;
    let home = PACK_ENVIRONMENTS.join(name);
    // One joEdit starts it at a time (many may ask at once); the others find it running.
    let starting = fs::OpenOptions::new().create(true).truncate(false).write(true).open(home.join("starting.lock"))?;
    if starting.try_lock().is_err() || pack_worker(name).is_some() {
        return Ok(());
    }
    let log = fs::OpenOptions::new().create(true).append(true).open(home.join("worker.log"))?;
    let mut command = Process::new("uv");
    command
        .args(["run", "--project", &path_string(&folder), "--no-sync", "python", &path_string(folder.join("run.py")), "--serve"])
        .envs(pack_environment(name))
        .env("JOEDIT_RECIPE", recipe_sum(&folder))
        .envs([("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("HF_DATASETS_OFFLINE", "1")])
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
    let starter = spawn_detached(&mut command).map_err(|error| not_installed("uv", error))?;
    // The worker replaces this with its own id once Python has started (and holds worker.lock from then on).
    write_json_file(home.join("worker.json"), &json!({ "starter": starter, "state": "starting", "recipe": recipe_sum(&folder) }))
    // `starting` is let go here: the next joEdit to ask sees the starter running.
}

// The end of a worker's log, to explain a failure.
fn worker_log(name: &str) -> String {
    let text = fs::read_to_string(PACK_ENVIRONMENTS.join(name).join("worker.log")).unwrap_or_default();
    let lines: Vec<&str> = text.trim().split('\n').collect();
    lines[lines.len().saturating_sub(12)..].join("\n")
}

// What a job is doing, for people waiting: "loading the models", "making 3/8, about 20 s left".
fn describe_progress(worker: Option<&Value>, progress: Option<&Value>) -> String {
    let Some(progress) = progress else {
        let state = worker.and_then(|w| w["state"].as_str()).unwrap_or("");
        return match state {
            "" | "ready" => "starting".into(),
            "working" => "working".into(),
            "loading" => "loading the models".into(),
            other => other.into(),
        };
    };
    let step = match (progress["step"].as_f64(), progress["total"].as_f64()) {
        (Some(step), Some(total)) if step != 0.0 && total != 0.0 => format!(" {step}/{total}"),
        _ => String::new(),
    };
    let left = progress["eta"].as_f64().filter(|eta| *eta != 0.0).map(|eta| format!(", about {} left", format_seconds(eta))).unwrap_or_default();
    format!("{}{step}{left}", progress["phase"].as_str().unwrap_or("working"))
}

fn format_seconds(seconds: f64) -> String {
    if seconds >= 90.0 { format!("{} min", js_round(seconds / 60.0)) } else { format!("{} s", js_round(seconds)) }
}

// The pack job this program is waiting for: Ctrl+C (or `jobs cancel`) stops it too.
static WAITING_FOR: Mutex<Option<PathBuf>> = Mutex::new(None);
static STOP_HANDLER: std::sync::Once = std::sync::Once::new();
static STOPPING: AtomicBool = AtomicBool::new(false);

// Ctrl+C, or `jobs cancel` (which also stops the programs this one started): call off the pack job it waits for,
// delete its temporary folders and leave. A temporary output file (see run_cli) is in a temporary folder's place.
fn stop_now() {
    STOPPING.store(true, std::sync::atomic::Ordering::SeqCst);
    drop(SPAWNING.lock().unwrap_or_else(|e| e.into_inner())); // a program just being started is in the list of what to stop
    if let Some(base) = WAITING_FOR.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let request = with_suffix(&base, ".json");
        if request.exists() {
            let _ = fs::remove_file(request); // not taken yet: never start it
        } else if with_suffix(&base, ".running").exists() {
            let _ = fs::write(with_suffix(&base, ".cancel"), ""); // taken: the worker stops at its next progress report
        }
    }
    end_tree(std::process::id(), false); // what it started: ffmpeg, Blender, the audio engine ...
    let folders = std::mem::take(&mut *TEMP_FOLDERS.lock().unwrap_or_else(|e| e.into_inner()));
    for folder in folders {
        let _ = fs::remove_dir_all(folder);
    }
    if let Some((temporary, _)) = TEMPORARY_OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = fs::remove_file(temporary);
    }
    // The messages files of the programs it was running (their Drop never runs now).
    for file in std::mem::take(&mut *MESSAGE_FILES.lock().unwrap_or_else(|e| e.into_inner())) {
        let _ = fs::remove_file(file);
    }
    std::process::exit(130);
}

// The temporary output file of the command running now and its real name (see run_cli), deleted if the program is stopped.
static TEMPORARY_OUTPUT: Mutex<Option<(String, String)>> = Mutex::new(None);

fn with_suffix(base: &Path, suffix: &str) -> PathBuf {
    PathBuf::from(format!("{}{suffix}", base.display()))
}

/// Run a job in a pack (its run.py arguments) and return its JSON result. Packs run offline: their models are in .packs/.
/// While it works, progress is printed to stderr every few seconds (every step in a background job, for `jobs`).
pub fn run_pack<S: AsRef<str>>(name: &str, args: &[S]) -> Result<Value> {
    let recipe = pack_recipe(name)?;
    if !is_pack_installed(name) {
        bail!("The \"{name}\" pack is not installed (or its models are missing). Run: {CLI} install {name}");
    }
    fs::create_dir_all(&*QUEUE)?;
    clean_queue();
    retire_old_worker(name, &recipe);
    let id = format!("{}-{}-{}", base36(now_ms()), std::process::id(), random_id(4));
    let base = QUEUE.join(&id);
    let args: Vec<&str> = args.iter().map(|a| a.as_ref()).collect();
    // The worker is shared and started elsewhere: it works in this program's folder, so relative paths mean the same.
    let cwd = std::env::current_dir().map(path_string).unwrap_or_default();
    write_json_file(with_suffix(&base, ".json"), &json!({ "pack": name, "args": args, "cwd": cwd }))?;
    *WAITING_FOR.lock().unwrap_or_else(|e| e.into_inner()) = Some(base.clone());
    STOP_HANDLER.call_once(|| {
        let _ = ctrlc::set_handler(stop_now);
    });
    let result = wait_for_pack(name, &base);
    *WAITING_FOR.lock().unwrap_or_else(|e| e.into_inner()) = None;
    for leftover in [".json", ".cancel"] {
        let _ = fs::remove_file(with_suffix(&base, leftover));
    }
    result
}

// Queue files of programs that are gone (stopped by force before they read their answer): their requests are
// never started and their answers and progress are deleted. A queue file's name holds its program's id.
fn clean_queue() {
    let Ok(entries) = fs::read_dir(&*QUEUE) else { return };
    let mut checked: HashMap<String, bool> = HashMap::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".running") {
            continue; // being worked on: the worker cleans it up
        }
        let Some(pid) = name.split('-').nth(1).filter(|pid| pid.chars().all(|c| c.is_ascii_digit())) else { continue };
        let gone = *checked.entry(pid.to_string()).or_insert_with(|| !is_running(&json!(pid.parse::<u64>().unwrap_or(0))));
        if gone {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn wait_for_pack(name: &str, base: &Path) -> Result<Value> {
    let (request, answer_file) = (with_suffix(base, ".json"), with_suffix(base, ".result.json"));
    let mut starts = 0;
    let mut said = String::new();
    let mut said_at: Option<Instant> = None;
    loop {
        if let Some(outcome) = read_json_quietly(&answer_file) {
            let _ = fs::remove_file(&answer_file);
            if outcome["ok"] != true {
                let error = match &outcome["error"] {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                bail!("The {name} pack: {error}");
            }
            return Ok(outcome["result"].clone());
        }
        let worker = pack_worker(name);
        if worker.is_none() {
            let waiting = request.exists();
            // The job was taken and its worker stopped (crashed, or ran out of memory) without an answer.
            if !waiting && !answer_file.exists() {
                bail!("The {name} pack stopped while working.\n{}", worker_log(name));
            }
            if waiting && starts >= 2 {
                bail!("The {name} pack could not start.\n{}", worker_log(name));
            }
            if waiting {
                start_worker(name)?;
                starts += 1;
            }
        }
        let now = format!("{name}: {}", describe_progress(worker.as_ref(), read_json_quietly(with_suffix(base, ".progress.json")).as_ref()));
        if std::env::var_os("JOEDIT_JOB").is_some() {
            job_progress(&now); // a job's log follows every step
        } else if now != said && said_at.is_none_or(|at| at.elapsed() > Duration::from_secs(5)) {
            eprintln!("{now}");
            said = now;
            said_at = Some(Instant::now());
        }
        sleep_ms(250);
    }
}

/// Stop every pack worker now (frees their memory), and say which were stopped.
pub fn stop_workers() -> Vec<String> {
    list_packs().into_iter().map(|pack| pack.name).filter(|name| stop_worker(name)).collect()
}

fn stop_worker(name: &str) -> bool {
    let Some(worker) = pack_worker(name) else { return false };
    let mut stopped = false;
    for pid in [worker["pid"].as_u64(), worker["starter"].as_u64()].into_iter().flatten() {
        stopped |= kill_tree(pid as u32);
    }
    let _ = fs::remove_file(PACK_ENVIRONMENTS.join(name).join("worker.json"));
    stopped
}

// ---------- AI models ----------
// Open AI models that run inside joEdit (ONNX Runtime via `ort`, text via `tokenizers`): no Python, no API keys,
// no internet. Models live in .models/<repo>/ inside joEdit. Each one is added once, when a task needs it, with
// `joedit install <name>`; after that every command runs fully offline.

#[derive(Debug, Clone, Serialize)]
pub struct AiModel {
    pub repo: &'static str,
    pub files: Vec<String>,
    pub does: &'static str,
    pub license: &'static str,
    /// The repo's commit the files come from: "main" (the newest), or a pinned commit.
    pub revision: &'static str,
    /// The SHA-256 of each file, in order; a download that differs is refused. Empty: not checked.
    pub sums: &'static [&'static str],
    /// Who made it and what was changed, for licences that ask to say so.
    pub credit: Option<&'static str>,
    /// Other models that are installed with this one (clone: the watermark it puts on every voice).
    pub with: &'static [&'static str],
    /// The add-on that runs it: "onnxruntime", or "audio" (audio.cpp: sounds, the expressive voice, talking photos).
    pub engine: &'static str,
}

// The files of a Whisper model (the encoder hears, the decoder writes the words).
fn whisper_files(encoder: &str) -> Vec<String> {
    let mut files = strings!["config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"];
    files.extend(strings![format!("onnx/{encoder}.onnx"), "onnx/decoder_model_merged_q4.onnx"]);
    files
}

/// Every AI model joEdit can add, by name.
pub static AI_MODELS: LazyLock<IndexMap<&'static str, AiModel>> = LazyLock::new(|| {
    let model = |repo, files: Vec<String>, does, license| AiModel { repo, files, does, license, revision: "main", sums: &[], credit: None, with: &[], engine: "onnxruntime" };
    IndexMap::from([
        ("whisper", model("onnx-community/whisper-base_timestamped", whisper_files("encoder_model"), "listen transcribe, captions: speech to text with the time of every word (~100 languages). 210 MB", "MIT")),
        ("whisper-tiny", model("onnx-community/whisper-tiny_timestamped", whisper_files("encoder_model"), "transcribe --model tiny: fastest, rougher. 120 MB", "MIT")),
        ("whisper-small", model("onnx-community/whisper-small_timestamped", whisper_files("encoder_model"), "transcribe --model small: more accurate. 590 MB", "MIT")),
        ("whisper-turbo", model("onnx-community/whisper-large-v3-turbo_timestamped", whisper_files("encoder_model_q4"), "transcribe --model turbo: most accurate. 760 MB", "MIT")),
        (
            "speech",
            // NVIDIA's Parakeet TDT 0.6B v3 as ONNX, in 8 bits. Whisper comes with it: it says which language is spoken,
            // and hears the languages this one does not. So does the model that hears where somebody speaks: it finds
            // speech that got no words.
            AiModel {
                revision: "14bad591109f9512ad41f964d38c55b3c5d4a67e",
                sums: &[
                    "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
                    "9aae7296cc0207f48dab8f983a8a359ec21cf7bdc224d0e70af1a817681cc441",
                    "4a4a463225c6fb65618ce2d26b4a38e825a372a170b7dcbc1cd23a3e6d6dc5b0",
                ],
                credit: Some("Parakeet TDT 0.6B v3 by NVIDIA (https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changed: converted to ONNX and to 8 bits by istupakov"),
                with: &["whisper", "speaker-turns"],
                ..model(
                    "istupakov/parakeet-tdt-0.6b-v3-onnx",
                    strings!["vocab.txt", "encoder-model.int8.onnx", "decoder_joint-model.int8.onnx"],
                    "listen transcribe, captions, speakers: far fewer wrong words and better word times in 25 European languages (NVIDIA Parakeet). 660 MB",
                    "CC-BY-4.0",
                )
            },
        ),
        (
            "kokoro",
            model(
                "onnx-community/Kokoro-82M-v1.0-ONNX",
                // The model, plus one small file per voice (voices/af_heart.bin …).
                strings!["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model.onnx"]
                    .into_iter()
                    .chain(crate::areas::voice::VOICES.iter().map(|(name, _)| format!("voices/{name}.bin")))
                    .collect(),
                "voice speak, movie voiceover: natural voices in English, Spanish, French, Italian and Portuguese. 330 MB",
                "Apache-2.0",
            ),
        ),
        (
            "cutout",
            AiModel {
                revision: "de15b22ba131738a16dff04aab8bdf8dc32e3ac1", // picture.rs has its steps written for exactly this file
                ..model("onnx-community/BiRefNet_lite-ONNX", strings!["config.json", "onnx/model.onnx"], "picture cutout, video reframe --follow: remove the background. 225 MB", "MIT")
            },
        ),
        (
            "depth",
            model("onnx-community/depth-anything-v2-small", strings!["config.json", "preprocessor_config.json", "onnx/model.onnx"], "picture depth, picture parallax: how far away everything is. 100 MB", "Apache-2.0"),
        ),
        (
            "vision",
            model(
                "onnx-community/siglip2-base-patch16-224-ONNX",
                strings!["config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "onnx/vision_model.onnx", "onnx/text_model_quantized.onnx"],
                "look find, look index: search pictures and video by meaning (SigLIP 2). 660 MB",
                "Apache-2.0",
            ),
        ),
        (
            "objects",
            model(
                "onnx-community/dfine_s_coco-ONNX",
                strings!["config.json", "preprocessor_config.json", "onnx/model.onnx"],
                "look objects, look track: find and follow 80 kinds of things (people, cars, dogs, cups ...) (D-FINE). 42 MB",
                "Apache-2.0",
            ),
        ),
        (
            "sounds",
            model(
                "Xenova/clap-htsat-unfused",
                strings!["config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "onnx/audio_model.onnx", "onnx/text_model_quantized.onnx"],
                "listen find, look index: search sounds by description (\"dog barking\", \"applause\") (CLAP). 245 MB",
                "Apache-2.0",
            ),
        ),
        (
            "read",
            AiModel {
                revision: "b8f84f0b80c529de40b4fbb3544b84fa7233a513",
                sums: &["5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634", "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1"],
                with: &["read-boxes"],
                ..model("PaddlePaddle/PP-OCRv6_small_rec_onnx", strings!["inference.onnx", "inference.yml"], "look read, look watch, look index, look review: read the text in pictures and video, with where it is, in 50 languages (PP-OCRv6). 31 MB", "Apache-2.0")
            },
        ),
        (
            "read-boxes",
            AiModel {
                revision: "28fe5895c24fd108c19eb3e8479f4ab385fbfc62",
                sums: &["d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e"],
                ..model("PaddlePaddle/PP-OCRv6_small_det_onnx", strings!["inference.onnx"], "look read: where the lines of text are (installed with read). 10 MB", "Apache-2.0")
            },
        ),
        (
            "speakers",
            // WeSpeaker's ResNet34-LM (voice prints), with pyannote's segmentation (which voice speaks at every moment).
            AiModel {
                revision: "6a61a1833ff2583aabeba044f5c8221f00b67ceb",
                sums: &["3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb"],
                credit: Some("WeSpeaker ResNet34-LM by the WeSpeaker project (https://github.com/wenet-e2e/wespeaker), CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changed: converted to ONNX by onnx-community"),
                with: &["speaker-turns"],
                ..model("onnx-community/wespeaker-voxceleb-resnet34-LM", strings!["onnx/model.onnx"], "listen speakers: who speaks when, also when two talk at once (WeSpeaker and pyannote). 33 MB", "CC-BY-4.0")
            },
        ),
        (
            "speaker-turns",
            AiModel {
                revision: "733a93b6473d019a773298e08cefa686894b1854",
                sums: &["057ee564753071c0b09b5b611648b50ac188d50846bff5f01e9f7bbf1591ea25"],
                ..model("onnx-community/pyannote-segmentation-3.0", strings!["onnx/model.onnx"], "listen speakers, transcribe: where each voice speaks (installed with speakers and speech). 6 MB", "MIT")
            },
        ),
        (
            "beats",
            AiModel {
                revision: "1677583e5382330c61ea206c5b84a1460f5cbe0a",
                sums: &["74b5d843cf6ace5fd67045b3fa3825a1ed1d4c04ccc6063631484efa2455846d"],
                ..model("openmirlab/beat-this-onnx", strings!["beat_this_small0.onnx"], "listen beats, beatSync: the beats and bars of any music, also without drums (Beat This!). 11 MB", "MIT")
            },
        ),
        ("faces", model("opencv/face_detection_yunet", strings!["face_detection_yunet_2023mar.onnx"], "look faces, look track --what face, video blur-faces: find faces (YuNet). 0.2 MB", "MIT")),
        (
            "denoise",
            AiModel {
                revision: "dd6818d00f50c836fed43a6243ebe49116de5964",
                ..model("Ceva-IP/DPDFNet", strings!["onnx/dpdfnet8_48khz_hr.onnx"], "sound denoise --voice: keep only the voice, whatever else is heard (DPDFNet). 15 MB", "Apache-2.0")
            },
        ),
        (
            "stems",
            // Demucs v4 (htdemucs) as one ONNX file, the spectrogram steps inside it; its weights stored as 16-bit.
            AiModel {
                revision: "d54ed9eb60e258ea82131c6ee14578628816456a",
                ..model("StemSplitio/htdemucs-onnx", strings!["htdemucs_fp16weights.onnx"], "voice stems: split music into vocals, drums, bass and other (Demucs v4). 170 MB", "MIT")
            },
        ),
        (
            "clone",
            AiModel {
                // Resemble AI's Chatterbox, exported to ONNX by onnx-community (pinned: voice.rs reads one table of
                // embed_tokens.onnx_data at a fixed place).
                revision: "3cab09af388d3f02bba43443fce88c1f4525ac43",
                with: &["watermark"],
                ..model(
                    "onnx-community/chatterbox-ONNX",
                    ["tokenizer.json", "onnx/speech_encoder.onnx", "onnx/embed_tokens.onnx", "onnx/language_model.onnx", "onnx/conditional_decoder.onnx"]
                        .into_iter()
                        .flat_map(|file| if file.ends_with(".onnx") { vec![file.to_string(), format!("{file}_data")] } else { vec![file.to_string()] })
                        .collect(),
                    "voice clone: say new words in the voice of a short sample, with consent (Chatterbox). 3.3 GB",
                    "MIT",
                )
            },
        ),
        (
            "watermark",
            AiModel {
                // Resemble AI's Perth watermarker (the one Chatterbox uses), exported to ONNX with its weights unchanged.
                revision: "1c22fd5ff7c3a5a5d9091a02175bf7e7a1d7970d",
                ..model(
                    "codebucketsolutions/perth-onnx",
                    strings!["perth_embed.onnx", "perth_detect.onnx", "LICENSE"],
                    "voice clone: the inaudible Perth watermark on every cloned voice, and its detector (installed with clone). 56 MB",
                    "MIT",
                )
            },
        ),
        // The models the audio engine runs (audio.cpp's own GGUF files of each model, 8-bit where that keeps the quality).
        (
            "sfx",
            AiModel {
                revision: "11e3c47bb075d56ca5ecce2a71efd10a912188a9",
                engine: "audio",
                ..model("audio-cpp/audio.cpp-gguf", strings!["MOSS-SoundEffect-v2-GGUF/moss-soundeffect-v2-q8_0.gguf"], "sound generate: any sound effect or ambience from a description (MOSS-SoundEffect v2). 4 GB", "Apache-2.0")
            },
        ),
        (
            "stable-audio",
            AiModel {
                revision: "11e3c47bb075d56ca5ecce2a71efd10a912188a9",
                engine: "audio",
                ..model(
                    "audio-cpp/audio.cpp-gguf",
                    strings!["Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-q8_0.gguf"],
                    "sound generate: the same in seconds, in stereo, up to 2 minutes (Stable Audio 3 small-sfx). Its licence has conditions: see --accept-licence. 1.7 GB",
                    "Stability AI Community License and Gemma Terms of Use",
                )
            },
        ),
        (
            "expressive",
            AiModel {
                revision: "2eb8d37c7f10672e69c8aa33091baa04c461b66c",
                engine: "audio",
                ..model("audio-cpp/Ming-3.0-TTS-0.5B-GGUF", strings!["ming-3.0-tts-0.5b-q8_0.gguf", "LICENSE"], "voice speak --style: a voice that takes direction, laughs and sighs, in 7 languages (Ming 3.0 TTS). 1.7 GB", "MIT")
            },
        ),
        (
            "talk",
            AiModel {
                revision: "fbf257f22b6d3ea3715eb1ba75a66b9ec255341e",
                engine: "audio",
                ..model("audio-cpp/TalkingHead-GGUF", strings!["talkinghead-realtime-f16.gguf", "LICENSE", "NOTICE"], "video talk: a photo of a face speaks a voice recording, with consent (Ampixa TalkingHead). 195 MB", "Apache-2.0")
            },
        ),
    ])
});

/// What must be accepted before a model with licence conditions is installed: (name, the conditions in short).
/// `joedit install <name>` prints them and stops until --accept-licence is given; the acceptance is kept in
/// .models/licences.json.
pub const LICENCE_CONDITIONS: &[(&str, &str)] = &[(
    "stable-audio",
    "Stable Audio 3 is under the Stability AI Community License (https://stability.ai/license). In short: \
     commercial use is free while you and your affiliates earn under US$1M a year (above that you need an enterprise licence); \
     commercial users must register with Stability AI; products must show \"Powered by Stability AI\"; its sounds may not train other \
     foundation models. Its text encoder is under Google's Gemma Terms of Use (https://ai.google.dev/gemma/terms). \
     The sfx model (Apache-2.0) does the same job without conditions, slower.",
)];

// The conditions of a model were accepted, by somebody who was asked (`file`: .models/licences.json).
fn is_licence_accepted(name: &str, file: &Path) -> bool {
    read_json_quietly(file).is_some_and(|record| record[name]["accepted"].is_string())
}

/// Stop until the conditions of a model were accepted: now, or earlier (written in the `file`).
pub fn check_licence(name: &str, conditions: &str, accepted: bool, file: &Path) -> Result<()> {
    if is_licence_accepted(name, file) {
        return Ok(());
    }
    if !accepted {
        bail!("{conditions}\nTo accept these conditions and install it: {CLI} install {name} --accept-licence");
    }
    let mut record = if file.exists() { read_json(&path_string(file))? } else { json!({}) };
    record[name] = json!({ "accepted": iso_now(), "conditions": conditions });
    if let Some(folder) = file.parent() {
        fs::create_dir_all(folder)?;
    }
    write_json_file(file, &record)
}

/// The folder a model lives in.
pub fn model_folder(name: &str) -> Result<PathBuf> {
    let Some(model) = AI_MODELS.get(name) else {
        bail!("Unknown AI model \"{name}\". Models: {}", AI_MODELS.keys().copied().collect::<Vec<_>>().join(", "));
    };
    Ok(MODELS.join(model.repo))
}

/// Its files are here, and its licence conditions, if it has some, were accepted.
pub fn is_model_installed(name: &str) -> bool {
    let (Some(model), Ok(folder)) = (AI_MODELS.get(name), model_folder(name)) else { return false };
    if LICENCE_CONDITIONS.iter().any(|(n, _)| *n == name) && !is_licence_accepted(name, &MODELS.join("licences.json")) {
        return false;
    }
    model.files.iter().all(|file| folder.join(file).exists()) && model.with.iter().all(|with| is_model_installed(with))
}

/// The model's folder, or a clear message saying how to add it.
pub fn require_model(name: &str) -> Result<PathBuf> {
    if !is_model_installed(name) {
        bail!("This needs the \"{name}\" AI model. Add it once with: {CLI} install {name}");
    }
    model_folder(name)
}

/// Every model: { name, does, license, credit?, installed }.
pub fn list_models() -> Vec<Value> {
    let entry = |(name, m): (&&str, &AiModel)| {
        let mut entry = json!({ "name": name, "does": m.does, "license": m.license, "installed": is_model_installed(name) });
        if let Some(credit) = m.credit {
            entry["credit"] = json!(credit);
        }
        entry
    };
    AI_MODELS.iter().map(entry).collect()
}

/// Download a file for an install (models, assets and updates; commands never do this).
/// It streams to <target>.part and only gets its real name when complete. A dropped connection
/// is tried again up to 3 times, carrying on from where it stopped.
pub fn download(url: &str, target: &Path) -> Result<()> {
    if let Some(folder) = target.parent() {
        fs::create_dir_all(folder)?;
    }
    let part = with_suffix(target, ".part");
    let name = target.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut attempt = 1;
    loop {
        match download_once(url, &part) {
            Ok(()) => {
                fs::rename(&part, target)?;
                return Ok(());
            }
            // Not there (404) or refused: trying again would not help.
            Err(error) if error.to_string().starts_with("http status: 4") => bail!("Downloading {name} failed: {url} answered {error:#}."),
            Err(error) if attempt == 3 => bail!("Downloading {name} failed: {error:#}. Run the same install again to carry on."),
            Err(error) => eprintln!("  connection dropped ({error:#}), trying again..."),
        }
        attempt += 1;
    }
}

fn download_once(url: &str, part: &Path) -> Result<()> {
    let have = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    let mut request = ureq::get(url);
    if have > 0 {
        request = request.header("Range", format!("bytes={have}-"));
    }
    let response = request.call().map_err(|error| anyhow!("{error}"))?;
    let carry_on = have > 0 && response.status().as_u16() == 206; // 206 = the rest of the file
    let mut file = fs::OpenOptions::new().create(true).write(true).append(carry_on).truncate(!carry_on).open(part)?;
    std::io::copy(&mut response.into_body().into_reader(), &mut file)?;
    Ok(())
}

// Add a model to .models/ (the only step that goes online), and the add-on it runs on (onnxruntime or audio).
// Nothing is downloaded before the model's licence conditions, if it has some, are accepted.
fn install_model(name: &str, accept_licence: bool) -> Result<Answer> {
    let folder = model_folder(name)?;
    let model = &AI_MODELS[name];
    if let Some((_, conditions)) = LICENCE_CONDITIONS.iter().find(|(n, _)| *n == name) {
        check_licence(name, conditions, accept_licence, &MODELS.join("licences.json"))?;
    }
    if model.engine == "audio" {
        audio_engine_here()?;
    }
    if !(find_add_on(model.engine)?.current)() && !is_source_checkout() {
        install_add_on(model.engine)?;
    }
    for with in model.with {
        install_model(with, false)?; // its own conditions are asked on their own
    }
    for (n, file) in model.files.iter().enumerate() {
        let target = folder.join(file);
        let is_right = || model.sums.get(n).is_none_or(|sum| sha256_of(&target).is_ok_and(|have| have == *sum));
        if target.exists() && is_right() {
            continue;
        }
        eprintln!("Adding {name}: {file}");
        let url = format!("https://huggingface.co/{}/resolve/{}/{file}", model.repo, model.revision);
        download(&url, &target)?;
        if !is_right() {
            fs::remove_file(&target)?;
            bail!("{url} is not the file joEdit {VERSION} knows (its checksum differs), so it was not kept.");
        }
    }
    answer(json!({ "model": name, "installed": true }))
}

static LOADED_MODELS: LazyLock<Mutex<HashMap<String, Arc<dyn Any + Send + Sync>>>> = LazyLock::new(Default::default);

/// Load each model once per run, even when many frames or files use it. `key` names it; `load` makes it.
pub fn load_model<T: Send + Sync + 'static>(key: &str, load: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
    let found = LOADED_MODELS.lock().unwrap_or_else(|e| e.into_inner()).get(key).cloned();
    if let Some(found) = found {
        return found.downcast::<T>().map_err(|_| anyhow!("The model \"{key}\" was loaded as another type."));
    }
    // Loading happens outside the lock (it can be slow, and a loader may load other models).
    let loaded: Arc<dyn Any + Send + Sync> = Arc::new(load()?);
    let mut models = LOADED_MODELS.lock().unwrap_or_else(|e| e.into_inner());
    let kept = models.entry(key.to_string()).or_insert(loaded).clone();
    kept.downcast::<T>().map_err(|_| anyhow!("The model \"{key}\" was loaded as another type."))
}

/// Let go of a model that is not needed any more in this run, so its memory is free for the next one. key: as in
/// `load_model`; name: the AI model whose files it runs. (Asked for again, it is loaded again.)
pub fn forget_model(key: &str, name: &str) {
    let Ok(folder) = require_model(name) else { return };
    let files = format!("onnx:{}", folder.display());
    LOADED_MODELS.lock().unwrap_or_else(|e| e.into_inner()).retain(|loaded, _| loaded != key && !loaded.starts_with(&files));
}

/// Let go of every loaded model, before long work that needs none (one still at work goes when it is done).
pub fn forget_models() {
    LOADED_MODELS.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// The model files that run on the GPU: the ones that measured faster there with the same output (M5 Pro, ONNX Runtime
/// 1.31 with its WebGPU plug-in 0.5.0; milliseconds per run on the CPU and on the GPU), and on an RTX 4060. Not here,
/// also measured: vision and sounds (about 1.4x, but slower than the CPU when the GPU is busy), faces (no faster), stems
/// (1.3x, but it needs 8 GB) and cutout (the plug-in could not run the published file; with joEdit's own steps an RTX 4060 is
/// no faster than its processor, and takes 14 s the first time).
const GPU_MODELS: &[(&str, &str)] = &[
    ("depth", "onnx/model.onnx"),            // 127 → 59
    ("objects", "onnx/model.onnx"),          // 42 → 21
    ("read-boxes", "inference.onnx"),        // reading a whole 16 s film: 1510 → 1000
    ("whisper", "onnx/encoder_model.onnx"),  // 77 → 35
    ("speakers", "onnx/model.onnx"),         // `listen speakers` on 26 minutes of talk: 31.8 s → 9.2 s
];

/// How every ONNX model is run. Its threads wait for more work by spinning for 20 millionths of a second, not for the
/// usual thousand: as fast (measured with speech to text, voices, things and faces), for a third less processor time.
pub fn onnx_builder(environment: &ort::environment::Environment) -> Result<ort::session::builder::SessionBuilder> {
    let builder = ort::session::Session::builder(environment).map_err(|e| anyhow!("{e}"))?;
    builder.with_config_entry("session.intra_op.spin_duration_us", "20").map_err(|e| anyhow!("{e}"))
}

/// What an NVIDIA card runs on top of that (RTX 4060 beside a 6-core Ryzen 5; whole commands, seconds on the CPU and on
/// the GPU). Text models and faces are slower there.
const NVIDIA_GPU_MODELS: &[(&str, &str)] = &[
    ("vision", "onnx/vision_model.onnx"),    // 100 pictures: 14.4 → 4.4
    ("sounds", "onnx/audio_model.onnx"),     // 4.0 → 3.8, with a third of the processor's work
    ("stems", "htdemucs_fp16weights.onnx"),  // 40 s of music: 23.2 → 11.5; takes 3.7 GB of the card's memory
];

/// What a Mac's GPU runs on top of that (M5 Pro), when it has 16 GB of memory: 16 s of speech in one go take 3 to 4 GB
/// of it (on the processor 0.9). Not measured elsewhere yet.
const MAC_GPU_MODELS: &[(&str, &str)] = &[
    ("kokoro", "onnx/model.onnx"), // 3 minutes of speech: 23.4 s → 13.5, with a twentieth of the processor's work
];

// Set when a model runs on the GPU, and when one failed there: from then on this run keeps to the CPU.
static ONNX_GPU_USED: AtomicBool = AtomicBool::new(false);
static ONNX_GPU_OFF: AtomicBool = AtomicBool::new(false);

/// Where this run's AI models work: "gpu" once one of them does, else "cpu".
pub fn ai_device() -> &'static str {
    if ONNX_GPU_USED.load(std::sync::atomic::Ordering::Relaxed) { "gpu" } else { "cpu" }
}

// True when a model file is to run on the GPU, if ONNX Runtime can use it (onnx_gpu).
fn for_gpu(name: &str, file: &str) -> bool {
    // With several cards it is not certain that the memory looked at is that of the card it would run on.
    let fits = || hardware().cards == 1 && hardware().vram_gb >= 6.0;
    let nvidia = || cfg!(windows) && NVIDIA_GPU_MODELS.contains(&(name, file)) && (name != "stems" || fits());
    !ONNX_GPU_OFF.load(std::sync::atomic::Ordering::Relaxed) && (GPU_MODELS.contains(&(name, file)) || nvidia() || cfg!(target_os = "macos") && MAC_GPU_MODELS.contains(&(name, file)) && hardware().ram_gb >= 16.0)
}

/// One ONNX file of an installed model, ready to run with ONNX Runtime (lock it to run: `session.lock()`).
/// file: e.g. "onnx/model.onnx". It runs on the GPU when it is for_gpu and this computer can, else on the CPU
/// (always there with JOEDIT_AI_CPU=1).
pub fn onnx_model(name: &str, file: &str) -> Result<Arc<Mutex<ort::session::Session>>> {
    let path = require_model(name)?.join(file);
    load_model(&format!("onnx:{}", path.display()), || {
        let environment = onnx_environment()?;
        if for_gpu(name, file) && onnx_gpu(&environment) {
            let gpu = environment.devices().filter(is_gpu_plugin).take(1);
            // A GPU that cannot load it is no reason to stop: the CPU can.
            if let Ok(session) = onnx_builder(&environment)?.with_devices(gpu, None).map_err(|e| anyhow!("{e}")).and_then(|mut b| b.commit_from_file(&path).map_err(|e| anyhow!("{e}"))) {
                ONNX_GPU_USED.store(true, std::sync::atomic::Ordering::Relaxed);
                return Ok(Mutex::new(session));
            }
        }
        let session = cpu_session()?.commit_from_file(&path).map_err(|e| anyhow!("Could not load {}: {e}", path.display()))?;
        Ok(Mutex::new(session))
    })
}

/// The start of an ONNX Runtime session on the CPU, like Transformers.js did: ort's default hands models to CoreML on
/// macOS, which can stall for minutes.
pub fn cpu_session() -> Result<ort::session::builder::SessionBuilder> {
    let environment = onnx_environment()?;
    let cpu = environment.devices().filter(|device| device.ep().is_ok_and(|ep| ep == "CPUExecutionProvider")).take(1);
    onnx_builder(&environment)?.with_devices(cpu, None).map_err(|e| anyhow!("{e}"))
}

// A graphics chip that ONNX Runtime's GPU plug-in can use.
fn is_gpu_plugin(device: &ort::device::Device) -> bool {
    device.ep().is_ok_and(|ep| ep == "WebGpuExecutionProvider")
}

// True when AI models can run on this computer's GPU: ONNX Runtime's GPU plug-in is there, loads (once per run) and
// finds one. On Windows it has to be an NVIDIA card, the kind measured there, and the only chip: with several, the plug-in
// may work on another one than it was asked to.
fn onnx_gpu(environment: &ort::environment::Environment) -> bool {
    static READY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *READY.get_or_init(|| {
        let Some((_, _, libraries)) = onnx_gpu_build(std::env::consts::OS, std::env::consts::ARCH) else { return false };
        let library = LIBS.join("onnxruntime").join(libraries[0]);
        if std::env::var("JOEDIT_AI_CPU").is_ok_and(|v| !v.is_empty()) || !library.exists() {
            return false;
        }
        without_stderr(|| environment.register_ep_library("webgpu", dunce::simplified(&library)).is_ok())
            && {
                let chips: Vec<_> = environment.devices().filter(is_gpu_plugin).collect();
                let nvidia = |device: &ort::device::Device| device.hardware_device().vendor().is_ok_and(|vendor| vendor.to_uppercase().contains("NVIDIA"));
                if cfg!(windows) { chips.len() == 1 && nvidia(&chips[0]) } else { !chips.is_empty() }
            }
    })
}

// Run something with this program's error messages switched off for that moment. Loading the GPU plug-in makes macOS
// print "Class MATStreamingSessionDelegate is implemented in both ... mysterious crashes" (Microsoft put the same
// class for its usage data in both libraries, which joEdit turns off), which means nothing here.
#[cfg(unix)]
fn without_stderr<T>(work: impl FnOnce() -> T) -> T {
    use std::os::fd::AsRawFd;
    let Ok(nowhere) = fs::OpenOptions::new().write(true).open("/dev/null") else { return work() };
    let kept = unsafe { libc::dup(2) };
    if kept < 0 {
        return work();
    }
    unsafe { libc::dup2(nowhere.as_raw_fd(), 2) };
    let result = work();
    unsafe {
        libc::dup2(kept, 2);
        libc::close(kept);
    }
    result
}

#[cfg(not(unix))]
fn without_stderr<T>(work: impl FnOnce() -> T) -> T {
    work()
}

static ONNX: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();

/// ONNX Runtime, started once per run (sessions are made with `Session::builder(&onnx_environment()?)`).
/// It is not part of the program: its library is loaded from libs/onnxruntime (`joedit install onnxruntime`;
/// in a source checkout build.rs puts it there).
pub fn onnx_environment() -> Result<ort::environment::Environment> {
    // One thread starts it: ONNX Runtime refuses a second start.
    static STARTING: Mutex<()> = Mutex::new(());
    let _one = STARTING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(environment) = ONNX.get() {
        return Ok(environment.clone());
    }
    require_add_on("onnxruntime")?;
    let library = onnxruntime_file();
    // By its full path: Windows has an older onnxruntime.dll of its own in System32.
    let environment = ort::init_from(dunce::simplified(&library))
        .map_err(|e| anyhow!("Could not load ONNX Runtime ({e}). Install it again: joedit install onnxruntime"))?
        .with_name("joedit")
        .with_telemetry(false)
        .build()
        .map_err(|e| anyhow!("Could not start ONNX Runtime: {e}"))?;
    Ok(ONNX.get_or_init(|| environment).clone())
}

/// Install ONNX Runtime, the engine every ONNX AI model runs on, into a folder (libs/onnxruntime).
pub fn install_onnxruntime(folder: &Path) -> Result<()> {
    eprintln!("Adding the onnxruntime add-on (ONNX Runtime {ONNXRUNTIME_VERSION})");
    fetch_onnxruntime(folder, std::env::consts::OS, std::env::consts::ARCH).map_err(|e| anyhow!(e))?;
    // Without the GPU plug-in AI models still run, on the CPU: the next `joedit setup` tries again.
    if let Err(error) = fetch_onnx_gpu(folder, std::env::consts::OS, std::env::consts::ARCH) {
        warn(&format!("{error}. AI models will run on the CPU."));
    }
    Ok(())
}

/// ONNX Runtime's library in the onnxruntime add-on (libonnxruntime.dylib, onnxruntime.dll ...).
pub fn onnxruntime_file() -> PathBuf {
    LIBS.join("onnxruntime").join(format!("{}onnxruntime{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX))
}

// ---------- The audio engine (audio.cpp) ----------
// A program beside joEdit (the audio add-on) that runs the sound effect, expressive voice and talking photo models on
// the GPU: Metal on a Mac, Vulkan elsewhere, or the processor when there is no GPU.

/// Fails where there is no audio engine, saying what works there instead.
pub fn audio_engine_here() -> Result<()> {
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    if audiocpp_build(os, arch).is_none() {
        bail!(
            "The audio engine (generated sounds, the expressive voice, talking photos) has no build for {os} {arch}. Here, use: {CLI} sound sfx or sound design for effects, {CLI} voice speak --engine kokoro for speech."
        );
    }
    Ok(())
}

/// A model's file and its engine are here (or an error that says how to add them). Answers the model file.
pub fn require_audio_model(name: &str) -> Result<PathBuf> {
    audio_engine_here()?;
    let folder = require_model(name)?;
    require_add_on("audio")?;
    Ok(folder.join(&AI_MODELS[name].files[0]))
}

/// The audio engine, ready to be given its job: `audio_engine(name, family, task, backend)`.
/// backend: "" for the best this computer has, "cpu" for the processor.
pub fn audio_engine(model: &str, family: &str, task: &str, backend: &str) -> Result<Process> {
    let file = require_audio_model(model)?;
    let best = if cfg!(all(target_os = "macos", target_arch = "aarch64")) { "metal" } else { "best" };
    let mut command = Process::new(LIBS.join("audio").join(exe_name("audiocpp_cli")));
    // NVIDIA cards on Vulkan: their newest matrix path (cooperative matrix 2) turns every MOSS sound into hiss, with no
    // error (RTX 4060, driver 610.88, audio.cpp 0.9.9). Without it the sound is the processor's, and nothing is slower.
    command.env("GGML_VK_DISABLE_COOPMAT2", "1");
    command.args(["--family", family, "--task", task, "--backend", if backend.is_empty() { best } else { backend }, "--model"]).arg(file).stdin(Stdio::null());
    // Its default is 4 threads. With one per core they wait on each other when the computer is busy (measured on an
    // M5 Pro: finding a face took 0.6 s with 4 and 129 s with 15); where the processor may do all the work, half the cores.
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let threads = if cfg!(target_os = "macos") { 4 } else { (cores / 2).clamp(1, 16) };
    command.args(["--threads", &threads.to_string()]);
    Ok(command)
}

/// Run a job on the audio engine and wait for it. One job at a time. On the GPU; when that fails (an old driver, too
/// little memory), once more on the processor, and the answer is a note saying so.
pub fn run_audio_engine(model: &str, family: &str, task: &str, args: &[String]) -> Result<Option<String>> {
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let output = output_safely(audio_engine(model, family, task, "")?.args(args))?;
    if output.status.success() {
        return Ok(None);
    }
    let error = audio_engine_error(&String::from_utf8_lossy(&output.stderr));
    if !output_safely(audio_engine(model, family, task, "cpu")?.args(args))?.status.success() {
        bail!("The audio engine failed: {error}");
    }
    Ok(Some(format!("Made on the processor, which is slow, because the GPU failed: {error}")))
}

/// The line of the audio engine's messages that says what went wrong.
pub fn audio_engine_error(messages: &str) -> String {
    let lines = || messages.lines().map(str::trim).filter(|line| !line.is_empty());
    lines().find_map(|line| line.strip_prefix("audiocpp_cli failed: ")).or_else(|| lines().next_back()).unwrap_or("it stopped without a message").to_string()
}

/// Keep how many seconds a generator took on this computer (.models/seconds.json), for `can_generate`.
pub fn remember_seconds(what: &str, seconds: f64) {
    let file = MODELS.join("seconds.json");
    let mut all = read_json(&path_string(&file)).ok().filter(Value::is_object).unwrap_or_else(|| json!({}));
    all[what] = json!(round_to(seconds, 1));
    let _ = write_json_file(file, &all);
}

/// How many seconds a generator took the last time on this computer (null: never run).
pub fn seconds_last_time(what: &str) -> Value {
    read_json(&path_string(MODELS.join("seconds.json"))).map(|all| all[what].clone()).unwrap_or(Value::Null)
}

// ---------- Assets ----------
// Assets are free downloads (instrument sounds, helper programs) saved in .assets/<name>.
// Install one with: joedit install <name>

#[derive(Debug, Clone, Serialize)]
pub struct AssetFile {
    pub url: String,
    pub path: String, // where it goes inside .assets/<name>/ (may include sub-folders)
    pub unzip: bool,  // a zip that is unpacked there
}

#[derive(Debug, Clone)]
pub struct Asset {
    pub name: &'static str,
    pub description: &'static str,
    pub license: &'static str,
    pub files: Vec<AssetFile>,
    /// Or: a step that installs it into its folder (.assets/<name>).
    pub install: Option<fn(&Path) -> Result<()>>,
}

// The name release zips of the GPU helper programs use for this system.
fn helper_system() -> &'static str {
    if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(windows) {
        "windows"
    } else {
        "ubuntu"
    }
}

/// Optional downloads, added only by `joedit install <name>` into .assets/. (The fonts are built in; Three.js is the three add-on.)
pub static ASSET_LIST: LazyLock<Vec<Asset>> = LazyLock::new(|| {
    let file = |url: String, path: &str, unzip| AssetFile { url, path: path.to_string(), unzip };
    vec![
        Asset {
            name: "instruments",
            description: "Instrument sounds for music compose: GeneralUser GS (259 instruments) and MuseScore General (fuller orchestra, piano and drums). 72 MB.",
            license: "GeneralUser GS License v2.0 (free for any use); MuseScore General: MIT",
            files: vec![
                file("https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2".into(), "GeneralUser-GS.sf2", false),
                file("https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3".into(), "MuseScore_General.sf3", false),
            ],
            install: None,
        },
        Asset {
            name: "upscaler",
            description: "Real-ESRGAN: makes pictures and video frames 2-4x bigger with AI-sharpened detail (runs on the GPU via Vulkan/Metal). 50 MB.",
            license: "BSD-3-Clause",
            files: vec![file(
                format!("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-{}.zip", helper_system()),
                "upscaler.zip",
                true,
            )],
            install: None,
        },
        Asset {
            name: "interpolator",
            description: "RIFE: invents in-between video frames with AI (smooth slow motion, 24 → 48/60 fps; runs on the GPU via Vulkan/Metal). 440 MB.",
            license: "MIT",
            files: vec![file(
                format!("https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-{}.zip", helper_system()),
                "interpolator.zip",
                true,
            )],
            install: None,
        },
        Asset {
            name: "browser",
            description: "A headless Chrome for HTML pages (graphics render and still), only needed if Google Chrome or Chromium is not installed.",
            license: "BSD (Chromium)",
            files: vec![],
            install: Some(install_browser),
        },
        Asset {
            name: "3d",
            description: "A starter set for 3D scenes: 20 models (furniture, plants, food), 12 scanned surfaces, 8 skies and studios, 2 people with 4 motions. 400 MB. One more, or several: `joedit install 3d:sofa_02,marble_01` (`joedit 3d assets <words>` finds them).",
            license: "CC0 (Poly Haven); the people and their motions: MIT (Microsoft Rocketbox)",
            files: vec![],
            install: Some(|_| {
                for (name, asset) in CATALOGUE_3D.iter() {
                    if asset.starter {
                        install_3d_asset(name)?;
                    }
                }
                Ok(())
            }),
        },
    ]
});

/// A thing for 3D scenes: a model, a scanned surface, an HDRI, a person or a motion (packs/blender/assets.json).
#[derive(Debug, Clone, Deserialize)]
pub struct Asset3d {
    pub kind: String,
    pub does: String,
    /// Real size in meters (models: width, depth, height; surfaces: how much one tile covers).
    #[serde(default)]
    pub size: Vec<f64>,
    #[serde(default)]
    pub faces: Option<u64>,
    /// `joedit install 3d` adds it.
    #[serde(default)]
    pub starter: bool,
    /// (path in its folder, address, bytes, SHA-256). Addresses start with ph: or rb: (see ASSET_3D_SOURCES).
    pub files: Vec<(String, String, u64, String)>,
}

// Where the 3D assets come from: (prefix, address). Rocketbox is pinned to a commit; every file to its SHA-256.
const ASSET_3D_SOURCES: [(&str, &str); 2] = [
    ("ph:", "https://dl.polyhaven.org/file/ph-assets/"),
    ("rb:", "https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/0943055db6ec570bcef9f2c8b41c9e5467c808f9/"),
];

/// Every thing for 3D scenes that can be installed, by name.
pub static CATALOGUE_3D: LazyLock<IndexMap<String, Asset3d>> =
    LazyLock::new(|| serde_json::from_slice(pack_file("blender/assets.json").unwrap_or(b"{}")).expect("packs/blender/assets.json"));

/// The folder of a 3D asset.
pub fn folder_3d(name: &str) -> PathBuf {
    ASSETS.join("3d").join(name)
}

impl Asset3d {
    pub fn megabytes(&self) -> f64 {
        round_to(self.files.iter().map(|f| f.2).sum::<u64>() as f64 / 1e6, 1)
    }

    /// Its licence, and the page or project it is from.
    pub fn credit(&self, name: &str) -> (&'static str, String) {
        match self.kind.as_str() {
            "person" | "motion" => ("MIT (Microsoft Rocketbox)", "https://github.com/microsoft/Microsoft-Rocketbox".to_string()),
            _ => ("CC0 (Poly Haven)", format!("https://polyhaven.com/a/{name}")),
        }
    }
}

// Download one 3D asset into .assets/3d/<name>, checking every file (or do nothing when it is there).
fn install_3d_asset(name: &str) -> Result<()> {
    let asset = &CATALOGUE_3D[name];
    let folder = folder_3d(name);
    let done = folder.join(".installed");
    if done.exists() {
        return Ok(());
    }
    eprintln!("Adding {name} ({} MB)", asset.megabytes());
    asset.files.par_iter().try_for_each(|(path, address, _, sha256)| -> Result<()> {
        let target = path.split('/').fold(folder.clone(), |folder, part| folder.join(part));
        // A person's pictures come uncompressed (13 MB each) and are kept small: hair with its see-through parts as a
        // .png, the rest as .jpg.
        let small = target.with_extension(if path.starts_with("opacity") { "png" } else { "jpg" });
        let shrink = path.ends_with(".tga");
        if shrink && small.exists() {
            return Ok(());
        }
        let url = ASSET_3D_SOURCES.iter().find_map(|(prefix, start)| Some(format!("{start}{}", address.strip_prefix(prefix)?))).with_context(|| format!("Unknown source: {address}"))?;
        if !sha256_of(&target).is_ok_and(|have| have == *sha256) {
            download(&url, &target)?;
            if sha256_of(&target)? != *sha256 {
                let _ = fs::remove_file(&target);
                bail!("{url} is not the file joEdit {VERSION} knows (its checksum differs), so it was not kept.");
            }
        }
        if shrink {
            let picture = image::open(&target)?;
            if small.extension().is_some_and(|e| e == "png") {
                picture.save(&small)?;
            } else {
                let file = std::io::BufWriter::new(fs::File::create(&small)?);
                picture.to_rgb8().write_with_encoder(image::codecs::jpeg::JpegEncoder::new_with_quality(file, 94))?;
            }
            fs::remove_file(&target)?;
        }
        Ok(())
    })?;
    fs::write(&done, iso_now())?;
    Ok(())
}

/// Install things for 3D scenes by name: "sofa_02", or several "sofa_02,marble_01".
pub fn install_3d(names: &str) -> Result<Answer> {
    let names: Vec<&str> = names.split(',').map(str::trim).filter(|n| !n.is_empty()).collect();
    if let Some(unknown) = names.iter().find(|n| !CATALOGUE_3D.contains_key(**n)) {
        let close: Vec<&str> = CATALOGUE_3D.keys().map(String::as_str).filter(|n| strsim::jaro_winkler(&n.to_lowercase(), &unknown.to_lowercase()) > 0.8).take(8).collect();
        bail!("No 3D asset called \"{unknown}\".{} Search: {CLI} 3d assets <words>", if close.is_empty() { String::new() } else { format!(" Close: {}.", close.join(", ")) });
    }
    if names.is_empty() {
        bail!("Name what to install: {CLI} install 3d:sofa_02,marble_01 (search with {CLI} 3d assets <words>), or {CLI} install 3d for the starter set.");
    }
    for name in &names {
        install_3d_asset(name)?;
    }
    answer(json!({ "assets": names, "installed": true, "folder": path_string(ASSETS.join("3d")) }))
}

// chrome-headless-shell from Chrome for Testing (the same build Puppeteer installs), the newest stable one.
fn install_browser(folder: &Path) -> Result<()> {
    let platform = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "mac-arm64",
        ("macos", _) => "mac-x64",
        ("windows", "x86") => "win32",
        ("windows", _) => "win64",
        ("linux", "x86_64") => "linux64",
        (os, arch) => bail!("There is no downloadable headless Chrome for {os} {arch}. Install Chromium with your package manager instead."),
    };
    let index = "https://googlechromelabs.github.io/chrome-for-testing/last-known-good-versions-with-downloads.json";
    let text = ureq::get(index).call().map_err(|e| anyhow!("{e}"))?.into_body().read_to_string().map_err(|e| anyhow!("{e}"))?;
    let list: Value = serde_json::from_str(&text)?;
    let url = list["channels"]["Stable"]["downloads"]["chrome-headless-shell"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|d| d["platform"] == platform)
        .and_then(|d| d["url"].as_str())
        .context("Chrome for Testing has no headless Chrome for this system.")?
        .to_string();
    let zip = folder.join("browser.zip");
    download(&url, &zip)?;
    unpack_asset_zip(&zip, folder)
}

/// An asset is installed when its install finished: install_asset writes .installed as its very last step,
/// so a download that was stopped part way (a <file>.part, or only some of the files) does not count.
pub fn is_asset_installed(name: &str) -> bool {
    let folder = ASSETS.join(name);
    if folder.join(".installed").exists() {
        return true;
    }
    // Installed by joEdit 2.2.0 or older (no .installed yet): complete when nothing is half-downloaded and every plain file is there.
    // A zip still there was never unpacked (unpacking deletes it), and a program the asset is for must be in it.
    let Ok(entries) = fs::read_dir(&folder) else { return false };
    let items: Vec<String> = entries.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    let files = ASSET_LIST.iter().find(|a| a.name == name).map(|a| a.files.clone()).unwrap_or_default();
    let known = !files.is_empty() || asset_program(name).is_some(); // the 3d library is not: only its marker counts
    known
        && !items.is_empty()
        && !items.iter().any(|item| item.ends_with(".part") || item.ends_with(".zip"))
        && files.iter().all(|f| f.unzip || folder.join(&f.path).exists())
        && asset_program(name).is_none_or(|program| program_inside(&folder, program).is_some())
}

// The program an asset that comes as an archive is for (it must be there for the asset to work).
fn asset_program(name: &str) -> Option<&'static str> {
    match name {
        "upscaler" => Some("realesrgan-ncnn-vulkan"),
        "interpolator" => Some("rife-ncnn-vulkan"),
        "browser" => Some("chrome-headless-shell"),
        _ => None,
    }
}

// A program (by name, ".exe" on Windows) in a folder or a folder inside it.
fn program_inside(folder: &Path, program: &str) -> Option<PathBuf> {
    let file = exe_name(program);
    let mut folders = vec![(folder.to_path_buf(), 0)];
    while let Some((at, depth)) = folders.pop() {
        for entry in fs::read_dir(&at).ok()?.flatten() {
            let path = entry.path();
            if path.is_dir() && depth < 3 {
                folders.push((path, depth + 1));
            } else if entry.file_name().to_string_lossy() == file && path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

/// Every asset: { name, description, license, installed }.
pub fn list_assets() -> Vec<Value> {
    ASSET_LIST.iter().map(|a| json!({ "name": a.name, "description": a.description, "license": a.license, "installed": is_asset_installed(a.name) })).collect()
}

/// Download an asset into .assets/<name>.
pub fn install_asset(name: &str) -> Result<Answer> {
    let Some(asset) = ASSET_LIST.iter().find(|a| a.name == name) else { bail!("Unknown asset \"{name}\".") };
    let folder = ASSETS.join(name);
    let done = folder.join(".installed");
    fs::create_dir_all(&folder)?;
    let _ = fs::remove_file(&done); // not installed again until this install finishes
    if let Some(install) = asset.install {
        install(&folder).map_err(|error| anyhow!("Installing \"{name}\" failed: {error:#}"))?;
    }
    for file in &asset.files {
        let target = folder.join(&file.path); // paths may include sub-folders
        if !file.unzip && target.exists() {
            continue; // already here (installing again only adds what is new)
        }
        download(&file.url, &target)?;
        if file.unzip {
            unpack_asset_zip(&target, &folder)?;
        }
    }
    if let Some(program) = asset_program(name).filter(|program| program_inside(&folder, program).is_none()) {
        bail!("Installing \"{name}\" did not give {program}. Run the same install again.");
    }
    fs::write(&done, iso_now())?;
    answer(json!({ "asset": name, "installed": true }))
}

/// Unpack a downloaded zip into an asset's folder and delete the zip. A zip that holds one folder has what is
/// inside moved up, so the programs are always at .assets/<name>/; programs get their "can run" flag.
/// It is unpacked into a fresh folder first, so an older install or a half-done unpack never changes the result:
/// what the zip holds replaces what has the same name.
pub fn unpack_asset_zip(zip: &Path, folder: &Path) -> Result<()> {
    let name = folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let staging = folder.with_file_name(format!(".{name}-unpacking-{}", random_id(6)));
    let unpacked = unzip(zip, &staging).and_then(|()| {
        let inside: Vec<PathBuf> = fs::read_dir(&staging)?.flatten().map(|e| e.path()).collect();
        let top = if inside.len() == 1 && inside[0].is_dir() { inside[0].clone() } else { staging.clone() };
        fs::create_dir_all(folder)?;
        for item in fs::read_dir(&top)?.flatten() {
            let place = folder.join(item.file_name());
            if place.is_dir() {
                fs::remove_dir_all(&place)?;
            } else if place.exists() {
                fs::remove_file(&place)?;
            }
            fs::rename(item.path(), &place)?;
        }
        Ok(())
    });
    remove_folder(&staging);
    unpacked?;
    fs::remove_file(zip)?;
    // Zips do not always keep the "can run" flag, so set it on the programs inside.
    #[cfg(unix)]
    for entry in fs::read_dir(folder)?.flatten() {
        use std::os::unix::fs::PermissionsExt;
        if !entry.file_name().to_string_lossy().contains('.') && entry.path().is_file() {
            fs::set_permissions(entry.path(), fs::Permissions::from_mode(0o755))?;
        }
    }
    Ok(())
}

/// Unpack a zip file into a folder (file permissions inside the zip are kept on macOS and Linux).
pub fn unzip(zip: &Path, folder: &Path) -> Result<()> {
    let file = fs::File::open(zip)?;
    let mut archive = zip::ZipArchive::new(std::io::BufReader::new(file)).with_context(|| format!("{} is not a zip file", zip.display()))?;
    archive.extract(folder).with_context(|| format!("Unpacking {} failed", zip.display()))?;
    Ok(())
}

/// Install an add-on, an AI model, an asset or a pack by name.
/// accept_licence: the user accepts the conditions of a model that has some (see LICENCE_CONDITIONS).
pub fn install(name: &str, extra: &str, accept_licence: bool) -> Result<Answer> {
    if ADD_ONS.iter().any(|a| a.name == name) {
        return install_add_on(name);
    }
    if AI_MODELS.contains_key(name) {
        return install_model(name, accept_licence);
    }
    if ASSET_LIST.iter().any(|a| a.name == name) {
        return install_asset(name);
    }
    if let Some(names) = name.strip_prefix("3d:") {
        return install_3d(names);
    }
    if name.is_empty() || pack_file(&format!("{name}/pyproject.toml")).is_none() {
        let add_ons: Vec<&str> = ADD_ONS.iter().map(|a| a.name).collect();
        let models: Vec<&str> = AI_MODELS.keys().copied().collect();
        let assets: Vec<&str> = ASSET_LIST.iter().map(|a| a.name).collect();
        bail!(
            "Nothing to install called \"{name}\". Add-ons: {}. AI models: {}. Assets: {}. Packs: {}",
            add_ons.join(", "),
            models.join(", "),
            assets.join(", "),
            pack_names().join(", ")
        );
    }
    install_pack(name, extra)
}

// ---------- Add-ons ----------
// The program alone does the basics: pictures, text and graphics, music, sound design. Add-ons are the bigger
// engines some work needs, downloaded once into libs/<name>/ by `joedit install <name>` (ffmpeg by `joedit setup`,
// which every install runs). Each download is pinned by this program and checked (SHA-256), so an add-on is always
// the one the program was made with. In a source checkout lib/libs already holds them (vendored, or fetched by
// build.rs) and they are never downloaded or changed there.

include!(concat!(env!("OUT_DIR"), "/add_on_files.rs"));
// The pinned FFmpeg and ONNX Runtime builds (core/pins.rs, shared with build.rs).
include!("pins.rs");

/// An add-on: a part of joEdit downloaded on request into libs/<name>/.
pub struct AddOn {
    pub name: &'static str,
    /// What it is for.
    pub does: &'static str,
    /// What needs it, for the one-line message when it is missing: "Live previews need the raylib add-on: ...".
    pub needed_by: &'static str,
    pub license: &'static str,
    /// There is a build for this system.
    pub supported: fn() -> bool,
    /// It is in libs/<name> and can be used.
    pub found: fn() -> bool,
    /// It is there and exactly the one this program pins (else setup brings it up to date).
    pub current: fn() -> bool,
    /// setup installs it even when it is not there yet (ffmpeg: every install needs it).
    pub wanted: fn() -> bool,
    /// Download it and put its files in the given new, empty folder (they are then moved into libs/<name>).
    pub install: fn(&Path) -> Result<()>,
}

/// Every add-on.
pub static ADD_ONS: &[AddOn] = &[
    AddOn {
        name: "ffmpeg",
        does: "FFmpeg 8 (ffmpeg and ffprobe): video, sound, look, listen, movie and check, almost everything",
        needed_by: "Video and sound",
        license: "GPL-3.0-or-later (jellyfin-ffmpeg)",
        supported: || true,
        found: || ["ffmpeg", "ffprobe"].iter().all(|name| LIBS.join("ffmpeg").join(exe_name(name)).exists()),
        current: || ffmpeg_ready(&LIBS.join("ffmpeg"), std::env::consts::OS, std::env::consts::ARCH),
        wanted: || true,
        install: install_ffmpeg,
    },
    AddOn {
        name: "onnxruntime",
        does: "ONNX Runtime 1.31 (Microsoft): runs the AI models (speech to text, voices, cutout, depth, search by meaning ...); added with any model",
        needed_by: "AI models",
        license: "MIT",
        supported: || true,
        found: || onnxruntime_file().exists(),
        current: || {
            let (folder, os, arch) = (LIBS.join("onnxruntime"), std::env::consts::OS, std::env::consts::ARCH);
            onnxruntime_ready(&folder, os, arch) && onnx_gpu_ready(&folder, os, arch)
        },
        // setup installs it whenever .models/ holds a model (an update from joEdit 3.0, where it was built in).
        wanted: || AI_MODELS.iter().any(|(name, model)| model.engine == "onnxruntime" && is_model_installed(name)),
        install: install_onnxruntime,
    },
    AddOn {
        name: "audio",
        does: "audio.cpp 0.9.9: runs the sound effect, expressive voice and talking photo models on the GPU; added with any of them",
        needed_by: "Generated sounds, the expressive voice and talking photos",
        license: "Apache-2.0",
        supported: || audiocpp_build(std::env::consts::OS, std::env::consts::ARCH).is_some(),
        found: || LIBS.join("audio").join(exe_name("audiocpp_cli")).exists(),
        current: || audiocpp_ready(&LIBS.join("audio"), std::env::consts::OS, std::env::consts::ARCH),
        wanted: || AI_MODELS.iter().any(|(name, model)| model.engine == "audio" && is_model_installed(name)),
        install: |folder| {
            eprintln!("Adding the audio add-on (audio.cpp {AUDIOCPP_RELEASE})");
            fetch_audiocpp(folder, std::env::consts::OS, std::env::consts::ARCH).map_err(|e| anyhow!(e))
        },
    },
    AddOn {
        name: "raylib",
        does: "raylib 6.2: the window of the live preview (fx preview), for a person to watch",
        needed_by: "Live previews",
        license: "zlib",
        supported: || true,
        found: || LIBS.join("raylib").join(raylib_library(platform(), arch())).exists(),
        current: || add_on_matches("raylib", &LIBS.join("raylib")),
        wanted: || false,
        install: |folder| install_release_add_on("raylib", folder),
    },
    AddOn {
        name: "three",
        does: "Three.js: real-time 3D in HTML pages (graphics render and still, movie scenes with \"html\")",
        needed_by: "3D in HTML pages",
        license: "MIT",
        supported: || true,
        found: || LIBS.join("three").join("three.module.js").exists(),
        current: || add_on_matches("three", &LIBS.join("three")),
        wanted: || false,
        install: |folder| install_release_add_on("three", folder),
    },
];

fn find_add_on(name: &str) -> Result<&'static AddOn> {
    ADD_ONS.iter().find(|a| a.name == name).ok_or_else(|| anyhow!("Unknown add-on \"{name}\"."))
}

/// An add-on's folder (libs/<name>), or the one-line error saying how to add it:
/// "Live previews need the raylib add-on: joedit install raylib".
pub fn require_add_on(name: &str) -> Result<PathBuf> {
    let add_on = find_add_on(name)?;
    if !(add_on.found)() {
        let how = if name == "ffmpeg" { format!("{CLI} setup") } else { format!("{CLI} install {name}") };
        bail!("{} need the {name} add-on: {how}", add_on.needed_by);
    }
    Ok(LIBS.join(name))
}

/// Every add-on: { name, does, license, supported (there is a build for this system), installed, current }.
pub fn list_add_ons() -> Vec<Value> {
    ADD_ONS
        .iter()
        .map(|a| json!({ "name": a.name, "does": a.does, "license": a.license, "supported": (a.supported)(), "installed": (a.found)(), "current": (a.current)() }))
        .collect()
}

/// raylib's library file for a system (Node-style names: platform darwin | win32 | linux, arch arm64 | x64).
pub fn raylib_library(platform: &str, arch: &str) -> &'static str {
    match (platform, arch) {
        ("darwin", _) => "libraylib.dylib",
        ("win32", _) => "raylib.dll",
        (_, "arm64") => "libraylib-arm64.so",
        _ => "libraylib.so",
    }
}

// The files of an add-on this system uses, with their SHA-256 (raylib: only this system's library and LICENSE).
fn add_on_files(name: &str) -> Vec<(&'static str, &'static str)> {
    let library = raylib_library(platform(), arch());
    ADD_ON_FILES.iter().filter(|(add_on, file, _)| *add_on == name && (name != "raylib" || *file == "LICENSE" || *file == library)).map(|(_, file, sum)| (*file, *sum)).collect()
}

/// The SHA-256 of a file, as hex.
pub fn sha256_of(file: &Path) -> Result<String> {
    let mut hasher = sha2::Sha256::new();
    let mut reader = fs::File::open(file)?;
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// True if a folder holds every file of the add-on this system uses, each with its pinned SHA-256.
pub fn add_on_matches(name: &str, folder: &Path) -> bool {
    let files = add_on_files(name);
    !files.is_empty() && files.iter().all(|(file, sum)| sha256_of(&file.split('/').fold(folder.to_path_buf(), |path, part| path.join(part))).is_ok_and(|have| have == *sum))
}

// The pinned jellyfin-ffmpeg build for this system (core/pins.rs, the same one build.rs fetches).
fn install_ffmpeg(folder: &Path) -> Result<()> {
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let Some((asset, sha256)) = ffmpeg_build(os, arch) else {
        bail!("joEdit has no FFmpeg build for {os} {arch}: install ffmpeg with your package manager (joEdit then uses it).");
    };
    let archive = download_checked(&ffmpeg_url(asset), sha256)?;
    unpack_ffmpeg(&archive, folder, os, arch).map_err(|e| anyhow!(e))?;
    let _ = fs::remove_file(&archive);
    Ok(())
}

/// The name of an add-on's zip in a joEdit release (release.yml makes them): raylib-macos-arm64.zip, three.zip ...
pub fn add_on_asset(name: &str) -> Option<String> {
    if name != "raylib" {
        return Some(format!("{name}.zip"));
    }
    Some(format!("raylib-{}.zip", release_system()?))
}

// raylib and three come from this program's own release (made from lib/libs), checked file by file.
fn install_release_add_on(name: &str, folder: &Path) -> Result<()> {
    let asset = add_on_asset(name).with_context(|| format!("There is no {name} add-on for {} {}.", platform(), arch()))?;
    let url = format!("{RELEASES}/download/v{VERSION}/{asset}");
    let archive = download_checked(&url, "")?;
    unpack_archive(&archive, folder)?;
    let _ = fs::remove_file(&archive);
    if !add_on_matches(name, folder) {
        bail!("The {name} add-on from {url} is not the one joEdit {VERSION} was made with (a file is missing or its checksum differs).");
    }
    Ok(())
}

/// Download a file into libs/.downloads/ (where a dropped download carries on next time) and check its SHA-256
/// (none given: checked file by file after unpacking). Answers the file.
pub fn download_checked(url: &str, sha256: &str) -> Result<PathBuf> {
    let name = url.rsplit('/').next().unwrap_or("download");
    let file = LIBS.join(".downloads").join(name);
    if !(file.exists() && !sha256.is_empty() && sha256_of(&file).is_ok_and(|have| have == sha256)) {
        let _ = fs::remove_file(&file);
        eprintln!("Downloading {url}");
        download(url, &file)?;
    }
    if !sha256.is_empty() {
        let have = sha256_of(&file)?;
        if have != sha256 {
            let _ = fs::remove_file(&file);
            bail!("{url} has the wrong checksum (expected {sha256}, got {have}); nothing was changed.");
        }
    }
    Ok(file)
}

/// Unpack a .zip, .tar.xz, .tar.gz or .tgz file into a folder (made if needed), in Rust: no unzip or tar program is
/// needed. Unix "can run" marks are kept; links inside tar files are kept as links.
pub fn unpack_archive(archive: &Path, folder: &Path) -> Result<()> {
    let name = archive.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    fs::create_dir_all(folder)?;
    let file = std::io::BufReader::new(fs::File::open(archive)?);
    let failed = |error: std::io::Error| anyhow!("Unpacking {} failed: {error}", archive.display());
    if name.ends_with(".zip") {
        return unzip(archive, folder);
    }
    if name.ends_with(".tar.xz") || name.ends_with(".txz") {
        return tar::Archive::new(lzma_rust2::XzReader::new(file, true)).unpack(folder).map_err(failed);
    }
    if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        return tar::Archive::new(flate2::read::GzDecoder::new(file)).unpack(folder).map_err(failed);
    }
    bail!("joEdit cannot unpack {name} (it knows .zip, .tar.xz and .tar.gz).")
}

/// Install an add-on into libs/<name> (or say it is already there). The download is unpacked and checked in a new
/// folder first, then its files are moved in one by one. A file in use (Windows: a loaded raylib.dll, a running
/// ffmpeg.exe) is renamed to <file>.old first, and deleted the next time joEdit starts.
pub fn install_add_on(name: &str) -> Result<Answer> {
    let add_on = find_add_on(name)?;
    if (add_on.current)() {
        return answer(json!({ "addOn": name, "installed": true, "note": "already installed" }));
    }
    if !(add_on.supported)() {
        bail!("There is no {name} add-on for this system ({} {}). It is only needed for: {}.", std::env::consts::OS, std::env::consts::ARCH, add_on.needed_by.to_lowercase());
    }
    if is_source_checkout() {
        bail!("This is a source checkout: lib/libs/{name} comes with the source (ffmpeg and onnxruntime: `cargo build --release` fetches them). It is never downloaded here.");
    }
    fs::create_dir_all(&*LIBS)?;
    // One install at a time in this joEdit folder (the same lock install.sh, install.ps1 and update take).
    let _lock = take_install_lock(&LIB)?;
    // Work folders left by an install that was stopped by force (none is running: this one holds the lock).
    for entry in fs::read_dir(&*LIBS)?.flatten() {
        if entry.file_name().to_string_lossy().starts_with(".new-") {
            remove_folder(&entry.path());
        }
    }
    let new = LIBS.join(format!(".new-{name}-{}", random_id(6)));
    fs::create_dir_all(&new)?;
    let installed = (add_on.install)(&new).and_then(|()| move_files_into(&new, &LIBS.join(name)));
    remove_folder(&new);
    let _ = fs::remove_dir(LIBS.join(".downloads")); // only when nothing is left in it
    installed.map_err(|error| anyhow!("Installing the {name} add-on failed: {error:#}"))?;
    answer(json!({ "addOn": name, "installed": true }))
}

// Move every file of `from` (and the folders inside it) into `to`, replacing what is there.
fn move_files_into(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)?.flatten() {
        let place = to.join(entry.file_name());
        if entry.path().is_dir() && !entry.path().is_symlink() {
            move_files_into(&entry.path(), &place)?;
            continue;
        }
        if fs::rename(entry.path(), &place).is_err() {
            // In use (Windows cannot replace a loaded library or a running program, but it can rename it).
            let old = with_suffix(&place, ".old");
            let _ = fs::remove_file(&old);
            fs::rename(&place, &old)?;
            fs::rename(entry.path(), &place)?;
        }
    }
    Ok(())
}

/// Delete the <file>.old files a Windows add-on install left in libs/<add-on>/ (they were in use then).
pub fn remove_old_add_on_files() {
    for add_on in fs::read_dir(&*LIBS).into_iter().flatten().flatten() {
        for entry in fs::read_dir(add_on.path()).into_iter().flatten().flatten() {
            if entry.file_name().to_string_lossy().ends_with(".old") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

// ---------- setup ----------

/// Bring this joEdit folder in line with the program: install the add-ons every install needs (ffmpeg), bring
/// installed add-ons up to this program's pins, write installed packs' recipes from the program, and name the packs
/// whose Python needs changed (install them again) and old pack folders nothing uses. Offline and quick when
/// everything already matches. install.sh, install.ps1 and `joedit update` run it.
pub fn setup_folder() -> Result<Answer> {
    fs::create_dir_all(&*LIBS)?;
    let mut add_ons = Vec::new();
    let mut failed = Vec::new();
    for add_on in ADD_ONS {
        let found = (add_on.found)();
        let state = if (add_on.current)() {
            "ready"
        } else if !(add_on.supported)() {
            "not made for this system"
        } else if !found && !(add_on.wanted)() {
            "not installed"
        } else if is_source_checkout() {
            if found { "from the source checkout" } else { "missing: cargo build --release fetches it" }
        } else {
            match install_add_on(add_on.name) {
                Ok(_) if found => "updated",
                Ok(_) => "installed",
                Err(error) => {
                    failed.push(format!("{error:#}"));
                    "failed"
                }
            }
        };
        add_ons.push(json!({ "name": add_on.name, "state": state }));
    }
    // Installed packs: their recipes from the program, and whether their Python needs changed since they were installed.
    let mut changed = Vec::new();
    for pack in list_packs().into_iter().filter(|p| p.installed) {
        write_pack_files(&pack.name)?;
        let record = PACK_ENVIRONMENTS.join(&pack.name).join("recipe-lock");
        match fs::read_to_string(&record) {
            Ok(sum) if sum.trim() != pack_lock_sum(&pack.name) => changed.push(pack.name),
            Ok(_) => {}
            // Installed by joEdit 3.0, which kept no record (3.1 changed no pack): it is the one installed.
            Err(_) => fs::write(&record, pack_lock_sum(&pack.name))?,
        }
    }
    // Pack folders in .packs/ that are no longer a pack (a pack that became part of the program).
    let known = pack_names();
    let unused: Vec<Value> = fs::read_dir(&*PACK_ENVIRONMENTS)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().is_dir() && entry.path().join("pyvenv.cfg").exists())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| !known.contains(name))
        .map(|name| {
            let folder = PACK_ENVIRONMENTS.join(&name);
            json!({ "pack": name, "folder": path_string(&folder), "sizeGB": round_to(folder_size(&folder) as f64 / 1024f64.powi(3), 2), "note": "no longer used: delete this folder to free the space" })
        })
        .collect();
    if !failed.is_empty() {
        bail!("Setup could not finish: {}. Run `{CLI} setup` again (it carries on where it stopped).", failed.join("; "));
    }
    fs::write(&*SETUP_STAMP, format!("{VERSION}\n"))?;
    let mut made = answer(json!({ "version": VERSION, "addOns": add_ons, "changedPacks": changed, "unusedPacks": unused }))?;
    if !changed.is_empty() {
        let again: Vec<String> = changed.iter().map(|name| format!("{CLI} install {name}")).collect();
        made.insert("next".into(), json!(format!("These packs changed; install them again: {}", again.join("  "))));
    }
    Ok(made)
}

// The size of everything in a folder, in bytes.
fn folder_size(folder: &Path) -> u64 {
    fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| match entry.metadata() {
            Ok(meta) if meta.is_dir() => folder_size(&entry.path()),
            Ok(meta) => meta.len(),
            Err(_) => 0,
        })
        .sum()
}

// ---------- Updates ----------
// `joedit update` replaces an installed joEdit (a release folder) with the newest release from GitHub.

/// Where releases are published.
pub const RELEASES: &str = "https://github.com/CaminoPresley/joEdit/releases";

/// This system's release zip. Each holds a joEdit/ folder, except Windows': there it is joEdit.zip with the files at
/// its top, because Windows' "Extract All" names the folder after the zip (so every system unzips to joEdit/).
pub fn release_zip() -> Option<&'static str> {
    Some(match release_system()? {
        "macos-arm64" => "joEdit-macos-arm64.zip",
        "linux-x64" => "joEdit-linux-x64.zip",
        "linux-arm64" => "joEdit-linux-arm64.zip",
        _ => "joEdit.zip",
    })
}

/// The systems releases are made for, by the names release files use: macos-arm64, linux-x64, linux-arm64, windows-x64.
pub fn release_system() -> Option<&'static str> {
    Some(match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "macos-arm64",
        ("linux", "x86_64") => "linux-x64",
        ("linux", "aarch64") => "linux-arm64",
        ("windows", "x86_64") => "windows-x64",
        _ => return None,
    })
}

// "v2.10.0" or "2.10.0" as numbers [2, 10, 0] (anything after a "-" is ignored).
fn version_numbers(version: &str) -> Vec<u64> {
    let version = version.trim().trim_start_matches('v');
    let version = version.split(['-', '+']).next().unwrap_or("");
    version.split('.').map(|part| part.parse().unwrap_or(0)).collect()
}

/// True if `latest` is a newer version than `current` ("2.10.0" is newer than "2.9.3"; a "v" in front is fine).
pub fn is_newer_version(latest: &str, current: &str) -> bool {
    let (mut a, mut b) = (version_numbers(latest), version_numbers(current));
    let length = a.len().max(b.len());
    a.resize(length, 0);
    b.resize(length, 0);
    a > b
}

/// One install or update of a joEdit folder at a time: install.sh, install.ps1 and `joedit update` all hold this lock
/// from before they download until they are done or have put everything back. It is a folder,
/// <joEdit>/.joedit-installing, made in one step (only one program can), holding the id of the program that has it
/// in `pid`. A lock whose program is gone (stopped by force) is taken over. Dropping it lets go.
pub struct InstallLock {
    folder: PathBuf,
}

/// The name of the lock folder inside a joEdit folder (see InstallLock).
pub const INSTALL_LOCK: &str = ".joedit-installing";

/// Take the install lock of a joEdit folder, or fail saying which program has it.
pub fn take_install_lock(dir: &Path) -> Result<InstallLock> {
    let folder = dir.join(INSTALL_LOCK);
    for _ in 0..3 {
        match fs::create_dir(&folder) {
            Ok(()) => {
                fs::write(folder.join("pid"), std::process::id().to_string())?;
                return Ok(InstallLock { folder });
            }
            Err(error) if error.kind() != std::io::ErrorKind::AlreadyExists => return Err(error.into()),
            Err(_) => {}
        }
        let holder = fs::read_to_string(folder.join("pid")).ok().and_then(|text| text.trim().parse::<u64>().ok());
        let age = fs::metadata(&folder).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).unwrap_or_default();
        let stale = match holder {
            Some(pid) => !is_running(&json!(pid)),
            None => age > Duration::from_secs(60), // made, but its program never wrote its id
        };
        if !stale {
            let who = holder.map(|pid| format!(" (process {pid})")).unwrap_or_default();
            bail!("Another joEdit install or update is running in {}{who}. Try again when it has finished; nothing was changed.", path_string(dir));
        }
        // Taken over: moved aside in one step (only one program can), then deleted.
        let aside = dir.join(format!("{INSTALL_LOCK}-stale-{}", random_id(6)));
        if fs::rename(&folder, &aside).is_ok() {
            remove_folder(&aside);
        }
    }
    bail!("Could not take the install lock {}.", path_string(&folder))
}

impl Drop for InstallLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.folder.join("pid"));
        let _ = fs::remove_dir(&self.folder);
    }
}

/// The newest release's version (e.g. "2.3.0"), read from where github.com/…/releases/latest leads (no API token).
pub fn latest_release() -> Result<String> {
    let response = ureq::get(&format!("{RELEASES}/latest")).call().map_err(|e| anyhow!("Could not reach GitHub: {e}"))?;
    let address = ureq::ResponseExt::get_uri(&response).to_string();
    let tag = address.rsplit('/').next().unwrap_or("");
    if !tag.starts_with('v') || version_numbers(tag).iter().all(|n| *n == 0) {
        bail!("Could not find the newest release at {RELEASES}/latest (it led to {address}).");
    }
    Ok(tag.trim_start_matches('v').to_string())
}

// ---------- Brand kit ----------
// A brand.json file keeps colors and fonts the same across titles, captions and movies.
// Every field is optional: { "colors": { "primary": "#7C5CFF" }, "fonts": { "heading": "Bebas Neue" }, "logo": "logo.png" }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrandColors {
    pub background: String,
    pub text: String,
    pub primary: String,
    pub accent: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrandFonts {
    pub heading: String,
    pub body: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Brand {
    pub colors: BrandColors,
    pub fonts: BrandFonts,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logo: Option<String>,
}

impl Default for Brand {
    fn default() -> Self {
        default_brand()
    }
}

/// What is used when a film has no brand of its own: ink and paper, a signal red, and the yellow of film subtitles. One
/// family of letters.
pub fn default_brand() -> Brand {
    Brand {
        colors: BrandColors { background: "#101213".into(), text: "#F2F4F3".into(), primary: "#D8362A".into(), accent: "#F6DE5C".into() },
        fonts: BrandFonts { heading: "Inter".into(), body: "Inter".into() },
        logo: None,
    }
}

/// Read a brand.json file (if given) on top of the defaults.
pub fn load_brand(path: Option<&str>) -> Result<Brand> {
    let Some(path) = path else { return Ok(default_brand()) };
    let custom = match read_json(path) {
        Ok(custom) => custom,
        Err(error) if error.to_string().starts_with("File not found") => return Err(error),
        Err(error) => bail!("{error} Example: {{\"colors\": {{\"primary\": \"#7C5CFF\"}}, \"fonts\": {{\"heading\": \"Montserrat\"}}}}"),
    };
    let mut brand = default_brand();
    let pick = |section: &str, key: &str, value: &mut String| {
        if let Some(text) = custom[section][key].as_str() {
            *value = text.to_string();
        }
    };
    pick("colors", "background", &mut brand.colors.background);
    pick("colors", "text", &mut brand.colors.text);
    pick("colors", "primary", &mut brand.colors.primary);
    pick("colors", "accent", &mut brand.colors.accent);
    pick("fonts", "heading", &mut brand.fonts.heading);
    pick("fonts", "body", &mut brand.fonts.body);
    let folder = Path::new(path).parent().unwrap_or(Path::new(""));
    brand.logo = custom["logo"].as_str().filter(|logo| !logo.is_empty()).map(|logo| path_string(folder.join(logo)));
    // A font may be the brand's own font file ("fonts/Brand.ttf", next to brand.json): it is added under its own name.
    for font in [&mut brand.fonts.heading, &mut brand.fonts.body] {
        if has_extension(font, &["ttf", "otf", "woff", "woff2", "ttc"]) {
            let file = folder.join(&*font);
            let bytes = fs::read(&file).map_err(|_| anyhow!("{path}: the font file {} was not found.", path_string(&file)))?;
            *font = register_font(&bytes, None).map_err(|error| anyhow!("{path}: {} {error}", path_string(&file)))?;
        }
    }
    Ok(brand)
}
