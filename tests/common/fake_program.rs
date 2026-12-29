//! Stands in for other programs in the tests. nvidia-smi: says what NVIDIA_SMI holds.
//! ffmpeg: stops after 12 frames, logs an error and still exits 0 (see common's `BadFfmpeg`).
//! GOOD_FFMPEG: the real one, which does the work. BAD_FFMPEG: what goes wrong: "encoder" (frames through a pipe into a
//! video), "nvenc" (only NVIDIA's encoder, in every command), "decoder" (frames of a video out through a pipe) or "parts"
//! (the parts that video interpolate and stabilize make) or "output" (every command that writes a video file). With
//! "silent " before it, no error is logged.
use std::process::{Command, exit};

fn main() {
    if let Ok(cards) = std::env::var("NVIDIA_SMI") {
        println!("{cards}");
        return;
    }
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let has = |pair: [&str; 2]| args.windows(2).any(|found| found == pair);
    let nvenc = args.iter().any(|arg| arg.ends_with("_nvenc")) && !has(["-f", "lavfi"]);
    let what = std::env::var("BAD_FFMPEG").unwrap_or_default();
    let silent = what.starts_with("silent ");
    let bad = match what.trim_start_matches("silent ") {
        "encoder" => has(["-i", "-"]),
        "nvenc" => nvenc,
        "decoder" => has(["-f", "rawvideo"]) && args.last().is_some_and(|last| last == "-"),
        "parts" => args.last().is_some_and(|last| last.ends_with(".h264")),
        "output" => args.last().is_some_and(|last| last.ends_with(".mp4")),
        _ => false,
    };
    if bad {
        let output = args.len() - 1;
        args.splice(output..output, ["-frames:v".to_string(), "12".to_string()]);
    }
    let ended = Command::new(std::env::var("GOOD_FFMPEG").expect("GOOD_FFMPEG")).args(&args).status().expect("run ffmpeg");
    if bad && !silent {
        eprintln!("[{} @ 0] Something went wrong", if nvenc { "h264_nvenc" } else { "codec" });
        exit(0);
    }
    exit(if bad { 0 } else { ended.code().unwrap_or(1) });
}
