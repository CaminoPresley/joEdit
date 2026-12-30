//! Stands in for other programs in the tests. nvidia-smi: says what NVIDIA_SMI holds.
//! ffmpeg: stops after 12 frames, logs an error and still exits 0 (see common's `BadFfmpeg`).
//! GOOD_FFMPEG: the real one, which does the work. BAD_FFMPEG: what goes wrong: "encoder" (frames through a pipe into a
//! video), "hardware" (only the video hardware, in every command), "decoder" (frames of a video out through a pipe) or
//! "parts" (the parts that video interpolate and stabilize make). A word before it says how: "silent" (no error is logged),
//! "quiet" (nor that frames are missing: it stops asking for more, and only their source tells), "start" (it fails at once)
//! or "middle" (it fails after some frames). ASKED: a file that gets a line for every command.
use std::io::{Read, Write};
use std::process::{Command, exit};

fn main() {
    if let Ok(cards) = std::env::var("NVIDIA_SMI") {
        println!("{cards}");
        return;
    }
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if let Ok(asked) = std::env::var("ASKED") {
        let mut file = std::fs::File::options().create(true).append(true).open(asked).expect("ASKED");
        file.write_all(format!("{}\n", args.join(" ")).as_bytes()).expect("ASKED");
    }
    let has = |pair: [&str; 2]| args.windows(2).any(|found| found == pair);
    let piped = has(["-i", "-"]);
    // (NVIDIA's encoder is tried with a test picture first.)
    let hardware = args.iter().find(|arg| arg.ends_with("_nvenc") || arg.ends_with("_videotoolbox")).filter(|_| !has(["-f", "lavfi"])).cloned();
    let wanted = std::env::var("BAD_FFMPEG").unwrap_or_default();
    let (how, what) = wanted.split_once(' ').unwrap_or(("", &wanted));
    let bad = match what {
        "encoder" => piped,
        "hardware" => hardware.is_some(),
        "decoder" => has(["-f", "rawvideo"]) && args.last().is_some_and(|last| last == "-"),
        "parts" => args.last().is_some_and(|last| last.ends_with(".h264")),
        _ => false,
    };
    if bad && (how == "start" || how == "middle") {
        if how == "middle" && piped {
            let _ = std::io::stdin().take(200_000).read_to_end(&mut Vec::new());
        }
        exit(1);
    }
    if bad {
        let output = args.len() - 1;
        args.splice(output..output, ["-frames:v".to_string(), "12".to_string()]);
    }
    let ended = Command::new(std::env::var("GOOD_FFMPEG").expect("GOOD_FFMPEG")).args(&args).status().expect("run ffmpeg");
    if bad && how != "silent" && how != "quiet" {
        eprintln!("[{} @ 0] Something went wrong", hardware.as_deref().unwrap_or("codec"));
        exit(0);
    }
    if bad && hardware.is_some() && !piped && how != "quiet" {
        println!("frame=3"); // it was given 12
    }
    exit(if bad { 0 } else { ended.code().unwrap_or(1) });
}
