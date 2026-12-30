//! The engine: joEdit's own FFmpeg, JSON reading, Chrome finding, probe, and frames in and out of video.
//! Plus the small shared helpers the areas build on. Run with: cargo test --test engine

mod common;

use common::*;
use joedit::areas::{graphics, video};
use joedit::core::shared::*;
use std::fs;
use std::process::Command;
use std::sync::LazyLock;

#[test]
fn joedit_uses_its_own_full_ffmpeg() {
    // No system install needed: the FFmpeg 8 the build fetched into libs/ffmpeg.
    assert!(FFMPEG.starts_with(&path_string(LIBS.join("ffmpeg"))), "{}", *FFMPEG);
    assert!(FFPROBE.starts_with(&path_string(LIBS.join("ffmpeg"))), "{}", *FFPROBE);
    let output = Command::new(FFMPEG.as_str()).args(["-hide_banner", "-filters"]).output().unwrap();
    let filters = String::from_utf8_lossy(&output.stdout);
    for name in ["drawtext", "subtitles", "lut3d", "xfade", "ebur128"] {
        assert!(filters.contains(&format!(" {name} ")), "no {name} filter");
    }
}

#[test]
fn json_with_a_byte_order_mark_reads_fine_and_broken_json_names_the_file() {
    // JSON saved by Windows editors starts with a byte-order mark.
    fs::write(file("bom.json"), format!("\u{feff}{}", json!({ "size": "160x90", "scenes": [{ "color": "red", "duration": 1 }] }))).unwrap();
    assert_eq!(read_json(&file("bom.json")).unwrap()["size"], "160x90");
    fs::write(file("broken.json"), "{ size: ").unwrap();
    let error = read_json(&file("broken.json")).unwrap_err().to_string();
    assert!(error.contains("broken.json is not valid JSON"), "{error}");
}

#[test]
fn a_movie_saved_with_a_byte_order_mark_validates() {
    fs::write(file("bom-movie.json"), format!("\u{feff}{}", json!({ "size": "160x90", "scenes": [{ "color": "red", "duration": 1 }] }))).unwrap();
    assert_eq!(ok_json(&["movie", "validate", &file("bom-movie.json")])["valid"], true);
}

#[test]
fn a_downloaded_headless_chrome_is_found_inside_its_folder() {
    let folder = DIR.join("browser-asset");
    fs::create_dir_all(folder.join("chrome-headless-shell-win64")).unwrap();
    fs::create_dir_all(folder.join("chrome-headless-shell")).unwrap(); // a folder with the same name is not the program
    fs::write(folder.join("chrome-headless-shell-win64").join("chrome-headless-shell.exe"), "").unwrap();
    let found = graphics::headless_shell_in(&path_string(&folder)).unwrap();
    assert!(regex::Regex::new(r"chrome-headless-shell-win64[\\/]chrome-headless-shell\.exe$").unwrap().is_match(&found), "{found}");
    assert_eq!(graphics::headless_shell_in(&file("no-such-folder")), None);
}

#[test]
fn probe_reads_streams_and_shows_rotated_phone_video_upright() {
    setup();
    run_ffmpeg(&["-loglevel", "error", "-y", "-display_rotation", "90", "-i", &file("in.mp4"), "-c", "copy", &file("rotated.mp4")]);
    let probed = probe(&file("rotated.mp4")).unwrap();
    let picture = probed.video().unwrap();
    assert_eq!((picture.width, picture.height, picture.rotation, picture.codec_name.as_str()), (240, 320, 90, "h264"));
    assert_eq!(probed.audio().unwrap().codec_name, "aac");
    near(probe(&file("in.mp4")).unwrap().duration(), 3.0, 0.15);
    // The same shape as ffprobe's JSON.
    let shape = serde_json::to_value(&probed).unwrap();
    assert_eq!(shape["streams"][0]["codec_type"], "video");
    assert_eq!(shape["streams"][0]["r_frame_rate"], "30/1");
    assert_eq!(shape["streams"][1]["sample_rate"], "44100");
    assert!(shape["format"]["format_name"].as_str().unwrap().contains("mp4"));
}

#[test]
fn a_file_that_is_not_media_says_so() {
    fs::write(file("notes.txt"), "hello").unwrap();
    let error = probe(&file("notes.txt")).unwrap_err().to_string();
    assert!(error.contains("as a picture, video or sound"), "{error}");
    assert!(probe(&file("missing.mp4")).unwrap_err().to_string().starts_with("File not found"));
}

#[test]
fn a_changed_or_replaced_file_is_probed_again() {
    let path = file("changing.mp4");
    let make = |size: &str, path: &str| run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("color=red:s={size}:d=0.2"), path]);
    let width = || probe(&path).unwrap().video().unwrap().width;
    make("64x32", &path);
    assert_eq!((width(), width()), (64, 64));
    // Another file takes its place, of the same length and with the same time.
    let other = file("changing-other.mp4");
    make("128x64", &other);
    let (mut old, mut new) = (fs::read(&path).unwrap(), fs::read(&other).unwrap());
    let length = old.len().max(new.len()) + 16;
    // Room at the end, in a box players skip.
    for bytes in [&mut old, &mut new] {
        let room = length - bytes.len();
        bytes.extend((room as u32).to_be_bytes());
        bytes.extend(b"free");
        bytes.resize(length, 0);
    }
    let time = std::time::SystemTime::now() - std::time::Duration::from_secs(1000);
    let put = |path: &str, bytes: &[u8]| {
        fs::write(path, bytes).unwrap();
        fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
    };
    put(&path, &old);
    assert_eq!(width(), 64);
    put(&other, &new);
    fs::rename(&other, &path).unwrap();
    assert_eq!(width(), 128, "replaced by another file");
    // Written again in place by joEdit itself.
    ffmpeg(&["-f", "lavfi", "-i", "color=red:s=96x48:d=0.2", &path]).unwrap();
    assert_eq!(width(), 96, "written by joEdit");
    // And by another program, which gives it back its length and time.
    put(&path, &new);
    assert_eq!(width(), 128);
    std::thread::sleep(std::time::Duration::from_millis(200)); // (Linux' clock for files goes in steps, on a busy computer in long ones)
    put(&path, &old);
    assert_eq!(width(), 64, "written in place, with its old time");
}

// ---------- Video hardware: it may fail, but never give fewer or other frames ----------

// Which program wrote a video's H.264: x264 signs its streams, video hardware does not.
fn written_by_x264(path: &str) -> bool {
    fs::read(path).unwrap().windows(4).any(|part| part == b"x264")
}

const TAGGED: &[&str] = &["-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"];

// A video whose picture changes size inside the stream: 25 frames each of these colors and sizes.
fn changing_size(name: &str, codec: &str, parts: &[(&str, &str)]) -> String {
    let raw = if codec == "libx265" { "hevc" } else { "h264" };
    let mut stream = Vec::new();
    for (color, size) in parts {
        let part = file(&format!("{name}-part.{raw}"));
        let source = format!("color={color}:s={size}:r=25:d=1");
        let mut args = vec!["-loglevel", "error", "-y", "-f", "lavfi", "-i", &source, "-c:v", codec, "-bf", "0"];
        if codec == "libx265" {
            args.extend(["-x265-params", "log-level=none:bframes=0"]);
        }
        args.extend(TAGGED);
        args.push(&part);
        run_ffmpeg(&args);
        stream.extend(fs::read(&part).unwrap());
    }
    let (whole, video) = (file(&format!("{name}.{raw}")), file(&format!("{name}.mp4")));
    fs::write(&whole, stream).unwrap();
    run_ffmpeg(&["-loglevel", "error", "-y", "-r", "25", "-i", &whole, "-c", "copy", &video]);
    video
}

// The color in the middle of every frame, as red, green or blue.
fn colors_of(video: &str) -> Vec<char> {
    let frames = read_frames(video, &FrameOptions::default()).unwrap().map(|frame| {
        let frame = frame.unwrap();
        let at = (frame.height / 2 * frame.width + frame.width / 2) as usize * 4;
        let rgb = &frame.pixels[at..at + 3];
        ['r', 'g', 'b'][(0..3).max_by_key(|c| rgb[*c]).unwrap()]
    });
    frames.collect()
}

#[test]
fn a_video_that_changes_size_keeps_every_frame() {
    let expected: Vec<char> = "rgb".chars().flat_map(|c| [c; 25]).collect();
    // x265 makes nothing under 64 pixels.
    for (codec, sizes) in [("libx264", &["8x8", "160x120", "640x480"][..]), ("libx265", &["64x64", "160x120", "640x480"][..])] {
        for size in sizes {
            let name = format!("change-{codec}-{size}");
            let video = changing_size(&name, codec, &[("red", "320x240"), ("lime", size), ("blue", "320x240")]);
            assert_eq!(colors_of(&video), expected, "{name} read");
            let edited = file(&format!("{name}-edited.mp4"));
            ok(&["video", "resize", &video, &edited, "--width", "320", "--height", "240"]);
            assert_eq!(colors_of(&edited), expected, "{name} edited");
            // Over the file itself too: a loss there could not be undone.
            ok(&["video", "resize", &video, &video, "--width", "320", "--height", "240"]);
            assert_eq!(colors_of(&video), expected, "{name} edited in place");
        }
    }
}

// The same with 3 seconds of sound: red small, green big, blue small.
fn changing_size_with_sound(name: &str) -> String {
    let (silent, video) = (changing_size(&format!("{name}-silent"), "libx264", &[("red", "320x180"), ("lime", "640x360"), ("blue", "320x180")]), file(&format!("{name}.mp4")));
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &silent, "-f", "lavfi", "-i", "sine=d=3", "-c:v", "copy", "-c:a", "aac", &video]);
    video
}

#[test]
fn every_edit_keeps_all_frames_of_a_video_that_changes_its_size() {
    let video = changing_size_with_sound("sizes");
    let made = file("sizes-out.mp4");
    let (once, twice) = ("25 red, 25 green, 25 blue", "50 red, 50 green, 50 blue");
    let mut edits = vec![
        (vec!["video", "trim", &video, &made, "--start", "0", "--end", "3"], once),
        (vec!["video", "speed", &video, &made, "--factor", "0.5"], twice),
        (vec!["video", "interpolate", &video, &made, "--fps", "50", "--method", "motion"], twice),
        (vec!["video", "fade", &video, &made, "--in", "0.04"], "1 black, 24 red, 25 green, 25 blue"),
        (vec!["video", "stabilize", &video, &made], once),
        (vec!["video", "pip", &video, &video, &made, "--size", "0.2"], once),
        (vec!["video", "concat", &video, &video, &made], "25 red, 25 green, 25 blue, 25 red, 25 green, 25 blue"),
    ];
    if has_model("objects") {
        edits.push((vec!["video", "reframe", &video, &made, "--aspect", "9:16", "--follow"], once));
    }
    if has_asset("interpolator") {
        edits.push((vec!["video", "interpolate", &video, &made, "--fps", "50", "--method", "ai"], twice));
    }
    let mut wrong = Vec::new();
    for (edit, expected) in edits {
        let run = cli_within(120, &edit);
        let seen = if run.code == 0 { colours(&made) } else { run.stderr };
        if seen != expected {
            wrong.push(format!("{} {}: {seen}", edit[1], edit[edit.len() - 1]));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    // Over the file itself: a loss there could not be undone.
    ok(&["video", "reverse", &video, &video]);
    assert_eq!(colours(&video), "25 blue, 25 green, 25 red");
}

#[test]
fn raw_video_that_changes_its_size_keeps_all_frames() {
    let sizes = [("red", "320x180"), ("lime", "640x360"), ("blue", "320x180")];
    let made = file("raw-sizes-out.mp4");
    let (all, back) = ("25 red, 25 green, 25 blue", "25 blue, 25 green, 25 red");
    for codec in ["libx264", "libx265"] {
        changing_size("raw-sizes", codec, &sizes);
        let raw = file(if codec == "libx265" { "raw-sizes.hevc" } else { "raw-sizes.h264" });
        let edits = [
            (vec!["video", "reverse", &raw, &made], back.to_string()),
            (vec!["video", "trim", &raw, &made, "--start", "0", "--end", "3"], all.to_string()),
            (vec!["video", "concat", &raw, &raw, &made], format!("{all}, {all}")),
            (vec!["video", "interpolate", &raw, &made, "--fps", "50", "--method", "motion"], all.replace("25", "50")),
        ];
        for (edit, expected) in edits {
            let run = cli_within(120, &edit);
            assert_eq!(run.code, 0, "{codec} {}: {}", edit[1], run.stderr);
            assert_eq!(colours(&made), expected, "{codec} {}", edit[1]);
        }
    }
}

#[test]
fn small_turned_clips_are_left_to_x264() {
    // Shown 480 wide and 720 high; and 720 wide, which the media engine takes where there is one.
    for (size, small) in [("720x480", true), ("480x720", false)] {
        let (flat, turned, made) = (file("turn-flat.mp4"), file("turn-small.mp4"), file("turn-made.mp4"));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("testsrc2=s={size}:r=30:d=1"), "-pix_fmt", "yuv420p", &flat]);
        run_ffmpeg(&["-loglevel", "error", "-y", "-display_rotation", "90", "-i", &flat, "-c", "copy", &turned]);
        ok(&["video", "trim", &turned, &made, "--start", "0", "--end", "1"]);
        assert_eq!(written_by_x264(&made), small || !has_media_engine(), "{size}");
    }
}

#[test]
fn joins_of_unlike_files_never_wait_for_ever() {
    // ffmpeg waits for itself when a picture changes its size in a command that joins several files.
    let (sizes, silent) = (changing_size_with_sound("join-sizes"), file("join-sizes-silent.mp4"));
    let (raw, short) = (file("join-raw.h264"), file("join-short.mp4"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=yellow:s=320x180:r=25:d=2", "-pix_fmt", "yuv420p", "-bf", "0", &raw]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=red:s=200x300:r=25:d=0.6", "-f", "lavfi", "-i", "sine=d=0.6:r=22050", "-pix_fmt", "yuv420p", &short]);
    let frames = [(&sizes, 75), (&silent, 75), (&raw, 50), (&short, 15)];
    let joins = [&[&raw, &sizes][..], &[&sizes, &raw], &[&raw, &silent], &[&silent, &raw], &[&short, &sizes], &[&raw, &sizes, &raw, &silent, &short], &[&sizes, &short, &silent, &sizes, &raw]];
    for join in joins {
        let made = file("join-out.mp4");
        let mut args = vec!["video", "concat"];
        args.extend(join.iter().map(|clip| clip.as_str()));
        args.push(&made);
        let run = cli_within(60, &args);
        assert_eq!(run.code, 0, "{join:?}: {}", run.stderr);
        let expected: i32 = join.iter().map(|clip| frames.iter().find(|(name, _)| name == clip).unwrap().1).sum();
        assert_eq!(frame_count(&made) as i32, expected, "{join:?}");
    }
    // Two pictures over each other, and a picture with the sound of another file.
    let made = file("join-over.mp4");
    for args in [vec!["video", "overlay", &raw, &sizes, &made], vec!["video", "pip", &sizes, &raw, &made], vec!["video", "add-audio", &silent, &made, "--audio", &sizes]] {
        let run = cli_within(60, &args);
        assert_eq!(run.code, 0, "{args:?}: {}", run.stderr);
    }
}

#[test]
fn frames_are_the_same_as_the_processor_decodes() {
    let make = |name: &str, more: &[&str]| {
        let path = file(name);
        let mut args = vec!["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=3"];
        args.extend(TAGGED);
        args.extend(more);
        args.push(&path);
        run_ffmpeg(&args);
        path
    };
    let interlaced = ["-vf", "setfield=tff", "-flags", "+ilme+ildct", "-c:v", "libx264"];
    // A stream that starts progressive and turns interlaced: nothing at its start says so.
    let mut stream = fs::read(make("late.h264", &["-c:v", "libx264"])).unwrap();
    stream.extend(fs::read(make("late-2.h264", &interlaced)).unwrap());
    fs::write(file("late.h264"), stream).unwrap();
    run_ffmpeg(&["-loglevel", "error", "-y", "-r", "25", "-i", &file("late.h264"), "-c", "copy", &file("late.mp4")]);
    let videos = [
        file("late.mp4"),
        make("interlaced.mp4", &interlaced),
        make("deep12.mp4", &["-c:v", "libx265", "-x265-params", "log-level=none", "-pix_fmt", "yuv420p12le"]),
        make("deep10.mp4", &["-c:v", "libx265", "-x265-params", "log-level=none", "-pix_fmt", "yuv420p10le"]),
    ];
    let mut other = Vec::new();
    for video in videos {
        let raw = Command::new(FFMPEG.as_str())
            .args(["-loglevel", "error", "-i", &video, "-vf", "scale=640:360:flags=neighbor+accurate_rnd+full_chroma_int,format=rgba", "-f", "rawvideo", "-"])
            .output()
            .unwrap()
            .stdout;
        let read: Vec<u8> = read_frames(&video, &FrameOptions::default()).unwrap().flat_map(|frame| frame.unwrap().pixels).collect();
        assert!(!raw.is_empty());
        if raw != read {
            other.push(video);
        }
    }
    assert!(other.is_empty(), "other frames than the processor's: {other:?}");
}

#[test]
fn tiny_and_huge_videos_are_edited() {
    for size in ["2x2", "8x8", "512x2", "4400x64"] {
        let (video, flipped) = (file(&format!("size-{size}.mp4")), file(&format!("size-{size}-flipped.mp4")));
        let source = format!("color=red:s={size}:r=10:d=1");
        let mut args = vec!["-loglevel", "error", "-y", "-f", "lavfi", "-i", &source, "-c:v", "libx264"];
        args.extend(TAGGED);
        args.push(&video);
        run_ffmpeg(&args);
        ok(&["video", "flip", &video, &flipped, "--direction", "horizontal"]);
        assert_eq!(colors_of(&flipped), vec!['r'; 10], "{size}");
    }
    // Taller than the media engine takes: it is not even asked.
    let (tall, portrait, made, asked) = (file("tall.mp4"), file("portrait.mp4"), file("tall-made.mp4"), file("tall-asked.txt"));
    for (size, video) in [("720x4100", &tall), ("640x3840", &portrait)] {
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("color=red:s={size}:r=10:d=1"), "-pix_fmt", "yuv420p", video]);
    }
    let _ = fs::remove_file(&asked);
    let watched = BadFfmpeg::new("tall-ffmpeg", &[]);
    // (With one side given, the other follows from the video.)
    for args in [
        vec!["video", "flip", &tall, &made, "--direction", "horizontal"],
        vec!["video", "resize", &tall, &made, "--width", "700", "--height", "4200"],
        vec!["video", "resize", &portrait, &made, "--height", "4200"],
        vec!["video", "resize", &portrait, &made, "--width", "700"],
    ] {
        let run = watched.cli_with("", &args, &[("ASKED", &asked)]);
        assert_eq!(run.code, 0, "{args:?}: {}", run.stderr);
    }
    let commands = fs::read_to_string(&asked).unwrap();
    assert!(commands.contains("libx264") && !commands.contains("videotoolbox") && !commands.contains("nvenc"), "{commands}");
    // Frames handed over one by one, wider than the media engine takes (it refuses at the start).
    paint(&file("wide.png"), 4400, 64, |_, _| [255, 0, 0, 255]);
    ok(&["picture", "animate", &file("wide.png"), &file("wide.mp4"), "--duration", "0.5", "--fps", "10", "--width", "4400", "--height", "64"]);
    assert_eq!(colors_of(&file("wide.mp4")), vec!['r'; 5]);
}

// 90 frames, big enough for Apple's media engine (320x240 is x264's). Made once, whichever tests ask for it.
fn big_video() -> String {
    static VIDEO: LazyLock<String> = LazyLock::new(|| test_clip("big.mp4", "640x360", 3));
    VIDEO.clone()
}

// 180 frames, big and long enough for every video hardware, with grain or without.
fn bigger_video() -> String {
    static VIDEO: LazyLock<String> = LazyLock::new(|| test_clip("bigger.mp4", "1280x720", 6));
    VIDEO.clone()
}

fn test_clip(name: &str, size: &str, seconds: u32) -> String {
    let (picture, sound) = (format!("testsrc2=s={size}:r=30:d={seconds}"), format!("sine=d={seconds}"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &picture, "-f", "lavfi", "-i", &sound, "-pix_fmt", "yuv420p", &file(name)]);
    file(name)
}

#[test]
fn when_the_video_hardware_fails_the_processor_does_the_work() {
    // A computer without video hardware (GitHub's) has only one way to go: once, and with the smaller video.
    let hardware = has_media_engine() || has_nvenc("h264");
    let input = big_video();
    let (bigger, bigger_frames) = if hardware { (bigger_video(), 180) } else { (input.clone(), 90) };
    let ways: &[&str] = if hardware { &["", "start hardware", "middle hardware", "silent hardware", "hardware"] } else { &["hardware"] };
    paint(&file("red.png"), 1280, 720, |_, _| [255, 0, 0, 255]);
    let clear = file("clear.webm");
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=1,format=yuva420p,colorchannelmixer=aa=0.5", "-c:v", "libvpx-vp9", "-cpu-used", "8",
        "-pix_fmt", "yuva420p", &clear,
    ]);
    let old = file("old-codec.mp4"); // (its picture is not one that sound edits copy)
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &input, "-c:v", "mpeg4", "-q:v", "3", "-c:a", "copy", &old]);
    let bad = BadFfmpeg::new("bad-hardware", &["onnx-community/dfine_s_coco-ONNX", "opencv"]);
    let shaky = file("shaky.mp4");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "mandelbrot=s=720x440:r=30:end_scale=2.9,crop=640:360:x='40+20*sin(n)':y='40+20*cos(1.7*n)'", "-t", "1", "-pix_fmt", "yuv420p", &shaky]);
    let (apple, asked) = (has_media_engine(), file("asked.txt"));
    let run = |how: &str, args: &[String], more: &[(&str, &str)]| {
        let _ = fs::remove_file(&asked);
        bad.cli_with(how, &args.iter().map(String::as_str).collect::<Vec<_>>(), &[&[("ASKED", asked.as_str())], more].concat())
    };
    let animate = |output: &str| strings!["picture", "animate", file("red.png"), output, "--duration", "4", "--fps", "30", "--width", "1280", "--height", "720"];
    for &how in ways {
        let name = how.replace(' ', "-");
        // long: NVIDIA's encoder takes it too, not only Apple's.
        let check = |what: &str, args: &[String], output: &str, frames: usize, long: bool| {
            let run = run(how, args, &[]);
            assert_eq!(run.code, 0, "{what}, {how}: {}", run.stderr);
            assert_eq!(frame_count(output), frames, "{what}, {how}");
            // Where there is video hardware it was asked first, and its file kept only when it worked.
            let there = apple || long && has_nvenc("h264");
            let commands = fs::read_to_string(&asked).unwrap();
            assert_eq!(commands.contains("h264_videotoolbox") || commands.contains("h264_nvenc"), there, "{what}, {how}: {commands}");
            assert_eq!(written_by_x264(output), !there || !how.is_empty(), "{what}, {how}");
        };
        // One ffmpeg command, also over the file itself; and frames handed over one by one.
        let (edited, animated) = (file(&format!("edited{name}.mp4")), file(&format!("animated{name}.mp4")));
        let flip = |input: &str| strings!["video", "flip", input, edited, "--direction", "horizontal"];
        check("flip of a bigger video", &flip(&bigger), &edited, bigger_frames, true);
        check("flip", &flip(&input), &edited, 90, false);
        check("flip in place", &flip(&edited), &edited, 90, false);
        // See-through VP9 is read by a decoder of its own, which is named before the input like the encoder after it.
        let (from_clear, under) = (file(&format!("from-clear{name}.mp4")), file(&format!("under{name}.mp4")));
        check("flip of see-through VP9", &strings!["video", "flip", clear, from_clear, "--direction", "horizontal"], &from_clear, 25, false);
        fs::copy(&input, &under).unwrap();
        check("overlay of see-through VP9 in place", &strings!["video", "overlay", under, clear, under, "--width", "0.3"], &under, 90, false);
        // A sound edit that has to write the picture too: with FFmpeg alone, and with its sound made by joEdit.
        for (n, factor) in ["0.5", "2"].iter().enumerate() {
            let louder = file(&format!("volume{n}{name}.mp4"));
            check("sound volume", &strings!["sound", "volume", old, louder, "--factor", factor], &louder, 90, false);
        }
        check("animate", &animate(&animated), &animated, 120, true);
        if has_gpu() {
            let blurred = file(&format!("blurred{name}.mp4"));
            check("fx apply", &strings!["fx", "apply", bigger, blurred, "--effect", "blur"], &blurred, bigger_frames, true);
            check("stabilize", &strings!["video", "stabilize", shaky, blurred], &blurred, 30, false);
            if has_model("objects") {
                check("reframe --follow", &strings!["video", "reframe", input, blurred, "--aspect", "16:9", "--follow"], &blurred, 90, false);
            }
        }
        let piped = file(&format!("piped{name}.mp4"));
        check("reverse", &strings!["video", "reverse", input, piped], &piped, 90, false);
        fs::copy(&input, &under).unwrap();
        check("reverse in place", &strings!["video", "reverse", under, under], &under, 90, false);
        if has_model("faces") {
            check("blur-faces", &strings!["video", "blur-faces", input, piped], &piped, 90, false);
        }
        // In the background too.
        let later = file(&format!("background{name}.mp4"));
        let started = run(how, &[animate(&later), strings!["--background"]].concat(), &[]);
        let id = serde_json::from_str::<serde_json::Value>(&started.stdout).unwrap()["job"].as_str().unwrap().to_string();
        let done = run(how, &strings!["jobs", "wait", id], &[]);
        assert_eq!(done.code, 0, "background, {how}: {}", done.stderr);
        assert_eq!(frame_count(&later), 120, "background, {how}");
    }
    // Left to the processor, the hardware is never asked.
    let output = file("processor.mp4");
    let run = run("", &animate(&output), &[("JOEDIT_VIDEO_CPU", "1")]);
    assert_eq!(run.code, 0, "{}", run.stderr);
    let commands = fs::read_to_string(&asked).unwrap();
    assert!(written_by_x264(&output) && !commands.contains("videotoolbox") && !commands.contains("nvenc"), "{commands}");
}

#[test]
fn hardware_that_stops_asking_for_frames_loses_none() {
    // Video without a sound, with one that ends before the picture, and with one that ends after it.
    let bad = BadFfmpeg::new("quiet-hardware", &[]);
    let output = file("asked-for.mp4");
    // A live recording does not say how long it is, so nobody could know. The processor does it, unless the packets were counted.
    let live = file("live.mkv");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=720x400:r=25:d=2.4", "-f", "lavfi", "-i", "sine=d=2.4", "-c:v", "mpeg4", "-c:a", "aac", "-f", "matroska", "-live", "1", &live]);
    for args in [["sound", "volume", &live, &output, "--factor", "0.5"], ["sound", "volume", &live, &output, "--factor", "1.2"], ["video", "flip", &live, &output, "--direction", "horizontal"], ["video", "speed", &live, &output, "--factor", "1"]] {
        let run = bad.cli("quiet hardware", &args);
        assert!(run.code == 0 && frame_count(&output) == 60, "{args:?}: {} frames, {}", frame_count(&output), run.stderr);
    }
    ok(&["sound", "volume", &live, &output, "--factor", "0.5"]);
    assert!(written_by_x264(&output));
    for (sound, seconds) in [("none", 0.0), ("short", 0.16), ("long", 4.0)] {
        // (Its codec is not one that sound edits copy, and .mkv does not say how long the picture is.)
        let (clip, wide) = (file(&format!("sound-{sound}.mov")), file(&format!("sound-{sound}.mkv")));
        let tone = format!("sine=d={seconds}");
        for (file, codec) in [(&clip, "mpeg4"), (&wide, "libx264")] {
            let mut args = vec!["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=720x400:r=25:d=2.4"];
            if seconds > 0.0 {
                args.extend(["-f", "lavfi", "-i", &tone]);
            }
            args.extend(["-c:v", codec, "-pix_fmt", "yuv420p", "-c:a", "aac", file]);
            run_ffmpeg(&args);
        }
        let mut commands: Vec<(Vec<&str>, usize)> = vec![
            (vec!["video", "flip", &wide, &output, "--direction", "horizontal"], 60),
            (vec!["video", "flip", &clip, &output, "--direction", "horizontal"], 60),
            (vec!["video", "trim", &clip, &output, "--start", "0.4", "--end", "2"], 40),
            (vec!["video", "speed", &wide, &output, "--factor", "0.5"], 120),
            // (Where the sound goes on after the picture, its last frame stays for as long.)
            (vec!["video", "reverse", &clip, &output], if sound == "long" { 100 } else { 60 }),
            (vec!["video", "overlay", &clip, &wide, &output, "--width", "0.3"], 60),
        ];
        if seconds > 0.0 {
            commands.push((vec!["sound", "volume", &clip, &output, "--factor", "1.2"], 60));
            commands.push((vec!["sound", "volume", &clip, &output, "--factor", "0.5"], 60));
            commands.push((vec!["sound", "eq", &clip, &output, "--bass", "2"], 60));
        }
        if sound != "long" {
            commands.push((vec!["video", "concat", &clip, &wide, &output], 120));
        }
        for (args, frames) in commands {
            let _ = fs::remove_file(&output);
            let run = bad.cli("quiet hardware", &args);
            assert_eq!(run.code, 0, "{args:?}: {}", run.stderr);
            assert_eq!(frame_count(&output), frames, "{args:?}");
            // And hardware that works is believed, whatever the sound is.
            ok(&args);
            assert_eq!(written_by_x264(&output), !has_media_engine(), "{args:?}");
        }
    }
}

#[test]
fn a_file_with_fewer_frames_than_were_written_is_an_error() {
    // An encoder on the processor that ends early and says all is well: nothing takes the old file's place.
    let bad = BadFfmpeg::new("bad-processor", &[]);
    paint(&file("still.png"), 320, 240, |_, _| [255, 0, 0, 255]);
    for ending in ["mp4", "webm", "gif"] {
        let output = file(&format!("kept.{ending}"));
        fs::write(&output, "the old file").unwrap();
        let args = ["picture", "animate", &file("still.png"), &output, "--duration", "2", "--fps", "10", "--width", "320", "--height", "240"];
        let run = bad.cli_with("silent encoder", &args, &[("JOEDIT_VIDEO_CPU", "1")]);
        assert_eq!(run.code, 1, "{ending}: {}", run.stdout);
        assert_eq!(fs::read(&output).unwrap(), b"the old file", "{ending}");
    }
}

#[test]
fn many_edits_at_once_all_come_out_whole() {
    let input = &big_video();
    let whole = std::thread::scope(|scope| {
        let runs: Vec<_> = (0..16)
            .map(|n| {
                scope.spawn(move || {
                    let output = file(&format!("at-once-{n}.mp4"));
                    ok(&["video", "flip", input, &output, "--direction", "horizontal"]);
                    frame_count(&output)
                })
            })
            .collect();
        runs.into_iter().map(|run| run.join().unwrap()).collect::<Vec<_>>()
    });
    assert_eq!(whole, vec![90; 16]);
}

#[test]
fn finished_videos_look_the_same_whichever_encoder_writes_them() {
    let input = &big_video();
    ok(&["video", "resize", input, &file("engine.mp4"), "--width", "640", "--height", "480"]);
    let run = cli_in(&lib(), &DIR, &["video", "resize", input, &file("processor-640.mp4"), "--width", "640", "--height", "480"], &[("JOEDIT_VIDEO_CPU", "1")]);
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert_eq!(written_by_x264(&file("engine.mp4")), !has_media_engine());
    let frames = |path: &str| read_frames(path, &FrameOptions::default()).unwrap().map(|frame| frame.unwrap().pixels).collect::<Vec<_>>();
    let (engine, processor) = (frames(&file("engine.mp4")), frames(&file("processor-640.mp4")));
    assert_eq!((engine.len(), processor.len()), (90, 90));
    for (a, b) in engine.iter().zip(&processor) {
        let off: u64 = a.iter().zip(b).map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
        assert!(off / (a.len() as u64) < 4, "the pictures differ by {} on average", off / a.len() as u64);
    }
    assert_eq!(stream_facts(&file("engine.mp4")), stream_facts(&file("processor-640.mp4")));
}

#[test]
fn every_kind_of_picture_goes_to_the_encoder_that_is_best_for_it() {
    let mut out = write_video(&file("drawn.mp4"), &VideoOptions { width: 640, height: 360, fps: 10.0, seconds: 1.0, drawn: true, ..Default::default() }).unwrap();
    out.write(&vec![128; 640 * 360 * 4]).unwrap();
    out.finish().unwrap();
    assert!(written_by_x264(&file("drawn.mp4")));
    if !has_gpu() {
        return skip("no graphics chip");
    }
    let (short, long) = (big_video(), bigger_video());
    let (apple, nvidia) = (has_media_engine(), has_nvenc("h264"));
    let kinds = [
        // Apple's media engine takes all but strong grain and short videos with grain, NVIDIA's encoder all but short videos without grain.
        (&long, ["fx", "apply", "--effect", "bloom"], apple || nvidia),
        (&short, ["fx", "apply", "--effect", "bloom"], apple),
        (&long, ["fx", "apply", "--effect", "bloom,grain"], nvidia),
        (&short, ["fx", "apply", "--effect", "grain"], nvidia),
        (&short, ["fx", "apply", "--effect", "film"], nvidia),
        (&long, ["fx", "apply", "--effect", "film"], apple || nvidia),
        (&long, ["video", "effects", "--grain", "0.8"], nvidia),
        (&short, ["video", "effects", "--grain", "0.4"], nvidia),
        (&long, ["video", "effects", "--grain", "0.4"], apple || nvidia),
        (&long, ["video", "effects", "--vignette", "0.3"], apple || nvidia),
    ];
    // Without video hardware every one goes to x264: the short bloom and grain are enough to see it.
    let kinds = kinds.into_iter().enumerate().filter(|(n, _)| apple || nvidia || [1, 3].contains(n)).map(|(_, kind)| kind);
    for (input, args, hardware) in kinds {
        let output = file("grainy.mp4");
        ok(&[args[0], args[1], input, &output, args[2], args[3]]);
        assert_eq!(written_by_x264(&output), !hardware, "{args:?} on {input}");
    }
    // As long as the part of it that is written, not as the video it comes from.
    let part = file("part.mp4");
    ok(&["video", "trim", &long, &part, "--start", "1", "--end", "2"]);
    assert_eq!(written_by_x264(&part), !apple);
}

#[test]
fn colors_a_video_does_not_explain_are_read_like_players_read_them() {
    // The same color, stored as players take it (HD: BT.709, smaller: BT.601), in files that do not say so.
    let color = [32, 192, 64];
    for (size, matrix) in [("1280x720", "bt709"), ("720x1280", "bt709"), ("640x360", "bt601"), ("720x576", "bt601")] {
        let video = file(&format!("untagged-{size}.mp4"));
        let source = format!("color=0x20C040:s={size}:r=10:d=1");
        let filters = format!("scale=out_color_matrix={matrix}:out_range=tv,format=yuv420p,setparams=colorspace=unknown:color_primaries=unknown:color_trc=unknown");
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &source, "-vf", &filters, "-c:v", "libx264", "-crf", "5", &video]);
        assert_eq!(probe(&video).unwrap().video().unwrap().color_space, None, "{size}");
        let near_color = |what: &str, got: &[u8]| {
            assert!(got.iter().zip(color).all(|(got, c)| (i32::from(*got) - c).abs() <= 4), "{size} {what}: {got:?}, not {color:?}");
        };
        let frame = |path: &str| grab_frame(path, 0.5, None).unwrap().unwrap().pixels[..3].to_vec();
        near_color("read_frames", &frame(&video));
        let made = |name: &str| file(&format!("untagged-{size}-{name}"));
        ok(&["video", "frame", &video, &made("still.png"), "--time", "0.5"]);
        near_color("video frame", &rgba(&made("still.png"), Some("1x1+20+20"))[..3]);
        ok(&["video", "frame", &video, &made("still.jpg"), "--time", "0.5"]);
        near_color("video frame .jpg", &image::open(made("still.jpg")).unwrap().to_rgb8().get_pixel(20, 20).0);
        ok(&["video", "gif", &video, &made("moving.gif"), "--width", "320"]);
        near_color("video gif", &frame(&made("moving.gif")));
        ok(&["video", "flip", &video, &made("flip.mp4"), "--direction", "horizontal"]);
        near_color("video flip", &frame(&made("flip.mp4")));
        ok(&["video", "reverse", &video, &made("reverse.mp4")]);
        near_color("video reverse", &frame(&made("reverse.mp4")));
        // Long enough to be made in parts, which start ffmpeg themselves.
        let long = made("long.mp4");
        run_ffmpeg(&["-loglevel", "error", "-y", "-stream_loop", "5", "-i", &video, "-c", "copy", &long]);
        ok(&["video", "interpolate", &long, &made("smooth.mp4"), "--fps", "20", "--method", "motion"]);
        near_color("video interpolate", &frame(&made("smooth.mp4")));
        // Through a filter graph.
        ok(&["video", "pip", &video, &video, &made("pip.mp4")]);
        near_color("video pip", &frame(&made("pip.mp4")));
        if has_gpu() {
            // The file brings the sound too, and its colors are not those of the frames that come through the pipe.
            let loud = made("loud.mp4");
            run_ffmpeg(&["-loglevel", "error", "-y", "-i", &video, "-f", "lavfi", "-i", "sine=d=1", "-c:v", "copy", &loud]);
            for source in [&video, &loud] {
                ok(&["fx", "apply", source, &made("fx.mp4"), "--effect", "sharpen"]);
                near_color(&format!("fx apply {source}"), &frame(&made("fx.mp4")));
                assert_eq!(probe(&made("fx.mp4")).unwrap().audio().is_some(), source == &loud, "{size}");
            }
            fs::write(made("film.json"), json!({ "size": size, "fps": 10, "scenes": [{ "video": video, "duration": 1 }] }).to_string()).unwrap();
            ok(&["movie", "render", &made("film.json"), &made("film.mp4")]);
            near_color("movie render", &frame(&made("film.mp4")));
        }
    }
}

#[test]
fn a_missing_output_path_is_said_to_be_missing() {
    setup();
    for args in [vec!["video", "flip", "--direction", "horizontal"], vec!["look", "sheet"], vec!["video", "convert"]] {
        let input = file("in.mp4");
        let mut all = vec![args[0], args[1], &input];
        all.extend(&args[2..]);
        let run = cli(&all);
        assert!(run.code == 1 && run.stderr.contains("Missing output path") && !run.stderr.contains("not found"), "{args:?}: {}", run.stderr);
    }
    let run = cli(&["video", "overlay", &file("in.mp4")]);
    assert!(run.stderr.contains("Missing files: this command takes <input> <picture|video> <output>"), "{}", run.stderr);
}

#[test]
fn frames_go_out_of_and_back_into_a_video() {
    let mut out = write_video(&file("frames.mp4"), &VideoOptions { width: 64, height: 32, fps: 10.0, seconds: 1.0, ..Default::default() }).unwrap();
    for i in 0..10 {
        out.write(&vec![if i < 5 { 0 } else { 255 }; 64 * 32 * 4]).unwrap();
    }
    out.finish().unwrap();
    near(video::info(&file("frames.mp4")).unwrap().duration, 1.0, 0.15);
    let mut firsts = Vec::new();
    for frame in read_frames(&file("frames.mp4"), &FrameOptions { width: Some(32), ..Default::default() }).unwrap() {
        let frame = frame.unwrap();
        assert_eq!(frame.pixels.len(), 32 * 16 * 4);
        firsts.push(frame.pixels[0]);
    }
    assert_eq!(firsts.len(), 10);
    assert!(firsts[0] < 30 && firsts[9] > 225, "first {}, last {}", firsts[0], firsts[9]);
    // One frame on its own, and stopping early stops ffmpeg.
    let still = grab_frame(&file("frames.mp4"), 0.75, None).unwrap().unwrap();
    assert!(still.pixels[0] > 225 && (still.time - 0.75).abs() < 1e-9);
    let mut reader = read_frames(&file("frames.mp4"), &FrameOptions::default()).unwrap();
    assert!(reader.next().is_some());
    drop(reader);
}

#[test]
fn frames_of_no_pixels_are_refused_instead_of_read_forever() {
    // 512x2 read 64 wide is 0 pixels high: such a frame never uses up ffmpeg's output.
    let mut out = write_video(&file("flat.mp4"), &VideoOptions { width: 512, height: 2, fps: 10.0, seconds: 1.0, ..Default::default() }).unwrap();
    out.write(&vec![128; 512 * 2 * 4]).unwrap();
    out.finish().unwrap();
    let error = read_frames(&file("flat.mp4"), &FrameOptions { width: Some(64), ..Default::default() }).err().expect("refused");
    assert!(error.to_string().contains("64x0"), "{error}");
}

#[test]
fn programs_are_found_on_the_path_like_the_shell_finds_them() {
    // has_program reads this process's PATH, so the checks run in a copy of this test with its own PATH.
    if std::env::var_os("JOEDIT_TEST_PATH").is_some() {
        assert!(has_program("tool"), "a runnable program (on Windows a .cmd, through PATHEXT)");
        assert!(!has_program("plain"), "a file that may not be run");
        assert!(!has_program("folder"), "a folder");
        // Unix: run bits for others but not for this user (root may run it all the same).
        assert!(cfg!(windows) || std::env::var("USER").is_ok_and(|u| u == "root") || !has_program("theirs"), "a program only others may run");
        return;
    }
    let bin = DIR.join("path-bin");
    fs::create_dir_all(bin.join("folder")).unwrap();
    #[cfg(windows)]
    for (name, text) in [("tool.cmd", "@echo off"), ("plain", "")] {
        fs::write(bin.join(name), text).unwrap();
    }
    #[cfg(unix)]
    for (name, mode) in [("tool", 0o755), ("plain", 0o644), ("theirs", 0o655)] {
        use std::os::unix::fs::PermissionsExt;
        fs::write(bin.join(name), "#!/bin/sh\n").unwrap();
        fs::set_permissions(bin.join(name), fs::Permissions::from_mode(mode)).unwrap();
    }
    let name = "programs_are_found_on_the_path_like_the_shell_finds_them";
    let run = Command::new(std::env::current_exe().unwrap()).args(["--exact", name]).env("PATH", &bin).env("JOEDIT_TEST_PATH", "1").output().unwrap();
    let said = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success() && said.contains("1 passed"), "{said}{}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn the_gpu_plug_in_keeps_its_licences_beside_it() {
    let folder = LIBS.join("onnxruntime");
    if !folder.join("VERSION-GPU").exists() {
        return skip("no GPU plug-in for ONNX Runtime on this system");
    }
    let text = |name: &str| fs::read_to_string(folder.join(name)).unwrap_or_default();
    assert!(text("LICENSE-GPU").contains("MIT License"));
    assert!(text("ThirdPartyNotices-GPU.txt").contains("Dawn"));
}

#[test]
fn an_ffmpeg_that_stops_early_but_exits_well_is_never_taken_for_a_success() {
    let bad = BadFfmpeg::new("bad-ffmpeg", &["opencv"]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=2", "-pix_fmt", "yuv420p", &file("whole.mp4")]);
    image::RgbaImage::from_pixel(640, 360, image::Rgba([90, 120, 200, 255])).save(file("still-in.png")).unwrap();
    std::fs::write(file("whole.json"), serde_json::json!({ "size": "640x360", "fps": 24, "scenes": [{ "video": "whole.mp4" }] }).to_string()).unwrap();
    let (video, still, movie) = (file("whole.mp4"), file("still-in.png"), file("whole.json"));
    let mut commands = vec![
        (vec!["picture", "animate", &still, "OUTPUT", "--duration", "2", "--fps", "30"], 60),
        (vec!["fx", "apply", &video, "OUTPUT", "--effect", "grain"], 48),
        (vec!["movie", "render", &movie, "OUTPUT"], 48),
    ];
    if has_model("faces") {
        commands.push((vec!["video", "blur-faces", &video, "OUTPUT"], 48));
    }
    for (command, frames) in commands {
        let output = |what: &str| file(&format!("stopped-{}-{what}.mp4", command[1]));
        let run = |what: &str| {
            let made = output(what);
            let args: Vec<&str> = command.iter().map(|arg| if *arg == "OUTPUT" { made.as_str() } else { arg }).collect();
            bad.cli(what, &args)
        };
        for what in ["encoder", "decoder"] {
            if what == "decoder" && command[0] == "picture" {
                continue;
            }
            let failed = run(what);
            assert_eq!(failed.code, 1, "{command:?} with a bad {what}: {}", failed.stdout);
            assert!(failed.stderr.contains("Something went wrong"), "{command:?} with a bad {what}: {}", failed.stderr);
            assert!(!std::path::Path::new(&output(what)).exists(), "{command:?} with a bad {what} left a video");
        }
        // The video hardware (where there is some): the whole command again with x264. And nothing bad was kept for a film.
        for what in ["hardware", ""] {
            let made = run(what);
            assert_eq!(made.code, 0, "{command:?}, {what}: {}", made.stderr);
            assert_eq!(frame_count(&output(what)), frames, "{command:?}, {what}");
        }
    }
    // Slow filters in parts: one run makes the video when a part has too few frames, or cannot be made. (12 seconds, so that
    // there are parts on every computer.)
    let (twelve, smooth, asked) = (file("twelve.mp4"), file("twelve-smooth.mp4"), file("twelve-asked.txt"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=25:duration=12", "-pix_fmt", "yuv420p", &twelve]);
    for what in ["parts", "silent parts", "start parts", "middle parts"] {
        for (command, frames) in [(vec!["video", "interpolate", &twelve, &smooth, "--fps", "50", "--method", "motion"], 600), (vec!["video", "stabilize", &twelve, &smooth], 300)] {
            let _ = fs::remove_file(&asked);
            let made = bad.cli_with(what, &command, &[("ASKED", &asked), ("WGPU_BACKEND", "webgpu")]); // (no graphics chip)
            assert_eq!((made.code, frame_count(&smooth)), (0, frames), "{what}, {command:?}: {}", made.stderr);
            let parts = fs::read_to_string(&asked).unwrap().lines().filter(|line| line.ends_with(".h264")).count();
            assert!(parts >= 2, "{what}, {command:?}: only {parts} parts were tried");
        }
    }
    // Commands that are one ffmpeg command: long enough for NVIDIA's encoder.
    let (long, small) = (file("long.mp4"), file("long-small.mp4"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=25:duration=6", "-preset", "ultrafast", "-pix_fmt", "yuv420p", &long]);
    let made = bad.cli("hardware", &["video", "resize", &long, &small, "--width", "640"]);
    assert_eq!((made.code, frame_count(&small)), (0, 150), "{}", made.stderr);
}

// The first part of a file (0..1) as a file of its own: a download that stopped.
fn cut_file(from: &str, part: f64, to: &str) {
    let bytes = fs::read(from).unwrap();
    fs::write(to, &bytes[..(bytes.len() as f64 * part) as usize]).unwrap();
}

#[test]
fn frames_missing_at_the_end_of_footage_are_an_error() {
    let (whole, video, cut) = (file("ends.mp4"), file("ends.mkv"), file("ends-cut.mkv"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=3", "-pix_fmt", "yuv420p", &whole]);
    // Matroska says how long the file is, not how long its picture is.
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &whole, "-c", "copy", &video]);
    cut_file(&video, 0.52, &cut);
    let commands = |input: &str| {
        let mut commands = vec![["fx", "apply", input, "--effect", "grain"].map(str::to_string)];
        if has_model("faces") {
            commands.push(["video", "blur-faces", input, "--every", "1"].map(str::to_string));
        }
        commands
    };
    let made = file("ends-made.mp4");
    let args = |command: &[String; 5]| [command[0].clone(), command[1].clone(), command[2].clone(), made.clone(), command[3].clone(), command[4].clone()];
    let bad = BadFfmpeg::new("bad-ffmpeg-ends", &["opencv"]);
    for command in commands(&cut) {
        let run = cli(&args(&command).each_ref().map(String::as_str));
        assert!(run.code == 1 && run.stderr.contains("cut off after 1."), "{command:?}: {} {}", run.stdout, run.stderr);
    }
    // A decoder that ends early without a word, on a healthy file.
    for command in commands(&whole) {
        let run = bad.cli("silent decoder", &args(&command).each_ref().map(String::as_str));
        assert!(run.code == 1 && run.stderr.contains("it read 0.5 of 3 seconds"), "{command:?}: {} {}", run.stdout, run.stderr);
    }
    // Fine: only the last frame is missing, or the sound goes on after the picture.
    let (nearly, sound) = (file("ends-nearly.mkv"), file("ends-sound.mkv"));
    cut_file(&video, 0.99, &nearly);
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &whole, "-f", "lavfi", "-i", "sine=d=6", "-c:v", "copy", &sound]);
    for (input, least) in [(nearly, 69), (sound, 72)] {
        for command in commands(&input) {
            ok(&args(&command).each_ref().map(String::as_str));
            assert!(frame_count(&made) >= least, "{command:?}: {}", frame_count(&made));
        }
    }
}

#[test]
fn nvidias_encoder_is_as_sharp_as_the_processors() {
    // How like the original a source looks after encoding (SSIM).
    let sharpness = |source: &str, encoder: &[String]| {
        let source = &format!("{source},scale=out_color_matrix=bt709:out_range=tv,format=yuv420p");
        let output = file("sharpness.mp4");
        let settings: Vec<&str> = encoder.iter().map(String::as_str).collect();
        run_ffmpeg(&[&["-loglevel", "error", "-y", "-f", "lavfi", "-i", source, "-colorspace", "bt709"][..], &settings, &[&output]].concat());
        let compare = "[0]format=yuv420p[a];[1]format=yuv420p[b];[a][b]ssim";
        let said = std::process::Command::new(FFMPEG.as_str()).args(["-hide_banner", "-i", &output, "-f", "lavfi", "-i", source, "-lavfi", compare, "-f", "null", "-"]).output().unwrap().stderr;
        let said = String::from_utf8_lossy(&said).into_owned();
        said.split("All:").nth(1).and_then(|rest| rest.split_whitespace().next()).and_then(|number| number.parse::<f64>().ok()).unwrap_or_else(|| panic!("{said}"))
    };
    let args = |text: &str| text.split(' ').map(str::to_string).collect::<Vec<_>>();
    let processor = [("h264", 17.0, args(&format!("-c:v libx264 -preset {FINAL_PRESET} -crf {FINAL_CRF}"))), ("hevc", 22.0, args("-c:v libx265 -preset fast -crf 22 -x265-params log-level=error:open-gop=0"))];
    for (codec, quality, processor) in processor {
        if !has_nvenc(codec) {
            continue;
        }
        for source in ["gradients=s=1280x720:r=24:d=1:seed=4:speed=0.01:c0=0x0B1026:c1=0x3A2B57:c2=0xC08050:n=3", "testsrc2=s=1280x720:r=24:d=1", "testsrc2=s=1280x720:r=24:d=1,noise=alls=12:allf=t:all_seed=1"] {
            let (card, processor) = (sharpness(source, &nvenc(codec, quality)), sharpness(source, &processor));
            println!("{codec} {source}: {card} {processor}");
            assert!(card >= processor, "{codec}, {source}: {card} on the card, {processor} on the processor");
        }
    }
}

#[test]
fn a_damaged_video_is_told_about_and_never_replaced() {
    let (whole, cut, made) = (file("replace.mp4"), file("replace-cut.mp4"), file("replace-made.mp4"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=5", "-pix_fmt", "yuv420p", "-movflags", "+faststart", &whole]);
    cut_file(&whole, 0.55, &cut);
    let before = fs::read(&cut).unwrap();
    for command in [["video", "resize", &cut, &cut, "--width", "320"], ["video", "speed", &cut, &cut, "--factor", "2"]] {
        let run = cli(&command);
        assert!(run.code == 1 && run.stderr.contains("not replaced"), "{command:?}: {} {}", run.stdout, run.stderr);
        assert!(fs::read(&cut).unwrap() == before, "{command:?} changed the file");
    }
    let result = ok_json(&["video", "resize", &cut, &made, "--width", "320"]);
    assert!(result["warnings"][0].as_str().unwrap_or_default().contains("is damaged"), "{result}");
    // Damaged sound counts too.
    let (sound, noise) = (file("replace-sound.mp4"), file("replace-noise.mp4"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &whole, "-f", "lavfi", "-i", "sine=d=5", "-c:v", "copy", &sound]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &sound, "-c", "copy", "-bsf:a", "noise=amount=if(mod(n\\,40)\\,-1\\,3)", &noise]);
    let before = fs::read(&noise).unwrap();
    let run = cli(&["video", "speed", &noise, &noise, "--factor", "2"]);
    assert!(run.code == 1 && run.stderr.contains("not replaced") && fs::read(&noise).unwrap() == before, "{} {}", run.stdout, run.stderr);
    // A healthy file is replaced, without a warning.
    let result = ok_json(&["video", "resize", &whole, &whole, "--width", "320"]);
    assert_eq!((frame_count(&whole), &result["warnings"]), (120, &serde_json::Value::Null));
}

#[test]
fn added_sound_may_end_before_the_picture_of_its_own_file() {
    // 3 seconds of picture and 1 of sound: the result is as long as the sound.
    let (whole, short, made) = (file("add.mp4"), file("add-short.mp4"), file("add-made.mp4"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=5", "-pix_fmt", "yuv420p", &whole]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=3", "-f", "lavfi", "-i", "sine=d=1", "-pix_fmt", "yuv420p", &short]);
    let result = ok_json(&["video", "add-audio", &whole, &made, "--audio", &short]);
    assert_eq!(result["warnings"], serde_json::Value::Null);
    near(result["made"]["duration"].as_f64().unwrap(), 1.0, 0.1);
}

#[test]
fn a_second_longer_video_track_does_not_matter() {
    for kind in ["mp4", "mkv"] {
        let (two, made) = (file(&format!("tracks.{kind}")), file("tracks-made.mp4"));
        run_ffmpeg(&[
            "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=3", "-f", "lavfi", "-i", "color=red:size=320x180:rate=24:duration=6", "-map", "0", "-map", "1", "-pix_fmt", "yuv420p", &two,
        ]);
        let mut commands = vec![vec!["fx", "apply", &two, &made, "--effect", "grain"], vec!["video", "resize", &two, &made, "--width", "320"], vec!["video", "trim", &two, &made, "--start", "0", "--end", "5"]];
        if has_model("faces") {
            commands.push(vec!["video", "blur-faces", &two, &made, "--every", "1"]);
        }
        for command in commands {
            let result = ok_json(&command);
            assert_eq!((frame_count(&made), &result["warnings"]), (72, &serde_json::Value::Null), "{command:?}");
        }
    }
}

#[test]
fn a_film_whose_later_part_cannot_be_read_fails() {
    // The second scene's first frames belong to the crossing in the part before it, so its own part begins later in it.
    let bad = BadFfmpeg::new("bad-ffmpeg-parts", &[]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=4", "-pix_fmt", "yuv420p", &file("four.mp4")]);
    let film = serde_json::json!({ "size": "320x180", "fps": 24, "scenes": [{ "color": "navy", "duration": 2 }, { "video": "four.mp4", "transition": { "type": "fade", "duration": 0.4 } }] });
    std::fs::write(file("four.json"), film.to_string()).unwrap();
    let run = bad.cli("decoder", &["movie", "render", &file("four.json"), &file("four-made.mp4")]);
    assert!(run.code == 1 && run.stderr.contains("Something went wrong"), "{} {}", run.stdout, run.stderr);
    let run = bad.cli("", &["movie", "render", &file("four.json"), &file("four-made.mp4")]);
    assert_eq!(run.code, 0, "{}", run.stderr);
}

#[test]
fn videos_too_small_for_a_graphics_cards_encoder_are_made_too() {
    // NVIDIA's encoder starts at 145x49 pixels: smaller videos are x264's, from ffmpeg commands and from frames.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=10:duration=0.5", &file("before-small.mp4")]);
    ok(&["video", "resize", &file("before-small.mp4"), &file("small.mp4"), "--width", "64"]);
    assert_eq!(probe(&file("small.mp4")).unwrap().video().unwrap().width, 64);
    let mut writer = write_video(&file("tiny.mp4"), &VideoOptions { width: 64, height: 36, fps: 10.0, seconds: 1.0, ..Default::default() }).unwrap();
    for _ in 0..3 {
        writer.write(&[200; 64 * 36 * 4]).unwrap();
    }
    writer.finish().unwrap();
    assert_eq!(probe(&file("tiny.mp4")).unwrap().video().unwrap().height, 36);
}

#[test]
fn colours_survive_frame_passes_tagged_bt709_so_players_show_them_the_same() {
    // Six bars of strong colours, 64 pixels wide, written as a video and passed through frames once more.
    let colours: [[u8; 3]; 6] = [[230, 40, 40], [40, 200, 60], [40, 60, 220], [240, 220, 50], [200, 60, 200], [128, 128, 128]];
    let (width, height) = (384usize, 64usize);
    let mut bars = vec![255u8; width * height * 4];
    for i in 0..width * height {
        bars[i * 4..i * 4 + 3].copy_from_slice(&colours[(i % width) / 64]);
    }
    let size = VideoOptions { width: width as u32, height: height as u32, fps: 10.0, seconds: 1.0, ..Default::default() };
    let mut first = write_video(&file("bars-1.mp4"), &size).unwrap();
    for _ in 0..5 {
        first.write(&bars).unwrap();
    }
    first.finish().unwrap();
    let mut second = write_video(&file("bars-2.mp4"), &size).unwrap();
    for frame in read_frames(&file("bars-1.mp4"), &FrameOptions::default()).unwrap() {
        second.write(&frame.unwrap().pixels).unwrap();
    }
    second.finish().unwrap();
    // ffmpeg describes the stream as e.g. "yuv420p(tv, bt709, progressive)": tv range, all three colour tags bt709.
    let described = String::from_utf8_lossy(&Command::new(FFMPEG.as_str()).args(["-hide_banner", "-i", &file("bars-2.mp4")]).output().unwrap().stderr).into_owned();
    assert!(regex::Regex::new(r"yuv420p\(tv, bt709[,)]").unwrap().is_match(&described), "{described}");
    // The middle of each bar comes back within 3 of 255 on every channel.
    let frame = read_frames(&file("bars-2.mp4"), &FrameOptions { count: Some(1), ..Default::default() }).unwrap().next().unwrap().unwrap();
    for (k, colour) in colours.iter().enumerate() {
        let at = (32 * width + k * 64 + 32) * 4;
        let got = &frame.pixels[at..at + 3];
        assert!(got.iter().zip(colour).all(|(v, c)| (i32::from(*v) - i32::from(*c)).abs() <= 3), "bar {k}: {colour:?} came back as {got:?}");
    }
}

// ---------- The shared helpers ----------

#[test]
fn arguments_are_read_like_before() {
    let args = parse_args(&strings!["a.png", "--width", "100", "--mask", "--x=-5", "b.png", "--last"]);
    assert_eq!(args.positional, ["a.png", "b.png"]);
    assert_eq!(args.flag("width"), Some("100"));
    assert!(args.is_true("mask") && args.is_true("last"));
    assert_eq!(number_flag(&args, "x").unwrap(), -5.0);
    assert_eq!(optional_number_flag(&args, "height", 7.0).unwrap(), 7.0);
    assert!(number_flag(&args, "mask").unwrap_err().to_string().contains("must be a number"));
    assert!(string_flag(&args, "mask").unwrap_err().to_string().contains("Missing --mask"));
    assert_eq!(closest("trimm", &["trim", "fade", "crop"]).as_deref(), Some("trim"));
    assert_eq!(closest("zzzzzz", &["trim", "fade"]), None);
}

#[test]
fn numbers_and_times_print_like_javascript() {
    assert_eq!(format_time(75.5), "1:15.5");
    assert_eq!(format_time(1.25), "0:01.3");
    assert_eq!(round(2.345), 2.35);
    assert_eq!(round_to(-2.5, 0), -2.0);
    assert_eq!(even(101.0), 102);
    assert_eq!(js_number(" 12 "), 12.0);
    assert!(js_number("abc").is_nan());
    assert_eq!(json_text(&json!({ "a": 5.0, "b": [0.5, -0.0], "c": "x" })), r#"{"a":5,"b":[0.5,0],"c":"x"}"#);
    assert_eq!(iso_time(0), "1970-01-01T00:00:00.000Z");
    assert_eq!(iso_time(1_796_392_541_123), "2026-12-04T13:55:41.123Z");
}

#[test]
fn every_video_written_is_tagged_bt709_and_playable_everywhere() {
    let tagged = bt709(&["-i", "a.png", "out.mp4"]);
    assert_eq!(
        tagged.join(" "),
        "-i a.png -c:v libx264 -crf 22 -preset faster -pix_fmt yuv420p -movflags +faststart -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -x264-params colorprim=bt709:transfer=bt709 out.mp4"
    );
    assert_eq!(bt709(&["-i", "a.mp4", "-c:v", "copy", "out.mp4"]).join(" "), "-i a.mp4 -c:v copy out.mp4");
    assert_eq!(bt709(&["-i", "a.mp4", "out.wav"]).join(" "), "-i a.mp4 out.wav");
    assert!(!bt709(&["-i", "a.png", "out.webm"]).contains(&"-x264-params".to_string()));
    // A picture's colors are rounded right on every processor (Intel's and AMD's quick way is up to 3 levels too dark).
    assert_eq!(bt709(&["-i", "a.mp4", "out.png"]).join(" "), "-i a.mp4 -sws_flags bicubic+accurate_rnd+full_chroma_int out.png");
    // A command's own choices stay: its pixel format (an input's -pix_fmt is not the output's), preset and codec.
    let chosen = bt709(&["-f", "rawvideo", "-pix_fmt", "rgba", "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv444p", "o.mkv"]);
    assert_eq!(chosen.iter().filter(|a| *a == "-pix_fmt").count(), 2, "{chosen:?}");
    assert!(chosen.contains(&"ultrafast".to_string()) && !chosen.contains(&"faster".to_string()), "{chosen:?}");
    let raw_in = bt709(&["-f", "rawvideo", "-pix_fmt", "rgba", "-i", "-", "-c:v", "libx264", "o.mp4"]);
    assert!(raw_in.windows(2).any(|w| w[0] == "-pix_fmt" && w[1] == "yuv420p"), "{raw_in:?}");
    // What stands before an input says how to read it: here a decoder, and the colors of raw frames.
    let read = ["-c:v", "copy", "-vn", "-colorspace", "bt709", "-i", "a.mkv"];
    assert_eq!(bt709(&[&read[..], &["o.mp4"]].concat())[read.len()..], bt709(&["-i", "a.mkv", "o.mp4"])[2..]);
    let prores = bt709(&["-i", "a.png", "-c:v", "prores_ks", "o.mov"]);
    assert!(!prores.contains(&"-pix_fmt".to_string()) && !prores.contains(&"-preset".to_string()), "{prores:?}");
    assert_eq!(concat_line("O'Brien/clip.mp4"), r"file 'O'\''Brien/clip.mp4'");
}

// A stream's facts as ffprobe tells them: "codec_name=h264|profile=High|pix_fmt=yuv420p|...".
fn stream_facts(path: &str) -> String {
    let output = Command::new(FFPROBE.as_str())
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,profile,pix_fmt,color_transfer,color_primaries,color_space", "-of", "compact=nokey=0", path])
        .output()
        .unwrap();
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

#[test]
fn ten_bit_and_four_four_four_video_comes_out_playable_and_fast_starting() {
    setup();
    // A 10-bit 4:4:4 source (what some cameras and screen recorders make): players refuse it as H.264.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv444p10le", &file("hi444.mp4")]);
    ok(&["video", "trim", &file("hi444.mp4"), &file("hi444-trim.mp4"), "--start", "0", "--end", "1"]);
    let facts = stream_facts(&file("hi444-trim.mp4"));
    assert!(facts.contains("profile=High|") && facts.contains("pix_fmt=yuv420p|"), "{facts}");
    // A white fade (its color source is 4:4:4) too.
    ok(&["video", "fade", &file("in.mp4"), &file("white-fade.mp4"), "--in", "1", "--color", "white"]);
    assert!(stream_facts(&file("white-fade.mp4")).contains("pix_fmt=yuv420p|"), "{}", stream_facts(&file("white-fade.mp4")));
    // The index (moov) comes before the media (mdat), so the web can play it while it downloads.
    let bytes = fs::read(file("hi444-trim.mp4")).unwrap();
    let at = |tag: &[u8]| bytes.windows(4).position(|w| w == tag).unwrap();
    assert!(at(b"moov") < at(b"mdat"));
}

// An HDR copy of a picture: `transfer` is "smpte2084" (HDR10) or "arib-std-b67" (HLG), reference white at 203 nits.
fn hdr_copy(source: &str, transfer: &str, output: &str) {
    let to_hdr = format!(
        "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt2020:t={transfer}:m=bt2020nc:r=tv:npl=203,format=yuv420p10le"
    );
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-i", source, "-vf", &to_hdr, "-c:v", "libx265", "-x265-params", "log-level=error", "-crf", "12",
        "-color_primaries", "bt2020", "-color_trc", transfer, "-colorspace", "bt2020nc", output,
    ]);
}

#[test]
fn hdr_video_is_tone_mapped_to_the_sdr_colors_everywhere() {
    // Colour bars as SDR, and the same as HLG (iPhone) and PQ (HDR10).
    let colours: [[u8; 3]; 4] = [[200, 60, 50], [60, 170, 80], [60, 80, 190], [128, 128, 128]];
    let mut bars = vec![255u8; 256 * 64 * 4];
    for i in 0..256 * 64 {
        bars[i * 4..i * 4 + 3].copy_from_slice(&colours[(i % 256) / 64]);
    }
    let mut sdr = write_video(&file("sdr-bars.mp4"), &VideoOptions { width: 256, height: 64, fps: 10.0, seconds: 1.0, ..Default::default() }).unwrap();
    for _ in 0..10 {
        sdr.write(&bars).unwrap();
    }
    sdr.finish().unwrap();
    for transfer in ["arib-std-b67", "smpte2084"] {
        let hdr = file(&format!("hdr-{transfer}.mp4"));
        hdr_copy(&file("sdr-bars.mp4"), transfer, &hdr);
        let probed = probe(&hdr).unwrap();
        assert!(probed.video().unwrap().is_hdr(), "{transfer}");
        // Frames for effects and AI come back near the SDR colors (not grey and flat).
        // Read small, they are shrunk before they are tone-mapped: the same colors.
        for width in [256, 64] {
            let frame = read_frames(&hdr, &FrameOptions { count: Some(1), width: Some(width), ..Default::default() }).unwrap().next().unwrap().unwrap();
            for (k, colour) in colours.iter().enumerate() {
                let bar = width as usize / 4;
                let at = (bar / 2 * width as usize + k * bar + bar / 2) * 4;
                let got = &frame.pixels[at..at + 3];
                assert!(got.iter().zip(colour).all(|(v, c)| (i32::from(*v) - i32::from(*c)).abs() <= 24), "{transfer} bar {k}, {width} wide: {colour:?} came back as {got:?}");
            }
        }
        // A plain edit writes SDR BT.709 8-bit 4:2:0, with all tags agreeing, and the same colors.
        let trimmed = file(&format!("hdr-{transfer}-trim.mp4"));
        ok(&["video", "trim", &hdr, &trimmed, "--start", "0", "--end", "0.5"]);
        let facts = stream_facts(&trimmed);
        assert!(facts.contains("pix_fmt=yuv420p|color_space=bt709|color_transfer=bt709|color_primaries=bt709"), "{facts}");
        let still = file(&format!("hdr-{transfer}.png"));
        // Any ffmpeg run through joEdit's helpers (here a still) gets the tone-mapped picture.
        ffmpeg(&["-ss", "0.2", "-i", &hdr, "-frames:v", "1", &still]).unwrap();
        for (k, colour) in colours.iter().enumerate() {
            let got = rgba(&still, Some(&format!("1x1+{}+32", k * 64 + 32)));
            assert!(got.iter().zip(colour).all(|(v, c)| (i32::from(*v) - i32::from(*c)).abs() <= 24), "{transfer} still bar {k}: {colour:?} came back as {got:?}");
        }
        // Frames that are SDR by now go beside the sound of the HDR file.
        let loud = file(&format!("hdr-{transfer}-loud.mp4"));
        run_ffmpeg(&["-loglevel", "error", "-y", "-i", &hdr, "-f", "lavfi", "-i", "sine=d=1", "-c:v", "copy", &loud]);
        for source in [&hdr, &loud] {
            if !has_gpu() {
                continue;
            }
            for command in [["fx", "apply", "--effect", "sharpen", "--amount", "1"], ["video", "grade", "--look", "warm", "--strength", "0"]] {
                let made = file(&format!("hdr-{transfer}-frames.mp4"));
                ok(&[&command[..2], &[source, &made], &command[2..]].concat());
                let facts = stream_facts(&made);
                assert!(facts.contains("pix_fmt=yuv420p|color_space=bt709|color_transfer=bt709|color_primaries=bt709"), "{command:?} {source}: {facts}");
                assert_eq!(probe(&made).unwrap().audio().is_some(), source == &loud, "{command:?} {source}");
                let frame = grab_frame(&made, 0.5, None).unwrap().unwrap();
                for (k, colour) in colours.iter().enumerate() {
                    let at = (32 * 256 + k * 64 + 32) * 4;
                    let got = &frame.pixels[at..at + 3];
                    assert!(got.iter().zip(colour).all(|(v, c)| (i32::from(*v) - i32::from(*c)).abs() <= 24), "{command:?} {source} bar {k}: {colour:?} came back as {got:?}");
                }
            }
        }
    }
}

#[test]
fn small_bright_detail_in_hdr_keeps_its_light_when_it_is_read_small() {
    let pq = |name: &str, size: &str, light: &str| {
        let video = file(name);
        let source = format!("nullsrc=s={size},format=yuv420p10le,geq=lum='{light}':cb=512:cr=512,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv");
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &source, "-c:v", "ffv1", "-color_trc", "smpte2084", "-color_primaries", "bt2020", "-colorspace", "bt2020nc", &video]);
        video
    };
    let brightness = |pixels: &[u8]| pixels.chunks(4).map(|p| f64::from(p[1])).sum::<f64>() / (pixels.len() / 4) as f64;
    // One second of fine bright stripes, then one of plain grey, with the same average of what is stored.
    let stripes = pq("pq-stripes.mkv", "1920x1080:r=8:d=2", "if(lt(N,8),64+448*mod(X,2),288)");
    let read: Vec<_> = read_frames(&stripes, &FrameOptions { width: Some(320), ..Default::default() }).unwrap().map(|f| brightness(&f.unwrap().pixels)).collect();
    assert!((read[0] - 95.0).abs() < 3.0 && (read[15] - 55.0).abs() < 3.0, "{read:?}");
    let scenes = ok(&["look", "scenes", &stripes]);
    assert!(scenes.contains("\"cuts\":[1]"), "the cut at 1 s is not found: {scenes}");
    // 4K is halved before it is tone-mapped, which small lights in the dark survive.
    let lights = pq("pq-lights.mkv", "3840x2160:r=1:d=1", "if(lt(mod(X,16),4)*lt(mod(Y,16),4),800,200)");
    let small = read_frames(&lights, &FrameOptions { width: Some(480), count: Some(1), ..Default::default() }).unwrap().next().unwrap().unwrap();
    let filters = format!("{HDR_TO_SDR},scale=480:270:flags=bicubic+accurate_rnd+full_chroma_int,format=rgba");
    let right = Command::new(FFMPEG.as_str()).args(["-v", "error", "-i", &lights, "-frames:v", "1", "-vf", &filters, "-f", "rawvideo", "-"]).output().unwrap().stdout;
    assert_eq!(small.pixels.len(), right.len());
    assert!((brightness(&small.pixels) - brightness(&right)).abs() < 2.0, "{} instead of {}", brightness(&small.pixels), brightness(&right));
}

#[test]
fn graphs_read_the_tone_mapped_picture_of_hdr_inputs() {
    let graph = tone_map_graph("[0:v]scale=100:-2[a];[1][0]overlay[v];[0]atrim=0:1[s]", &[0]);
    assert!(graph.starts_with(&format!("[0:v]{HDR_TO_SDR},split=2[hdr0_0][hdr0_1];")), "{graph}");
    assert!(graph.contains("[hdr0_0]scale") && graph.contains("[1][hdr0_1]overlay") && graph.contains("[0]atrim"), "{graph}");
    assert_eq!(tone_map_graph("[1:v]scale=10:10[o]", &[0]), "[1:v]scale=10:10[o]");
}

#[test]
fn frames_come_from_the_video_stream_probe_describes() {
    // Two pictures in one file: a red 64x64 first track, and a blue 128x64 one marked as the default.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=red:size=64x64:rate=10:duration=1", "-f", "lavfi", "-i", "color=blue:size=128x64:rate=20:duration=1",
        "-map", "0", "-map", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-disposition:v:0", "0", "-disposition:v:1", "default", &file("two-tracks.mp4"),
    ]);
    let frame = grab_frame(&file("two-tracks.mp4"), 0.0, None).unwrap().unwrap();
    assert_eq!((frame.width, frame.height), (64, 64));
    assert!(frame.pixels[0] > 200 && frame.pixels[2] < 60, "{:?}", &frame.pixels[..4]);
}

#[test]
fn wide_gamut_photos_are_converted_to_srgb_as_they_open() {
    use image::ImageEncoder;
    // A Display P3 photo (iPhones take these) of a strong P3 red; and the same numbers tagged sRGB.
    let p3 = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    let srgb = moxcms::ColorProfile::new_srgb().encode().unwrap();
    for (name, profile) in [("p3.png", &p3), ("srgb-tagged.png", &srgb)] {
        let picture = image::RgbaImage::from_pixel(16, 16, image::Rgba([233, 52, 35, 255]));
        let mut encoder = image::codecs::png::PngEncoder::new(fs::File::create(file(name)).unwrap());
        encoder.set_icc_profile(profile.clone()).unwrap();
        encoder.write_image(picture.as_raw(), 16, 16, image::ExtendedColorType::Rgba8).unwrap();
    }
    // In sRGB the P3 red is redder than its numbers: more red, less green and blue.
    let [r, g, b, a] = open_picture(&file("p3.png")).unwrap().get_pixel(8, 8).0;
    assert!(r > 245 && g < 40 && b < 30 && a == 255, "P3 red opened as {:?}", [r, g, b]);
    // sRGB pictures keep their exact numbers.
    assert_eq!(open_picture(&file("srgb-tagged.png")).unwrap().get_pixel(8, 8).0, [233, 52, 35, 255]);
}

#[test]
fn text_without_spaces_and_long_words_wrap_inside_the_width() {
    let style = TextStyle { size: Some(40.0), max_width: Some(300.0), ..Default::default() };
    for text in ["これは非常に長い日本語の文章で、改行されるべきです", "Supercalifragilisticexpialidocious_and_more", "Short words then Supercalifragilisticexpialidocious"] {
        let block = measure_text(text, &style);
        assert!(block.lines.len() > 1, "{text}: {:?}", block.lines);
        for line in &block.lines {
            assert!(text_width(line, &style) <= 300.0, "{text}: \"{line}\" is too wide");
        }
        assert_eq!(block.lines.concat().replace(' ', ""), text.replace(' ', ""), "letters were lost");
    }
}

#[test]
fn right_to_left_text_starts_at_the_right() {
    assert!(is_right_to_left("שלום Hello") && is_right_to_left("  مرحبا") && !is_right_to_left("Hello שלום"));
    // "א" then spaces then "H": read right to left, the H is drawn at the left end.
    let style = TextStyle { size: Some(40.0), ..Default::default() };
    let draw = |text: &str| {
        let mut surface = new_surface(400, 60).unwrap();
        draw_text(surface.canvas(), text, 0.0, 0.0, &style).unwrap();
        surface_pixels(&mut surface)
    };
    let (alone, mixed) = (draw("H"), draw("א        H"));
    let left_ink = |pixels: &[u8]| (0..60).flat_map(|y| (0..40).map(move |x| (y * 400 + x) * 4 + 3)).map(|i| u32::from(pixels[i])).sum::<u32>();
    assert!(left_ink(&alone) > 0);
    assert_eq!(left_ink(&mixed), left_ink(&alone), "the left end is not the H");
}

#[test]
fn many_threads_reading_and_writing_frames_at_once_never_hang() {
    // Pipes started at the same moment on several threads must not leak into each other's ffmpeg (a reader would then
    // wait for ever for its pipe to close). Eight threads, each writing a short video and reading it back, five times.
    let (done, finished) = std::sync::mpsc::channel();
    for thread in 0..8 {
        let done = done.clone();
        std::thread::spawn(move || {
            for round in 0..5 {
                let name = file(&format!("threads-{thread}-{round}.mkv"));
                let mut out = write_video(&name, &VideoOptions { width: 32, height: 32, fps: 10.0, seconds: 1.0, ..Default::default() }).unwrap();
                for _ in 0..5 {
                    out.write(&[128u8; 32 * 32 * 4]).unwrap();
                }
                out.finish().unwrap();
                assert_eq!(read_frames(&name, &FrameOptions::default()).unwrap().count(), 5);
                assert_eq!(read_frames(&name, &FrameOptions { count: Some(2), ..Default::default() }).unwrap().count(), 2);
                assert!(probe(&name).is_ok());
            }
            done.send(()).unwrap();
        });
    }
    for _ in 0..8 {
        finished.recv_timeout(std::time::Duration::from_secs(120)).expect("a thread hung reading or writing frames");
    }
}

#[test]
fn frames_can_be_decoded_ahead_and_encoded_behind_with_the_same_result() {
    setup();
    // The same edit (invert every frame) in lockstep and overlapped: the frames that come out are identical.
    let options = VideoOptions { width: 320, height: 240, fps: 30.0, seconds: 1.0, ..Default::default() };
    let mut plain = write_video(&file("lockstep.mkv"), &options).unwrap();
    for frame in read_frames(&file("in.mp4"), &FrameOptions::default()).unwrap() {
        let mut pixels = frame.unwrap().pixels;
        pixels.iter_mut().for_each(|v| *v = 255 - *v);
        plain.write(&pixels).unwrap();
    }
    plain.finish().unwrap();
    let frames = read_frames(&file("in.mp4"), &FrameOptions::default()).unwrap().ahead(3);
    let mut behind = write_video(&file("overlapped.mkv"), &options).unwrap().behind(3);
    let mut count = 0;
    for frame in frames {
        let frame = frame.unwrap();
        let mut pixels = behind.spare(frame.pixels.len());
        pixels.iter_mut().zip(&frame.pixels).for_each(|(out, v)| *out = 255 - *v);
        behind.write(pixels).unwrap();
        count += 1;
    }
    behind.finish().unwrap();
    assert_eq!(count, 90);
    let all = |path: &str| read_frames(path, &FrameOptions::default()).unwrap().map(|f| f.unwrap().pixels).collect::<Vec<_>>();
    assert!(all(&file("lockstep.mkv")) == all(&file("overlapped.mkv")));
    // Reading into one buffer reuses it.
    let mut reader = read_frames(&file("in.mp4"), &FrameOptions { count: Some(3), ..Default::default() }).unwrap();
    let mut pixels = Vec::new();
    let mut times = Vec::new();
    while let Some(time) = reader.read_into(&mut pixels).unwrap() {
        times.push(time);
    }
    assert_eq!(times.len(), 3);
    assert_eq!(pixels.len(), 320 * 240 * 4);
}

#[test]
fn drawing_on_a_frame_changes_it_in_place() {
    // Opaque: drawn where it is. See-through: through a canvas, and the untouched pixels keep their values.
    for alpha in [255u8, 128] {
        let mut pixels = [10u8, 20, 30, alpha].repeat(8 * 8);
        draw_on_frame(&mut pixels, 8, 8, |canvas| {
            let mut paint = skia_safe::Paint::default();
            paint.set_color(skia_safe::Color::from_argb(255, 255, 0, 0));
            canvas.draw_rect(skia_safe::Rect::from_xywh(0.0, 0.0, 4.0, 8.0), &paint);
        })
        .unwrap();
        assert_eq!(&pixels[..4], [255, 0, 0, 255]);
        let untouched = &pixels[(4 * 8 + 6) * 4..(4 * 8 + 6) * 4 + 4];
        assert!(untouched.iter().zip([10u8, 20, 30, alpha]).all(|(v, w)| (i32::from(*v) - i32::from(w)).abs() <= 1), "alpha {alpha}: {untouched:?}");
    }
    // A canvas made from see-through pixels gives the same pixels back.
    let pixels = [200u8, 100, 50, 128].repeat(4);
    let mut surface = surface_from_pixels(&pixels, 2, 2).unwrap();
    let back = surface_pixels(&mut surface);
    assert!(back.iter().zip(&pixels).all(|(a, b)| (i32::from(*a) - i32::from(*b)).abs() <= 1), "{back:?}");
}

#[test]
fn css_colors_are_understood() {
    assert_eq!(color_rgba("#000000AA").unwrap(), [0, 0, 0, 170]);
    assert_eq!(color_rgba("#f80").unwrap(), [255, 136, 0, 255]);
    assert_eq!(color_rgba("rgba(0,0,0,0.5)").unwrap(), [0, 0, 0, 128]);
    assert_eq!(color_rgba("white").unwrap(), [255, 255, 255, 255]);
    assert_eq!(color_rgba("hsl(120, 100%, 50%)").unwrap(), [0, 255, 0, 255]);
    assert!(color_rgba("not-a-color").is_err());
}

#[test]
fn colors_read_as_they_did_in_3_1() {
    // hsl()'s plain saturation and lightness go from 0 to 1, as in joEdit 3.1 (CSS reads them from 0 to 100).
    assert_eq!(color_rgba("hsl(0, 1, 0.5)").unwrap(), [255, 0, 0, 255]);
    assert_eq!(color_rgba("hsl(120,1,0.25)").unwrap(), [0, 128, 0, 255]);
    assert_eq!(color_rgba("hsla(120, 1, 0.5, 0.5)").unwrap(), [0, 255, 0, 128]);
    assert_eq!(color_rgba("hsl(0, 0, 1)").unwrap(), [255, 255, 255, 255]);
    assert_eq!(color_rgba("hsl(0deg 100% 50% / 0.5)").unwrap(), [255, 0, 0, 128]);
    assert_eq!(color_rgba("hsl(0 100 50)").unwrap(), [255, 0, 0, 255]);
    // Hex needs its "#", as in 3.1 and browsers.
    for word in ["bad", "add", "cafe", "123", "ff0000", ""] {
        assert!(color_rgba(word).is_err(), "{word}");
    }
    assert_eq!(color_rgba("#cafe").unwrap(), [204, 170, 255, 238]);
}

#[test]
fn text_is_measured_and_drawn_with_joedits_fonts() {
    let style = TextStyle { size: Some(40.0), ..Default::default() };
    let short = measure_text("Hi", &style);
    let long = measure_text("Hello there, world", &style);
    assert!(long.width > short.width && short.width > 0.0);
    let wrapped = measure_text("one two three four five six", &TextStyle { max_width: Some(120.0), ..style.clone() });
    assert!(wrapped.lines.len() > 1, "{:?}", wrapped.lines);
    // White text drawn on a see-through canvas leaves white pixels.
    let mut surface = new_surface(200, 80).unwrap();
    draw_text(surface.canvas(), "HI", 10.0, 10.0, &style).unwrap();
    let pixels = surface_pixels(&mut surface);
    assert!(pixels.chunks(4).any(|p| p == [255, 255, 255, 255]));
    save_canvas(&mut surface, &file("text.png"), 0).unwrap();
    assert_eq!(probe(&file("text.png")).unwrap().video().unwrap().width, 200);
}

#[test]
fn pictures_open_upright_and_save_in_any_format() {
    setup();
    let picture = open_picture(&file("in.png")).unwrap();
    assert_eq!(picture.dimensions(), (400, 300));
    for name in ["out.jpg", "out.webp", "out.avif", "out.bmp", "out.tiff"] {
        save_picture(&picture, &file(name), 80).unwrap();
        let saved = probe(&file(name)).unwrap();
        assert_eq!(saved.video().unwrap().width, 400, "{name}");
    }
    assert!(open_picture(&file("in.mp4")).unwrap_err().to_string().contains("not a picture"));
}

#[test]
fn a_brand_file_sits_on_top_of_the_defaults() {
    fs::write(file("brand.json"), r##"{"colors": {"primary": "#FF0000"}, "logo": "logo.png"}"##).unwrap();
    let brand = load_brand(Some(&file("brand.json"))).unwrap();
    assert_eq!((brand.colors.primary.as_str(), brand.colors.text.as_str(), brand.fonts.heading.as_str()), ("#FF0000", default_brand().colors.text.as_str(), default_brand().fonts.heading.as_str()));
    assert_eq!(brand.logo, Some(file("logo.png")));
    assert_eq!(load_brand(None).unwrap(), default_brand());
}

#[test]
fn a_brand_can_bring_its_own_font_file() {
    fs::create_dir_all(file("brand-fonts")).unwrap();
    fs::copy(FONTS.join("PlayfairDisplay.ttf"), file("brand-fonts/House.ttf")).unwrap();
    fs::write(file("brand-own-font.json"), r#"{"fonts": {"heading": "brand-fonts/House.ttf"}}"#).unwrap();
    let brand = load_brand(Some(&file("brand-own-font.json"))).unwrap();
    assert_eq!(brand.fonts.heading, "Playfair Display");
    assert!(has_font(&brand.fonts.heading));
    fs::write(file("brand-missing-font.json"), r#"{"fonts": {"body": "nowhere/Missing.otf"}}"#).unwrap();
    assert!(load_brand(Some(&file("brand-missing-font.json"))).unwrap_err().to_string().contains("Missing.otf"));
}

#[test]
fn a_missing_font_is_reported_not_silently_replaced() {
    setup();
    assert!(has_font("Inter") && has_font("Bebas Neue") && !has_font("Comic Sansz Nowhere"));
    let result = ok_json(&["picture", "text", &file("in.png"), &file("font-warn.png"), "--text", "Hi", "--font", "Comic Sansz Nowhere"]);
    assert!(result["warnings"].as_array().is_some_and(|w| w.iter().any(|w| w.as_str().unwrap().contains("Comic Sansz Nowhere"))), "{result}");
}

#[test]
fn formats_joedit_cannot_write_are_refused_up_front() {
    setup();
    let refused = cli(&["picture", "resize", &file("in.png"), &file("out.heic"), "--width", "100"]);
    assert_eq!(refused.code, 1);
    assert!(refused.stderr.contains("cannot write .heic"), "{}", refused.stderr);
}

#[test]
fn a_command_knows_its_outputs_real_name_and_files_named_after_it_get_it_too() {
    setup();
    // A command that writes its output, a record naming it (like voice clone's consent record) and a file named after
    // its stem (like voice speak's words). It runs on a temporary name, renamed when it worked.
    let commands = Commands::from([(
        "make",
        joedit::core::shared::Command::new("make <input> <output>", |a| {
            let output = a.arg(1);
            fs::write(output, "made")?;
            fs::write(format!("{output}.record.txt"), format!("output: {}", final_output(output)))?;
            let stem = output.trim_end_matches(".png");
            fs::write(format!("{stem}.words.json"), "[]")?;
            answer(json!({ "wrote": output, "words": format!("{stem}.words.json") }))
        }),
    )]);
    let output = file("named/made.png");
    let code = run_cli("test", &commands, &strings!["make", file("in.png"), output]);
    assert_eq!(code, 0);
    assert_eq!(fs::read_to_string(&output).unwrap(), "made");
    assert_eq!(fs::read_to_string(format!("{output}.record.txt")).unwrap(), format!("output: {output}"));
    assert!(std::path::Path::new(&file("named/made.words.json")).exists());
    let names: Vec<String> = fs::read_dir(file("named")).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    assert!(!names.iter().any(|n| n.starts_with(".joedit-")), "{names:?}");
    // Paths that are not the output come back as they are.
    assert_eq!(final_output("other.png"), "other.png");
}

#[test]
fn video_with_sound_is_written_to_webm_and_gif() {
    setup();
    let frame = vec![200u8; 64 * 48 * 4];
    for (name, sound) in [("sound.webm", Some("opus")), ("sound.gif", None), ("sound.mkv", Some("pcm_s16le")), ("sound-aac.mp4", Some("aac"))] {
        let options = VideoOptions { width: 64, height: 48, fps: 10.0, seconds: 1.0, audio: Some(file("sound.mp3")), ..Default::default() };
        let mut writer = write_video(&file(name), &options).unwrap();
        for _ in 0..10 {
            writer.write(&frame).unwrap();
        }
        writer.finish().unwrap_or_else(|e| panic!("{name}: {e}"));
        let probed = probe(&file(name)).unwrap();
        assert_eq!(probed.audio().map(|a| a.codec_name.as_str()), sound, "{name}");
    }
    assert!(takes_audio("a.mp4") && takes_audio("a.webm") && !takes_audio("a.gif") && !takes_audio("a.png"));
}

#[test]
fn overlaying_an_hdr_clip_on_itself_converts_both() {
    setup();
    // A uniform clip, as HDR10. The overlay converts its main picture itself (as video overlay does); the layer still
    // has to be converted, or it comes out darker and duller than the main picture.
    paint(&file("uniform.png"), 64, 48, |_, _| [176, 64, 48, 255]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-loop", "1", "-i", &file("uniform.png"), "-t", "1", "-r", "10", "-pix_fmt", "yuv420p", &file("uniform.mp4")]);
    hdr_copy(&file("uniform.mp4"), "smpte2084", &file("uniform-hdr.mp4"));
    let hdr = file("uniform-hdr.mp4");
    let graph = format!("[0:v]{HDR_TO_SDR},null[main];[1:v]scale=32:-2[layer];[main][layer]overlay=x=16:y=12[v]");
    let out = file("hdr-on-hdr.png");
    ffmpeg(&strings!["-i", hdr, "-i", hdr, "-filter_complex", graph, "-map", "[v]", "-frames:v", 1, out]).unwrap();
    let (outside, inside) = (rgba(&out, Some("1x1+4+4")), rgba(&out, Some("1x1+32+24")));
    let apart = outside.iter().zip(&inside).take(3).map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs()).max().unwrap();
    assert!(apart <= 6, "the overlay {inside:?} differs from the picture under it {outside:?}");
    // The main picture is converted once, not twice.
    let args = bt709(&strings!["-i", hdr, "-i", hdr, "-filter_complex", format!("[0:v]{HDR_TO_SDR}[a];[1:v]null[b];[a][b]overlay[v]"), "-map", "[v]", out]);
    let graph = &args[args.iter().position(|a| a == "-filter_complex").unwrap() + 1];
    assert_eq!(graph.matches("tonemap").count(), 2, "{graph}");
}

#[test]
fn an_svg_drawn_bigger_stays_sharp() {
    let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10"><rect x="0" y="0" width="10" height="10" fill="#ff0000"/><rect x="10" y="0" width="10" height="10" fill="#0000ff"/></svg>"##;
    assert_eq!(svg_size(svg).unwrap(), (20, 10));
    let big = svg_picture_sized(svg, None, Some((400, 200))).unwrap();
    assert_eq!(big.dimensions(), (400, 200));
    // Drawn at that size, the edge between the colors is one pixel wide (a scaled-up 20x10 picture blurs it over 20).
    assert_eq!(big.get_pixel(198, 100).0, [255, 0, 0, 255]);
    assert_eq!(big.get_pixel(201, 100).0, [0, 0, 255, 255]);
    assert_eq!(svg_picture(svg, None).unwrap().dimensions(), (20, 10));
}

// Measures the overlapped frame helpers against lockstep on 10 s of 1080p with 6 ms of work per frame (what a GPU
// effect costs). Run with: cargo test --release --test engine -- --ignored --nocapture frame_pipeline_speed
#[test]
#[ignore]
fn frame_pipeline_speed() {
    let clip = file("bench-1080.mp4");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=10", "-c:v", "libx264", "-preset", "ultrafast", &clip]);
    let options = VideoOptions { width: 1920, height: 1080, fps: 30.0, seconds: 1.0, ..Default::default() };
    let work = |pixels: &mut [u8]| {
        std::thread::sleep(std::time::Duration::from_millis(6));
        pixels[0] = 255 - pixels[0];
    };
    let started = std::time::Instant::now();
    let mut out = write_video(&file("bench-lockstep.mp4"), &options).unwrap();
    for frame in read_frames(&clip, &FrameOptions::default()).unwrap() {
        let mut pixels = frame.unwrap().pixels;
        work(&mut pixels);
        out.write(&pixels).unwrap();
    }
    out.finish().unwrap();
    let lockstep = started.elapsed().as_secs_f64();
    let started = std::time::Instant::now();
    let frames = read_frames(&clip, &FrameOptions::default()).unwrap().ahead(3);
    let mut out = write_video(&file("bench-overlapped.mp4"), &options).unwrap().behind(3);
    for frame in frames {
        let mut pixels = frame.unwrap().pixels;
        work(&mut pixels);
        out.write(pixels).unwrap();
    }
    out.finish().unwrap();
    let overlapped = started.elapsed().as_secs_f64();
    eprintln!("lockstep {lockstep:.2} s, overlapped {overlapped:.2} s ({:.2}x)", lockstep / overlapped);
}

// On Windows a file that a program has open cannot be replaced.
#[test]
fn a_finished_file_waits_for_a_held_one_or_uses_it_when_it_is_the_same() {
    let (new, old) = (file("place-new.txt"), file("place-old.txt"));
    let read = |path: &str| fs::read_to_string(path).unwrap_or_default();
    fs::write(&new, "new").unwrap();
    fs::write(&old, "old").unwrap();
    assert!(move_into_place(&new, &old, || false).unwrap());
    assert_eq!((read(&old).as_str(), read(&new).as_str()), ("new", ""));

    // Held the whole time: the same thing is used as it is, another one stops with a word about why.
    fs::write(&new, "new").unwrap();
    let Some(held) = hold(std::slice::from_ref(&old)) else { return };
    assert!(!move_into_place(&new, &old, || same_bytes(&new, &old)).unwrap());
    assert_eq!((read(&old).as_str(), read(&new).as_str()), ("new", ""));
    fs::write(&new, "newer").unwrap();
    let error = move_into_place(&new, &old, || same_bytes(&new, &old)).unwrap_err().to_string();
    assert!(error.contains("open in another program"), "{error}");
    assert_eq!((read(&old).as_str(), read(&new).as_str()), ("new", "newer"));

    // Let go after a while: replaced then.
    let let_go = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(1500));
        drop(held);
    });
    assert!(move_into_place(&new, &old, || same_bytes(&new, &old)).unwrap());
    let_go.join().unwrap();
    assert_eq!(read(&old), "newer");
}
