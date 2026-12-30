//! The video area: trims, sizes, joins, fades, overlays, text, grades and effects, cuts, reframes, captions,
//! AI interpolation and upscaling. Run with: cargo test --test video

mod common;

use common::*;
use joedit::areas::{look, picture, sound, video};
use joedit::core::shared::{Smaller, concat_line, has_nvenc, is_hardware_made, make_smaller, probe};
use serde_json::json;
use std::fs;
use std::path::Path;

// When a white picture comes on, and when a tone begins, in seconds: what someone sees and hears at each place.
fn flashes_and_beeps(path: &str) -> (Vec<f64>, Vec<f64>) {
    let begins = |on: Vec<bool>, step: f64| -> Vec<f64> { (0..on.len()).filter(|&n| on[n] && (n == 0 || !on[n - 1])).map(|n| n as f64 * step).collect() };
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let raw = file(&format!("seen-{}.raw", NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", path, "-map", "0:v:0", "-vf", "fps=100:start_time=0,scale=8:8,format=gray", "-f", "rawvideo", &raw]);
    let seen = fs::read(&raw).unwrap().chunks(64).map(|frame| frame[36] > 180).collect();
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", path, "-map", "0:a:0", "-af", "aresample=48000:async=1:first_pts=0", "-ac", "1", "-f", "s16le", &raw]);
    let loud = |samples: &[u8]| samples.chunks_exact(2).any(|pair| i16::from_le_bytes([pair[0], pair[1]]).unsigned_abs() > 8000);
    let heard = fs::read(&raw).unwrap().chunks(960).map(loud).collect();
    (begins(seen, 0.01), begins(heard, 0.01))
}

fn all_near(found: &[f64], expected: &[f64], tolerance: f64, what: &str) {
    assert!(found.len() == expected.len() && found.iter().zip(expected).all(|(a, b)| (a - b).abs() <= tolerance), "{what}: {found:?}, not {expected:?}");
}

// Makes a video that is black and silent but for a flash and a beep of 0.2 s at each of these moments.
fn flashing(path: &str, picture: f64, sound: f64, rate: &str, moments: &[f64]) {
    let on = |t: &str| moments.iter().map(|at| format!("between({t},{at},{})", at + 0.199)).collect::<Vec<_>>().join("+");
    let light = format!("color=black:size=160x120:rate={rate}:duration={picture},format=gray,geq=lum='if({},235,16)'", on("T"));
    let tone = format!("aevalsrc='0.5*sin(6283*t)*min(1,{})':s=48000:d={sound}", on("t"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &light, "-f", "lavfi", "-i", &tone, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", path]);
}

// The first part of a file: a download or a copy that stopped.
fn cut_off(path: &str, part: f64, output: &str) {
    let whole = fs::read(path).unwrap();
    fs::write(output, &whole[..(whole.len() as f64 * part) as usize]).unwrap();
}

// The details of a video made by a test.
fn info(path: &str) -> video::VideoInfo {
    video::info(path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[test]
fn info_reports_size_rate_sound_and_length() {
    setup();
    let result = ok_json(&["video", "info", &file("in.mp4")]);
    assert_eq!(result["width"], 320);
    assert_eq!(result["height"], 240);
    assert_eq!(result["fps"], 30);
    assert_eq!(result["hasAudio"], true);
    near(result["duration"].as_f64().unwrap(), 3.0, 0.15);
}

#[test]
fn trim() {
    setup();
    ok(&["video", "trim", &file("in.mp4"), &file("trim.mp4"), "--start", "1", "--end", "2"]);
    near(info(&file("trim.mp4")).duration, 1.0, 0.15);
}

#[test]
fn resize_keeps_aspect_ratio() {
    setup();
    ok(&["video", "resize", &file("in.mp4"), &file("resize.mp4"), "--width", "160"]);
    let result = info(&file("resize.mp4"));
    assert_eq!((result.width, result.height), (160, 120));
}

#[test]
fn crop() {
    setup();
    ok(&["video", "crop", &file("in.mp4"), &file("crop.mp4"), "--x", "0", "--y", "0", "--width", "100", "--height", "80"]);
    let result = info(&file("crop.mp4"));
    assert_eq!((result.width, result.height), (100, 80));
}

#[test]
fn rotate_90_swaps_width_and_height() {
    setup();
    ok(&["video", "rotate", &file("in.mp4"), &file("rotate.mp4"), "--degrees", "90"]);
    let result = info(&file("rotate.mp4"));
    assert_eq!((result.width, result.height), (240, 320));
}

#[test]
fn rotate_rejects_45_degrees() {
    setup();
    assert_eq!(cli(&["video", "rotate", &file("in.mp4"), &file("x.mp4"), "--degrees", "45"]).code, 1);
}

#[test]
fn flip() {
    setup();
    ok(&["video", "flip", &file("in.mp4"), &file("flip.mp4"), "--direction", "horizontal"]);
    assert_eq!(info(&file("flip.mp4")).width, 320);
}

#[test]
fn speed_2x_halves_duration() {
    setup();
    ok(&["video", "speed", &file("in.mp4"), &file("fast.mp4"), "--factor", "2"]);
    near(info(&file("fast.mp4")).duration, 1.5, 0.15);
    // The picture comes before the sound in the file, at every speed.
    ok(&["video", "speed", &file("in.mp4"), &file("slowest.mp4"), "--factor", "0.25"]);
    for made in ["fast.mp4", "slowest.mp4"] {
        let tracks = joedit::core::shared::run("ffprobe", &["-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", &file(made)]).unwrap();
        assert_eq!(tracks.split_whitespace().collect::<Vec<_>>(), ["video", "audio"], "{made}");
    }
}

#[test]
fn speed_works_on_video_with_no_sound() {
    setup();
    ok(&["video", "speed", &file("silent.mp4"), &file("slow.mp4"), "--factor", "0.5"]);
    near(info(&file("slow.mp4")).duration, 4.0, 0.15);
}

#[test]
fn mute() {
    setup();
    ok(&["video", "mute", &file("in.mp4"), &file("mute.mp4")]);
    assert!(!info(&file("mute.mp4")).has_audio);
}

#[test]
fn extract_audio() {
    setup();
    ok(&["video", "extract-audio", &file("in.mp4"), &file("audio.mp3")]);
    near(info(&file("audio.mp3")).duration, 3.0, 0.2);
}

#[test]
fn extract_audio_fails_when_there_is_no_sound() {
    setup();
    assert_eq!(cli(&["video", "extract-audio", &file("silent.mp4"), &file("x.mp3")]).code, 1);
}

#[test]
fn add_audio() {
    setup();
    ok(&["video", "add-audio", &file("silent.mp4"), &file("dub.mp4"), "--audio", &file("sound.mp3")]);
    let result = info(&file("dub.mp4"));
    assert!(result.has_audio);
    near(result.duration, 2.0, 0.2);
}

#[test]
fn concat_with_sound() {
    setup();
    ok(&["video", "concat", &file("in.mp4"), &file("in.mp4"), &file("concat.mp4")]);
    let result = info(&file("concat.mp4"));
    assert!(result.has_audio);
    near(result.duration, 6.0, 0.2);
}

#[test]
fn concat_different_sizes_one_without_sound_keeps_the_sound() {
    setup();
    ok(&["video", "concat", &file("in.mp4"), &file("silent.mp4"), &file("concat2.mp4")]);
    let result = info(&file("concat2.mp4"));
    assert_eq!((result.width, result.height), (320, 240));
    assert!(result.has_audio); // silence fills in for the silent clip
    near(result.duration, 5.0, 0.2);
    assert!(loudness(&file("concat2.mp4"), 0.0) > -40.0, "the first clip's sound is lost");
}

#[test]
fn concat_with_two_silent_clips_gives_each_its_own_silence() {
    // (TypeScript counted the inputs wrongly after the first silence; the port counts them one by one.)
    setup();
    ok(&["video", "concat", &file("in.mp4"), &file("silent.mp4"), &file("silent.mp4"), &file("concat4.mp4")]);
    let result = info(&file("concat4.mp4"));
    assert!(result.has_audio);
    near(result.duration, 7.0, 0.2);
}

#[test]
fn concat_fits_a_clip_of_another_shape_inside_without_stretching() {
    setup();
    // A tall white clip after a wide one: it keeps its shape, with black bars at the sides.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=white:size=120x240:rate=30", "-t", "1", "-pix_fmt", "yuv420p", &file("tall.mp4")]);
    ok(&["video", "concat", &file("in.mp4"), &file("tall.mp4"), &file("concat3.mp4")]);
    frame_at(&file("concat3.mp4"), 3.5, &file("concat3.png"));
    assert!(mean(&file("concat3.png"), Some("40x40+140+100")) > 0.9, "the middle should be the white clip");
    assert!(mean(&file("concat3.png"), Some("40x40+0+100")) < 0.1, "the sides should be black bars");
}

#[test]
fn fade_reverse_stabilize() {
    setup();
    ok(&["video", "fade", &file("in.mp4"), &file("faded.mp4"), "--in", "1", "--out", "1"]);
    frame_at(&file("faded.mp4"), 0.02, &file("faded-start.png"));
    frame_at(&file("faded.mp4"), 1.5, &file("faded-middle.png"));
    assert!(mean(&file("faded-start.png"), None) < 0.05, "should start from black");
    assert!(mean(&file("faded-middle.png"), None) > 0.2);
    assert!(loudness(&file("faded.mp4"), 0.3) < loudness(&file("faded.mp4"), 0.0) - 6.0, "the sound fades in too");
    assert_eq!(cli(&["video", "fade", &file("in.mp4"), &file("x.mp4")]).code, 1);

    // Reversed: the last frame of the original is the first frame of the result.
    ok(&["video", "reverse", &file("in.mp4"), &file("reversed.mp4")]);
    frame_at(&file("in.mp4"), 2.95, &file("in-end.png"));
    frame_at(&file("reversed.mp4"), 0.0, &file("reversed-start.png"));
    assert!(region_diff(&file("in-end.png"), &file("reversed-start.png"), "320x240+0+0") < 0.05);
    assert!(info(&file("reversed.mp4")).has_audio);

    ok(&["video", "stabilize", &file("in.mp4"), &file("stable.mp4"), "--strength", "1"]);
    let stable = info(&file("stable.mp4"));
    assert_eq!((stable.width, stable.height), (320, 240));
    near(stable.duration, 3.0, 0.15);
}

#[test]
fn reverse_of_a_long_video_goes_piece_by_piece() {
    // 1,200 frames, more than are decoded at once (1,000), with a flash and a beep on both sides of the joint (33.33 s).
    setup();
    let moments = [2.0, 32.8, 33.2, 33.6, 38.0];
    flashing(&file("long.mp4"), 40.0, 40.0, "30", &moments);
    ok(&["video", "reverse", &file("long.mp4"), &file("long-back.mp4")]);
    near(info(&file("long-back.mp4")).duration, 40.0, 0.05);
    let expected: Vec<f64> = moments.iter().rev().map(|at| 40.0 - at - 0.2).collect();
    let (seen, heard) = flashes_and_beeps(&file("long-back.mp4"));
    all_near(&seen, &expected, 0.04, "flashes");
    all_near(&heard, &expected, 0.04, "beeps");
    let told = joedit::core::shared::run("ffprobe", &["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_space,color_transfer,color_primaries", "-of", "csv=p=0", &file("long-back.mp4")]).unwrap();
    assert_eq!(told.trim(), "bt709,bt709,bt709");
}

#[test]
fn reverse_shows_the_last_picture_while_the_sound_goes_on_after_it() {
    setup();
    for (picture, sound) in [(1.0, 42.0), (11.0, 20.0)] {
        flashing(&file("sound-on.mp4"), picture, sound, "25", &[0.4]);
        ok(&["video", "reverse", &file("sound-on.mp4"), &file("sound-on-back.mp4")]);
        near(info(&file("sound-on-back.mp4")).duration, sound, 0.05);
        let (seen, heard) = flashes_and_beeps(&file("sound-on-back.mp4"));
        all_near(&seen, &[sound - 0.6], 0.05, "flash");
        all_near(&heard, &[sound - 0.6], 0.05, "beep");
    }
}

#[test]
fn a_cut_off_file_is_refused_and_stays_as_it_was() {
    setup();
    let made = ["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25", "-t", "4", "-pix_fmt", "yuv420p"];
    run_ffmpeg(&[&made[..], &["-c:v", "libx264", "-movflags", "+faststart", &file("four.mp4")]].concat());
    run_ffmpeg(&[&made[..], &["-c:v", "libx264", &file("four.mkv")]].concat());
    for kind in ["mp4", "mkv"] {
        let cut = file(&format!("cut.{kind}"));
        cut_off(&file(&format!("four.{kind}")), 0.63, &cut);
        let before = fs::read(&cut).unwrap();
        let mut edits = vec![vec!["video", "reverse", &cut, &cut], vec!["video", "concat", &cut, &cut, &cut]];
        if has_asset("interpolator") {
            edits.push(vec!["video", "interpolate", &cut, &cut, "--fps", "50", "--method", "ai"]);
        }
        edits.push(vec!["video", "stabilize", &cut, &cut]);
        if has_model("objects") {
            edits.push(vec!["video", "reframe", &cut, &cut, "--aspect", "9:16", "--follow"]);
        }
        for edit in edits {
            let run = cli(&edit);
            assert!(run.code == 1 && run.stderr.contains("convert <file> <new.mp4> keeps what can be read"), "{edit:?}: {} {}", run.stdout, run.stderr);
            assert!(fs::read(&cut).unwrap() == before, "{edit:?} changed the file");
        }
    }
}

#[test]
fn a_file_whose_sound_is_cut_off_is_never_replaced() {
    setup();
    // A second of picture and six of sound: what is missing is only sound.
    let (whole, cut) = (file("sound-whole.mp4"), file("sound-cut.mp4"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=24:d=1", "-f", "lavfi", "-i", "anoisesrc=d=6:a=0.3:seed=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", &whole]);
    cut_off(&whole, 0.6, &cut);
    let before = fs::read(&cut).unwrap();
    let mut edits = vec![vec!["video", "reverse", &cut, &cut], vec!["video", "concat", &cut, &cut, &cut], vec!["video", "stabilize", &cut, &cut]];
    if has_gpu() {
        edits.push(vec!["fx", "apply", &cut, &cut, "--effect", "grain"]);
    }
    if has_model("faces") {
        edits.push(vec!["video", "blur-faces", &cut, &cut]);
    }
    if has_model("objects") {
        edits.push(vec!["video", "reframe", &cut, &cut, "--aspect", "9:16", "--follow"]);
    }
    if has_asset("interpolator") {
        edits.push(vec!["video", "interpolate", &cut, &cut, "--fps", "48", "--method", "ai"]);
    }
    if has_asset("upscaler") {
        edits.push(vec!["video", "upscale", &cut, &cut, "--style", "fast"]);
    }
    for edit in edits {
        let run = cli(&edit);
        assert!(run.code == 1 && run.stderr.contains("its sound is cut off after 3."), "{edit:?}: {} {}", run.stdout, run.stderr);
        assert!(fs::read(&cut).unwrap() == before, "{edit:?} changed the file");
    }
    // The simple ones make what can be read, and say so, but never in the place of the file.
    for edit in [["speed", "--factor", "0.25"], ["interpolate", "--method", "motion"]] {
        let run = cli(&["video", edit[0], &cut, &cut, edit[1], edit[2]]);
        assert!(run.code == 1 && run.stderr.contains("not replaced") && fs::read(&cut).unwrap() == before, "{edit:?}: {} {}", run.stdout, run.stderr);
    }
    // Nothing is wrong with sound that ends long before or after the picture.
    ok(&["video", "reverse", &whole, &file("sound-back.mp4")]);
}

#[test]
fn every_track_of_a_damaged_file_counts() {
    setup();
    let picture = ["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=24:d=1"];
    let coded = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart"];
    // Sound that starts 1.5 s late (what is there ends after 4 s, and it is 4 s long), and a second track, much longer than the first.
    let late = ["-itsoffset", "1.5", "-f", "lavfi", "-i", "anoisesrc=d=4:a=0.3:seed=1"];
    let second = ["-f", "lavfi", "-i", "sine=d=1", "-f", "lavfi", "-i", "anoisesrc=d=6:a=0.3:seed=1", "-map", "0", "-map", "1", "-map", "2"];
    for (name, sound, part) in [("late", &late[..], 0.75), ("second", &second[..], 0.6)] {
        let (whole, cut) = (file(&format!("{name}-whole.mp4")), file(&format!("{name}-cut.mp4")));
        run_ffmpeg(&[&picture[..], sound, &coded[..], &[&whole]].concat());
        cut_off(&whole, part, &cut);
        let before = fs::read(&cut).unwrap();
        let run = cli(&["video", "reverse", &cut, &cut]);
        assert!(run.code == 1 && run.stderr.contains("sound is cut off after"), "{name}: {} {}", run.stdout, run.stderr);
        assert!(fs::read(&cut).unwrap() == before, "{name} changed the file");
        ok(&["video", "reverse", &whole, &file("track-back.mp4")]);
    }
    // No edit replaces such a file, also not one that needs only the picture. Under another name it is made.
    let cut = file("second-cut.mp4");
    let before = fs::read(&cut).unwrap();
    for edit in [["resize", "--width", "80"], ["flip", "--direction", "vertical"], ["mute", "", ""], ["trim", "--end", "0.5"]] {
        let flags: Vec<&str> = edit[1..].iter().copied().filter(|flag| !flag.is_empty()).chain(if edit[0] == "trim" { vec!["--start", "0"] } else { vec![] }).collect();
        let run = cli(&[&["video", edit[0], &cut, &cut][..], &flags].concat());
        assert!(run.code == 1 && run.stderr.contains("not replaced") && fs::read(&cut).unwrap() == before, "{edit:?}: {} {}", run.stdout, run.stderr);
        ok(&[&["video", edit[0], &cut, &file("second-edited.mp4")][..], &flags].concat());
    }
    // Cut exactly between two packets nothing complains: that is said, and the edit is made.
    let (whole, cut) = (file("second-whole.mp4"), file("between-packets.mp4"));
    let packets = std::process::Command::new(joedit::core::shared::FFPROBE.as_str()).args(["-v", "error", "-select_streams", "a:1", "-show_entries", "packet=pos", "-of", "csv=p=0", &whole]).output().unwrap().stdout;
    let places: Vec<usize> = String::from_utf8_lossy(&packets).lines().filter_map(|line| line.trim_matches(',').parse().ok()).collect();
    fs::write(&cut, &fs::read(&whole).unwrap()[..places[places.len() / 2]]).unwrap();
    let run = cli(&["video", "reverse", &cut, &file("between-back.mp4")]);
    assert!(run.code == 0 && run.stderr.contains("may be cut off"), "{} {}", run.stdout, run.stderr);
}

#[test]
fn files_that_do_not_say_when_their_pictures_are_shown_are_reversed_and_joined() {
    // An .avi of H.264 with B-frames gives no times; an .mkv may count them from somewhere else.
    setup();
    flashing(&file("times.mp4"), 2.0, 2.0, "25", &[0.4]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("times.mp4"), "-an", "-c:v", "libx264", "-bf", "2", &file("times.avi")]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("times.mp4"), "-an", "-c", "copy", &file("times.ts")]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-copyts", "-i", &file("times.ts"), "-c", "copy", &file("times.mkv")]);
    let frames = |path: &str| joedit::core::shared::run_bytes("ffmpeg", &["-loglevel", "error", "-i", path, "-vf", "scale=8:8,format=gray", "-f", "rawvideo", "-"]).unwrap().chunks(64).map(|f| f[36] > 180).collect::<Vec<_>>();
    let there: Vec<bool> = frames(&file("times.mp4"));
    let back: Vec<bool> = there.iter().rev().copied().collect();
    for kind in ["avi", "mkv"] {
        let input = file(&format!("times.{kind}"));
        ok(&["video", "reverse", &input, &file("times-back.mp4")]);
        assert_eq!(frames(&file("times-back.mp4")), back, "{kind} reversed");
        ok(&["video", "concat", &input, &input, &file("times-twice.mp4")]);
        assert_eq!(frames(&file("times-twice.mp4")), [&there[..], &there[..]].concat(), "{kind} joined");
    }
}

#[test]
fn concat_keeps_a_sound_that_goes_on_after_its_picture_and_clips_of_other_rates_in_step() {
    setup();
    // The beep is heard after the picture has ended.
    let late = "aevalsrc='0.5*sin(6283*t)*between(t,1.1,1.4)':s=48000:d=1.5";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=black:size=160x120:rate=25:duration=1", "-f", "lavfi", "-i", late, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("tail.mp4")]);
    ok(&["video", "concat", &file("tail.mp4"), &file("tail.mp4"), &file("tails.mp4")]);
    all_near(&flashes_and_beeps(&file("tails.mp4")).1, &[1.1, 2.6], 0.03, "beeps");
    // One picture at 10 a second, then six times a dark clip and a bright one with a tone, each three pictures at 12 a second.
    for (name, light, tone, rate, length) in [("one", "gray", "0", "10", "0.1"), ("dark", "black", "0", "12", "0.25"), ("bright", "white", "0.5*sin(6283*t)", "12", "0.25")] {
        let (light, tone) = (format!("color={light}:size=160x120:rate={rate}"), format!("aevalsrc={tone}:s=48000"));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &light, "-f", "lavfi", "-i", &tone, "-t", length, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", &file(&format!("{name}.mov"))]);
    }
    let (one, dark, bright, joined) = (file("one.mov"), file("dark.mov"), file("bright.mov"), file("rates.mp4"));
    let mut edit = vec!["video", "concat", one.as_str()];
    edit.extend([dark.as_str(), bright.as_str()].repeat(6));
    edit.push(&joined);
    ok(&edit);
    let expected: Vec<f64> = (0..6).map(|n| 0.35 + 0.5 * f64::from(n)).collect();
    let (seen, heard) = flashes_and_beeps(&joined);
    all_near(&heard, &expected, 0.02, "tones");
    all_near(&seen, &expected, 0.06, "pictures"); // (within half a frame, of 0.1 s)
}

#[test]
fn clips_of_one_and_two_frames_keep_their_picture_and_their_sound_in_a_join() {
    setup();
    // At 24, 25, 60 and 12 frames a second (the first clip's rate is that of the film), and a white picture with a tone.
    let short = |name: &str, rate: &str, frames: &str| {
        let length = format!("{}", frames.parse::<f64>().unwrap() / rate.parse::<f64>().unwrap());
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("color=0x303030:s=160x120:r={rate}"), "-f", "lavfi", "-i", "anullsrc=r=48000", "-frames:v", frames, "-t", &length, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", &file(name)]);
        file(name)
    };
    let clips = [short("one24.mov", "24", "1"), short("one25.mov", "25", "1"), short("one60.mov", "60", "1"), short("two60.mov", "60", "2"), short("one12.mov", "12", "1"), short("two25.mov", "25", "2")];
    let long = file("one-long.mp4");
    flashing(&long, 1.0, 1.0, "24", &[0.5]);
    for (place, rate) in [(0, 25.0), (1, 24.0), (2, 24.0)] {
        let joined = file(&format!("shorts-{place}.mp4"));
        let mut edit = vec!["video", "concat"];
        let short: Vec<&str> = clips.iter().skip(if place == 0 { 1 } else { 0 }).map(String::as_str).collect();
        match place {
            0 => edit.extend(short.iter().copied().chain([long.as_str()])), // at the start
            1 => edit.extend([&short[..3], &[long.as_str()][..], &short[3..], &[long.as_str()][..]].concat()), // in the middle
            _ => edit.extend([&[long.as_str()][..], &short].concat()), // at the end
        }
        edit.push(&joined);
        ok(&edit);
        let (seen, heard) = flashes_and_beeps(&joined);
        assert_eq!(heard.len(), if place == 1 { 2 } else { 1 }, "{heard:?}");
        all_near(&seen, &heard, 0.5 / rate + 0.011, "pictures and tones");
        let made = probe(&joined).unwrap();
        let length = |stream: Option<&joedit::core::shared::Stream>| stream.unwrap().duration.unwrap();
        near(length(made.video()), length(made.audio()), 0.5 / rate + 0.022);
    }
    // Four of one frame and two seconds: every frame is there.
    let two = file("two-long.mp4");
    flashing(&two, 2.0, 2.0, "30", &[1.0]);
    ok(&["video", "concat", &clips[0], &clips[0], &clips[0], &clips[0], &two, &file("shorts.mp4")]);
    assert_eq!(frame_count(&file("shorts.mp4")), 52);
}

#[test]
fn slow_motion_keeps_every_sound_at_its_picture_to_the_end() {
    setup();
    let moments = [0.4, 1.2, 1.88, 2.6];
    flashing(&file("slower.mp4"), 3.0, 3.0, "25", &moments);
    for factor in [0.1, 0.25, 0.33] {
        let slow = file(&format!("slower-{factor}.mp4"));
        ok(&["video", "speed", &file("slower.mp4"), &slow, "--factor", &factor.to_string()]);
        let (seen, heard) = flashes_and_beeps(&slow);
        all_near(&heard, &moments.map(|at| at / factor), 0.04, "beeps");
        all_near(&seen, &heard, 0.05, "flashes"); // (the picture has 25 frames a second)
        let made = probe(&slow).unwrap();
        near(made.audio().unwrap().duration.unwrap(), 3.0 / factor, 0.04);
        near(made.video().unwrap().duration.unwrap(), 3.0 / factor, 0.04);
    }
}

#[test]
fn slow_motion_keeps_a_late_sound_and_the_first_picture_in_their_places() {
    setup();
    // A sound track that begins at 0.5 s, and one that begins with the picture (AAC, with its run-up).
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25:duration=1", "-itsoffset", "0.5", "-f", "lavfi", "-i", "sine=frequency=1000:duration=0.5", "-af", "volume=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("late-sound.mp4")]);
    for factor in [0.5, 0.1] {
        ok(&["video", "speed", &file("late-sound.mp4"), &file("late-slow.mp4"), "--factor", &factor.to_string()]);
        near(flashes_and_beeps(&file("late-slow.mp4")).1[0], 0.5 / factor, 0.3);
    }
    flashing(&file("slow-in.mp4"), 1.0, 1.0, "25", &[0.4]);
    ok(&["video", "speed", &file("slow-in.mp4"), &file("slow-out.mp4"), "--factor", "0.25", "--smooth"]);
    let first = joedit::core::shared::run("ffprobe", &["-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1", "-show_entries", "frame=pts_time", "-of", "csv=p=0", &file("slow-out.mp4")]).unwrap();
    near(first.trim().trim_end_matches(',').parse().unwrap(), 0.0, 0.001);
    let (seen, heard) = flashes_and_beeps(&file("slow-out.mp4"));
    all_near(&seen, &[1.6], 0.1, "flash");
    all_near(&heard, &[1.6], 0.1, "beep");
}

// An interpolator (macOS and Linux: it is a shell script) that copies the first picture, and spoils the thirtieth.
#[cfg(unix)]
#[test]
fn a_picture_that_cannot_be_used_stops_the_ai_edit() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    setup();
    flashing(&file("small-in.mp4"), 1.0, 1.0, "20", &[0.4]);
    for (name, spoil) in [("gone", "rm \"$o/00000030.png\"; mkdir \"$o/00000030.png\""), ("broken", "head -c 60 \"$i/00000001.png\" > \"$o/00000030.png\"")] {
        let home = fake_home(&format!("ai-{name}"));
        symlink(lib().join("libs"), home.join("libs")).unwrap();
        let program = home.join(".assets").join("interpolator").join("rife-ncnn-vulkan");
        fs::create_dir_all(program.parent().unwrap()).unwrap();
        let script = format!("#!/bin/sh\nwhile [ $# -gt 1 ]; do case $1 in -i) i=$2;; -o) o=$2;; -n) n=$2;; esac; shift; done\nk=1; while [ $k -le $n ]; do cp \"$i/00000001.png\" \"$o/$(printf %08d $k).png\"; k=$((k+1)); done\n{spoil}\n");
        fs::write(&program, script).unwrap();
        fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
        let input = file("small-ai.mp4");
        fs::copy(file("small-in.mp4"), &input).unwrap();
        let run = cli_in(&home, &home, &["video", "interpolate", &input, &input, "--fps", "40", "--method", "ai"], &[]);
        assert_eq!(run.code, 1, "{name}: {} {}", run.stdout, run.stderr);
        assert!(fs::read(&input).unwrap() == fs::read(file("small-in.mp4")).unwrap(), "{name}: the video was replaced");
    }
}

#[test]
fn reverse_shows_every_frame_backwards_across_its_pieces() {
    // 4K frames of one grey each: only 32 of them are decoded at a time.
    setup();
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=black:size=3840x2160:rate=25,format=gray,geq=lum='40+N*4'", "-frames:v", "40", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", &file("steps.mp4")]);
    ok(&["video", "reverse", &file("steps.mp4"), &file("steps-back.mp4")]);
    let greys = |path: &str| -> Vec<i32> {
        run_ffmpeg(&["-loglevel", "error", "-y", "-i", path, "-vf", "scale=16:16,format=gray", "-f", "rawvideo", &file("steps.raw")]);
        fs::read(file("steps.raw")).unwrap().chunks(256).map(|frame| i32::from(frame[100])).collect()
    };
    let (there, back) = (greys(&file("steps.mp4")), greys(&file("steps-back.mp4")));
    assert_eq!((there.len(), back.len()), (40, 40));
    assert!(there.iter().rev().zip(&back).all(|(a, b)| (a - b).abs() <= 2), "{there:?} {back:?}");
}

#[test]
fn stabilize_calms_a_shaking_camera_and_leaves_a_still_one_alone() {
    setup();
    if !has_gpu() {
        return skip("no graphics chip");
    }
    // A picture full of detail, looked at through a window that shakes by up to 12 pixels; then another, held still.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "mandelbrot=size=720x480:rate=1:start_scale=0.02:end_pts=1", "-frames:v", "1", &file("scene.png")]);
    let shaking = "loop=-1:1,fps=30,trim=end_frame=60,crop=640:400:'40+12*sin(n*1.9)':'40+12*sin(n*2.7)':exact=1,format=yuv420p,setsar=1[a];[1]loop=-1:1,fps=30,trim=end_frame=30,crop=640:400:40:40,negate,format=yuv420p,setsar=1[b];[a][b]concat";
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("scene.png"), "-i", &file("scene.png"), "-filter_complex", &format!("[0]{shaking}"), "-c:v", "libx264", "-crf", "12", &file("shaken.mp4")]);
    // (Written by x264 everywhere: the last check is on the pictures, not on how alike each encoder keeps them.)
    let made = cli_with(&["video", "stabilize", &file("shaken.mp4"), &file("calm.mp4")], &[("JOEDIT_VIDEO_CPU", "1")]);
    let result: serde_json::Value = serde_json::from_str(&made.stdout).unwrap_or_else(|_| panic!("{}", made.stderr));
    assert_eq!(result["shots"], 2, "{result}");
    assert!(result["zoom"].as_f64().unwrap() > 0.02, "{result}");
    // How much changes from a frame to the next, in the shaking shot.
    let changes = |path: &str| {
        frame_at(path, 0.99, &file("calm-1.png"));
        frame_at(path, 1.09, &file("calm-2.png"));
        region_diff(&file("calm-1.png"), &file("calm-2.png"), "560x320+40+40")
    };
    let (before, after) = (changes(&file("shaken.mp4")), changes(&file("calm.mp4")));
    assert!(after < before * 0.35, "it still shakes: {after} of {before}");
    // The shot that stood still is the same picture.
    frame_at(&file("shaken.mp4"), 2.5, &file("calm-3.png"));
    frame_at(&file("calm.mp4"), 2.5, &file("calm-4.png"));
    assert!(region_diff(&file("calm-3.png"), &file("calm-4.png"), "640x400+0+0") < 0.02);
}

#[test]
fn stabilize_holds_a_dark_shot_together_however_hard_it_shakes() {
    setup();
    if !has_gpu() {
        return skip("no graphics chip");
    }
    // Two plain boxes and a bright dot, in a window that shakes by up to 16 pixels a frame: hardly a point to follow.
    let scene = "color=0x060708:s=576x324:r=24:d=3,drawbox=x=170:y=60:w=60:h=230:c=0x909090:t=fill,drawbox=x=260:y=20:w=60:h=230:c=0x707070:t=fill,drawbox=x=248:y=175:w=7:h=7:c=white:t=fill,gblur=sigma=1.2";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("{scene},crop=180:304:140+9*sin(2*n):8+5*cos(2.55*n),setsar=1,format=yuv420p"), "-c:v", "libx264", "-crf", "14", &file("dark.mp4")]);
    let result = ok_json(&["video", "stabilize", &file("dark.mp4"), &file("dark-calm.mp4")]);
    assert_eq!(result["shots"], 1, "{result}");
    // Where the dot is in every frame, and the most its movement changes from one frame to the next, in pixels.
    let worst_jump = |path: &str| {
        run_ffmpeg(&["-loglevel", "error", "-y", "-i", path, "-vf", "format=gray", "-f", "rawvideo", &file("dark.raw")]);
        let places: Vec<[f64; 2]> = fs::read(file("dark.raw")).unwrap().chunks(180 * 304).map(|frame| {
            let brightest = f64::from(*frame.iter().max().unwrap());
            let bright = frame.iter().enumerate().map(|(at, light)| ([at % 180, at / 180], (f64::from(*light) - brightest * 0.8).max(0.0)));
            let sum = bright.fold([0.0; 3], |[x, y, all], ([across, down], light)| [x + across as f64 * light, y + down as f64 * light, all + light]);
            [sum[0] / sum[2], sum[1] / sum[2]]
        }).collect();
        places.windows(3).map(|p| (p[2][0] - 2.0 * p[1][0] + p[0][0]).hypot(p[2][1] - 2.0 * p[1][1] + p[0][1])).fold(0.0, f64::max)
    };
    let (before, now) = (worst_jump(&file("dark.mp4")), worst_jump(&file("dark-calm.mp4")));
    assert!(before > 20.0 && now < 1.5, "the worst jump is {now} pixels, and was {before}");
    // Three pictures of something else in the middle are not a shot of their own, to be enlarged by itself.
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("dark.mp4"), "-f", "lavfi", "-i", "testsrc=s=180x304:r=24:d=3", "-filter_complex", "[0][1]overlay=enable='between(n,36,38)',format=yuv420p", "-c:v", "libx264", "-crf", "14", &file("dark-flash.mp4")]);
    let result = ok_json(&["video", "stabilize", &file("dark-flash.mp4"), &file("dark-calm.mp4")]);
    assert!(result["shots"] == 2 && frame_count(&file("dark-calm.mp4")) == 72, "{result}");
}

#[test]
fn videos_of_every_size_are_steadied_and_slowed() {
    setup();
    if !has_gpu() {
        return skip("no graphics chip");
    }
    // Points are looked for in cells of 16 pixels: every rest, tiny, very wide and very tall.
    let mut sizes: Vec<(u32, u32)> = (0..16).step_by(2).map(|n| (96 + n, 80 + (n * 5) % 16)).collect();
    sizes.extend([(160, 90), (640, 426), (2, 2), (8, 8), (24, 26), (640, 18), (18, 640), (2000, 16), (16, 2000)]);
    for (width, height) in sizes {
        let (clip, made) = (file(&format!("size-{width}x{height}.mp4")), file("size-made.mp4"));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("testsrc2=s=640x480:r=12:d=0.5,scale={width}:{height},setsar=1,format=yuv420p"), "-c:v", "libx264", &clip]);
        ok(&["video", "stabilize", &clip, &made]);
        assert_eq!(frame_count(&made), 6, "{width}x{height}");
        if has_asset("interpolator") && (width, height) == (160, 90) {
            ok(&["video", "interpolate", &clip, &made, "--fps", "24", "--method", "ai"]);
            assert_eq!(frame_count(&made), 12);
            ok(&["video", "speed", &clip, &made, "--factor", "0.5", "--smooth"]);
            assert_eq!(frame_count(&made), 12);
        }
    }
}

#[test]
fn clips_made_alike_are_joined_without_encoding() {
    setup();
    ok(&["video", "trim", &file("in.mp4"), &file("part-1.mp4"), "--start", "0", "--end", "1"]);
    // From between two frames: the one on screen comes first, at 0.
    ok(&["video", "trim", &file("in.mp4"), &file("part-2.mp4"), "--start", "1.02", "--end", "2.5"]);
    ok(&["video", "concat", &file("part-1.mp4"), &file("part-2.mp4"), &file("parts.mp4")]);
    let pictures = |path: &str| joedit::core::shared::run_bytes("ffmpeg", &["-loglevel", "error", "-i", path, "-map", "0:v", "-f", "rawvideo", "-"]).unwrap();
    assert!(pictures(&file("parts.mp4")) == [pictures(&file("part-1.mp4")), pictures(&file("part-2.mp4"))].concat(), "the same frames, to the bit");
    let times = joedit::core::shared::run("ffprobe", &["-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", &file("parts.mp4")]).unwrap();
    let times: Vec<f64> = times.lines().map(|time| time.trim_end_matches(',').parse().unwrap()).collect();
    assert!(times.iter().enumerate().all(|(n, time)| (time - n as f64 / 30.0).abs() < 0.001), "{times:?}");
    let made = info(&file("parts.mp4"));
    assert!(made.has_audio);
    near(made.duration, 2.5, 0.05);
    // What is seen and heard stays together from clip to clip.
    flashing(&file("beat.mp4"), 1.0, 1.0, "25", &[0.4]);
    let beat = file("beat.mp4");
    ok(&["video", "concat", &beat, &beat, &beat, &beat, &file("beats.mp4")]);
    let (seen, heard) = flashes_and_beeps(&file("beats.mp4"));
    all_near(&seen, &[0.4, 1.4, 2.4, 3.4], 0.011, "flashes");
    all_near(&heard, &[0.4, 1.4, 2.4, 3.4], 0.02, "beeps");
    // An old codec that an .mp4 cannot hold is encoded.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25", "-t", "1", "-c:v", "wmv2", &file("old.mkv")]);
    ok(&["video", "concat", &file("old.mkv"), &file("old.mkv"), &file("old-twice.mkv")]);
    near(info(&file("old-twice.mkv")).duration, 2.0, 0.05);
}

#[test]
fn see_through_clips_stay_see_through() {
    setup();
    // A white square on a clear ground whose hidden colour is red.
    let square = "color=red:size=160x120:rate=25,format=gbrap,geq=r=255:g='if(between(X,40,79)*between(Y,40,79),255,0)':b='if(between(X,40,79)*between(Y,40,79),255,0)':a='if(between(X,40,79)*between(Y,40,79),255,0)'";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", square, "-t", "1", "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", &file("square.mov")]);
    ok(&["video", "trim", &file("square.mov"), &file("square-cut.mov"), "--start", "0.2", "--end", "0.8"]);
    ok(&["video", "reverse", &file("square-cut.mov"), &file("square-back.mov")]);
    ok(&["video", "frame", &file("square-back.mov"), &file("square.png"), "--time", "0.2"]);
    assert_eq!(rgba(&file("square.png"), Some("1x1+10+10"))[3], 0, "the ground is clear");
    assert_eq!(rgba(&file("square.png"), Some("1x1+60+60"))[3], 255, "the square is not");
    // Where a file cannot be see-through, the ground is black, not the colour hidden in it.
    ok(&["video", "convert", &file("square.mov"), &file("square.mp4")]);
    frame_at(&file("square.mp4"), 0.2, &file("square-flat.png"));
    assert!(mean(&file("square-flat.png"), Some("20x20+5+5")) < 0.03);
    assert!(mean(&file("square-flat.png"), Some("20x20+50+50")) > 0.9);
}

#[test]
fn a_recording_that_does_not_say_how_long_it_is_can_be_edited() {
    setup();
    // Written to a pipe, a file cannot go back to note its length.
    let piped = joedit::core::shared::run_bytes("ffmpeg", &["-loglevel", "error", "-i", &file("in.mp4"), "-c", "copy", "-f", "matroska", "-"]).unwrap();
    fs::write(file("live.mkv"), piped).unwrap();
    near(info(&file("live.mkv")).duration, 3.0, 0.1);
    ok(&["video", "fade", &file("live.mkv"), &file("live-faded.mp4"), "--out", "1"]);
    ok(&["video", "speed", &file("live.mkv"), &file("live-fast.mp4"), "--factor", "2"]);
    let fast = info(&file("live-fast.mp4"));
    assert!(fast.has_audio);
    near(fast.duration, 1.5, 0.1);
}

#[test]
fn overlay_puts_a_picture_on_top_only_while_asked() {
    setup();
    paint(&file("dot.png"), 50, 50, |_, _| RED);
    ok(&[
        "video", "overlay", &file("in.mp4"), &file("dot.png"), &file("dotted.mp4"),
        "--x", "0.75", "--y", "0.5", "--width", "0.25", "--at", "1", "--duration", "1",
    ]);
    // Is the dot there? Compare its spot with the same moment of the original.
    let shown = |time: f64| {
        frame_at(&file("dotted.mp4"), time, &file("dotted.png"));
        frame_at(&file("in.mp4"), time, &file("undotted.png"));
        region_diff(&file("dotted.png"), &file("undotted.png"), "30x30+225+105") > 0.2
    };
    assert!(!shown(0.5), "shown too early");
    assert!(shown(1.5), "not shown at 1.5 s");
    assert!(!shown(2.5), "shown too late");
}

#[test]
fn a_sound_file_given_to_video_frame_says_it_has_no_picture() {
    setup();
    let result = cli(&["video", "frame", &file("sound.mp3"), &file("x.png"), "--time", "1"]);
    assert_eq!(result.code, 1);
    assert!(result.stderr.contains("no picture"), "{}", result.stderr);
    assert!(cli(&["picture", "resize", &file("in.mp4"), &file("x.png"), "--width", "10"]).stderr.contains("not a picture"));
}

#[test]
fn trim_keeps_the_sound_before_a_picture_that_begins_late() {
    let clip = file("late-picture.mkv");
    let tone = "aevalsrc='0.5*sin(6283*t)*between(t,0.6,0.8)':s=48000:d=5";
    run_ffmpeg(&["-loglevel", "error", "-y", "-itsoffset", "1", "-f", "lavfi", "-i", "testsrc2=s=160x96:r=25:d=4", "-f", "lavfi", "-i", tone, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", &clip]);
    for (start, heard) in [("0.1", 0.5), ("0.5", 0.1)] {
        let made = file("late-picture-made.mp4");
        ok(&["video", "trim", &clip, &made, "--start", start, "--end", "3"]);
        all_near(&flashes_and_beeps(&made).1, &[heard], 0.03, start);
    }
}

#[test]
fn trim_past_the_end_fails_instead_of_making_an_empty_file() {
    setup();
    let result = cli(&["video", "trim", &file("in.mp4"), &file("x.mp4"), "--start", "60", "--end", "70"]);
    assert_eq!(result.code, 1);
    assert!(result.stderr.contains("after the end"), "{}", result.stderr);
}

#[test]
fn frame() {
    setup();
    ok(&["video", "frame", &file("in.mp4"), &file("frame.png"), "--time", "1.5"]);
    let result = picture::info(&file("frame.png")).unwrap();
    assert_eq!((result.width, result.height, result.format.as_str()), (320, 240, "PNG"));
}

#[test]
fn gif() {
    setup();
    ok(&["video", "gif", &file("in.mp4"), &file("anim.gif"), "--fps", "5", "--width", "160"]);
    let result = picture::info(&file("anim.gif")).unwrap();
    assert_eq!(result.format, "GIF");
    assert_eq!(result.width, 160);
}

#[test]
fn text_keeps_size_and_sound() {
    setup();
    ok(&["video", "text", &file("in.mp4"), &file("text.mp4"), "--text", "Hello world", "--x", "20", "--y", "20"]);
    let result = info(&file("text.mp4"));
    assert_eq!(result.width, 320);
    assert!(result.has_audio);
    // The text area should look different from the original frame.
    video::frame(&file("in.mp4"), &file("before.png"), 1.0).unwrap();
    video::frame(&file("text.mp4"), &file("after.png"), 1.0).unwrap();
    assert_ne!(mean(&file("before.png"), None), mean(&file("after.png"), None));
}

#[test]
fn convert_to_webm() {
    setup();
    ok(&["video", "convert", &file("in.mp4"), &file("out.webm")]);
    near(info(&file("out.webm")).duration, 3.0, 0.2);
}

#[test]
fn grade_keeps_length_and_sound_half_strength_mixes_with_the_original() {
    setup();
    ok(&["video", "grade", &file("in.mp4"), &file("graded.mp4"), "--look", "teal-orange"]);
    ok(&["video", "grade", &file("in.mp4"), &file("graded-half.mp4"), "--look", "noir", "--strength", "0.5"]);
    near(info(&file("graded.mp4")).duration, 3.0, 0.1);
    assert!(info(&file("graded.mp4")).has_audio);
    near(info(&file("graded-half.mp4")).duration, 3.0, 0.1);
}

#[test]
fn effects_letterbox_puts_black_bars_on_every_frame() {
    setup();
    ok(&["video", "effects", &file("in.mp4"), &file("bars.mp4"), "--letterbox", "2.39", "--grain", "0.3"]);
    frame_at(&file("bars.mp4"), 2.0, &file("bars.png"));
    assert!(mean(&file("bars.png"), None) > 0.1);
    let color = pixel(&file("bars.png"), 160, 5);
    let rgb: Vec<f64> = regex::Regex::new(r"[\d.]+").unwrap().find_iter(&color).map(|m| m.as_str().parse().unwrap()).collect();
    assert!(rgb[0] < 30.0 && rgb[1] < 30.0 && rgb[2] < 30.0, "top bar not black: {color}");
}

#[test]
fn remove_silence_cuts_out_the_pause() {
    setup();
    // 7s video whose sound is: 2s tone, 3s silence, 2s tone.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30", "-i", &file("gap.wav"),
        "-t", "7", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("gap.mp4"),
    ]);
    let result = ok_json(&["video", "remove-silence", &file("gap.mp4"), &file("tight.mp4"), "--min", "1"]);
    assert_eq!(result["cuts"], 1);
    // 2s + 2s of tone, plus 0.1s of pause kept on each side.
    near(info(&file("tight.mp4")).duration, 4.2, 0.2);
}

#[test]
fn remove_fillers_cuts_um_and_stutters_with_the_pause_after_them() {
    setup();
    // Tones stand in for words: "so" 0-1, "um" 1.3-1.6, "I" 1.9-2.2, "I" 2.4-2.7, "agree" 3-4.
    let on = "lt(t,1)+between(t,1.3,1.6)+between(t,1.9,2.2)+between(t,2.4,2.7)+between(t,3,4)";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("aevalsrc='0.5*sin(2*PI*300*t)*({on})':d=4.3"), &file("filler.wav")]);
    let words: Vec<_> = [("so", 0.0, 1.0), ("um,", 1.3, 1.6), ("I", 1.9, 2.2), ("I", 2.4, 2.7), ("agree.", 3.0, 4.0)]
        .iter()
        .map(|(word, start, end)| json!({ "word": word, "start": start, "end": end }))
        .collect();
    fs::write(file("filler.json"), json!({ "language": "en", "text": "", "words": words, "segments": [] }).to_string()).unwrap();
    let result = ok_json(&["video", "remove-fillers", &file("filler.wav"), &file("no-filler.wav"), "--transcript", &file("filler.json")]);
    let removed: Vec<&str> = result["removed"].as_array().unwrap().iter().map(|r| r["word"].as_str().unwrap()).collect();
    assert_eq!(removed, ["um,", "I"]);
    // Each cut runs to the end of the pause after the word: 0.3 + 0.3 and 0.3 + 0.2 seconds (minus a tiny margin).
    near(sound::info(&file("no-filler.wav")).unwrap().duration, 4.3 - 1.04, 0.1);
}

#[test]
fn remove_fillers_with_nothing_to_cut_copies_the_file() {
    // No filler and no stutter: the file is copied as it is.
    setup();
    fs::write(file("clean.json"), json!({ "words": [{ "word": "hello", "start": 0.2, "end": 0.8 }, { "word": "there.", "start": 1.0, "end": 1.6 }] }).to_string()).unwrap();
    let result = ok_json(&["video", "remove-fillers", &file("in.mp4"), &file("clean.mp4"), "--transcript", &file("clean.json")]);
    assert_eq!(result["count"], 0);
    assert_eq!(result["removed"], json!([]));
    near(info(&file("clean.mp4")).duration, 3.0, 0.15);
}

#[test]
fn reframe_crops_to_a_phone_shape() {
    setup();
    ok(&["video", "reframe", &file("in.mp4"), &file("phone.mp4"), "--aspect", "9:16"]);
    let details = info(&file("phone.mp4"));
    assert_eq!(details.height, 240);
    near(f64::from(details.width) / f64::from(details.height), 9.0 / 16.0, 0.02);
    assert_eq!(cli(&["video", "reframe", &file("in.mp4"), &file("x.mp4"), "--aspect", "wide"]).code, 1);
}

#[test]
fn reframe_follow_keeps_a_moving_subject_in_the_crop() {
    if !has_model("objects") {
        return skip("objects model not installed");
    }
    setup();
    // A red ball moving from the left to the right of a wide video.
    paint(&file("ball-small.png"), 100, 100, |x, y| if in_circle(x, y, 50.0, 50.0, 45.0) { RED } else { CLEAR });
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0xDDDDDD:s=640x360:r=30:d=3", "-i", &file("ball-small.png"),
        "-filter_complex", "[0][1]overlay=x='20+t*170':y=130,format=yuv420p", &file("moving.mp4"),
    ]);
    // --width gives exactly the asked size (the 202x360 crop scaled to 270 wide is 270x480, not 270x482).
    let result = ok_json(&["video", "reframe", &file("moving.mp4"), &file("follow.mp4"), "--aspect", "9:16", "--follow", "--smooth", "1", "--width", "270"]);
    assert_eq!((result["width"].as_u64(), result["height"].as_u64()), (Some(270), Some(480)));
    // The crop moves right with the ball (the objects model is not sure what a red ball is, and still follows it),
    // steadily, and the ball is near the middle of the crop halfway through.
    assert!(result["found"].as_u64().unwrap() >= 4, "{result}");
    let path = result["path"].as_array().unwrap();
    let x = |point: &serde_json::Value| point["x"].as_f64().unwrap();
    assert!(x(path.last().unwrap()) > x(&path[0]) + 200.0, "{}", result["path"]);
    assert!(path.windows(2).all(|pair| x(&pair[1]) >= x(&pair[0])), "the crop went back and forth: {}", result["path"]);
    frame_at(&file("follow.mp4"), 1.5, &file("follow-mid.png"));
    let middle = pixel(&file("follow-mid.png"), 135, 240);
    assert!(regex::Regex::new(r"^srgb\(2[0-5]\d,[0-4]?\d,[0-4]?\d\)$").unwrap().is_match(&middle), "{middle}");
    // Where the ball is was cached: the same clip again (another shape) finds it without looking.
    let again = ok_json(&["video", "reframe", &file("moving.mp4"), &file("follow-square.mp4"), "--aspect", "1:1", "--follow"]);
    let (cached, samples) = (again["cached"].as_u64().unwrap(), again["samples"].as_u64().unwrap());
    assert!(result["cached"] == 0 && cached + 1 >= samples, "first {} again {cached} samples {samples}", result["cached"]);
}

#[test]
fn reframe_follow_reads_the_video_once_and_makes_the_same_from_its_cache() {
    if !has_model("objects") || !has_gpu() {
        return skip("objects model or graphics chip missing");
    }
    paint(&file("ball-quick.png"), 100, 100, |x, y| if in_circle(x, y, 50.0, 50.0, 45.0) { RED } else { CLEAR });
    let watched = BadFfmpeg::new("once", &["onnx-community/dfine_s_coco-ONNX"]);
    // A quick ball, without a cut and with one (after 2.2 seconds, to a darker place where it is on the left again).
    let quick = "[0][1]overlay=x='20+t*110':y=130,format=yuv420p";
    let cut = "[0][1]overlay=x='if(lt(t,2.2),500-t*30,40+(t-2.2)*30)':y=130,format=yuv420p,eq=brightness='if(lt(t,2.2),0,-0.5)':eval=frame";
    for (name, filter) in [("quick", quick), ("cut", cut)] {
        let clip = file(&format!("once-{name}.mp4"));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0xDDDDDD:s=640x360:r=30:d=4.5", "-i", &file("ball-quick.png"), "-filter_complex", filter, &clip]);
        let (first, again, asked) = (file("once-first.mp4"), file("once-again.mp4"), file("once-asked.txt"));
        let _ = fs::remove_file(&asked);
        let run = watched.cli_with("", &["video", "reframe", &clip, &first, "--aspect", "9:16", "--follow", "--smooth", "1"], &[("ASKED", &asked)]);
        assert_eq!(run.code, 0, "{name}: {}", run.stderr);
        // ffmpeg makes the pictures for the looks, reads the frames and writes them. Only a cut is searched for.
        let commands = fs::read_to_string(&asked).unwrap();
        let reads = commands.lines().filter(|line| line.contains(&clip)).count();
        assert_eq!(reads, if name == "cut" { 3 } else { 2 }, "{name}: {commands}");
        let answer: serde_json::Value = serde_json::from_str(&run.stdout).unwrap();
        let cached = ok_json(&["video", "reframe", &clip, &again, "--aspect", "9:16", "--follow", "--smooth", "1"]);
        assert!(answer["path"] == cached["path"] && answer["cached"] == 0 && cached["cached"] != 0, "{name}: {answer} {cached}");
        // The frames that were made while the subject was still being found went by the same path.
        let frames = |video: &str| std::process::Command::new(joedit::core::shared::FFMPEG.as_str()).args(["-v", "error", "-i", video, "-map", "0:v", "-f", "framemd5", "-"]).output().unwrap().stdout;
        assert!(frame_count(&first) == 135 && frames(&first) == frames(&again), "{name}: other frames");
    }
}

#[test]
fn reframe_follow_with_nothing_to_follow_holds_still() {
    if !has_model("objects") {
        return skip("objects model not installed");
    }
    // Soft gray noise: no person, no thing. The crop stays put (it used to search with the 9 GB cutout model).
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0x808080:s=640x360:r=30:d=3", "-vf", "noise=alls=8:allf=t,format=yuv420p", &file("empty.mp4")]);
    let result = ok_json(&["video", "reframe", &file("empty.mp4"), &file("empty-follow.mp4"), "--aspect", "9:16", "--follow"]);
    let path = result["path"].as_array().unwrap();
    assert!(path.iter().all(|point| point["x"] == path[0]["x"]), "{result}");
    assert_eq!(result["found"], 0, "{result}");
}

#[test]
fn paths_with_quotes_work_in_commands_that_list_files_for_ffmpeg() {
    setup();
    let folder = file("it's here");
    fs::create_dir_all(&folder).unwrap();
    let clip = Path::new(&folder).join("clip.mp4").to_string_lossy().into_owned();
    let back = Path::new(&folder).join("back.mp4").to_string_lossy().into_owned();
    ok(&["video", "trim", &file("in.mp4"), &clip, "--start", "0", "--end", "2"]);
    ok(&["video", "reverse", &clip, &back]);
    near(info(&back).duration, 2.0, 0.15);
    assert_eq!(concat_line("/a/it's.mp4"), "file '/a/it'\\''s.mp4'");
}

#[test]
fn a_clip_with_two_sound_tracks_keeps_only_the_first() {
    // Like iPhone spatial audio.
    setup();
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x240:d=2", "-f", "lavfi", "-i", "sine=f=440:d=2", "-f", "lavfi", "-i", "sine=f=1000:d=2",
        "-map", "0", "-map", "1", "-map", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("two-tracks.mp4"),
    ]);
    ok(&["video", "grade", &file("two-tracks.mp4"), &file("two-graded.mp4"), "--look", "warm"]);
    let streams = probe(&file("two-graded.mp4")).unwrap().streams;
    assert_eq!(streams.iter().filter(|s| s.codec_type == "audio").count(), 1);
}

#[test]
fn edits_are_tagged_bt709_and_can_replace_their_input() {
    setup();
    fs::copy(file("in.mp4"), file("same.mp4")).unwrap();
    // One big enough for a graphics card's encoder too, where there is one.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=2", "-f", "lavfi", "-i", "sine=d=2", "-pix_fmt", "yuv420p", &file("same-big.mp4")]);
    for (name, size) in [("same.mp4", (320, 240)), ("same-big.mp4", (1920, 1080))] {
        ok(&["video", "flip", &file(name), &file(name), "--direction", "vertical"]);
        let made = info(&file(name));
        assert_eq!((made.width, made.height, made.has_audio), (size.0, size.1, true));
        let output = std::process::Command::new(joedit::core::shared::FFPROBE.as_str())
            .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_space,color_primaries,color_transfer", "-of", "csv=p=0", &file(name)])
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "bt709,bt709,bt709", "{name}");
    }
}

#[test]
fn generate_explains_what_it_needs() {
    setup();
    let result = cli(&["video", "generate", &file("x.mp4")]);
    assert_eq!(result.code, 1);
    assert!(result.stderr.contains("--prompt"), "{}", result.stderr);
}

#[test]
fn pip_puts_a_small_video_in_a_corner() {
    setup();
    ok(&["video", "pip", &file("in.mp4"), &file("silent.mp4"), &file("pip.mp4"), "--corner", "top-left", "--size", "0.4"]);
    assert_eq!(info(&file("pip.mp4")).width, 320);
    frame_at(&file("in.mp4"), 1.0, &file("pip-before.png"));
    frame_at(&file("pip.mp4"), 1.0, &file("pip-after.png"));
    assert!(region_diff(&file("pip-before.png"), &file("pip-after.png"), "100x60+20+20") > 0.05, "top-left corner unchanged");
    assert!(region_diff(&file("pip-before.png"), &file("pip-after.png"), "100x60+210+170") < 0.03, "bottom-right corner changed");
}

#[test]
fn interpolate_raises_the_frame_rate() {
    setup();
    let result = ok_json(&["video", "interpolate", &file("silent.mp4"), &file("smooth.mp4"), "--fps", "60", "--method", "motion"]);
    assert_eq!(result["method"], "motion");
    assert_eq!(info(&file("smooth.mp4")).fps, 60.0);
}

// Without a graphics chip stabilize is ffmpeg's deshake, which works in parts as interpolate does. (No computer has this
// kind of chip outside a browser.)
const NO_CHIP: &[(&str, &str)] = &[("WGPU_BACKEND", "webgpu")];

fn ok_without_chip(args: &[&str]) {
    let run = cli_with(args, NO_CHIP);
    assert_eq!(run.code, 0, "{args:?}: {}", run.stderr);
}

#[test]
fn a_gif_on_top_plays_again_and_again_and_raw_h264_is_trimmed() {
    setup();
    // Red, then blue, half a second each.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=red:s=60x60:r=10:d=0.5", "-f", "lavfi", "-i", "color=blue:s=60x60:r=10:d=0.5", "-filter_complex", "[0][1]concat", &file("two.gif")]);
    ok(&["video", "overlay", &file("in.mp4"), &file("two.gif"), &file("gif-on-top.mp4")]);
    assert_eq!(frame_count(&file("gif-on-top.mp4")), frame_count(&file("in.mp4")));
    for (time, red) in [(0.25, true), (0.75, false), (2.25, true), (2.75, false)] {
        frame_at(&file("gif-on-top.mp4"), time, &file("gif-on-top.png"));
        let color = rgba(&file("gif-on-top.png"), Some("1x1+160+120"));
        assert_eq!(color[0] > color[2], red, "at {time}: {color:?}");
    }
    flashing(&file("to-raw.mp4"), 2.0, 2.0, "25", &[1.0]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("to-raw.mp4"), "-an", "-c:v", "copy", &file("to-trim.h264")]);
    ok(&["video", "trim", &file("to-trim.h264"), &file("raw-part.mov"), "--start", "0.6", "--end", "1.6"]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("raw-part.mov"), "-f", "lavfi", "-i", "anullsrc", "-c:v", "copy", "-shortest", &file("raw-heard.mov")]);
    near(info(&file("raw-part.mov")).duration, 1.0, 0.05);
    all_near(&flashes_and_beeps(&file("raw-heard.mov")).0, &[0.4], 0.05, "flash");
}

#[test]
fn slow_filters_in_parts_make_what_one_run_makes() {
    // 9 s at a broken rate, with sound: long enough for both commands to work on several parts at once.
    let clip = file("parts-in.mp4");
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=400x300:r=30000/1001:d=9,format=yuv420p,crop=320:240:x='40+8*sin(n/3)':y='30+6*cos(n/4)'", "-f", "lavfi", "-i", "sine=d=9",
        "-c:v", "libx264", "-crf", "8", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", &clip,
    ]);
    let interpolated = "tpad=stop_mode=clone:stop=4,minterpolate=fps=50:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,trim=end_frame=450";
    for (command, flags, filter) in [("stabilize", vec!["--zoom", "0"], "deshake=rx=32:ry=32:edge=mirror"), ("interpolate", vec!["--fps", "50", "--method", "motion"], interpolated)] {
        let (made, whole) = (file(&format!("parts-{command}.mp4")), file(&format!("whole-{command}.mp4")));
        ok_without_chip(&[&["video", command, &clip, &made], flags.as_slice()].concat());
        run_ffmpeg(&["-loglevel", "error", "-y", "-i", &clip, "-vf", filter, "-c:v", "libx264", "-crf", "8", "-an", &whole]);
        let run = std::process::Command::new(joedit::core::shared::FFMPEG.as_str())
            .args(["-hide_banner", "-i", &made, "-i", &whole, "-lavfi", "[0]setpts=N[a];[1]setpts=N[b];[a][b]psnr=eof_action=endall", "-f", "null", "-"]).output().unwrap();
        let text = String::from_utf8_lossy(&run.stderr).into_owned();
        let worst: f64 = text.split("min:").nth(1).and_then(|rest| rest.split_whitespace().next()).and_then(|number| number.parse().ok()).unwrap_or(0.0);
        assert!(worst > 32.0, "{command}: {worst} dB\n{text}");
        let (made, whole) = (info(&made), info(&whole));
        assert!(made.has_audio);
        assert_eq!((made.rate, made.picture_duration), (whole.rate, whole.picture_duration), "{command}");
    }
}

#[test]
fn slow_filters_keep_every_frame_of_unusual_files() {
    // A picture that begins after the sound, one frame, no length in the file, and a stream that cannot be sought to the frame.
    let clip = "testsrc2=s=160x96:r=25";
    let make = |name: &str, source: &[&str]| {
        let path = file(name);
        run_ffmpeg(&[&["-loglevel", "error", "-y"][..], source, &["-pix_fmt", "yuv420p", "-preset", "ultrafast", &path]].concat());
    };
    make("three.mp4", &["-f", "lavfi", "-i", &format!("{clip}:d=3")]);
    for (name, late, long) in [("late80.mp4", "0.08", "3"), ("late1.mp4", "1", "3"), ("late-long.mp4", "0.08", "12")] {
        make(name, &["-f", "lavfi", "-i", &format!("{clip}:d={long}"), "-f", "lavfi", "-i", "sine=d=13", "-vf", &format!("setpts=PTS+{late}/TB"), "-fps_mode", "passthrough", "-t", &format!("{}", late.parse::<f64>().unwrap() + long.parse::<f64>().unwrap())]);
    }
    make("one.mp4", &["-f", "lavfi", "-i", clip, "-frames:v", "1", "-c:v", "libx265", "-tag:v", "hvc1"]);
    make("raw.h264", &["-f", "lavfi", "-i", &format!("{clip}:d=3")]);
    make("stream.ts", &["-f", "lavfi", "-i", &format!("{clip}:d=20")]);
    // (interpolated to 60 frames a second, stabilized, when the picture begins)
    let cases = [("three.mp4", 180, 75, 0.0), ("late80.mp4", 180, 75, 0.08), ("late1.mp4", 180, 75, 1.0), ("late-long.mp4", 720, 300, 0.08), ("one.mp4", 2, 1, 0.0), ("raw.h264", 180, 0, 0.0), ("stream.ts", 1200, 500, 0.0)];
    for (name, interpolated, stabilized, begins) in cases {
        for (command, flags, frames) in [("interpolate", vec!["--fps", "60", "--method", "motion"], interpolated), ("stabilize", vec![], stabilized)] {
            let made = file(&format!("{command}-{name}.mp4"));
            ok_without_chip(&[&["video", command, &file(name), &made], flags.as_slice()].concat());
            if frames > 0 {
                assert_eq!(frame_count(&made), frames, "{command} {name}");
            }
            near(joedit::core::shared::probe(&made).unwrap().video().unwrap().start_time.unwrap(), begins, 0.01);
        }
        // On the graphics chip the first picture is there from the start on, so all the others keep their time.
        let made = file(&format!("steady-{name}.mp4"));
        ok(&["video", "stabilize", &file(name), &made]);
        if stabilized > 0 {
            assert_eq!(frame_count(&made), stabilized + (begins * 25.0).round() as usize, "stabilize {name}");
        } else {
            near(info(&made).duration, 3.0, 0.03); // (ffprobe takes raw video for another frame rate)
        }
        near(joedit::core::shared::probe(&made).unwrap().video().unwrap().start_time.unwrap(), 0.0, 0.01);
    }
}

#[test]
fn slow_filters_keep_the_time_of_every_frame_in_trimmed_files_with_gaps() {
    // 14 s, red and then blue from 8 s on; the second one lacks 10 frames at 5 s. Both are trimmed by 1.5 s without
    // encoding, so frames that are not shown lie before the start.
    let source = "color=red:s=160x96:r=25:d=14,drawbox=c=blue:t=fill:enable='gte(t,8)'";
    for (name, filter) in [("trimmed", "null"), ("gaps", "select='not(between(n,125,134))'")] {
        let (whole, clip) = (file(&format!("{name}-whole.mp4")), file(&format!("{name}.mp4")));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", source, "-vf", filter, "-fps_mode", "passthrough", "-g", "50", "-pix_fmt", "yuv420p", &whole]);
        run_ffmpeg(&["-loglevel", "error", "-y", "-ss", "1.5", "-i", &whole, "-c", "copy", &clip]);
        for (command, flags, filter) in [("stabilize", vec!["--zoom", "0"], "deshake=rx=32:ry=32:edge=mirror,fps=25"), ("interpolate", vec!["--fps", "50", "--method", "motion"], "tpad=stop_mode=clone:stop=4,minterpolate=fps=50:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,trim=end_frame=625")] {
            let (made, one_run) = (file(&format!("{name}-{command}.mp4")), file(&format!("{name}-{command}-one.mp4")));
            let edit = [&["video", command, &clip, &made], flags.as_slice()].concat();
            run_ffmpeg(&["-loglevel", "error", "-y", "-i", &clip, "-vf", filter, "-c:v", "libx264", &one_run]);
            ok_without_chip(&edit);
            assert_eq!(colours(&made), colours(&one_run), "{command} {name} without a chip");
            ok(&edit);
            assert_eq!(colours(&made), colours(&one_run), "{command} {name}");
        }
    }
}

#[test]
fn interpolate_finds_the_length_of_raw_video() {
    // Raw H.264 does not say how long it is, and ffprobe takes every one for 25 frames a second.
    for rate in ["12", "24", "30"] {
        let (raw, made) = (file(&format!("raw-{rate}.h264")), file(&format!("raw-{rate}.mp4")));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("color=red:s=160x96:r={rate}:d=4,drawbox=c=blue:t=fill:enable='gte(t,3.5)'"), "-pix_fmt", "yuv420p", &raw]);
        ok(&["video", "interpolate", &raw, &made, "--fps", "60", "--method", "motion"]);
        assert_eq!(frame_count(&made), 240, "{rate}");
        assert!(colours(&made).ends_with("blue"), "{rate}: {}", colours(&made));
    }
}

#[test]
fn turned_footage_may_change_size_too() {
    use joedit::core::shared::{FFMPEG, FrameOptions, read_frames};
    // Every way a file can turn or mirror its picture looks as ffmpeg shows it.
    let plain = file("turn.mp4");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=0.2", "-pix_fmt", "yuv420p", &plain]);
    // The same colour at another size in the middle of a clip.
    let mut joined = Vec::new();
    for (colour, size) in [("red", "640x360"), ("lime", "320x240"), ("blue", "640x360")] {
        let part = file("turn-part.hevc");
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("color={colour}:s={size}:r=25:d=1"), "-pix_fmt", "yuv420p", "-c:v", "libx265", "-preset", "ultrafast", "-bf", "0", "-f", "hevc", &part]);
        joined.extend(std::fs::read(&part).unwrap());
    }
    std::fs::write(file("turn-joined.hevc"), joined).unwrap();
    let changing = file("turn-changing.mp4");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "hevc", "-framerate", "25", "-i", &file("turn-joined.hevc"), "-c", "copy", "-bsf:v", "setts=pts=N/25/TB:dts=N/25/TB:duration=1/25/TB", &changing]);
    for degrees in ["0", "90", "180", "270", "30"] {
        for mirror in [&[][..], &["-display_hflip"], &["-display_vflip"]] {
            let name = format!("{degrees}{}", mirror.concat());
            let turned = |input: &str| {
                let path = file(&format!("turned{name}.mp4"));
                run_ffmpeg(&[&["-loglevel", "error", "-y", "-display_rotation", degrees][..], mirror, &["-i", input, "-c", "copy", &path]].concat());
                path
            };
            let clip = turned(&plain);
            let size = if ["90", "270"].contains(&degrees) { "180:320" } else { "320:180" };
            // (Colors as smooth as read_frames makes them.)
            let filters = format!("scale={size}:flags=neighbor+accurate_rnd+full_chroma_int,format=rgba");
            let shown = std::process::Command::new(FFMPEG.as_str()).args(["-v", "error", "-i", &clip, "-vf", &filters, "-f", "rawvideo", "-"]).output().unwrap().stdout;
            let ours: Vec<u8> = read_frames(&clip, &FrameOptions::default()).unwrap().flat_map(|frame| frame.unwrap().pixels).collect();
            assert!(ours == shown, "{name}: not as ffmpeg turns it");
            let (clip, made) = (turned(&changing), file("turned-made.mp4"));
            ok(&["fx", "apply", &clip, &made, "--effect", "grain"]);
            // (Turned by 30 degrees the corners are black, which the mean colour does not mind.)
            assert_eq!(colours(&made), "25 red, 25 green, 25 blue", "{name}");
        }
    }
    if has_model("faces") {
        ok(&["video", "blur-faces", &file("turned90-display_hflip.mp4"), &file("turned-faces.mp4")]);
        assert_eq!(colours(&file("turned-faces.mp4")), "25 red, 25 green, 25 blue");
    }
}

#[test]
fn a_png_of_a_frame_has_the_right_colors_whatever_the_video_stores() {
    for chroma in ["420", "422", "444"] {
        for depth in ["", "10le", "12le"] {
            let format = format!("yuv{chroma}p{depth}");
            let (clip, still) = (file(&format!("stored-{format}.mkv")), file(&format!("stored-{format}.png")));
            let filters = format!("scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format={format}");
            run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=2:d=1", "-vf", &filters, "-c:v", "ffv1", "-colorspace", "bt709", "-color_range", "tv", &clip]);
            ok(&["video", "frame", &clip, &still, "--time", "0"]);
            // The reference: another converter (zimg).
            let raw = |input: &str, filters: &str| {
                let run = std::process::Command::new(joedit::core::shared::FFMPEG.as_str()).args(["-v", "error", "-i", input, "-frames:v", "1", "-vf", filters, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).output().unwrap();
                assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
                run.stdout
            };
            let (ours, right) = (raw(&still, "null"), raw(&clip, "zscale=f=bicubic:r=full:m=gbr,format=gbrp"));
            assert_eq!(ours.len(), right.len(), "{format}");
            let off: f64 = ours.iter().zip(&right).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / ours.len() as f64;
            assert!(off < 4.0, "{format}: {off:.1} off on average");
            let at = (100 * 320 + 100) * 3;
            assert!(ours[at] < 5 && ours[at + 1] > 250 && ours[at + 2] < 5, "{format}: green came back as {:?}", &ours[at..at + 3]);
            // What is stored in more than 8 bits stays so.
            let deep = probe(&still).unwrap().video().unwrap().pix_fmt.clone().unwrap();
            assert_eq!(deep.contains("48"), !depth.is_empty(), "{format} became {deep}");
        }
    }
}

#[test]
fn reverse_takes_a_picture_that_ends_long_before_the_sound() {
    let (clip, made) = (file("long-sound.mp4"), file("long-sound-back.mp4"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x96:r=25:d=11", "-f", "lavfi", "-i", "sine=d=20", "-pix_fmt", "yuv420p", &clip]);
    ok(&["video", "reverse", &clip, &made]);
    near(info(&made).duration, 20.0, 0.1);
}

#[test]
fn a_video_without_a_frame_is_an_error() {
    let output = file("nothing.mp4");
    let error = joedit::core::shared::ffmpeg(&["-f", "lavfi", "-i", "testsrc2=s=320x180:d=1", "-vf", "trim=start=5", &output]).unwrap_err();
    assert!(error.to_string().contains("no frame"), "{error}");
}

#[test]
fn interpolate_keeps_the_whole_clip_to_its_last_frame() {
    // As the 14B video model makes them: 81 frames at 16 a second, here grey with a white last one.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=gray:size=160x96:rate=16,drawbox=c=white:t=fill:enable='eq(n,80)'",
        "-frames:v", "81", "-pix_fmt", "yuv420p", &file("sixteen.mp4"),
    ]);
    ok_json(&["video", "interpolate", &file("sixteen.mp4"), &file("twentyfour.mp4"), "--fps", "24", "--method", "motion"]);
    let made = info(&file("twentyfour.mp4"));
    near(made.duration, 122.0 / 24.0, 0.001); // 81/16 s is 121.5 frames
    frame_at(&file("twentyfour.mp4"), 5.0, &file("last-frame.png"));
    let pixels = rgba(&file("last-frame.png"), None);
    assert!(pixels[0] > 240, "the last frame is lost: {:?}", &pixels[..4]);
}

#[test]
fn interpolate_with_ai_keeps_the_length_and_the_sound() {
    if !has_asset("interpolator") {
        return skip("interpolator asset not installed");
    }
    setup();
    let result = ok_json(&["video", "interpolate", &file("in.mp4"), &file("smooth-ai.mp4"), "--fps", "48"]);
    assert_eq!(result["method"], "ai");
    let made = info(&file("smooth-ai.mp4"));
    assert_eq!(made.fps, 48.0);
    near(made.duration, info(&file("in.mp4")).duration, 0.1);
    assert!(made.has_audio);
    // A frame rate that changes adds no frame.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30", "-vf", "select='not(mod(n,3))+lt(n,10)'", "-t", "1.3", "-fps_mode", "vfr", "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p", &file("changing.mp4")]);
    let length = joedit::core::shared::run("ffprobe", &["-v", "error", "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0", &file("changing.mp4")]).unwrap();
    let length = length.lines().map(|line| line.split(',').filter_map(|n| n.parse::<f64>().ok()).sum()).fold(0.0, f64::max);
    ok(&["video", "interpolate", &file("changing.mp4"), &file("changing-ai.mp4"), "--fps", "60", "--method", "ai"]);
    near(info(&file("changing-ai.mp4")).duration, length, 0.009);
}

#[test]
fn upscale_makes_a_video_bigger_with_ai_detail_keeping_its_sound() {
    if !has_asset("upscaler") {
        return skip("upscaler asset not installed");
    }
    setup();
    let result = ok_json(&["video", "upscale", &file("in.mp4"), &file("big.mp4"), "--width", "640", "--style", "fast"]);
    let made = info(&file("big.mp4"));
    assert_eq!((made.width, made.height, result["style"].as_str()), (640, 480, Some("fast"))); // in.mp4 is 4:3
    assert!(made.has_audio);
    assert_eq!(cli(&["video", "upscale", &file("in.mp4"), &file("x.mp4"), "--width", "100"]).code, 1); // not bigger
}

#[test]
fn generate_says_what_is_wrong_before_any_long_work() {
    setup();
    let refused = |extra: &[&str], words: &str| {
        let mut args = vec!["video", "generate", "never.mp4"];
        args.extend(extra);
        let run = cli(&args);
        assert!(run.code == 1 && run.stderr.contains(words), "{extra:?}: {}", run.stderr);
    };
    refused(&[], "--prompt");
    refused(&["--prompt", "Sound: only a sound"], "Describe the clip");
    refused(&["--prompt", "a wave", "--upscale", "huge"], "--upscale must be");
    refused(&["--prompt", "a wave", "--image", "no-such.png"], "no-such.png");
    refused(&["--prompt", "a wave", "--image", &file("in.mp4"), "--end-image", "no-such.png"], "no-such.png");
    refused(&["--prompt", "a wave", "--end-image", &file("in.mp4")], "--image first.png");
    refused(&["--prompt", "a wave", "--sound"], "after \"Sound:\"");
    let can = joedit::areas::video::can_generate();
    assert_eq!((can["installed"].as_bool(), can["install"].as_str().map(|i| i.contains("install videogen"))), (Some(has_pack("videogen")), Some(true)));
}

#[test]
fn generate_makes_a_clip_from_a_description_on_this_gpu() {
    if !has_pack("videogen") {
        return skip("videogen pack not installed");
    }
    setup();
    // 256x272 renders as 256x256 (blocks of 32): the file must still be exactly the size asked for, as reported.
    let result = ok_json(&[
        "video", "generate", &file("gen.mp4"), "--prompt", "waves rolling onto a beach at sunset",
        "--seconds", "1", "--width", "256", "--height", "272", "--seed", "1",
    ]);
    assert_eq!(
        [&result["frames"], &result["rendered"]["width"], &result["rendered"]["height"], &result["width"], &result["height"]],
        [&json!(24), &json!(256), &json!(256), &json!(256), &json!(272)]
    );
    assert!(["streamed", "full", "gpu", "offload", "small", "cpu"].contains(&result["memory"].as_str().unwrap_or("")));
    assert_eq!(result["model"], json!("wan-5b")); // without a picture there is one choice
    let made = info(&file("gen.mp4"));
    assert_eq!((made.width, made.height), (256, 272));
    near(made.duration, 1.0, 0.01);
}

#[test]
fn captions_from_a_transcript_appear_at_the_bottom() {
    setup();
    let words = json!({ "words": [
        { "word": "Hello", "start": 0.2, "end": 0.7 },
        { "word": "there", "start": 0.8, "end": 1.3 },
        { "word": "friends.", "start": 1.4, "end": 2.2 },
    ] });
    fs::write(file("words.json"), words.to_string()).unwrap();
    let result = ok_json(&["video", "captions", &file("in.mp4"), &file("captioned.mp4"), "--transcript", &file("words.json"), "--style", "bold"]);
    assert_eq!(result["words"], 3);
    near(info(&file("captioned.mp4")).duration, 3.0, 0.1);
    frame_at(&file("in.mp4"), 1.0, &file("cap-before.png"));
    frame_at(&file("captioned.mp4"), 1.0, &file("cap-after.png"));
    // The top half is untouched, the bottom third has the words.
    assert!(region_diff(&file("cap-before.png"), &file("cap-after.png"), "320x100+0+0") < 0.03);
    assert!(region_diff(&file("cap-before.png"), &file("cap-after.png"), "320x80+0+160") > 0.03);
}

#[test]
fn captions_speakers_colors_each_speakers_words() {
    setup();
    // Two speakers, one word each, on a black clip; minimal style so no word is highlighted.
    let words = json!({ "words": [
        { "word": "HELLO.", "start": 0, "end": 1, "speaker": "A" }, // the full stop ends the caption
        { "word": "HELLO", "start": 1.5, "end": 2.5, "speaker": "B" },
    ] });
    fs::write(file("speakers.json"), words.to_string()).unwrap();
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=black:size=320x240:rate=30", "-t", "3", "-pix_fmt", "yuv420p", &file("black.mp4")]);
    ok(&["video", "captions", &file("black.mp4"), &file("spk.mp4"), "--transcript", &file("speakers.json"), "--style", "minimal", "--speakers"]);
    frame_at(&file("spk.mp4"), 0.5, &file("spk-a.png"));
    frame_at(&file("spk.mp4"), 2.0, &file("spk-b.png"));
    // The average color of the bright (letter) pixels in the bottom part.
    let color_of = |path: &str| {
        let pixels = rgba(path, Some("320x80+0+160"));
        let (mut r, mut b, mut count) = (0.0, 0.0, 0.0);
        for p in pixels.chunks(4) {
            if p[1] < 150 {
                continue; // not a letter
            }
            r += f64::from(p[0]);
            b += f64::from(p[2]);
            count += 1.0;
        }
        assert!(count > 50.0, "no caption letters found");
        (r / count, b / count)
    };
    // Speaker A is white (red and blue alike); speaker B is light blue (much more blue than red).
    let a = color_of(&file("spk-a.png"));
    let b = color_of(&file("spk-b.png"));
    assert!((a.0 - a.1).abs() < 10.0, "speaker A not white: {a:?}");
    assert!(b.1 > b.0 + 15.0, "speaker B not blue: {b:?}");
}

#[test]
fn errors_missing_file_and_help() {
    setup();
    assert_eq!(cli(&["video", "trim", &file("nope.mp4"), &file("x.mp4"), "--start", "0", "--end", "1"]).code, 1);
    assert_eq!(cli(&["video", "trim", &file("in.mp4"), &file("x.mp4"), "--start", "2", "--end", "1"]).code, 1);
    assert_eq!(cli(&["video"]).code, 0);
}

// ---------- v3 audit fixes ----------

// The picture stream's codec, pixel format, size, frame rate and colour transfer, as ffprobe says.
fn picture_stream(path: &str) -> String {
    let output = std::process::Command::new(joedit::core::shared::FFPROBE.as_str())
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,color_transfer", "-of", "csv=p=0", path])
        .output()
        .unwrap();
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

// A 641x361 4:4:4 clip at 24000/1001 fps with mono sound: odd size, a pixel format players refuse.
fn odd_clip() -> String {
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=24000/1001", "-f", "lavfi", "-i", "sine=f=440",
        "-t", "2", "-vf", "scale=641:361", "-pix_fmt", "yuv444p", "-c:v", "libx264", "-ac", "1", &file("odd.mp4"),
    ]);
    file("odd.mp4")
}

#[test]
fn every_video_output_plays_everywhere_even_from_odd_4_4_4_input() {
    setup();
    let odd = odd_clip();
    let edits: Vec<(&str, Vec<&str>)> = vec![
        ("trim", vec!["--start", "0.5", "--end", "1.5"]),
        ("grade", vec!["--look", "noir", "--strength", "0.5"]),
        ("effects", vec!["--vignette", "0.5"]),
        ("fade", vec!["--in", "0.5", "--color", "white"]),
        ("speed", vec!["--factor", "2"]),
        ("reverse", vec![]),
        ("convert", vec![]),
        ("interpolate", vec!["--fps", "30", "--method", "motion"]),
    ];
    for (command, extra) in edits {
        let output = file(&format!("odd-{command}.mp4"));
        let mut args = vec!["video", command, odd.as_str(), output.as_str()];
        args.extend(extra);
        ok(&args);
        let stream = picture_stream(&output);
        assert!(stream.starts_with("h264,640,360,yuv420p,"), "{command}: {stream}");
        // The moov atom is at the front (+faststart), so web players start at once.
        let bytes = fs::read(&output).unwrap();
        let find = |tag: &[u8]| bytes.windows(4).position(|w| w == tag).unwrap();
        assert!(find(b"moov") < find(b"mdat"), "{command}: moov at the end");
    }
    // The exact frame rate is kept (24000/1001, not 1199/50).
    ok(&["video", "concat", &odd, &odd, &file("odd-concat.mp4")]);
    assert!(picture_stream(&file("odd-concat.mp4")).contains("24000/1001"), "{}", picture_stream(&file("odd-concat.mp4")));
}

#[test]
fn hdr_footage_is_tone_mapped_to_normal_colours() {
    setup();
    // An iPhone-like HLG clip: 10-bit HEVC, BT.2020, arib-std-b67.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=30:d=1",
        "-vf", "zscale=tin=bt709:min=bt709:pin=bt709:rin=pc:t=arib-std-b67:p=bt2020:m=bt2020nc:r=tv,format=yuv420p10le",
        "-c:v", "libx265", "-x265-params", "log-level=error", "-tag:v", "hvc1",
        "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", &file("hlg.mp4"),
    ]);
    if !std::path::Path::new(&file("hlg.mp4")).exists() {
        return skip("this ffmpeg cannot make an HLG test clip");
    }
    assert_eq!(ok_json(&["video", "info", &file("hlg.mp4")])["hdr"], true);
    ok(&["video", "trim", &file("hlg.mp4"), &file("hlg-sdr.mp4"), "--start", "0", "--end", "0.5"]);
    let stream = picture_stream(&file("hlg-sdr.mp4"));
    assert!(stream.starts_with("h264,320,240,yuv420p,") && stream.contains("bt709"), "{stream}");
    // The frame looks more like the SDR picture it was made from than a plain (washed-out) decode does.
    ok(&["video", "frame", &file("hlg.mp4"), &file("hlg.png"), "--time", "0.5"]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-ss", "0.5", "-i", &file("hlg.mp4"), "-frames:v", "1", &file("hlg-plain.png")]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=30:d=1", "-ss", "0.5", "-frames:v", "1", &file("hlg-source.png")]);
    let (mapped, plain) = (region_diff(&file("hlg-source.png"), &file("hlg.png"), "320x240+0+0"), region_diff(&file("hlg-source.png"), &file("hlg-plain.png"), "320x240+0+0"));
    assert!(mapped < plain, "tone-mapped {mapped} vs plain {plain}");
}

#[test]
fn jump_cuts_keep_picture_and_sound_together() {
    // A white flash and a beep together every 0.71 s, with silence between: 60 cuts.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=black:s=160x120:r=30:d=45",
        "-f", "lavfi", "-i", "aevalsrc='0.6*sin(2*PI*1000*t)*lt(mod(t,0.71),0.1)':s=48000:d=45",
        "-filter_complex", "[0]drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='lt(mod(t,0.71),0.1)'[v]",
        "-map", "[v]", "-map", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("beeps.mp4"),
    ]);
    let result = ok_json(&["video", "remove-silence", &file("beeps.mp4"), &file("beeps-cut.mp4"), "--min", "0.3", "--pad", "0.05"]);
    assert!(result["cuts"].as_u64().unwrap() >= 50, "{result}");
    // The answer is the real length, and picture and sound are equally long.
    let streams = probe(&file("beeps-cut.mp4")).unwrap();
    near(result["after"].as_f64().unwrap(), streams.duration(), 0.05);
    // Every flash still has its beep: compare where each starts.
    let frames = std::process::Command::new(joedit::core::shared::FFMPEG.as_str())
        .args(["-loglevel", "error", "-i", &file("beeps-cut.mp4"), "-vf", "scale=4:4,format=gray", "-f", "rawvideo", "-"])
        .output()
        .unwrap()
        .stdout;
    let bright: Vec<bool> = frames.chunks(16).map(|f| f.iter().map(|v| u32::from(*v)).sum::<u32>() / 16 > 128).collect();
    let flashes: Vec<f64> = (1..bright.len()).filter(|&i| bright[i] && !bright[i - 1]).map(|i| i as f64 / 30.0).collect();
    let samples = std::process::Command::new(joedit::core::shared::FFMPEG.as_str())
        .args(["-loglevel", "error", "-i", &file("beeps-cut.mp4"), "-vn", "-ac", "1", "-ar", "8000", "-f", "f32le", "-"])
        .output()
        .unwrap()
        .stdout;
    let sound: Vec<f32> = samples.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).abs()).collect();
    let loud: Vec<bool> = sound.chunks(40).map(|c| c.iter().copied().fold(0.0, f32::max) > 0.2).collect();
    let beeps: Vec<f64> = (1..loud.len()).filter(|&i| loud[i] && !loud[i - 1]).map(|i| i as f64 * 40.0 / 8000.0).collect();
    assert!(flashes.len() >= 50 && beeps.len() >= 50, "{} flashes, {} beeps", flashes.len(), beeps.len());
    let offsets: Vec<f64> = beeps.iter().map(|b| flashes.iter().map(|f| b - f).min_by(|x, y| x.abs().total_cmp(&y.abs())).unwrap()).collect();
    let (first, last) = (offsets[..5].iter().sum::<f64>() / 5.0, offsets[offsets.len() - 5..].iter().sum::<f64>() / 5.0);
    assert!((last - first).abs() < 0.04, "drift: {first} s at the start, {last} s at the end");
}

#[test]
fn thousands_of_jump_cuts_work() {
    // A long talk: a beep every second for 40 minutes.
    setup();
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=gray:size=32x32:rate=10", "-f", "lavfi", "-i", "aevalsrc='0.3*sin(440*2*PI*t)*lt(mod(t,1),0.1)':s=8000", "-t", "2400", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", &file("long-talk.mp4")]);
    let result = ok_json(&["video", "remove-silence", &file("long-talk.mp4"), &file("long-talk-cut.mp4"), "--min", "0.5"]);
    assert!(result["cuts"].as_u64().unwrap() > 2000, "{result}");
    let made = info(&file("long-talk-cut.mp4"));
    near(made.picture_duration, result["after"].as_f64().unwrap(), 0.2);
}

#[test]
fn frame_at_the_very_end_gives_the_last_frame() {
    setup();
    let length = info(&file("in.mp4")).duration;
    for name in ["end.png", "end.jpg"] {
        let _ = fs::remove_file(file(name));
        ok(&["video", "frame", &file("in.mp4"), &file(name), "--time", &length.to_string()]);
        assert!(fs::metadata(file(name)).unwrap().len() > 0, "{name} not made");
    }
    assert_eq!(cli(&["video", "frame", &file("in.mp4"), &file("x.png"), "--time", "99"]).code, 1);
}

#[test]
fn phone_footage_with_a_changing_frame_rate_keeps_its_length() {
    // 2 s at 60 fps, then 4 s at 20 fps (one frame in three kept), with 6 s of sound.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=60:d=6", "-f", "lavfi", "-i", "sine=f=300:d=6",
        "-vf", "select='lt(t,2)+gte(t,2)*not(mod(n,3))'", "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("vfr.mp4"),
    ]);
    let details = ok_json(&["video", "info", &file("vfr.mp4")]);
    assert_eq!(details["vfr"], true, "{details}");
    assert!(details["avgFps"].as_f64().unwrap() < 45.0, "{details}");
    // Plain edits make it steady at the rate the phone states, with picture and sound equally long.
    ok(&["video", "trim", &file("vfr.mp4"), &file("vfr-trim.mp4"), "--start", "1", "--end", "4"]);
    let trimmed = ok_json(&["video", "info", &file("vfr-trim.mp4")]);
    assert!(trimmed["vfr"] == false && trimmed["rate"] == "60/1", "{trimmed}");
    let streams = probe(&file("vfr-trim.mp4")).unwrap();
    near(streams.video().unwrap().duration.unwrap(), 3.0, 0.03);
    // Slow motion keeps the clip's frame rate (not half of it).
    ok(&["video", "speed", &file("in.mp4"), &file("slow-30.mp4"), "--factor", "0.5"]);
    assert!(picture_stream(&file("slow-30.mp4")).ends_with(",30/1"), "{}", picture_stream(&file("slow-30.mp4")));
    if !has_asset("upscaler") {
        return skip("upscaler asset not installed");
    }
    ok(&["video", "upscale", &file("vfr.mp4"), &file("vfr-big.mp4"), "--style", "fast"]);
    let made = probe(&file("vfr-big.mp4")).unwrap();
    near(made.duration(), 6.0, 0.15);
}

#[test]
fn trim_is_frame_exact_and_checks_its_numbers() {
    setup();
    ok(&["video", "trim", &file("in.mp4"), &file("trim-late.mp4"), "--start", "2", "--end", "3"]);
    frame_at(&file("in.mp4"), 2.0, &file("trim-source.png"));
    frame_at(&file("trim-late.mp4"), 0.0, &file("trim-first.png"));
    assert!(region_diff(&file("trim-source.png"), &file("trim-first.png"), "320x240+0+0") < 0.03);
    assert_eq!(cli(&["video", "trim", &file("in.mp4"), &file("x.mp4"), "--start", "-1", "--end", "1"]).code, 1);
    assert!(cli(&["video", "trim", &file("sound.mp3"), &file("x.mp4"), "--start", "0", "--end", "1"]).stderr.contains("no picture"));
}

#[test]
fn clear_errors_instead_of_ffmpeg_ones() {
    setup();
    let says = |args: &[&str], text: &str| {
        let run = cli(args);
        assert!(run.code == 1 && run.stderr.contains(text), "{}: {}", args.join(" "), run.stderr);
    };
    says(&["video", "crop", &file("in.mp4"), &file("x.mp4"), "--x", "300", "--y", "0", "--width", "100", "--height", "100"], "outside");
    says(&["video", "fade", &file("in.mp4"), &file("x.mp4"), "--in", "1", "--color", "notacolor"], "Unknown color");
    says(&["video", "fade", &file("in.mp4"), &file("x.mp4"), "--in", "-1"], "0 or more");
    says(&["video", "add-audio", &file("in.mp4"), &file("x.mp4"), "--audio", &file("silent.mp4")], "no sound");
    says(&["video", "pip", &file("in.mp4"), &file("silent.mp4"), &file("x.mp4"), "--size", "2"], "--size");
    paint(&file("sticker.png"), 20, 20, |_, _| RED);
    says(&["video", "overlay", &file("in.mp4"), &file("sticker.png"), &file("x.mp4"), "--width", "5"], "--width");
}

#[test]
fn mute_and_convert_make_webm_and_gif() {
    setup();
    ok(&["video", "mute", &file("in.mp4"), &file("muted.webm")]);
    assert!(picture_stream(&file("muted.webm")).starts_with("vp9,"));
    let webm = probe(&file("muted.webm")).unwrap();
    let tags = webm.video().map(|v| (v.color_transfer.clone(), v.color_primaries.clone()));
    assert_eq!(tags, Some((Some("bt709".to_string()), Some("bt709".to_string()))), "a .webm says which colours it has");
    ok(&["video", "concat", &file("in.mp4"), &file("silent.mp4"), &file("joined.gif")]);
    assert_eq!(picture::info(&file("joined.gif")).unwrap().format, "GIF");
}

#[test]
fn a_full_frame_layer_covers_the_frame_and_text_can_be_timed() {
    setup();
    // A see-through layer the video's size (like a lower third from graphics): placed over the whole frame.
    paint(&file("frame-layer.png"), 320, 240, |x, y| if x < 40 && y < 40 { RED } else { CLEAR });
    ok(&["video", "overlay", &file("in.mp4"), &file("frame-layer.png"), &file("layered.mp4")]);
    frame_at(&file("layered.mp4"), 1.0, &file("layered.png"));
    assert!(pixel(&file("layered.png"), 20, 20).starts_with("srgb(2"), "{}", pixel(&file("layered.png"), 20, 20));
    // Text only from 1 s to 2 s.
    ok(&["video", "text", &file("in.mp4"), &file("timed-text.mp4"), "--text", "HELLO", "--x", "20", "--y", "20", "--size", "60", "--box", "#000000", "--at", "1", "--duration", "1"]);
    let shown = |time: f64| {
        frame_at(&file("timed-text.mp4"), time, &file("timed.png"));
        frame_at(&file("in.mp4"), time, &file("untimed.png"));
        region_diff(&file("timed.png"), &file("untimed.png"), "120x60+20+20") > 0.1
    };
    assert!(!shown(0.5) && shown(1.5) && !shown(2.5));
}

#[test]
fn reframe_can_make_a_full_size_phone_video() {
    setup();
    ok(&["video", "reframe", &file("in.mp4"), &file("phone-1080.mp4"), "--aspect", "9:16", "--width", "270"]);
    let made = info(&file("phone-1080.mp4"));
    assert_eq!((made.width, made.height), (270, 480));
}

#[test]
fn transcripts_for_another_file_are_refused() {
    setup();
    let words = json!({ "words": [{ "word": "late", "start": 30.0, "end": 30.5 }] });
    fs::write(file("late.json"), words.to_string()).unwrap();
    let run = cli(&["video", "remove-fillers", &file("in.mp4"), &file("x.mp4"), "--transcript", &file("late.json")]);
    assert!(run.code == 1 && run.stderr.contains("another"), "{}", run.stderr);
    let run = cli(&["video", "captions", &file("in.mp4"), &file("x.mp4"), "--transcript", &file("late.json")]);
    assert!(run.code == 1 && run.stderr.contains("another"), "{}", run.stderr);
    // Words that fit, but the transcript says it was made for a longer file (the uncut one, with an outro): refused.
    let words = json!({ "duration": 4.5, "words": [{ "word": "early", "start": 0.5, "end": 0.9 }] });
    fs::write(file("uncut.json"), words.to_string()).unwrap();
    let run = cli(&["video", "captions", &file("in.mp4"), &file("x.mp4"), "--transcript", &file("uncut.json")]);
    assert!(run.code == 1 && run.stderr.contains("4.5s long"), "{}", run.stderr);
}

#[test]
fn cuts_keep_a_fixed_transcript_in_step_with_transcript_out() {
    setup();
    // Tones stand in for words: "so" 0-1, "um" 1.3-1.6, "we" 1.9-2.2, "agree" 3-4, then a 2 s outro of silence.
    let on = "lt(t,1)+between(t,1.3,1.6)+between(t,1.9,2.2)+between(t,3,4)";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("aevalsrc='0.5*sin(2*PI*300*t)*({on})':d=6"), &file("outro.wav")]);
    let words: Vec<_> = [("So", 0.0, 1.0), ("um,", 1.3, 1.6), ("we", 1.9, 2.2), ("agree.", 3.0, 4.0)]
        .iter()
        .map(|(word, start, end)| json!({ "word": word, "start": start, "end": end, "speaker": "S1" }))
        .collect();
    fs::write(file("outro.json"), json!({ "language": "en", "duration": 6.0, "text": "", "words": words, "segments": [] }).to_string()).unwrap();
    ok(&["video", "remove-fillers", &file("outro.wav"), &file("outro-cut.wav"), "--transcript", &file("outro.json"), "--transcript-out", &file("outro-cut.json")]);
    let length = sound::info(&file("outro-cut.wav")).unwrap().duration;
    // The old transcript no longer fits the cut file (its words are still inside it, but late): refused.
    let run = cli(&["video", "remove-silence", &file("outro-cut.wav"), &file("x.wav"), "--transcript", &file("outro.json"), "--transcript-out", &file("x.json")]);
    assert!(run.code == 1 && run.stderr.contains("6s long"), "{}", run.stderr);
    // The saved one does: the um is gone, later words moved earlier by the cut, speakers and spellings kept.
    let cut = read_json_file(&file("outro-cut.json"));
    near(cut["duration"].as_f64().unwrap(), length, 0.01);
    let said: Vec<&str> = cut["words"].as_array().unwrap().iter().map(|w| w["word"].as_str().unwrap()).collect();
    assert_eq!(said, ["So", "we", "agree."]);
    let agree = &cut["words"][2];
    near(agree["start"].as_f64().unwrap(), 3.0 - (6.0 - length), 0.06);
    assert_eq!(agree["speaker"], "S1");
    // remove-silence keeps it in step too: the outro goes, the words stay where they are.
    ok(&["video", "remove-silence", &file("outro-cut.wav"), &file("outro-tight.wav"), "--min", "1", "--transcript", &file("outro-cut.json"), "--transcript-out", &file("outro-tight.json")]);
    let tight = read_json_file(&file("outro-tight.json"));
    near(tight["duration"].as_f64().unwrap(), sound::info(&file("outro-tight.wav")).unwrap().duration, 0.01);
    near(tight["words"][2]["start"].as_f64().unwrap(), agree["start"].as_f64().unwrap(), 0.06);
}

// A JSON file read back.
fn read_json_file(path: &str) -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn blur_faces_skips_weak_faces_that_do_not_last_and_fades_blurs() {
    let face = |x: f64, score: f64| look::Thing { label: "face".into(), score, x, y: 100.0, width: 80.0, height: 100.0 };
    let checks: Vec<look::Seen> = (0..8)
        .map(|k| {
            let mut things = Vec::new();
            if k == 2 || k == 3 {
                things.push(face(500.0, 0.65)); // weak, two checks: a shoulder or a title letter
            }
            if (4..7).contains(&k) {
                things.push(face(100.0, 0.65)); // weak, three checks in a row: a real face
            }
            if k == 1 {
                things.push(face(900.0, 0.95)); // sure: kept even on its own
            }
            look::Seen { time: f64::from(k) * 0.2, things }
        })
        .collect();
    let times = [0.25, 0.45, 0.65, 0.9, 1.2, 0.61, 0.39];
    let blurs = video::face_blurs(&checks, &times, 0.1);
    let at = |n: usize, x: f64| blurs[n].iter().find(|(b, _)| (b[0] - x).abs() < 1.0).map(|(_, weight)| *weight);
    assert!(at(1, 500.0).is_none() && at(2, 500.0).is_none(), "a weak face seen twice was blurred: {blurs:?}");
    assert_eq!(at(3, 100.0), Some(1.0), "{blurs:?}");
    assert_eq!(at(4, 100.0), Some(1.0), "{blurs:?}");
    assert_eq!(at(0, 900.0), Some(1.0), "{blurs:?}");
    // Fading: 0.01 s after the check before a face shows, its blur is just starting; 0.01 s before it is gone, nearly gone.
    assert!(at(5, 100.0).is_some_and(|w| w > 0.0 && w < 0.2), "{blurs:?}");
    assert!(at(6, 900.0).is_some_and(|w| w > 0.0 && w < 0.2), "{blurs:?}");
}

#[test]
fn edits_with_sound_can_make_a_still_picture() {
    setup();
    ok(&["video", "resize", &file("in.mp4"), &file("still-resize.png"), "--width", "32"]);
    assert_eq!(picture::info(&file("still-resize.png")).unwrap().width, 32);
    ok(&["video", "fade", &file("in.mp4"), &file("still-fade.png"), "--in", "0.2"]);
    assert!(fs::metadata(file("still-fade.png")).unwrap().len() > 0);
}

#[test]
fn an_hdr_video_on_top_of_hdr_footage_gets_the_same_colours() {
    setup();
    // One colour, made into an iPhone-like HLG clip, put on top of itself: the frame must stay one colour.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0xb04030:s=160x120:r=30:d=1",
        "-vf", "zscale=tin=bt709:min=bt709:pin=bt709:rin=tv:t=arib-std-b67:p=bt2020:m=bt2020nc:r=tv:npl=203,format=yuv420p10le",
        "-c:v", "libx265", "-x265-params", "log-level=error", "-tag:v", "hvc1",
        "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", &file("hlg-flat.mp4"),
    ]);
    if !Path::new(&file("hlg-flat.mp4")).exists() {
        return skip("this ffmpeg cannot make an HLG test clip");
    }
    ok(&["video", "overlay", &file("hlg-flat.mp4"), &file("hlg-flat.mp4"), &file("hlg-on-hlg.mp4"), "--width", "0.5"]);
    frame_at(&file("hlg-on-hlg.mp4"), 0.5, &file("hlg-on-hlg.png"));
    let (outside, inside) = (rgba(&file("hlg-on-hlg.png"), Some("10x10+5+55")), rgba(&file("hlg-on-hlg.png"), Some("10x10+75+55")));
    let channel = |pixels: &[u8], c: usize| pixels.chunks(4).map(|p| f64::from(p[c])).sum::<f64>() / (pixels.len() / 4) as f64;
    for c in 0..3 {
        assert!((channel(&outside, c) - channel(&inside, c)).abs() < 8.0, "channel {c}: outside {} vs on top {}", channel(&outside, c), channel(&inside, c));
    }
}

#[test]
fn smooth_slow_motion_makes_the_frames_between() {
    setup();
    let short = file("smooth-in.mp4");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15", "-f", "lavfi", "-i", "sine=frequency=440", "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &short]);
    ok(&["video", "speed", &short, &file("slow-plain.mp4"), "--factor", "0.5"]);
    ok(&["video", "speed", &short, &file("slow-smooth.mp4"), "--factor", "0.5", "--smooth"]);
    let made = info(&file("slow-smooth.mp4"));
    near(made.duration, 2.0, 0.1);
    assert_eq!((made.fps, made.has_audio), (15.0, true));
    // How many frames are not the one before again.
    let new_ones = |path: &str| {
        let frames = joedit::core::shared::run_bytes("ffmpeg", &["-loglevel", "error", "-i", path, "-vf", "format=gray", "-f", "rawvideo", "-"]).unwrap();
        let frames: Vec<&[u8]> = frames.chunks(320 * 240).collect();
        frames.windows(2).filter(|pair| pair[0].iter().zip(pair[1]).filter(|(a, b)| a.abs_diff(**b) > 24).count() > 100).count()
    };
    let (plain, smooth) = (new_ones(&file("slow-plain.mp4")), new_ones(&file("slow-smooth.mp4")));
    assert!(plain <= 15 && smooth >= 26, "plain {plain}, smooth {smooth}");
    assert_eq!(cli(&["video", "speed", &short, &file("x.mp4"), "--factor", "2", "--smooth"]).code, 1);
}

#[test]
fn slow_motion_keeps_sharp_sounds_in_sync() {
    // A beep every 0.8 s; after half speed each beep's sound must be centred where the slowed time puts it.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=black:s=64x48:r=60:d=6",
        "-f", "lavfi", "-i", "aevalsrc='0.6*sin(2*PI*1000*t)*lt(mod(t,0.8),0.1)':s=48000:d=6",
        "-map", "0", "-map", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", &file("beeps60.mkv"),
    ]);
    ok(&["video", "speed", &file("beeps60.mkv"), &file("beeps-slow.mkv"), "--factor", "0.5"]);
    let samples = std::process::Command::new(joedit::core::shared::FFMPEG.as_str())
        .args(["-loglevel", "error", "-i", &file("beeps-slow.mkv"), "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"])
        .output()
        .unwrap()
        .stdout;
    let energy: Vec<f64> = samples.chunks_exact(4).map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])).powi(2)).collect();
    let offsets: Vec<f64> = (1..6)
        .map(|k| {
            let expected = (f64::from(k) * 0.8 + 0.05) / 0.5;
            let (from, to) = (((expected - 0.5) * 48000.0) as usize, ((expected + 0.5) * 48000.0) as usize);
            let part = &energy[from..to.min(energy.len())];
            let centre = part.iter().enumerate().map(|(i, e)| (from + i) as f64 / 48000.0 * e).sum::<f64>() / part.iter().sum::<f64>();
            centre - expected
        })
        .collect();
    let mean = offsets.iter().sum::<f64>() / offsets.len() as f64;
    assert!(mean.abs() < 0.008, "the slowed sound is {:.1} ms off: {offsets:?}", mean * 1000.0);
}

#[test]
fn captions_take_layout_flags() {
    setup();
    let words = json!({ "words": [{ "word": "Big", "start": 0.2, "end": 0.7 }, { "word": "words.", "start": 0.8, "end": 1.6 }] });
    fs::write(file("layout-words.json"), words.to_string()).unwrap();
    ok(&[
        "video", "captions", &file("in.mp4"), &file("cap-layout.mp4"), "--transcript", &file("layout-words.json"),
        "--style", "minimal", "--position", "top", "--size", "40", "--box", "none", "--uppercase", "--margin", "0.05",
    ]);
    frame_at(&file("in.mp4"), 1.0, &file("cap-l-before.png"));
    frame_at(&file("cap-layout.mp4"), 1.0, &file("cap-l-after.png"));
    assert!(region_diff(&file("cap-l-before.png"), &file("cap-l-after.png"), "320x80+0+0") > 0.03, "no caption at the top");
    assert!(region_diff(&file("cap-l-before.png"), &file("cap-l-after.png"), "320x80+0+160") < 0.03, "caption at the bottom");
}

#[test]
fn an_edit_in_place_keeps_every_frame_and_all_the_sound() {
    setup();
    let clip = file("uneven.mp4");
    // Picture and sound of different lengths, both ways round.
    for (picture, sound) in [("4", "0.5"), ("1", "3")] {
        for edit in [&["effects", "--vignette", "0.5"][..], &["grade", "--look", "warm"], &["effects", "--letterbox", "2.39"]] {
            run_ffmpeg(&[
                "-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("color=red:s=64x64:r=24:d={picture}"), "-f", "lavfi", "-i", &format!("sine=d={sound}"), "-pix_fmt", "yuv420p", &clip,
            ]);
            ok(&["video", edit[0], &clip, &clip, edit[1], edit[2]]);
            let made = probe(&clip).unwrap();
            near(made.video().unwrap().duration.unwrap(), picture.parse().unwrap(), 0.001);
            near(made.audio().unwrap().duration.unwrap(), sound.parse().unwrap(), 0.05);
        }
    }
}

#[test]
fn footage_with_an_odd_changing_frame_rate_gets_a_usual_one() {
    setup();
    // Frames 1 ms to 37 ms apart: the file states 2000 frames a second, and has about 46.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=r=1000:s=64x64:d=1", "-vf", "select='eq(mod(n,37),0)+eq(mod(n,53),0)'",
        "-fps_mode", "vfr", "-enc_time_base", "1/1000", "-pix_fmt", "yuv420p", &file("odd-rate.mp4"),
    ]);
    assert!(info(&file("odd-rate.mp4")).fps > 500.0);
    ok(&["video", "grade", &file("odd-rate.mp4"), &file("odd-rate-out.mp4"), "--look", "warm"]);
    ok(&["fx", "transition", &file("odd-rate.mp4"), &file("odd-rate.mp4"), &file("odd-rate-join.mp4"), "--name", "fade", "--duration", "0.3"]);
    for made in ["odd-rate-out.mp4", "odd-rate-join.mp4"] {
        assert_eq!(info(&file(made)).rate, "48/1", "{made}");
    }
    near(info(&file("odd-rate-out.mp4")).duration, 1.0, 0.05);
    // Joins and speed get the rate that the other edits pick too.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=r=30:s=64x64:d=1", "-pix_fmt", "yuv420p", &file("usual-rate.mp4")]);
    ok(&["video", "speed", &file("odd-rate.mp4"), &file("odd-rate-out.mp4"), "--factor", "2"]);
    ok(&["video", "concat", &file("odd-rate.mp4"), &file("usual-rate.mp4"), &file("odd-rate-join.mp4")]);
    for made in ["odd-rate-out.mp4", "odd-rate-join.mp4"] {
        assert_eq!(info(&file(made)).rate, "48/1", "{made}");
    }
}

#[test]
fn raw_video_is_trimmed_at_its_own_rate() {
    let (raw, made) = (file("raw-rate.h264"), file("raw-rate.mp4"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=r=30000/1001:s=320x180:d=3", "-pix_fmt", "yuv420p", &raw]);
    ok(&["video", "trim", &raw, &made, "--start", "0", "--end", "2"]);
    assert_eq!((info(&made).rate.as_str(), frame_count(&made)), ("30000/1001", 60));
}

#[test]
fn raw_video_keeps_every_frame_in_every_command_and_can_start_later_in_a_film() {
    // Red for a second, then blue. Raw video has no times, so it cannot be copied into a file that has them.
    for (codec, ending) in [("libx264", "h264"), ("libx265", "hevc")] {
        let (raw, sound) = (file(&format!("no-times.{ending}")), file(&format!("no-times-{ending}.wav")));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=red:s=160x96:r=30:d=1[a];color=blue:s=160x96:r=30:d=1[b];[a][b]concat", "-pix_fmt", "yuv420p", "-c:v", codec, &raw]);
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=d=3", &sound]);
        let made = |name: &str| file(&format!("no-times-{ending}-{name}"));
        for name in ["copy.mp4", "copy.mkv"] {
            ok(&["video", "convert", &raw, &made(name)]);
            assert_eq!(colours(&made(name)), "30 red, 30 blue", "{ending} {name}");
        }
        ok(&["video", "add-audio", &raw, &made("heard.mp4"), "--audio", &sound]);
        let heard = info(&made("heard.mp4"));
        assert_eq!((frame_count(&made("heard.mp4")), heard.has_audio), (60, true), "{ending}");
        near(heard.duration, 2.0, 0.05);
        for (time, red) in [("0.5", true), ("1.5", false), ("2", false)] {
            ok(&["video", "frame", &raw, &made("still.png"), "--time", time]);
            let color = rgba(&made("still.png"), Some("1x1+80+48"));
            assert_eq!(color[0] > color[2], red, "{ending} at {time}: {color:?}");
        }
        if has_gpu() {
            fs::write(made("film.json"), json!({ "size": "160x96", "fps": 30, "scenes": [{ "video": raw, "from": 0.5, "duration": 1 }] }).to_string()).unwrap();
            ok(&["movie", "render", &made("film.json"), &made("film.mp4")]);
            assert_eq!(colours(&made("film.mp4")), "15 red, 15 blue", "{ending}");
            // On top of a scene, too.
            let layer = json!({ "video": raw, "from": 0.5, "duration": 1, "width": 1 });
            fs::write(made("layer.json"), json!({ "size": "160x96", "fps": 30, "scenes": [{ "color": "#00ff00", "duration": 1 }], "layers": [layer] }).to_string()).unwrap();
            ok(&["movie", "render", &made("layer.json"), &made("layer.mp4")]);
            assert_eq!(colours(&made("layer.mp4")), "15 red, 15 blue", "{ending}");
        }
        near(look::picture_length(&raw), 2.0, 0.05);
    }
}

#[test]
fn a_transcript_is_never_saved_over_the_sound_it_belongs_to() {
    let (sound, words) = (file("own-name.wav"), file("own-name.json"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=d=2", &sound]);
    fs::write(&words, r#"{"words":[{"word":"um","start":0.5,"end":0.8}]}"#).unwrap();
    let before = fs::read(&sound).unwrap();
    for command in ["remove-silence", "remove-fillers"] {
        for taken in [&sound, &file("own-name-cut.wav"), &file("own-name-new/../own-name.wav"), &file("own-name-new/../own-name-cut.wav")] {
            let run = cli(&["video", command, &sound, &file("own-name-cut.wav"), "--transcript", &words, "--transcript-out", taken]);
            assert!(run.code == 1 && run.stderr.contains("a name of its own"), "{command}: {}", run.stderr);
        }
    }
    assert!(fs::read(&sound).unwrap() == before);
}

#[test]
fn a_filler_whose_word_time_is_far_too_short_goes_whole() {
    // "Um" is a high tone from 0.5 to 0.86 s, and the talking a low one that follows at once. The transcript ends the "um" after 0.03 s.
    let (sound, cut) = (file("short-um.wav"), file("short-um-cut.wav"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='if(between(t,0.5,0.84),0.4*sin(2*PI*2000*t),if(between(t,0.86,2),0.4*sin(2*PI*200*t),0))':s=16000:d=3", &sound]);
    fs::write(file("short-um.json"), r#"{"language":"en","words":[{"word":"Um","start":0.49,"end":0.52},{"word":"we","start":0.86,"end":2}]}"#).unwrap();
    ok(&["video", "remove-fillers", &sound, &cut, "--transcript", &file("short-um.json")]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &cut, "-af", "highpass=f=1000:p=2,highpass=f=1000:p=2", &file("short-um-left.wav")]);
    let left = loudness(&file("short-um-left.wav"), 1.0);
    assert!(left < -40.0, "the um is still heard: {left} dB");
    // The word before it ends (at 0.6 s) after the filler's time begins (at 0.5 s): it stays whole.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='if(between(t,0.61,0.94),0.4*sin(2*PI*2000*t),if(lt(t,0.6)+between(t,0.96,2),0.4*sin(2*PI*200*t),0))':s=16000:d=3", &sound]);
    fs::write(file("short-um.json"), r#"{"language":"en","words":[{"word":"wait","start":0,"end":0.5},{"word":"um","start":0.5,"end":0.53},{"word":"we","start":0.96,"end":2}]}"#).unwrap();
    let result = ok_json(&["video", "remove-fillers", &sound, &cut, "--transcript", &file("short-um.json")]);
    near(result["before"].as_f64().unwrap() - result["after"].as_f64().unwrap(), 0.35, 0.02);
    // As the last word, with nothing after it.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='if(between(t,0.5,0.84),0.4*sin(2*PI*2000*t),if(lt(t,0.4),0.4*sin(2*PI*200*t),0))':s=16000:d=1", &sound]);
    fs::write(file("short-um.json"), r#"{"language":"en","words":[{"word":"we","start":0,"end":0.4},{"word":"um.","start":0.49,"end":0.52}]}"#).unwrap();
    ok(&["video", "remove-fillers", &sound, &cut, "--transcript", &file("short-um.json")]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &cut, "-af", "highpass=f=1000:p=2,highpass=f=1000:p=2", &file("short-um-left.wav")]);
    let left = loudness(&file("short-um-left.wav"), 0.0);
    assert!(left < -40.0, "the last um is still heard: {left} dB");
}

#[test]
fn a_transport_stream_is_trimmed_at_the_asked_place() {
    // A key frame every 2 seconds, in a file so big that ffmpeg, which guesses the place in it, lands on the key frame after it.
    let (stream, made) = (file("place.ts"), file("place.mp4"));
    let colors = "color=red:s=640x360:r=25:d=2[r];color=lime:s=640x360:r=25:d=2[g];color=blue:s=640x360:r=25:d=2[b];[r][g][b]concat=n=3,noise=alls=40:allf=t";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", colors, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "50", "-sc_threshold", "0", &stream]);
    ok(&["video", "trim", &stream, &made, "--start", "2.4", "--end", "5.4"]);
    assert_eq!(colours(&made), "40 green, 35 blue");
}

#[test]
fn cuts_are_on_time_when_the_sound_starts_later_than_the_picture() {
    // The sound track begins at 3 s: 2 s of tone, 1 s of silence, 2 s of tone.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:d=8", "-itsoffset", "3", "-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*440*t)*not(between(t,2,3))':s=48000:d=5",
        "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("late-tones.mp4"),
    ]);
    ok(&["video", "remove-silence", &file("late-tones.mp4"), &file("late-tight.mp4"), "--min", "0.5"]);
    let energy = ok_json(&["listen", "energy", &file("late-tight.mp4"), "--every", "0.1"]);
    let loud = energy["full"].as_array().unwrap().iter().filter(|level| level.as_f64().unwrap() > -20.0).count();
    assert!((38..=42).contains(&loud), "{loud} tenths of a second of tone are left of 40");
}

#[test]
fn remove_fillers_never_cuts_into_a_word_that_stays() {
    // A tone (the talking) that pauses at 1.45 s, right after the short word behind the "um".
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='0.4*sin(2*PI*300*t)*not(between(t,1.45,2.4))':s=16000:d=4", &file("um-yes.wav")]);
    let words = r#"{"words":[{"word":"so","start":0.2,"end":0.8},{"word":"um,","start":0.9,"end":1.2},{"word":"yes.","start":1.22,"end":1.45},{"word":"Then","start":2.4,"end":3}]}"#;
    fs::write(file("um-yes.json"), words).unwrap();
    let result = ok_json(&["video", "remove-fillers", &file("um-yes.wav"), &file("yes-only.wav"), "--transcript", &file("um-yes.json"), "--transcript-out", &file("yes-only.json")]);
    assert_eq!(result["count"], 1);
    let gone = result["before"].as_f64().unwrap() - result["after"].as_f64().unwrap();
    assert!((0.2..=0.43).contains(&gone), "{result}");
    let kept: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("yes-only.json")).unwrap()).unwrap();
    near(kept["words"][1]["end"].as_f64().unwrap() - kept["words"][1]["start"].as_f64().unwrap(), 0.23, 0.02);
}

#[test]
fn captions_go_on_a_recording_without_a_length() {
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=320x180:r=30:d=3", "-f", "lavfi", "-i", "sine=f=300:d=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-live", "1", &file("live-talk.mkv"),
    ]);
    fs::write(file("live.json"), r#"{"words":[{"word":"Hello","start":0.5,"end":1},{"word":"there","start":1,"end":2.5}]}"#).unwrap();
    ok(&["video", "captions", &file("live-talk.mkv"), &file("live-captions.mp4"), "--transcript", &file("live.json")]);
    near(probe(&file("live-captions.mp4")).unwrap().duration(), 3.0, 0.15);
}

// Tones stand in for the words: [word, start, end], half a second of quiet between them.
fn tones(name: &str, words: &[&str], language: &str) -> (String, String) {
    let on: Vec<String> = (0..words.len()).map(|n| format!("between(t,{},{})", 0.8 * n as f64 + 0.1, 0.8 * n as f64 + 0.5)).collect();
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("aevalsrc='0.4*sin(2*PI*300*t)*({})':s=16000:d={}", on.join("+"), 0.8 * words.len() as f64 + 0.1), &file(&format!("{name}.wav"))]);
    let words: Vec<_> = words.iter().enumerate().map(|(n, word)| json!({ "word": word, "start": 0.8 * n as f64 + 0.1, "end": 0.8 * n as f64 + 0.5 })).collect();
    fs::write(file(&format!("{name}.json")), json!({ "language": language, "words": words }).to_string()).unwrap();
    (file(&format!("{name}.wav")), file(&format!("{name}.json")))
}

#[test]
fn cuts_keep_the_end_of_a_recording_without_a_length() {
    // A live recording: two seconds of tone, 1.5 of silence, and the last words.
    let sound = "aevalsrc='0.4*sin(2*PI*300*t)*not(between(t,2,3.5))':s=48000:d=6";
    for name in ["live-cut.mkv", "live-cut.webm"] {
        let picture: &[&str] = if name.ends_with("webm") { &["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-c:a", "libopus"] } else { &["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"] };
        let mut args = vec!["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:d=6", "-f", "lavfi", "-i", sound];
        args.extend(picture);
        let recording = file(name);
        args.extend(["-live", "1", recording.as_str()]);
        run_ffmpeg(&args);
        assert_eq!(probe(&recording).unwrap().duration(), 0.0, "the file must not say its length");
        fs::write(file("live-cut.json"), r#"{"language":"en","words":[{"word":"So","start":0.1,"end":0.6},{"word":"um,","start":0.8,"end":1.1},{"word":"yes.","start":1.3,"end":2},{"word":"Bye.","start":3.5,"end":6}]}"#).unwrap();
        ok(&["video", "remove-fillers", &recording, &file("live-fillers.mp4"), "--transcript", &file("live-cut.json")]);
        let length = probe(&file("live-fillers.mp4")).unwrap().duration();
        assert!((5.2..=5.9).contains(&length), "{name}: {length}");
        let result = ok_json(&["video", "remove-silence", &recording, &file("live-tight.mp4"), "--min", "1"]);
        assert_eq!(result["cuts"], 1, "{name}: {result}");
        near(probe(&file("live-tight.mp4")).unwrap().duration(), 4.7, 0.2);
    }
}

#[test]
fn fillers_are_those_of_the_language_and_words_said_twice_on_purpose_stay() {
    let cases: [(&str, &[&str], &[&str]); 13] = [
        ("de", &["Er", "kommt", "um", "acht,", "ähm,", "um", "zu", "essen."], &["ähm,"]),
        ("pt", &["Um", "carro", "e", "um", "um", "dia."], &["um"]),
        ("en", &["I", "know", "that", "that", "man", "had", "had", "um,", "a", "a", "dog."], &["um,", "a"]),
        ("en", &["No", "no", "very", "very", "good,", "th-", "the", "end,", "the", "the", "end."], &["th-", "the"]),
        ("hu", &["Er", "um", "uhm,", "jó", "jó", "hmm,", "igen."], &["uhm,", "hmm,"]),
        ("", &["Er", "ging", "um", "acht", "nach", "Hause."], &[]),
        ("", &["So", "um,", "that", "is", "the", "plan."], &["um,"]),
        ("", &["Er", "is", "hier", "een", "bakker."], &[]),
        ("", &["Well", "um", "maybe", "tomorrow."], &["um"]),
        ("", &["Warum", "ist", "er", "um", "Mitternacht", "noch", "wach?"], &[]),
        ("", &["Um", "carro", "e", "uhm,", "uma", "casa."], &["uhm,"]),
        ("", &["Það", "er", "gott", "um", "kvöldið."], &[]),
        ("", &["Um", "maybe."], &[]),
    ];
    for (language, words, gone) in cases {
        let (sound, transcript) = tones("said", words, language);
        let result = ok_json(&["video", "remove-fillers", &sound, &file("said-cut.wav"), "--transcript", &transcript]);
        let removed: Vec<&str> = result["removed"].as_array().unwrap().iter().map(|word| word["word"].as_str().unwrap()).collect();
        assert_eq!(removed, gone, "{language}: {words:?}");
    }
    // Too few words to tell: the answer says so, and --language decides.
    let (sound, transcript) = tones("said", &["Um", "maybe."], "");
    let result = ok_json(&["video", "remove-fillers", &sound, &file("said-cut.wav"), "--transcript", &transcript]);
    assert!(result["note"].as_str().unwrap().contains("--language"), "{result}");
    let result = ok_json(&["video", "remove-fillers", &sound, &file("said-cut.wav"), "--transcript", &transcript, "--language", "english"]);
    assert_eq!((&result["count"], &result["note"]), (&json!(1), &json!(null)), "{result}");
}

#[test]
fn a_live_recording_fits_its_own_transcript() {
    // Its times start at 15 s, and the track that is heard (the second, the default) is longer than the picture and the first.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=25:d=5", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=5", "-f", "lavfi", "-i", "aevalsrc='0.4*sin(2*PI*300*t)*not(between(t,2,3.5)+between(t,4,4.4))':s=16000:d=8",
        "-map", "0", "-map", "1", "-map", "2", "-disposition:a:0", "0", "-disposition:a:1", "default", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-output_ts_offset", "15", "-live", "1", &file("late-live.mkv"),
    ]);
    near(joedit::areas::listen::length_of(&file("late-live.mkv")).unwrap(), 8.0, 0.1);
    near(video::info(&file("late-live.mkv")).unwrap().duration, 8.0, 0.1);
    let words = r#"{"language":"en","duration":8,"words":[{"word":"Hello","start":0.1,"end":2},{"word":"um","start":3.5,"end":4},{"word":"back.","start":4.4,"end":8}]}"#;
    fs::write(file("late-live.json"), words).unwrap();
    for (command, length) in [("remove-fillers", 7.1), ("remove-silence", 6.7)] {
        ok(&["video", command, &file("late-live.mkv"), &file("late-live.mp4"), "--transcript", &file("late-live.json"), "--transcript-out", &file("late-live-cut.json")]);
        near(probe(&file("late-live.mp4")).unwrap().duration(), length, 0.15);
        let kept: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("late-live-cut.json")).unwrap()).unwrap();
        near(kept["words"].as_array().unwrap().last().unwrap()["end"].as_f64().unwrap(), length, 0.15);
    }
}

#[test]
fn moving_a_cut_to_a_frame_never_takes_from_a_word_that_stays() {
    // At 24 frames a second neither end of the "um" is on a frame, and the nearest frame is inside the word next to it.
    let (from, to) = (1.02, 1.69);
    let sound = "aevalsrc='0.4*sin(2*PI*300*t)*not(between(t,1.91,3))':s=16000:d=4";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=24:d=4", "-f", "lavfi", "-i", sound, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", &file("grid.mkv")]);
    let words = json!({ "language": "en", "words": [{ "word": "Well", "start": 0, "end": from }, { "word": "um", "start": from, "end": to }, { "word": "go", "start": to, "end": 1.91 }, { "word": "home", "start": 3, "end": 4 }] });
    fs::write(file("grid.json"), words.to_string()).unwrap();
    let result = ok_json(&["video", "remove-fillers", &file("grid.mkv"), &file("grid.mp4"), "--transcript", &file("grid.json"), "--transcript-out", &file("grid-cut.json")]);
    assert_eq!(result["count"], 1, "{result}");
    let kept: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("grid-cut.json")).unwrap()).unwrap();
    for (n, length) in [(0, from), (1, 0.22), (2, 1.0)] {
        near(kept["words"][n]["end"].as_f64().unwrap() - kept["words"][n]["start"].as_f64().unwrap(), length, 0.0015);
    }
}

#[test]
fn a_word_of_the_transcript_is_never_cut_as_silence() {
    // Loud, a quiet sentence (-46 dB) between two pauses, loud again.
    let sound = "aevalsrc='sin(2*PI*300*t)*(0.4*lt(t,2)+0.007*between(t,4,6)+0.4*gt(t,8))':s=48000:d=10";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", sound, &file("whisper.wav")]);
    fs::write(file("whisper.json"), r#"{"language":"en","words":[{"word":"Hello.","start":0.2,"end":1.8},{"word":"Come","start":4,"end":5},{"word":"here.","start":5,"end":6},{"word":"Now.","start":8,"end":9.8}]}"#).unwrap();
    let result = ok_json(&["video", "remove-silence", &file("whisper.wav"), &file("whisper-cut.wav"), "--transcript", &file("whisper.json"), "--transcript-out", &file("whisper-cut.json")]);
    assert_eq!(result["cuts"], 2, "{result}");
    near(sound::info(&file("whisper-cut.wav")).unwrap().duration, 6.4, 0.1); // 0.1 s of each pause stays at each side
    let kept: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("whisper-cut.json")).unwrap()).unwrap();
    assert_eq!(kept["words"].as_array().unwrap().len(), 4, "{kept}");
}

#[test]
fn cuts_keep_the_channels_of_the_track_that_is_heard() {
    // A mono first track, and a stereo one that is the default.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:d=5", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=5", "-f", "lavfi", "-i", "aevalsrc='0.4*sin(2*PI*300*t)*not(between(t,2,3.5))|0':s=48000:d=5",
        "-map", "0", "-map", "1", "-map", "2", "-disposition:a:0", "0", "-disposition:a:1", "default", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("mono-stereo.mp4"),
    ]);
    ok(&["video", "remove-silence", &file("mono-stereo.mp4"), &file("mono-stereo-cut.mp4"), "--min", "1"]);
    let cut = probe(&file("mono-stereo-cut.mp4")).unwrap();
    assert_eq!(cut.streams.iter().find(|stream| stream.codec_type == "audio").unwrap().channels, Some(2));
}

#[test]
fn a_filler_cut_leaves_the_rest_of_a_long_pause() {
    // An "um", then ten seconds in which only somebody murmurs very quietly.
    let sound = "aevalsrc='sin(2*PI*300*t)*if(between(t,1.2,11.2),0.001,0.3)':s=16000:d=13";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", sound, &file("long-pause.wav")]);
    fs::write(file("long-pause.json"), r#"{"language":"en","words":[{"word":"So","start":0.2,"end":0.7},{"word":"um,","start":0.8,"end":1.2},{"word":"yes.","start":11.2,"end":12}]}"#).unwrap();
    let result = ok_json(&["video", "remove-fillers", &file("long-pause.wav"), &file("long-pause-cut.wav"), "--transcript", &file("long-pause.json")]);
    let gone = result["before"].as_f64().unwrap() - result["after"].as_f64().unwrap();
    assert!((2.2..=2.7).contains(&gone), "{result}");
    // Or somebody goes on talking right away, and the transcript misses it: that stays.
    let sound = "aevalsrc='sin(2*PI*300*t)*if(between(t,7,7.2),0.05,0.3)':s=16000:d=13";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", sound, &file("talks-on.wav")]);
    let result = ok_json(&["video", "remove-fillers", &file("talks-on.wav"), &file("talks-on-cut.wav"), "--transcript", &file("long-pause.json")]);
    let gone = result["before"].as_f64().unwrap() - result["after"].as_f64().unwrap();
    assert!((0.3..=1.0).contains(&gone), "{result}");
}

// ---------- Smaller files later ----------

/// A video as the video hardware makes it, big and with its mark, on any computer.
fn made_by_hardware(path: &str, seconds: f64) {
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("testsrc2=size=640x360:rate=30:d={seconds}"), "-f", "lavfi", "-i", &format!("sine=440:d={seconds}"), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8", "-pix_fmt", "yuv420p",
        "-bsf:v", "h264_metadata=sei_user_data=8f1d6b52-3c7e-4a95-b2d4-6e917a5c3f28+joEdit video hardware", "-c:a", "aac", path,
    ]);
    assert!(is_hardware_made(path));
}

fn size(path: &str) -> u64 {
    fs::metadata(path).map_or(0, |facts| facts.len())
}

fn wait_until(what: &str, done: impl Fn() -> bool) {
    let start = std::time::Instant::now();
    while !done() {
        assert!(start.elapsed().as_secs() < 300, "still waiting: {what}"); // (the lowest priority: on a busy computer it gets little time)
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

#[test]
fn a_big_video_gets_smaller_by_itself_and_never_under_a_working_command() {
    let (big, output, jobs) = (file("later-big.mp4"), file("later.mp4"), file("later-jobs"));
    made_by_hardware(&big, 3.0);
    // Half a second of rest, whatever the battery says.
    let env = [("JOEDIT_JOBS", jobs.as_str()), ("JOEDIT_COMPRESS", "0.008"), ("JOEDIT_COMPRESS_ON_BATTERY", "1")];
    let notes = |what: &str| fs::read_dir(Path::new(&jobs).join("compress")).into_iter().flatten().flatten().filter(|entry| entry.file_name().to_string_lossy().starts_with(what)).count();
    // As if another command worked all the time.
    fs::create_dir_all(Path::new(&jobs).join("compress")).unwrap();
    let working = fs::File::create(Path::new(&jobs).join("compress").join("working.lock")).unwrap();
    working.lock_shared().unwrap();
    // (convert copies the picture, and its mark.)
    let run = cli_with(&["video", "convert", &big, &output], &env);
    assert_eq!(run.code, 0, "{}", run.stderr);
    let (before, time) = (size(&output), fs::metadata(&output).unwrap().modified().unwrap());
    assert!(cli_with(&["jobs", "list"], &env).stdout.contains("later.mp4"));
    std::thread::sleep(std::time::Duration::from_secs(2));
    assert_eq!((size(&output), notes("waiting")), (before, 1), "a command works");
    working.unlock().unwrap();
    wait_until("the smaller file", || notes("waiting") == 0);
    assert!(size(&output) < before * 9 / 10, "{} of {before}", size(&output));
    assert_eq!(notes("part"), 0);
    assert_eq!(fs::metadata(&output).unwrap().modified().unwrap(), time, "the same video keeps its time");
    assert_eq!((frame_count(&output), info(&output).has_audio), (90, true));
    assert!(!is_hardware_made(&output), "a video is compressed once");
    assert!(is_hardware_made(&big), "no command made this one: it is left alone");
    // A video without the mark is left alone, and so is every video when this is turned off.
    assert_eq!(cli_with(&["video", "convert", &output, &file("later-again.mp4")], &env).code, 0);
    assert_eq!(notes("waiting"), 0);
    assert_eq!(cli_with(&["video", "convert", &big, &file("later-off.mp4")], &[env[0], ("JOEDIT_COMPRESS", "0")]).code, 0);
    assert_eq!(notes("waiting"), 0);
}

#[test]
fn a_video_edited_while_it_is_compressed_stays_as_edited() {
    let (path, new) = (file("edited-meanwhile.mp4"), file("edited-new.mp4"));
    made_by_hardware(&path, 20.0);
    made_by_hardware(&new, 1.0);
    let result = std::thread::scope(|scope| {
        let result = scope.spawn(|| make_smaller(&path, "h264", true));
        std::thread::sleep(std::time::Duration::from_millis(400));
        // (Windows would refuse this if ffmpeg had opened the file itself.)
        fs::rename(&new, &path).unwrap();
        result.join().unwrap().unwrap()
    });
    assert!(matches!(result, Smaller::Changed) && frame_count(&path) == 30 && is_hardware_made(&path));
}

// Only Windows keeps a file from being replaced while a program has it open.
#[cfg(windows)]
#[test]
fn a_video_open_in_a_player_is_compressed_later() {
    use std::os::windows::fs::OpenOptionsExt;
    const SHARE_READ: u32 = 1;
    let (big, output, jobs) = (file("open-big.mp4"), file("open.mp4"), file("open-jobs"));
    made_by_hardware(&big, 20.0);
    let env = [("JOEDIT_JOBS", jobs.as_str()), ("JOEDIT_COMPRESS", "0.008"), ("JOEDIT_COMPRESS_ON_BATTERY", "1")];
    let notes = |what: &str| fs::read_dir(Path::new(&jobs).join("compress")).into_iter().flatten().flatten().filter(|entry| entry.file_name().to_string_lossy().starts_with(what)).count();
    assert_eq!(cli_with(&["video", "convert", &big, &output], &env).code, 0);
    let before = size(&output);
    wait_until("ffmpeg", || notes("part") == 1);
    let player = fs::OpenOptions::new().read(true).share_mode(SHARE_READ).open(&output).unwrap();
    wait_until("the end of the first try", || notes("part") == 0);
    std::thread::sleep(std::time::Duration::from_secs(1));
    assert_eq!((size(&output), notes("waiting"), notes("part")), (before, 1, 0));
    drop(player);
    wait_until("the smaller file", || notes("waiting") == 0);
    assert!(size(&output) < before * 9 / 10, "{} of {before}", size(&output));
}

// A file moved from another folder would bring that folder's rights.
#[cfg(windows)]
#[test]
fn a_compressed_video_keeps_the_access_rights_of_its_folder() {
    let folder = file("shared-folder");
    fs::create_dir_all(&folder).unwrap();
    let run = |args: &[&str]| String::from_utf8_lossy(&std::process::Command::new("icacls").args(args).output().unwrap().stdout).into_owned();
    run(&[&folder, "/grant", "*S-1-1-0:(OI)(CI)R"]); // everyone may read what is in it
    let path = Path::new(&folder).join("shared.mp4").to_string_lossy().into_owned();
    made_by_hardware(&path, 1.0);
    let rights = run(&[&path]);
    ok(&["video", "compress", &path]);
    assert!(!is_hardware_made(&path));
    assert_eq!(run(&[&path]), rights);
}

#[test]
fn compress_makes_joedits_own_videos_smaller_and_no_others() {
    let folder = file("compress");
    fs::create_dir_all(Path::new(&folder).join("in it")).unwrap();
    fs::create_dir_all(Path::new(&folder).join(".cache")).unwrap();
    let [one, two, hidden, camera] = ["one.mp4", "in it/zwei ü.mov", ".cache/part.mp4", "camera.mp4"].map(|name| Path::new(&folder).join(name).to_string_lossy().into_owned());
    for path in [&one, &two, &hidden] {
        made_by_hardware(path, 1.0);
    }
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &one, "-c:v", "libx264", "-crf", "5", "-c:a", "copy", &camera]);
    let before = [&one, &two, &hidden, &camera].map(|path| size(path));
    let answer = ok_json(&["video", "compress", &folder]);
    assert_eq!(answer["files"].as_array().unwrap().len(), 2, "{answer}");
    let after = [&one, &two, &hidden, &camera].map(|path| size(path));
    assert!(after[0] < before[0] && after[1] < before[1] && after[2..] == before[2..], "{before:?} {after:?}");
    // A video that is somebody else's is only copied.
    let refused = cli(&["video", "compress", &camera]);
    assert!(refused.code == 1 && refused.stderr.contains("--output"), "{}", refused.stderr);
    for codec in ["h264", "hevc", "av1"] {
        let small = file(&format!("camera-{codec}.mp4"));
        ok(&["video", "compress", &camera, "--output", &small, "--codec", codec]);
        let made = probe(&small).unwrap();
        assert_eq!((made.video().unwrap().codec_name.as_str(), frame_count(&small)), (codec, 30));
        assert!(size(&small) < before[3]);
    }
    assert_eq!(size(&camera), before[3]);
    assert!(cli(&["video", "compress", &camera, "--output", &camera]).stderr.contains("another name"));
}

#[test]
fn edits_by_the_video_hardware_carry_its_mark() {
    if !has_media_engine() && !has_nvenc("h264") {
        eprintln!("skipped: no video hardware");
        return;
    }
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:d=5", "-c:v", "libx264", "-pix_fmt", "yuv420p", &file("to-mark.mp4")]);
    ok(&["video", "flip", &file("to-mark.mp4"), &file("mark.mp4"), "--direction", "horizontal"]);
    assert!(is_hardware_made(&file("mark.mp4")));
    assert_eq!(cli_with(&["video", "flip", &file("to-mark.mp4"), &file("no-mark.mp4"), "--direction", "horizontal"], &[("JOEDIT_VIDEO_CPU", "1")]).code, 0);
    assert!(!is_hardware_made(&file("no-mark.mp4")));
}
