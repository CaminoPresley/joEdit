//! The look area: contact sheets and strips, cuts, comparisons, colors, search by meaning, objects, faces,
//! reading text, tracking and the footage index. Run with: cargo test --test look

mod common;

use common::*;
use joedit::areas::{look, picture, video};
use joedit::core::shared::{TextStyle, draw_text, picture_canvas, save_canvas};
use std::fs;
use std::path::Path;

// The size of a picture made by a test.
fn size(path: &str) -> (u32, u32) {
    let info = picture::info(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    (info.width, info.height)
}

// Write text on a picture, as `picture text` does (white, bold, `size` pixels, (x, y) the top of the text).
fn write_text(input: &str, output: &str, text: &str, x: f64, y: f64, size: f64) {
    let mut surface = picture_canvas(input).expect("open picture");
    draw_text(surface.canvas(), text, x, y, &TextStyle { size: Some(size), ..Default::default() }).expect("draw text");
    save_canvas(&mut surface, output, 0).expect("save picture");
}

// A real photo that comes with macOS (an iPhone-style .heic), so no download is needed.
const ZEBRA: &str = "/Library/User Pictures/Animals/Zebra.heic";

#[test]
fn sheet_makes_a_labelled_grid_of_frames() {
    setup();
    let result = ok_json(&["look", "sheet", &file("in.mp4"), &file("sheet.png"), "--count", "4", "--width", "160"]);
    assert_eq!(result["times"].as_array().unwrap().len(), 4);
    // 2x2 grid of 160px frames, plus spacing and a title.
    let (width, height) = size(&file("sheet.png"));
    assert!((320..400).contains(&width), "width {width}");
    assert!(height > 240, "height {height}");
}

#[test]
fn sheet_fills_a_page_and_no_more() {
    setup();
    for (name, shape) in [("wide", "1920x1080"), ("upright", "1080x1920")] {
        let (video, sheet) = (file(&format!("{name}-page.mp4")), file(&format!("{name}-page.png")));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("testsrc2=s={shape}:r=10:d=2"), "-pix_fmt", "yuv420p", &video]);
        ok(&["look", "sheet", &video, &sheet]);
        let (width, height) = size(&sheet);
        assert!(width.max(height) <= 1544 && width.max(height) > 1400, "{name}: {width}x{height}");
    }
}

#[test]
fn sheet_shows_the_frame_of_each_time() {
    setup();
    // A new grey every 0.5 s, at 24 frames a second.
    let steps: Vec<String> = (0..8).map(|n| format!("color=c=0x{0:02x}{0:02x}{0:02x}:s=320x180:r=24:d=0.5[g{n}]", 20 + 30 * n)).collect();
    let joined: String = (0..8).map(|n| format!("[g{n}]")).collect();
    run_ffmpeg(&["-loglevel", "error", "-y", "-filter_complex", &format!("{};{joined}concat=n=8:v=1:a=0,format=yuv420p[v]", steps.join(";")), "-map", "[v]", &file("greys.mp4")]);
    ok(&["look", "strip", &file("greys.mp4"), &file("greys.png"), "--start", "0.02", "--end", "3.52", "--count", "8", "--width", "100"]);
    let strip = image::open(file("greys.png")).unwrap().to_rgb8();
    let seen: Vec<u8> = (0..8).map(|n| strip.get_pixel(8 + 108 * n + 50, strip.height() - 50).0[0]).collect();
    assert!(seen.iter().enumerate().all(|(n, grey)| (i32::from(*grey) - 20 - 30 * n as i32).abs() < 8), "{seen:?}");
}

// How bright (0 to 255) the middle of each frame of a strip is.
fn strip_brightness(input: &str, start: f64, end: f64, count: usize, width: usize) -> Vec<u8> {
    let output = format!("{input}-strip.png");
    ok(&["look", "strip", input, &output, "--start", &start.to_string(), "--end", &end.to_string(), "--count", &count.to_string(), "--width", &width.to_string()]);
    let strip = image::open(&output).unwrap().to_rgb8();
    let middle = (strip.height() - 30) / 2 + 15;
    let row = (0..count).map(|n| strip.get_pixel((8 + (8 + width) * n + width / 2) as u32, middle).0[1]);
    row.collect()
}

#[test]
fn a_long_video_can_be_looked_at_many_times() {
    setup();
    // Twenty minutes with another grey every two seconds, looked at that often.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=black:s=64x64:r=2:d=1200,format=gray,geq=lum='30*mod(floor(N/4),7)',format=yuv420p", "-crf", "10", &file("long.mp4")]);
    let seen = strip_brightness(&file("long.mp4"), 0.0, 1198.0, 600, 16);
    let wrong: Vec<_> = seen.iter().enumerate().filter(|(n, light)| (i32::from(**light) - 30 * (*n as i32 % 7)).abs() > 8).collect();
    assert!(wrong.is_empty(), "{wrong:?}");
    // Four minutes of 24 frames a second.
    let folder = file("long-footage");
    fs::create_dir_all(&folder).unwrap();
    let inside = |name: &str| Path::new(&folder).join(name).to_string_lossy().into_owned();
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=gray:s=64x64:r=24:d=240", "-pix_fmt", "yuv420p", &inside("four.mp4")]);
    let watched = ok_json(&["look", "watch", &inside("four.mp4"), "--every", "2", "--output", &file("watched-four")]);
    assert_eq!(watched["checkedEvery"], 2, "{watched}");
    if has_model("faces") {
        ok(&["look", "index", &folder, "--only", "faces"]);
        let log = logged(&inside("index.json"));
        assert!(log["four.mp4"].get("error").is_none() && log["four.mp4"]["faces"]["most"] == 0, "{}", log["four.mp4"]);
    }
}

#[test]
fn a_picture_that_starts_after_its_sound_is_seen_when_a_player_shows_it() {
    setup();
    // Sound from 0, a picture from 1 s to 4 s, white (a title, when text can be read) from 2 s to 3 s.
    let late = |picture: &str, name: &str| {
        run_ffmpeg(&["-loglevel", "error", "-y", "-itsoffset", "1", "-i", &file(picture), "-f", "lavfi", "-i", "sine=f=300:d=4", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", &file(name)]);
    };
    let white = "color=black:s=640x360:r=24:d=3,drawbox=c=white:t=fill:enable='between(t,0.99,1.98)'";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", white, "-pix_fmt", "yuv420p", &file("white-later.mp4")]);
    late("white-later.mp4", "late.mp4");
    late("white-later.mp4", "late.mkv");
    for name in ["late.mp4", "late.mkv"] {
        let late = file(name);
        let length = look::picture_length(&late);
        assert!((length - 4.0).abs() < 0.05, "{name}: the picture ends at {length}");
        let seen = strip_brightness(&late, 0.5, 3.5, 7, 100);
        assert_eq!(seen.iter().map(|light| *light > 128).collect::<Vec<_>>(), [false, false, false, true, true, false, false], "{name}: {seen:?}");
        let watched = ok_json(&["look", "watch", &late, "--every", "1", "--output", &file("watched-late")]);
        assert_eq!(watched["scenes"], serde_json::json!([{ "start": 0, "end": 2 }, { "start": 2, "end": 3 }, { "start": 3, "end": 4 }]), "{name}: {watched}");
    }
    if has_model("read") {
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0x334455:s=960x540", "-frames:v", "1", &file("late-card.png")]);
        write_text(&file("late-card.png"), &file("late-title.png"), "GRAND OPENING", 100.0, 200.0, 90.0);
        run_ffmpeg(&[
            "-loglevel", "error", "-y", "-loop", "1", "-r", "24", "-t", "3", "-i", &file("late-card.png"), "-loop", "1", "-r", "24", "-t", "3", "-i", &file("late-title.png"),
            "-filter_complex", "[0][1]overlay=enable='between(t,0.99,1.98)'", "-pix_fmt", "yuv420p", &file("title-later.mp4"),
        ]);
        late("title-later.mp4", "late-title.mp4");
        let read = ok_json(&["look", "read", &file("late-title.mp4")]);
        let watched = ok_json(&["look", "watch", &file("late-title.mp4"), "--every", "1", "--output", &file("watched-late-title")]);
        for text in [&read["texts"][0], &watched["text"][0]] {
            assert_eq!([&text["text"], &text["start"], &text["end"]], [&serde_json::json!("GRAND OPENING"), &serde_json::json!(2), &serde_json::json!(3)], "{read} {watched}");
        }
    }
}

#[test]
fn frames_of_a_video_with_uneven_times_are_found_by_their_own_times() {
    setup();
    // 13 black frames over 4 s, but the one from 0.5 s to 0.6 s is white.
    let times = "if(lt(N,1),0,if(lt(N,2),350,if(lt(N,3),500,600+(N-3)*340)))";
    let frames = format!("color=black:s=320x180:r=10:d=1.3,drawbox=c=white:t=fill:enable='eq(n,2)',settb=1/1000,setpts='{times}'");
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", &frames, "-fps_mode", "vfr", "-enc_time_base", "1/1000", "-video_track_timescale", "1000", "-pix_fmt", "yuv420p",
        &file("uneven.mp4"),
    ]);
    let seen = strip_brightness(&file("uneven.mp4"), 0.1, 1.0, 10, 100);
    assert_eq!(seen.iter().map(|light| *light > 128).collect::<Vec<_>>(), [false, false, false, false, true, false, false, false, false, false], "{seen:?}");
}

#[test]
fn a_video_that_does_not_say_how_long_it_is_is_looked_at_to_its_end() {
    setup();
    // As a live recording leaves it: 16 s without a length anywhere.
    let live = |name: &str, seconds: u32| {
        let source = format!("testsrc2=s=320x180:r=24:d={seconds}");
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &source, "-pix_fmt", "yuv420p", "-f", "matroska", "-live", "1", &file(name)]);
        file(name)
    };
    let video = live("live.mkv", 16);
    let length = look::picture_length(&video);
    assert!((length - 16.0).abs() < 0.05, "{length}");
    let sheet = ok_json(&["look", "sheet", &video, &file("live.png"), "--count", "4"]);
    assert_eq!(sheet["times"], serde_json::json!([2, 6, 10, 14]), "{sheet}");
    let watched = ok_json(&["look", "watch", &live("live-short.mkv", 3), "--output", &file("watched-live")]);
    assert_eq!([&watched["duration"], &watched["scenes"][0]["end"]], [3, 3], "{watched}");
    if has_model("faces") {
        assert_eq!(ok_json(&["look", "faces", &video, "--every", "6"])["checked"], 3);
    }
    if has_model("read") {
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0x334455:s=960x540", "-frames:v", "1", &file("live-card.png")]);
        write_text(&file("live-card.png"), &file("live-title.png"), "GRAND OPENING", 100.0, 200.0, 90.0);
        run_ffmpeg(&["-loglevel", "error", "-y", "-loop", "1", "-r", "24", "-t", "2", "-i", &file("live-title.png"), "-pix_fmt", "yuv420p", "-f", "matroska", "-live", "1", &file("live-title.mkv")]);
        let text = ok_json(&["look", "read", &file("live-title.mkv")])["texts"][0].clone();
        assert_eq!([&text["start"], &text["end"]], [0, 2], "{text}");
    }
}

#[test]
fn footage_that_is_odd_in_two_ways_is_seen_as_a_player_shows_it() {
    setup();
    // A second of red, one of green in a smaller size and one of blue in the first size, in one stream.
    let mut joined = Vec::new();
    for (color, size) in [("red", "640x360"), ("lime", "320x240"), ("blue", "640x360")] {
        let part = file("odd-part.hevc");
        run_ffmpeg(&[
            "-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("color={color}:s={size}:r=25:d=1"), "-pix_fmt", "yuv420p", "-c:v", "libx265", "-preset", "ultrafast",
            "-x265-params", "log-level=error", "-bf", "0", "-f", "hevc", &part,
        ]);
        joined.extend(fs::read(&part).unwrap());
    }
    fs::write(file("odd-joined.hevc"), joined).unwrap();
    let times = "setts=pts=N/25/TB:dts=N/25/TB:duration=1/25/TB";
    let sizes = file("odd-sizes.mp4");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "hevc", "-framerate", "25", "-i", &file("odd-joined.hevc"), "-c", "copy", "-bsf:v", times, &sizes]);
    // Its picture is turned on its side, starts a second after the sound, and the file does not say how long it is.
    run_ffmpeg(&["-loglevel", "error", "-y", "-display_rotation", "90", "-i", &sizes, "-c", "copy", &file("odd-turned.mp4")]);
    let late = ["-loglevel", "error", "-y", "-itsoffset", "1", "-display_rotation", "90", "-i", &sizes, "-f", "lavfi", "-i", "sine=f=300:d=4", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac"];
    run_ffmpeg(&[&late[..], &[&file("odd-late.mp4")]].concat());
    run_ffmpeg(&[&late[..], &["-f", "matroska", "-live", "1", &file("odd-late-live.mkv")]].concat());
    let colors = |input: &str, times: &[f64]| -> Vec<&str> {
        let output = format!("{input}.png");
        let color = |time: &f64| {
            ok(&["look", "strip", input, &output, "--start", &time.to_string(), "--end", &(time + 0.01).to_string(), "--count", "2", "--width", "100"]);
            let strip = image::open(&output).unwrap().to_rgb8();
            let [r, g, b] = strip.get_pixel(58, (strip.height() - 30) / 2 + 15).0;
            ["red", "lime", "blue"][[r, g, b].iter().enumerate().max_by_key(|(_, light)| **light).unwrap().0]
        };
        times.iter().map(color).collect()
    };
    for (name, late, turned) in [("odd-sizes.mp4", 0.0, false), ("odd-turned.mp4", 0.0, true), ("odd-late.mp4", 1.0, true), ("odd-late-live.mkv", 1.0, true)] {
        let input = file(name);
        let length = look::picture_length(&input);
        assert!((length - 3.0 - late).abs() < 0.05, "{name}: {length}");
        let at = [0.2, late + 0.8, late + 1.2, late + 1.8, late + 2.2, late + 2.9];
        assert_eq!(colors(&input, &at), ["red", "red", "lime", "lime", "blue", "blue"], "{name}");
        let watched = ok_json(&["look", "watch", &input, "--count", "4", "--output", &file("watched-odd")]);
        let cuts: Vec<f64> = watched["scenes"].as_array().unwrap().iter().skip(1).map(|scene| scene["start"].as_f64().unwrap() - late).collect();
        assert!(cuts.len() == 2 && (cuts[0] - 1.0).abs() < 0.05 && (cuts[1] - 2.0).abs() < 0.05, "{name}: {watched}");
        assert!(watched.get("warnings").is_none(), "{name}: {watched}");
        let (width, height) = (watched["width"].as_u64().unwrap(), watched["height"].as_u64().unwrap());
        assert_eq!((width, height), if turned { (360, 640) } else { (640, 360) }, "{name}");
        // Its frames stand upright, 100 px wide.
        let strip = size(&format!("{input}.png"));
        assert_eq!(strip.1 > 170, turned, "{name}: {strip:?}");
    }
}

#[test]
fn a_file_that_is_cut_off_is_looked_at_to_its_real_end() {
    setup();
    // Twelve seconds in greys that change each second, the picture a second after the sound. Then only its first part.
    let (whole, sound) = (file("cut-whole.mp4"), ["-f", "lavfi", "-i", "sine=f=300:d=13"]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=black:s=320x180:r=24:d=12,format=gray,geq=lum='30*mod(floor(N/24),7)+random(1)*8',format=yuv420p", "-g", "24", &whole]);
    let late = [&["-loglevel", "error", "-y", "-itsoffset", "1", "-i", &whole][..], &sound, &["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart"]].concat();
    for kind in ["mp4", "mkv"] {
        let (healthy, cut) = (file(&format!("cut-healthy.{kind}")), file(&format!("cut-off.{kind}")));
        run_ffmpeg(&[&late[..], &[&healthy]].concat());
        assert!((look::picture_length(&healthy) - 13.0).abs() < 0.05, "{kind}");
        assert!(ok_json(&["look", "scenes", &healthy]).get("warnings").is_none(), "{kind}");
        let bytes = fs::read(&healthy).unwrap();
        fs::write(&cut, &bytes[..bytes.len() * 6 / 10]).unwrap();
        let length = look::picture_length(&cut);
        assert!((4.0..11.0).contains(&length), "{kind}: {length}");
        let watched = ok_json(&["look", "watch", &cut, "--count", "4", "--output", &file("watched-cut")]);
        assert!((watched["scenes"].as_array().unwrap().last().unwrap()["end"].as_f64().unwrap() - length).abs() < 0.02, "{kind}: {length} {watched}");
        assert!(watched["sheetTimes"][3].as_f64().unwrap() < length, "{kind}: {watched}");
        // The picture that is there, at its own times.
        let last = length - 0.5;
        let seen = strip_brightness(&cut, last - 3.0, last, 4, 100);
        let wanted = (0..4).map(|n| 30 * ((last - 3.0 + f64::from(n) - 1.0) as i32 % 7) + 4);
        assert!(seen.iter().zip(wanted).all(|(light, wanted)| (i32::from(*light) - wanted).abs() < 10), "{kind}: {seen:?} up to {last}");
        for command in [vec!["look", "scenes", &cut], vec!["look", "sheet", &cut, &file("cut-sheet.png")]] {
            for answer in [&watched, &ok_json(&command)] {
                assert!(answer["warnings"][0].as_str().is_some_and(|text| text.contains("cut off after")), "{kind}, {command:?}: {answer}");
            }
        }
    }
}

#[test]
fn seconds_between_checks_are_a_number_above_zero() {
    setup();
    fs::create_dir_all(file("every")).unwrap();
    fs::copy(file("silent.mp4"), Path::new(&file("every")).join("silent.mp4")).unwrap();
    let (video, folder, out) = (file("silent.mp4"), file("every"), file("every.json"));
    let mut commands = vec![vec!["look", "watch", &video]];
    commands.extend([("objects", "objects"), ("faces", "faces"), ("read", "read")].iter().filter(|(_, model)| has_model(model)).map(|(command, _)| vec!["look", *command, &video]));
    if has_model("faces") {
        commands.push(vec!["look", "index", &folder, "--only", "faces"]);
        commands.push(vec!["video", "blur-faces", &video, &out]);
    }
    if has_model("objects") {
        commands.push(vec!["look", "track", &video, &out]);
        commands.push(vec!["video", "reframe", &video, &out, "--aspect", "9:16", "--follow"]);
    }
    if has_model("vision") {
        commands.push(vec!["look", "find", &video, "--query", "a dog"]);
    }
    for command in &commands {
        for every in ["--every=0", "--every=-1", "--every=inf", "--every=nan"] {
            let run = cli(&[command.as_slice(), &[every]].concat());
            assert!(run.code == 1 && run.stderr.contains("--every") && !run.stderr.contains("panicked"), "{command:?} {every}: {} {}", run.stdout, run.stderr);
        }
    }
}

#[test]
fn sheet_explains_that_sound_files_have_no_picture() {
    setup();
    let result = cli(&["look", "sheet", &file("sound.mp3"), &file("x.png")]);
    assert_eq!(result.code, 1);
    assert!(result.stderr.contains("listen wave"), "{}", result.stderr);
}

#[test]
fn strip_makes_one_row_of_frames() {
    setup();
    let result = ok_json(&["look", "strip", &file("in.mp4"), &file("strip.png"), "--start", "1", "--end", "2", "--count", "5", "--width", "100"]);
    assert_eq!(result["times"], serde_json::json!([1, 1.25, 1.5, 1.75, 2]));
    let (width, height) = size(&file("strip.png"));
    assert!(width >= 500 && width > height * 3, "{width}x{height}");
}

#[test]
fn sheet_and_strip_work_when_the_sound_outlasts_the_picture() {
    setup();
    // 2 s of picture and 4 s of sound (common after adding music or a voice-over).
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=2", "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("long-sound.mp4"),
    ]);
    let result = ok_json(&["look", "sheet", &file("long-sound.mp4"), &file("long-sound-sheet.png"), "--count", "6", "--width", "120"]);
    let times: Vec<f64> = result["times"].as_array().unwrap().iter().map(|t| t.as_f64().unwrap()).collect();
    assert!(times.iter().all(|t| *t < 2.0), "frames past the picture's end: {times:?}");
    let strip = ok_json(&["look", "strip", &file("long-sound.mp4"), &file("long-sound-strip.png"), "--start", "1", "--end", "4", "--count", "4", "--width", "100"]);
    assert!(strip["times"][3].as_f64().unwrap() < 2.0, "{strip}");
    // Many frames from a short clip: every one is found (a missing one would repeat the frame before it).
    ok(&["look", "sheet", &file("silent.mp4"), &file("dense-sheet.png"), "--count", "70", "--width", "40"]);
    ok(&["look", "colors", &file("long-sound.mp4")]);
}

#[test]
fn colors_leave_out_see_through_pixels() {
    setup();
    // A red dot on a see-through picture: the colors are red only (not black for the empty part).
    paint(&file("dot-colors.png"), 100, 100, |x, y| if in_circle(x, y, 50.0, 50.0, 20.0) { RED } else { CLEAR });
    let result = ok_json(&["look", "colors", &file("dot-colors.png"), "--count", "3"]);
    let colors = result["colors"].as_array().unwrap();
    assert_eq!(colors.len(), 1, "{colors:?}");
    assert_eq!(colors[0]["hex"], "#FF0000");
    assert_eq!(cli(&["look", "colors", &file("dot-colors.png"), "--count", "0"]).code, 1);
}

#[test]
fn same_picture_ignores_noise_but_not_a_changed_word() {
    let (width, height) = (320u32, 180u32);
    let frame = |digit_on: bool, noise: u8| -> Vec<u8> {
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                // A dark frame with a white "digit" (a 10x14 block) that a changed frame does not have.
                let lit = digit_on && (150..160).contains(&x) && (80..94).contains(&y);
                let v = if lit { 255 } else { 40 + ((x * 7 + y * 13) % 3) as u8 * noise };
                pixels.extend([v, v, v, 255]);
            }
        }
        pixels
    };
    assert!(look::same_picture(&frame(true, 0), &frame(true, 2), width, height), "noise counted as a change");
    assert!(!look::same_picture(&frame(true, 0), &frame(false, 0), width, height), "a changed digit was missed");
}

#[test]
fn read_reads_a_still_video_once_and_keeps_its_text_for_every_check() {
    if !has_model("read") {
        return skip("read model not installed");
    }
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0x223344:s=1280x720", "-frames:v", "1", &file("slide.png")]);
    write_text(&file("slide.png"), &file("slide.png"), "QUARTERLY RESULTS", 120.0, 280.0, 90.0);
    run_ffmpeg(&["-loglevel", "error", "-y", "-loop", "1", "-t", "6", "-i", &file("slide.png"), "-r", "25", "-pix_fmt", "yuv420p", &file("slide.mp4")]);
    let started = std::time::Instant::now();
    let result = ok_json(&["look", "read", &file("slide.mp4")]);
    let seconds = started.elapsed().as_secs_f64();
    assert_eq!(result["checked"], 6);
    assert_eq!(result["texts"][0]["text"], "QUARTERLY RESULTS", "{result}");
    assert_eq!((result["texts"][0]["start"].as_f64(), result["texts"][0]["end"].as_f64()), (Some(0.0), Some(6.0)), "{result}");
    eprintln!("read 6 checks of a still slide in {seconds:.1} s");
}

#[test]
fn find_in_a_folder_skips_a_broken_file() {
    if !has_model("vision") {
        return skip("vision model not installed");
    }
    let folder = file("find-folder");
    fs::create_dir_all(&folder).unwrap();
    paint(&format!("{folder}/ball.png"), 160, 120, |x, y| if in_circle(x, y, 80.0, 60.0, 40.0) { RED } else { WHITE });
    paint(&format!("{folder}/sky.png"), 160, 120, |_, _| [59, 130, 246, 255]);
    fs::write(format!("{folder}/broken.mp4"), b"12345").unwrap();
    fs::write(format!("{folder}/broken.png"), b"12345").unwrap();
    let result = ok_json(&["look", "find", &folder, "--query", "a red ball", "--top", "1"]);
    assert_eq!(result["searched"], 2, "{result}");
    assert!(result["matches"][0]["file"].as_str().unwrap().ends_with("ball.png"), "{result}");
    // Skipped files are named the same way as the matches (the path in the folder searched).
    let skipped: Vec<&str> = result["skipped"].as_array().unwrap().iter().map(|s| s["file"].as_str().unwrap()).collect();
    let names: Vec<String> = skipped.iter().map(|s| std::path::Path::new(s).file_name().unwrap().to_string_lossy().into_owned()).collect();
    assert_eq!(names, ["broken.mp4", "broken.png"]);
    let matched = result["matches"][0]["file"].as_str().unwrap();
    assert_eq!(std::path::Path::new(matched).parent(), std::path::Path::new(skipped[0]).parent(), "{result}");
}

#[test]
fn scenes_finds_the_cut_between_two_clips() {
    setup();
    ok(&["video", "concat", &file("in.mp4"), &file("silent.mp4"), &file("two-shots.mp4")]);
    let result = ok_json(&["look", "scenes", &file("two-shots.mp4")]);
    assert_eq!(result["count"], 1);
    let cut = result["cuts"][0].as_f64().unwrap();
    assert!((cut - 3.0).abs() < 0.1, "cut at {cut}");
}

#[test]
fn scenes_finds_a_dissolve_and_no_cut_in_a_flash() {
    setup();
    let film = |name: &str, graph: &str| {
        run_ffmpeg(&["-loglevel", "error", "-y", "-filter_complex", graph, "-map", "[v]", "-pix_fmt", "yuv420p", &file(name)]);
        ok_json(&["look", "scenes", &file(name)])["cuts"].as_array().unwrap().iter().map(|c| c.as_f64().unwrap()).collect::<Vec<f64>>()
    };
    let dissolve = film("dissolve.mp4", &format!("{MOVING},settb=1/24[a];{OTHER},settb=1/24[b];[a][b]xfade=transition=fade:duration=0.5:offset=2.5[v]"));
    assert!(dissolve.len() == 1 && (2.4..3.1).contains(&dissolve[0]), "{dissolve:?}");
    let flash = film("flash.mp4", &format!("{MOVING},drawbox=color=white:t=fill:enable='between(n,36,37)'[v]"));
    assert!(flash.is_empty(), "{flash:?}");
}

#[test]
fn a_quick_zoom_is_no_cut() {
    setup();
    // One picture: a second still, half a second in which it gets 2.5 times as big, and a second still.
    let part = "clip((on/30-1)/0.5\\,0\\,1)";
    let zoom = format!("zoompan=z='pow(2.5\\,{part}*{part}*(3-2*{part}))':x='(iw-iw/zoom)*0.4':y='(ih-ih/zoom)*0.6':d=75:s=640x360:fps=30,format=yuv420p");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=1920x1080", "-frames:v", "1", &file("zoom.png")]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("zoom.png"), "-vf", &zoom, &file("zoom.mp4")]);
    let found = ok_json(&["look", "scenes", &file("zoom.mp4")]);
    assert_eq!(found["count"], 0, "{found}");
}

// The cuts of a film made by an ffmpeg graph that ends in [v].
fn cuts_of(name: &str, graph: &str) -> Vec<f64> {
    run_ffmpeg(&["-loglevel", "error", "-y", "-filter_complex", graph, "-map", "[v]", "-pix_fmt", "yuv420p", &file(name)]);
    look::scenes(&file(name), 0.3).unwrap().cuts
}

#[test]
fn a_fast_pan_is_no_cut() {
    setup();
    // The camera swings over one wide picture in 0.8 s, 2.3 times the width of the frame: to the right, to the left, and
    // down with a shaking hand.
    let part = "clip((t-0.6)/0.8,0,1)";
    let shaking = format!("crop=320:180:x='100+3*sin(t*37)':y='420*{part}+3*sin(t*41)'");
    for (name, crop) in [
        ("pan-right", format!("crop=320:180:x='740*{part}':y=200")),
        ("pan-left", format!("crop=320:180:x='740*(1-{part})':y=200")),
        ("pan-down", shaking),
    ] {
        let clip = format!("{name}.mp4");
        assert!(cuts_of(&clip, &format!("mandelbrot=s=1060x610:r=25,trim=start_frame=30:end_frame=31,loop=49:1,setpts=N/25/TB,{}[v]", crop.replace(',', "\\,"))).is_empty(), "{name}");
        let take = ok_json(&["look", "take", &file(&clip), "--output", &file(name)]);
        assert!(!codes(&take).iter().any(|code| code.contains("unasked-cut")), "{take}");
    }
}

#[test]
fn a_jump_in_a_moving_shot_is_a_cut() {
    // A pan that leaves out five frames, and one that is suddenly a quarter closer.
    let jump = file("jump-in-pan.mp4");
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=768x432:r=30:d=3",
        "-vf", "crop=384:216:'30+8*clip(n-20,0,23)':108,select='not(between(n,30,34))',setpts=N/(30*TB)", "-frames:v", "60", "-pix_fmt", "yuv420p", "-crf", "15", &jump,
    ]);
    assert_eq!(look::scenes(&jump, 0.3).unwrap().cuts, [1.0]);
    let punch = file("punch-in-pan.mp4");
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-filter_complex",
        "mandelbrot=s=1280x720:r=30,trim=start_frame=30:end_frame=31,loop=59:1,setpts=N/30/TB,split[a][b];[a]crop=480:270:'60+6*n':200,trim=end_frame=30[wide];[b]crop=384:216:'108+6*n':227,scale=480:270,trim=start_frame=30,setpts=PTS-STARTPTS[close];[wide][close]concat",
        "-pix_fmt", "yuv420p", "-crf", "15", &punch,
    ]);
    assert_eq!(look::scenes(&punch, 0.3).unwrap().cuts, [1.0]);
}

#[test]
fn light_that_comes_on_and_stays_is_a_cut_and_a_flash_is_none() {
    let filmed = |name: &str, lit: &str| {
        let film = file(name);
        let filter = format!("loop=loop=-1:size=1:start=0,format=gray,{lit},format=yuv420p");
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=384x216:r=30:d=2", "-vf", &filter, "-t", "2", "-crf", "14", &film]);
        look::scenes(&film, 0.3).unwrap().cuts
    };
    assert_eq!(filmed("light-on.mp4", "lutyuv=y='(val-16)*0.2+16':enable='lt(t,1)',drawbox=x=30:y=100:w=32:h=20:c=white:t=fill:enable='gte(t,1)'"), [1.0]);
    assert!(filmed("light-flash.mp4", "lutyuv=y='val*0.3+165':enable='between(t,1,1.09)'").is_empty());
}

#[test]
fn a_fast_zoom_out_is_no_cut_at_any_frame_rate() {
    if !Path::new(ZEBRA).exists() {
        return skip("macOS sample photo missing");
    }
    for rate in [30, 50, 60, 120] {
        let film = file(&format!("zoom-out-{rate}.mp4"));
        let zoom = format!("scale=1536:864,zoompan=z='1+0.85*max(0,1-abs(on/{rate}-1.2)/0.7)':d={}:s=384x216:fps={rate},format=yuv420p", rate * 3);
        run_ffmpeg(&["-loglevel", "error", "-y", "-i", ZEBRA, "-vf", &zoom, &film]);
        let cuts = look::scenes(&film, 0.3).unwrap().cuts;
        assert!(cuts.is_empty(), "{rate} fps: {cuts:?}");
        let take = ok_json(&["look", "take", &film, "--output", &file(&format!("zoom-out-{rate}"))]);
        assert!(!take["faults"].to_string().contains("unasked-cut"), "{rate} fps: {take}");
    }
}

#[test]
fn a_fade_to_black_or_from_it_is_one_cut() {
    setup();
    // The camera moves on while the picture fades: new pictures in every frame, or each one shown twice.
    for (fps, pictures, seconds) in [(50, 50, 0.75), (60, 60, 0.75), (50, 25, 0.5), (60, 30, 0.5)] {
        for fade in ["in", "out"] {
            let graph = format!("mandelbrot=s=1060x610:r={pictures},trim=start_frame=30:end_frame=31,loop=149:1,setpts=N/{pictures}/TB,crop=320:180:x='100+60*t':y=200,fade={fade}:st=0.65:d={seconds},fps={fps},trim=duration=2[v]");
            let name = format!("fade-{fade}-{fps}-{pictures}.mp4");
            let cuts = cuts_of(&name, &graph);
            assert!(cuts.len() <= 1, "{name}: {cuts:?}");
        }
    }
}

#[test]
fn a_card_of_five_frames_keeps_both_cuts_at_60_fps() {
    setup();
    for fps in [25, 50, 60, 120] {
        let frames = if fps == 120 { 10 } else { 5 };
        let card = f64::from(frames) / f64::from(fps);
        let graph = format!("testsrc2=s=320x180:r={fps}:d=1[a];color=blue:s=320x180:r={fps}:d={card}[b];smptebars=s=320x180:r={fps}:d=1[c];[a][b][c]concat=n=3[v]");
        assert_eq!(cuts_of(&format!("card-{fps}.mp4"), &graph), [1.0, ((1.0 + card) * 100.0).round() / 100.0], "{fps} fps");
    }
}

#[test]
fn a_zoom_later_on_does_not_swallow_a_dissolve() {
    setup();
    // Two dissolves close together, and later a hard cut to a picture that is zoomed into.
    let pair = "testsrc2=s=320x180:r=25:d=1.2[a];smptebars=s=320x180:r=25:d=0.56[b];testsrc2=s=320x180:r=25:d=4,hflip[c];\
        [a][b]xfade=duration=0.2:offset=1[x];[x][c]xfade=duration=0.2:offset=1.36,format=yuv420p[p]";
    let zoom = "testsrc2=s=1920x1080:d=0.04,zoompan=z='1+clip(on-15,0,12)*0.1':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=50:s=320x180:fps=25[z]";
    assert_eq!(cuts_of("dissolves-zoom.mp4", &format!("{pair};{zoom};[p][z]concat[v]")), [1.12, 1.48, 5.36]);
}

#[test]
fn scenes_keeps_both_cuts_around_a_short_card() {
    setup();
    // Blue for 0.28 s: a player shows it as a picture of its own, not as the middle of a transition.
    let color = |name: &str, seconds: f64| format!("color=c={name}:s=320x180:r=25:d={seconds}");
    let film = |name: &str, graph: &str| {
        run_ffmpeg(&["-loglevel", "error", "-y", "-filter_complex", graph, "-map", "[v]", "-pix_fmt", "yuv420p", &file(name)]);
        look::scenes(&file(name), 0.3).unwrap().cuts
    };
    let join = |colors: &[(&str, f64)]| {
        let sources: Vec<String> = colors.iter().enumerate().map(|(n, (name, seconds))| format!("{}[p{n}]", color(name, *seconds))).collect();
        let names: String = (0..colors.len()).map(|n| format!("[p{n}]")).collect();
        format!("{};{names}concat=n={}[v]", sources.join(";"), colors.len())
    };
    assert_eq!(film("short-card.mp4", &join(&[("red", 1.0), ("blue", 0.28), ("yellow", 1.0)])), [1.0, 1.28]);
    // Four pictures a second, for a while.
    let fast: Vec<(&str, f64)> = ["red", "blue", "yellow", "green", "white", "purple", "orange", "navy"].into_iter().map(|name| (name, 0.24)).collect();
    let cuts = film("fast-cards.mp4", &join(&fast));
    assert_eq!(cuts, (1..8).map(|n| f64::from(n) * 0.24).map(|t| (t * 100.0).round() / 100.0).collect::<Vec<_>>());
    // A short shot that drifts over sand: every frame is another one, and it is still a shot.
    let grain = "color=gray:s=320x180:r=25:d=0.32,noise=alls=100,scale=80:-2:flags=neighbor,scale=320:180:flags=neighbor,scroll=h=0.004";
    let grainy = format!("smptebars=s=320x180:r=25:d=1[a];{grain}[b];testsrc2=s=320x180:r=25:d=1[c];[a][b][c]concat=n=3[v]");
    assert_eq!(film("short-grain.mp4", &grainy), [1.0, 1.32]);
    // A fade through black is still one change of shot.
    let faded = "testsrc2=s=320x180:r=25:d=1.5,fade=out:st=1.3:d=0.2[a];smptebars=s=320x180:r=25:d=1.5,fade=in:d=0.2[b];[a][b]concat[v]";
    let cuts = film("through-black.mp4", faded);
    assert!(cuts.len() == 1 && (cuts[0] - 1.5).abs() < 0.3, "{cuts:?}");
}

#[test]
fn compare_same_picture_scores_0_different_pictures_more() {
    setup();
    // A mirrored copy (made with ffmpeg here; `picture flip` belongs to the picture area).
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("in.png"), "-vf", "hflip", &file("flipped.png")]);
    let same = ok_json(&["look", "compare", &file("in.png"), &file("in.png"), &file("same.png")]);
    let different = ok_json(&["look", "compare", &file("in.png"), &file("flipped.png"), &file("different.png")]);
    assert_eq!(same["difference"], 0);
    assert_eq!(same["same"], true);
    assert!(different["difference"].as_f64().unwrap() > 0.1);
    assert_eq!(different["same"], false);
    // Three panels side by side: first, second, differences.
    assert!(size(&file("different.png")).0 > 1200);
}

#[test]
fn colors_finds_the_main_colors_and_their_shares() {
    setup();
    // in.png is 3/4 red and 1/4 blue.
    let result = ok_json(&["look", "colors", &file("in.png"), "--count", "4", "--swatch", &file("swatch.png")]);
    let colors = result["colors"].as_array().unwrap();
    assert_eq!(colors.len(), 2, "{colors:?}");
    // Color reduction may land a step off (e.g. #0100FE), so compare each channel loosely.
    let channels = |hex: &str| [1, 3, 5].map(|i| i64::from_str_radix(&hex[i..i + 2], 16).unwrap());
    let close = |hex: &str, expected: &str| channels(hex).iter().zip(channels(expected)).all(|(a, b)| (a - b).abs() <= 4);
    assert!(close(colors[0]["hex"].as_str().unwrap(), "#FF0000"), "{}", colors[0]["hex"]);
    near(colors[0]["share"].as_f64().unwrap(), 0.75, 0.02);
    assert!(close(colors[1]["hex"].as_str().unwrap(), "#0000FF"), "{}", colors[1]["hex"]);
    assert!(Path::new(&file("swatch.png")).exists());
}

#[test]
fn find_locates_the_moment_that_matches_a_description() {
    if !has_model("vision") {
        return skip("vision model not installed");
    }
    // 2s of blue sky color, 2s of a red ball on white, 2s of green: the ball is at 2-4s.
    paint(&file("ball.png"), 320, 240, |x, y| if in_circle(x, y, 160.0, 120.0, 80.0) { RED } else { WHITE });
    run_ffmpeg(&[
        "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=0x3B82F6:s=320x240:r=30:d=2",
        "-loop", "1", "-t", "2", "-r", "30", "-i", &file("ball.png"),
        "-f", "lavfi", "-i", "color=c=0x16A34A:s=320x240:r=30:d=2",
        "-filter_complex", "[0][1][2]concat=n=3:v=1[v]", "-map", "[v]", "-pix_fmt", "yuv420p", &file("find.mp4"),
    ]);
    let result = ok_json(&["look", "find", &file("find.mp4"), "--query", "a red ball", "--top", "1", "--sheet", &file("found.png")]);
    let best = &result["matches"][0];
    let time = best["time"].as_f64().unwrap();
    assert!(time > 2.0 && time < 4.0, "best match at {time}");
    near(best["start"].as_f64().unwrap(), 2.0, 0.01);
    near(best["end"].as_f64().unwrap(), 4.0, 0.01);
    assert!(Path::new(&file("found.png")).exists());
}

#[test]
fn find_sees_pictures_that_swapped_names_and_videos_of_one_frame() {
    if !has_model("vision") {
        return skip("vision model not installed");
    }
    let folder = file("swap");
    let _ = fs::remove_dir_all(&folder);
    fs::create_dir_all(&folder).unwrap();
    let at = |name: &str| format!("{folder}/{name}");
    paint(&at("a.png"), 320, 240, |x, y| if in_circle(x, y, 160.0, 120.0, 80.0) { RED } else { WHITE });
    paint(&at("b.png"), 320, 240, |_, _| [22, 163, 74, 255]);
    let best = || ok_json(&["look", "find", &folder, "--query", "a red ball", "--top", "1"])["matches"][0]["file"].as_str().unwrap().to_string();
    assert!(best().ends_with("a.png"));
    fs::rename(at("a.png"), at("c.png")).unwrap();
    fs::rename(at("b.png"), at("a.png")).unwrap();
    fs::rename(at("c.png"), at("b.png")).unwrap();
    assert!(best().ends_with("b.png"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &at("b.png"), "-frames:v", "1", "-pix_fmt", "yuv420p", &file("one-frame.mp4")]);
    let one = ok_json(&["look", "find", &file("one-frame.mp4"), "--query", "a red ball"]);
    assert_eq!(one["matches"].as_array().unwrap().len(), 1, "{one}");
    assert!(one["matches"][0]["end"].as_f64().unwrap() <= 0.05, "{one}");
    // Another video under the same name, with the same time but another size.
    let film = |name: &str, picture: &str| run_ffmpeg(&["-loglevel", "error", "-y", "-loop", "1", "-i", picture, "-t", "1", "-r", "10", "-pix_fmt", "yuv420p", &file(name)]);
    let score = || ok_json(&["look", "find", &file("same-time.mp4"), "--query", "a red ball"])["matches"][0]["score"].as_f64().unwrap();
    film("same-time.mp4", &at("a.png"));
    let time = fs::metadata(file("same-time.mp4")).unwrap().modified().unwrap();
    let green = score();
    film("same-time.mp4", &at("b.png"));
    fs::File::options().write(true).open(file("same-time.mp4")).unwrap().set_modified(time).unwrap();
    assert!(score() > green + 0.02, "{green}");
}

#[test]
fn one_thing_is_one_find() {
    if !has_model("objects") || !Path::new(ZEBRA).exists() {
        return skip("objects model or macOS sample photo missing");
    }
    // Looked at this closely, the model guesses the same zebra many times.
    let found = ok_json(&["look", "objects", ZEBRA, "--min", "0.1"]);
    let things: Vec<look::Thing> = serde_json::from_value(found["things"].clone()).unwrap();
    for (n, a) in things.iter().enumerate() {
        for b in things[..n].iter().filter(|b| b.label == a.label) {
            let side = |from: f64, long: f64, other: f64, wide: f64| ((from + long).min(other + wide) - from.max(other)).max(0.0);
            let shared = side(a.x, a.width, b.x, b.width) * side(a.y, a.height, b.y, b.height);
            assert!(shared < 0.7 * (a.width * a.height + b.width * b.height - shared), "{a:?} and {b:?}");
        }
    }
    assert_eq!(things[0].label, "zebra");
}

#[test]
fn a_blurred_shop_window_is_no_face() {
    if !has_model("faces") {
        return skip("faces model not installed");
    }
    // Blurred colors in a big picture. Up close the faces model takes them for a face; in the whole picture it sees none.
    let boxed = |x: u32, y: u32, wide: f64, from: f64, to: f64| (f64::from(x) - 1200.0).abs() < wide && (from..to).contains(&(f64::from(y) - 500.0));
    paint(&file("window-sharp.png"), 1920, 1080, |x, y| {
        let (across, down) = ((f64::from(x) - 1200.0) / 31.05, (f64::from(y) - 459.3) / 24.4);
        match () {
            () if boxed(x, y, 34.5, 23.25, 69.75) => [104, 204, 50, 255],
            () if boxed(x, y, 17.25, -23.25, 23.25) => [171, 101, 36, 255],
            () if across * across + down * down < 1.0 => [11, 126, 14, 255],
            () if boxed(x, y, 105.0, -105.0, 105.0) => [211, 162, 145, 255],
            () => [40, 40, 46, 255],
        }
    });
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("window-sharp.png"), "-vf", "format=gbrp,gblur=sigma=10", &file("window.png")]);
    let found = ok_json(&["look", "faces", &file("window.png")]);
    assert_eq!(found["count"], 0, "{found}");
}

#[test]
fn objects_finds_and_boxes_things_in_a_photo() {
    if !has_model("objects") || !Path::new(ZEBRA).exists() {
        return skip("objects model or macOS sample photo missing");
    }
    let result = ok_json(&["look", "objects", ZEBRA, "--draw", &file("zebra-boxes.png")]);
    let things = result["things"].as_array().unwrap();
    let zebra = things.iter().find(|t| t["label"] == "zebra").unwrap_or_else(|| panic!("{things:?}"));
    assert!(zebra["score"].as_f64().unwrap() > 0.8, "{things:?}");
    assert!(zebra["width"].as_f64().unwrap() > 300.0 && zebra["height"].as_f64().unwrap() > 300.0);
    assert_eq!(size(&file("zebra-boxes.png")).0, 512);
    assert!(cli(&["look", "objects", ZEBRA, "--what", "kazoo"]).stderr.contains("knows: face, person"));
    // Labels read as people write them ("dining table", not the model's "diningtable"); the old names still work.
    let known = cli(&["look", "objects", ZEBRA, "--what", "kazoo"]).stderr;
    assert!(known.contains("dining table") && known.contains("potted plant") && !known.contains("diningtable"), "{known}");
    ok(&["look", "objects", ZEBRA, "--what", "diningtable,zebra"]);
}

#[test]
fn read_finds_the_text_in_a_picture_and_when_text_shows_in_a_video() {
    if !has_model("read") {
        return skip("read model not installed");
    }
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0x334455:s=1280x720", "-frames:v", "1", &file("sign.png")]);
    write_text(&file("sign.png"), &file("sign.png"), "GRAND OPENING", 100.0, 150.0, 90.0);
    let result = ok_json(&["look", "read", &file("sign.png"), "--draw", &file("sign-boxes.png")]);
    assert_eq!(result["text"], "GRAND OPENING");
    let line = &result["lines"][0];
    assert!((line["x"].as_f64().unwrap() - 100.0).abs() < 15.0 && (line["y"].as_f64().unwrap() - 160.0).abs() < 30.0, "{}", result["lines"]);
    assert!(Path::new(&file("sign-boxes.png")).exists());
    // Small letters and spaces come through, and a picture without text has none.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "mandelbrot=s=1280x720", "-frames:v", "1", &file("no-words.png")]);
    assert_eq!(ok_json(&["look", "read", &file("no-words.png")])["text"], "");
    write_text(&file("no-words.png"), &file("some-words.png"), "Open every day of the week", 80.0, 600.0, 36.0);
    assert_eq!(ok_json(&["look", "read", &file("some-words.png")])["text"], "Open every day of the week");
    // A video: the sign for 2 s, then a second line joins it for 2 s.
    write_text(&file("sign.png"), &file("sign2.png"), "THANKS FOR COMING", 100.0, 450.0, 70.0);
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-loop", "1", "-t", "2", "-i", &file("sign.png"), "-loop", "1", "-t", "2", "-i", &file("sign2.png"),
        "-filter_complex", "[0][1]concat=n=2:v=1:a=0,format=yuv420p", &file("signs.mp4"),
    ]);
    let texts = ok_json(&["look", "read", &file("signs.mp4")])["texts"].clone();
    let seen: Vec<(String, f64, f64)> = texts
        .as_array()
        .unwrap()
        .iter()
        .map(|t| (t["text"].as_str().unwrap().to_string(), t["start"].as_f64().unwrap(), t["end"].as_f64().unwrap()))
        .collect();
    assert_eq!(seen, vec![("GRAND OPENING".to_string(), 0.0, 4.0), ("THANKS FOR COMING".to_string(), 2.0, 4.0)]);
}

// A folder with a picture and a 2 s video with sound.
fn footage(name: &str) -> String {
    let folder = file(name);
    fs::create_dir_all(&folder).unwrap();
    let inside = |file: &str| Path::new(&folder).join(file).to_string_lossy().into_owned();
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0x334455:s=640x360", "-frames:v", "1", &inside("card.png")]);
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x240:d=2", "-f", "lavfi", "-i", "sine=f=440:d=2", "-shortest", "-pix_fmt", "yuv420p",
        &inside("clip.mp4"),
    ]);
    folder
}

// A "#rrggbb" color within 2 steps per channel of another (decoders on other processors round differently).
fn near_color(found: &serde_json::Value, wanted: &str) {
    let rgb = |hex: &str| (1..7).step_by(2).map(|i| i64::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect::<Vec<_>>();
    let text = found.as_str().unwrap_or_default();
    assert!(text.len() == 7 && rgb(text).iter().zip(rgb(wanted)).all(|(a, b)| (a - b).abs() <= 2), "{text} is not near {wanted}");
}

// The files logged in an index file.
fn logged(path: &str) -> serde_json::Value {
    serde_json::from_str::<serde_json::Value>(&fs::read_to_string(path).unwrap()).unwrap()["files"].clone()
}

#[test]
fn index_logs_a_folder_of_footage_and_only_looks_again_at_files_that_changed() {
    let folder = footage("footage");
    let first = ok_json(&["look", "index", &folder]);
    assert_eq!([&first["files"], &first["looked"], &first["reused"]], [2, 2, 0]);
    let log = logged(&format!("{folder}/index.json"));
    assert_eq!(log["card.png"]["kind"], "picture");
    near_color(&log["card.png"]["colors"][0], "#334455");
    assert_eq!(log["clip.mp4"]["kind"], "video");
    assert!((log["clip.mp4"]["duration"].as_f64().unwrap() - 2.0).abs() < 0.1 && log["clip.mp4"]["lufs"].as_f64().unwrap() < 0.0);
    let again = ok_json(&["look", "index", &folder]);
    assert_eq!([&again["looked"], &again["reused"]], [0, 2]);
    // Words an older joEdit heard are heard again; a picture has none.
    let index_file = format!("{folder}/index.json");
    let mut old: serde_json::Value = serde_json::from_str(&fs::read_to_string(&index_file).unwrap()).unwrap();
    for name in ["card.png", "clip.mp4"] {
        old["files"][name].as_object_mut().unwrap().remove("hearing");
    }
    fs::write(&index_file, old.to_string()).unwrap();
    let heard = ok_json(&["look", "index", &folder]);
    assert_eq!([&heard["looked"], &heard["reused"]], [1, 1]);
    // --only picks parts; asking for other parts looks again. Progress goes to stderr, the result to stdout.
    let cuts_file = format!("{folder}/cuts.json");
    let only = cli(&["look", "index", &folder, "--only", "cuts", "--output", &cuts_file]);
    assert_eq!(only.code, 0, "{}", only.stderr);
    assert!(only.stderr.contains("index: 1/2"), "{}", only.stderr);
    let cuts = logged(&cuts_file);
    assert!(cuts["clip.mp4"].get("colors").is_none() && cuts["clip.mp4"].get("cuts").is_some(), "{}", cuts["clip.mp4"]);
    assert!(cli(&["look", "index", &folder, "--only", "smells"]).stderr.contains("smells"));
}

// The same as the test above, with only the parts that do not listen (so it runs before the listen area is done).
#[test]
fn index_without_the_listening_parts_logs_a_folder_and_reuses_unchanged_files() {
    let folder = footage("footage-seen");
    let parts = "cuts,colors,things,faces,text";
    let first = ok_json(&["look", "index", &folder, "--only", parts]);
    assert_eq!([&first["files"], &first["looked"], &first["reused"]], [2, 2, 0]);
    let log = logged(&format!("{folder}/index.json"));
    assert_eq!(log["card.png"]["kind"], "picture");
    assert_eq!(log["card.png"]["width"], 640);
    near_color(&log["card.png"]["colors"][0], "#334455");
    assert_eq!(log["clip.mp4"]["kind"], "video");
    assert!((log["clip.mp4"]["duration"].as_f64().unwrap() - 2.0).abs() < 0.1 && log["clip.mp4"]["lufs"].as_f64().unwrap() < 0.0);
    assert_eq!(log["clip.mp4"]["parts"], parts);
    // Pictures and videos log things and faces in the same shape: [{label, most, ...}] and {most, ...}.
    for name in ["card.png", "clip.mp4"] {
        if has_model("objects") {
            assert!(log[name]["things"].is_array(), "{name}: {}", log[name]["things"]);
        }
        if has_model("faces") {
            assert!(log[name]["faces"]["most"].is_u64(), "{name}: {}", log[name]["faces"]);
        }
    }
    let again = ok_json(&["look", "index", &folder, "--only", parts]);
    assert_eq!([&again["looked"], &again["reused"]], [0, 2]);
    let cuts_file = format!("{folder}/cuts.json");
    let only = cli(&["look", "index", &folder, "--only", "cuts", "--output", &cuts_file]);
    assert_eq!(only.code, 0, "{}", only.stderr);
    assert!(only.stderr.contains("index: 1/2"), "{}", only.stderr);
    let cuts = logged(&cuts_file);
    assert!(cuts["clip.mp4"].get("colors").is_none() && cuts["clip.mp4"].get("cuts").is_some(), "{}", cuts["clip.mp4"]);
    assert!(cli(&["look", "index", &folder, "--only", "smells"]).stderr.contains("smells"));
}

#[test]
fn the_index_is_replaced_in_one_step() {
    let folder = footage("footage-step");
    let index = format!("{folder}/index.json");
    ok(&["look", "index", &folder, "--only", "colors"]);
    // A second name for the old file: writing into it would change both, a new file in its place does not.
    let old = file("old-index.json");
    let _ = fs::remove_file(&old);
    fs::hard_link(&index, &old).unwrap();
    let before = fs::read_to_string(&old).unwrap();
    ok(&["look", "index", &folder, "--only", "cuts"]);
    assert_eq!(fs::read_to_string(&old).unwrap(), before);
    assert_ne!(fs::read_to_string(&index).unwrap(), before);
}

#[cfg(unix)]
#[test]
fn the_index_keeps_its_permissions_and_its_link_and_a_read_only_one_is_left_alone() {
    use std::os::unix::fs::PermissionsExt;
    let folder = footage("footage-kept");
    let index = format!("{folder}/index.json");
    let real = file("kept-elsewhere.json");
    let mode = |path: &str| fs::metadata(path).unwrap().permissions().mode() & 0o777;
    let allow = |mode: u32| fs::set_permissions(&real, fs::Permissions::from_mode(mode)).unwrap();
    let _ = fs::remove_file(&index);
    if Path::new(&real).exists() {
        allow(0o600);
    }
    fs::write(&real, "{}").unwrap();
    allow(0o600);
    std::os::unix::fs::symlink(&real, &index).unwrap();
    ok(&["look", "index", &folder, "--only", "colors"]);
    assert!(fs::symlink_metadata(&index).unwrap().file_type().is_symlink());
    assert!(fs::read_to_string(&real).unwrap().contains("clip.mp4"));
    assert_eq!(mode(&real), 0o600);
    let before = fs::read_to_string(&real).unwrap();
    allow(0o444);
    let refused = cli(&["look", "index", &folder, "--only", "cuts"]);
    assert!(refused.code == 1 && refused.stderr.contains("read-only"), "{}", refused.stderr);
    assert_eq!((fs::read_to_string(&real).unwrap(), mode(&real)), (before.clone(), 0o444));
    // Others may write it, its owner may not.
    allow(0o464);
    let refused = cli(&["look", "index", &folder, "--only", "cuts"]);
    assert!(refused.code == 1 && refused.stderr.contains("read-only"), "{}", refused.stderr);
    assert_eq!((fs::read_to_string(&real).unwrap(), mode(&real)), (before.clone(), 0o464));
    // An access list can forbid it too.
    #[cfg(target_os = "macos")]
    {
        allow(0o600);
        let change = |how: &str| assert!(std::process::Command::new("chmod").args([how, "everyone deny write", &real]).status().unwrap().success());
        change("+a");
        let refused = cli(&["look", "index", &folder, "--only", "cuts"]);
        let after = fs::read_to_string(&real).unwrap();
        change("-a");
        assert!(refused.code == 1 && refused.stderr.contains("read-only") && after == before, "{}", refused.stderr);
    }
}

#[test]
fn index_looks_again_when_it_would_answer_in_another_way() {
    let folder = footage("footage-old");
    let index = format!("{folder}/index.json");
    let run = || ok_json(&["look", "index", &folder, "--only", "cuts,colors"]);
    run();
    let good: serde_json::Value = serde_json::from_str(&fs::read_to_string(&index).unwrap()).unwrap();
    // As joEdit 4.0 saved it (it did not say what it was made with), as other models made it, and with a file that failed.
    let changes = [("madeWith", None), ("madeWith", Some("look 1, some/model@1")), ("error", Some("ffmpeg stopped"))];
    for (key, value) in changes {
        let mut old = good.clone();
        old["files"]["clip.mp4"][key] = serde_json::json!(value);
        fs::write(&index, old.to_string()).unwrap();
        let again = run();
        assert_eq!([&again["looked"], &again["reused"]], [1, 1], "{key} {value:?}: {again}");
        assert!(logged(&index)["clip.mp4"].get("error").is_none());
    }
    // A part whose model is added later is looked at then.
    if has_model("faces") {
        let home = fake_home_with_ffmpeg("index-home");
        let faces = |home: &Path| {
            let run = cli_in(home, home, &["look", "index", &folder, "--only", "faces", "--output", &file("faces-index.json")], &[]);
            serde_json::from_str::<serde_json::Value>(run.stdout.trim()).unwrap_or_else(|_| panic!("{}", run.stderr))
        };
        assert_eq!(faces(&home)["looked"], 2);
        assert_eq!(faces(&home)["reused"], 2);
        assert_eq!(faces(&lib())["looked"], 2, "the faces model is here now");
        assert!(logged(&file("faces-index.json"))["clip.mp4"]["faces"]["most"].is_u64());
    }
}

#[test]
fn answers_without_the_reading_model_say_so_and_how_to_add_it() {
    let folder = footage("footage-unread");
    let clip = format!("{folder}/clip.mp4");
    let home = fake_home_with_ffmpeg("no-reading");
    let run = |args: &[&str]| cli_in(&home, &home, args, &[]);
    let refused = run(&["look", "read", &clip]);
    assert!(refused.code == 1 && refused.stderr.contains("joedit install read") && !refused.stderr.contains("delete"), "{}", refused.stderr);
    // An install from before 4.1 has a reading model that is not used any more.
    let old = home.join(".models").join("onnx-community").join("Florence-2-base-ft");
    fs::create_dir_all(&old).unwrap();
    let says = |answer: String| assert!(answer.contains("joedit install read") && answer.contains("you can delete") && answer.contains("Florence-2-base-ft"), "{answer}");
    says(run(&["look", "read", &clip]).stderr);
    let answer = |args: &[&str], key: &str| {
        let run = run(args);
        let answer: serde_json::Value = serde_json::from_str(run.stdout.trim()).unwrap_or_else(|_| panic!("{args:?}: {}", run.stderr));
        answer[key].to_string()
    };
    says(answer(&["look", "watch", &clip], "notUsed"));
    says(answer(&["look", "index", &folder], "notUsed"));
    says(answer(&["look", "review", &clip, "--output", &file("unread-review")], "unseen"));
    says(answer(&["look", "take", &clip], "unseen"));
}

#[test]
fn objects_and_track_follow_a_thing_moving_through_a_video() {
    if !has_model("objects") || !Path::new(ZEBRA).exists() {
        return skip("objects model or macOS sample photo missing");
    }
    // A zebra photo sliding from left to right over a gray background for 3 seconds.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=25:d=3", "-i", ZEBRA,
        "-filter_complex", "[1]scale=220:220[z];[0][z]overlay=x='20+t*120':y=70", "-pix_fmt", "yuv420p", &file("zebra.mp4"),
    ]);
    let seen = ok_json(&["look", "objects", &file("zebra.mp4"), "--every", "0.5", "--draw", &file("zebra-sheet.png")]);
    let zebra = seen["seen"].as_array().unwrap().iter().find(|s| s["label"] == "zebra").unwrap_or_else(|| panic!("{seen}")).clone();
    assert_eq!(zebra["most"], 1);
    let moments = zebra["moments"].as_array().unwrap();
    assert!(moments[0][0].as_f64().unwrap() <= 0.5 && moments[moments.len() - 1][1].as_f64().unwrap() >= 2.5, "{moments:?}");
    let result = ok_json(&["look", "track", &file("zebra.mp4"), &file("zebra-track.json"), "--what", "zebra", "--every", "0.25"]);
    assert!(result["coverage"].as_f64().unwrap() > 0.8, "{result}");
    let saved: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("zebra-track.json")).unwrap()).unwrap();
    assert_eq!(saved["width"], 640);
    // The box moves right by about 120 pixels a second.
    let points = saved["points"].as_array().unwrap();
    let (first, last) = (&points[0], &points[points.len() - 1]);
    let speed = (last["x"].as_f64().unwrap() - first["x"].as_f64().unwrap()) / (last["time"].as_f64().unwrap() - first["time"].as_f64().unwrap());
    assert!(speed > 90.0 && speed < 150.0, "moves {speed} px/s");
}

#[test]
fn track_goes_on_with_a_thing_that_comes_back_while_something_else_looks_a_bit_like_it() {
    if !has_model("objects") || !Path::new(ZEBRA).exists() {
        return skip("objects model or macOS sample photo missing");
    }
    // A zebra that leaves a faint shadow of itself behind (the model is less sure of it) and comes back on the right,
    // in green light at first, while the shadow is still there.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=25:d=4", "-i", ZEBRA,
        "-filter_complex", "[1]scale=220:220,format=rgba,split=4[a][b][c][d];[b]colorchannelmixer=aa=0.03[shadow];[c]colorchannelmixer=rr=0.3:bb=0.3[green];\
         [0][a]overlay=20:70:enable='lt(t,0.9)'[1a];[1a][shadow]overlay=20:70:enable='between(t,0.9,1.6)'[2a];\
         [2a][green]overlay=300:70:enable='between(t,1.4,1.6)'[3a];[3a][d]overlay=300:70:enable='gt(t,1.6)',format=yuv420p", &file("zebra-back.mp4"),
    ]);
    let result = ok_json(&["look", "track", &file("zebra-back.mp4"), &file("zebra-back.json"), "--what", "zebra", "--every", "0.25", "--min", "0.9"]);
    assert!(result["start"] == 0 && result["others"] == 0 && result["coverage"].as_f64().unwrap() > 0.9, "{result}");
}

#[test]
fn what_is_seen_ends_with_the_film() {
    if !has_model("objects") || !Path::new(ZEBRA).exists() {
        return skip("objects model or macOS sample photo missing");
    }
    // 2.6 s, and the zebra comes in the last second: seen in the checks at 2 and 2.5 s only.
    let clip = file("zebra-late.mp4");
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=25:d=2.6", "-i", ZEBRA,
        "-filter_complex", "[1]scale=220:220[z];[0][z]overlay=x=200:y=70:enable='gte(t,1.8)'", "-pix_fmt", "yuv420p", &clip,
    ]);
    let moments = |things: &serde_json::Value| -> Vec<[f64; 2]> { serde_json::from_value(things.as_array().unwrap().iter().find(|s| s["label"] == "zebra").unwrap_or_else(|| panic!("{things}"))["moments"].clone()).unwrap() };
    assert_eq!(moments(&ok_json(&["look", "objects", &clip, "--every", "0.5"])["seen"]), [[2.0, 2.6]]);
    let watched = ok_json(&["look", "watch", &clip, "--every", "0.5", "--output", &file("zebra-late")]);
    assert_eq!(moments(&watched["objects"]), [[2.0, 2.6]]);
}

#[test]
fn faces_finds_faces_and_blur_faces_hides_them_in_a_moving_video() {
    if !has_model("faces") || !has_pack("image") {
        return skip("faces model or image pack missing");
    }
    // A made-up photo of two people (made on this computer), then a 2 s pan across it.
    ok(&[
        "picture", "generate", &file("people.jpg"), "--prompt", "candid photo of two friends laughing at a cafe table, faces visible, a plain brick wall behind them, nobody else in the room",
        "--width", "768", "--height", "512", "--seed", "7",
    ]);
    let found = ok_json(&["look", "faces", &file("people.jpg")]);
    assert_eq!(found["count"], 2, "{found}");
    // The same two, small in a big picture.
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("people.jpg"), "-vf", "scale=480:-2,pad=3840:2160:2700:1500:gray", &file("far-people.png")]);
    assert_eq!(ok_json(&["look", "faces", &file("far-people.png")])["count"], 2);
    // In a film too, at every check: after the first one it looks up close only where they were.
    run_ffmpeg(&["-loglevel", "error", "-y", "-loop", "1", "-i", &file("far-people.png"), "-vf", "scale=1920:-2,format=yuv420p", "-t", "2", "-r", "25", "-crf", "14", &file("far-people.mp4")]);
    let film = look::things_over_time(&file("far-people.mp4"), &["face".to_string()], 0.25, None).unwrap();
    assert!(film.len() == 8 && film.iter().all(|check| check.things.len() == film[0].things.len()), "{film:?}");
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-loop", "1", "-i", &file("people.jpg"), "-f", "lavfi", "-i", "sine=frequency=300:duration=2",
        "-filter_complex", "[0]scale=960:-2,crop=640:480:x='80*t':y=40,format=yuv420p[v]", "-map", "[v]", "-map", "1:a", "-t", "2", "-r", "25", &file("people.mp4"),
    ]);
    let result = ok_json(&["video", "blur-faces", &file("people.mp4"), &file("blurred.mp4")]);
    assert_eq!(result["mostFaces"], 2);
    assert!(video::info(&file("blurred.mp4")).unwrap().has_audio);
    // The face is now smooth: its detail (difference from a blurred copy) drops a lot. Where the first face is in the
    // video after 1 s: 1.25 times bigger, with the pan 80 px along and 40 px down.
    let face = &found["things"][0];
    let at = |key: &str| face[key].as_f64().unwrap() * 1.25;
    let region = format!("60:80:{:.0}:{:.0}", at("x") + at("width") / 2.0 - 30.0 - 80.0, at("y") + at("height") / 2.0 - 40.0 - 40.0);
    let detail = |path: &str, region: &str| {
        let output = std::process::Command::new(joedit::core::shared::FFMPEG.as_str())
            .args(["-hide_banner", "-ss", "1", "-i", path, "-frames:v", "1", "-vf", &format!("crop={region},edgedetect,signalstats,metadata=print"), "-f", "null", "-"])
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&output.stderr).into_owned();
        regex::Regex::new(r"YAVG=([\d.]+)").unwrap().captures(&log).map(|c| c[1].parse::<f64>().unwrap()).unwrap_or(0.0)
    };
    assert!(detail(&file("blurred.mp4"), &region) < detail(&file("people.mp4"), &region) * 0.5, "face not blurred");
}

#[test]
fn watch_gives_shots_motion_and_pictures_of_one_video() {
    setup();
    // 3 s still black, then 3 s of one moving test picture, then a hard cut to 3 s of another, with sound.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=black:s=320x240:d=3:r=30", "-f", "lavfi", "-i", "testsrc=size=320x240:d=3:r=30",
        "-f", "lavfi", "-i", "testsrc2=size=320x240:d=3:r=30", "-f", "lavfi", "-i", "sine=frequency=300:duration=9",
        "-filter_complex", "[0][1][2]concat=n=3:v=1:a=0[v]", "-map", "[v]", "-map", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("shots.mp4"),
    ]);
    let folder = file("watched");
    let result = ok_json(&["look", "watch", &file("shots.mp4"), "--output", &folder, "--count", "6"]);
    assert_eq!(result["folder"], folder.as_str());
    assert_eq!(result["sheetTimes"].as_array().unwrap().len(), 6);
    assert!(Path::new(result["sheet"].as_str().unwrap()).exists());
    assert_eq!(result["scenes"], serde_json::json!([{ "start": 0, "end": 3 }, { "start": 3, "end": 6 }, { "start": 6, "end": 9 }]), "{result}");
    // One value a second; the black start stands still, the test pictures move.
    let motion = &result["motion"];
    assert_eq!(motion["values"].as_array().unwrap().len(), 9, "{motion}");
    assert_eq!(motion["still"], serde_json::json!([[0, 3]]), "{motion}");
    let busiest = result["busiest"].as_array().unwrap();
    assert!(!busiest.is_empty() && busiest.len() <= 3, "{result}");
    for moment in busiest {
        assert!(moment["start"].as_f64().unwrap() >= 3.0, "the still start is not busy: {moment}");
        assert!(Path::new(moment["strip"].as_str().unwrap()).exists());
    }
    assert_eq!(result["colors"].as_array().unwrap().len(), 5, "{result}");
    assert!(result["next"].as_str().unwrap().contains("listen hear"), "{result}");
    if !has_model("read") {
        assert!(result["notUsed"].as_str().unwrap().contains("read"), "{result}");
    }
    // Without --output it makes a new folder of its own in the temporary folder.
    let own = ok_json(&["look", "watch", &file("silent.mp4"), "--count", "2"]);
    let own_folder = own["folder"].as_str().unwrap();
    assert!(own_folder.contains("joedit-watch") && Path::new(own_folder).join("sheet.png").exists(), "{own}");
    assert!(!own["next"].as_str().unwrap().contains("listen hear"), "a silent video has no sound to hear: {own}");
    let sound = cli(&["look", "watch", &file("sound.mp3")]);
    assert_eq!(sound.code, 1);
    assert!(sound.stderr.contains("listen hear"), "{}", sound.stderr);
}

#[test]
fn watch_handles_odd_files_and_flags() {
    setup();
    // A .ts video is a video (colors come back), and a strip of picture 0 px tall at 64 wide still gives motion.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x8:rate=30", "-t", "1.2", "-c:v", "libx264", "-g", "5", "-pix_fmt", "yuv420p", "-f", "mpegts", &file("thin.ts")]);
    let thin = ok_json(&["look", "watch", &file("thin.ts"), "--output", &file("watched-thin"), "--count", "2"]);
    assert!(thin["colors"].as_array().is_some_and(|c| !c.is_empty()), "{thin}");
    assert_eq!(thin["motion"]["values"].as_array().unwrap().len(), 2, "{thin}");
    // A still clip shorter than 2 s has no still stretch of 2 s.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=gray:s=160x120:d=1.2:r=30", "-c:v", "libx264", "-pix_fmt", "yuv420p", &file("short-still.mp4")]);
    let still = ok_json(&["look", "watch", &file("short-still.mp4"), "--output", &file("watched-still"), "--count", "2"]);
    assert_eq!(still["motion"]["still"], serde_json::json!([]), "{still}");
    // A song's cover art is no picture to watch.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=220:duration=1", "-i", &file("in.png"), "-map", "0", "-map", "1",
        "-c:a", "libmp3lame", "-c:v", "png", "-disposition:v:0", "attached_pic", &file("cover.mp3"),
    ]);
    let cover = cli(&["look", "watch", &file("cover.mp3")]);
    assert_eq!(cover.code, 1);
    assert!(cover.stderr.contains("listen hear"), "{}", cover.stderr);
    for every in ["0", "-1"] {
        let run = cli(&["look", "watch", &file("silent.mp4"), "--every", every]);
        assert_eq!(run.code, 1);
        assert!(run.stderr.contains("--every"), "{}", run.stderr);
    }
}

#[cfg(unix)]
#[test]
fn watch_clears_only_its_own_old_runs_and_never_through_a_link() {
    setup();
    let temp = Path::new(&file("own-temp")).to_path_buf();
    let runs = temp.join("joedit-watch");
    let watch = |input: &str| cli_in(&lib(), &temp, &["look", "watch", input, "--count", "2"], &[("TMPDIR", temp.to_str().unwrap())]);
    for name in ["old-run", "not-joedits"] {
        fs::create_dir_all(runs.join(name)).unwrap();
    }
    fs::write(runs.join("old-run").join(".joedit-run"), "").unwrap();
    for name in ["old-run", "not-joedits"] {
        let two_days_ago = std::time::SystemTime::now() - std::time::Duration::from_secs(2 * 24 * 3600);
        fs::File::open(runs.join(name)).unwrap().set_modified(two_days_ago).unwrap();
    }
    // A long file name still fits in a folder name (at most 255 bytes).
    let long = file(&format!("{}.mp4", "é".repeat(120)));
    fs::copy(file("silent.mp4"), &long).unwrap();
    let run = watch(&long);
    assert_eq!(run.code, 0, "{}", run.stderr);
    let made: serde_json::Value = serde_json::from_str(run.stdout.trim()).unwrap();
    assert!(Path::new(made["folder"].as_str().unwrap()).join(".joedit-run").exists(), "{made}");
    assert!(!runs.join("old-run").exists() && runs.join("not-joedits").exists());
    // A link in place of its folder is refused.
    fs::remove_dir_all(&runs).unwrap();
    std::os::unix::fs::symlink(temp.join("elsewhere"), &runs).unwrap();
    let linked = watch(&file("silent.mp4"));
    assert_eq!(linked.code, 1);
    assert!(linked.stderr.contains("link"), "{}", linked.stderr);
}

// ---------- Review ----------

// A film of 24 frames a second made from ffmpeg sources in a row, with a tone at a normal loudness.
fn film(name: &str, parts: &[&str], more: &str) -> String {
    let sources: String = parts.iter().enumerate().map(|(n, part)| format!("{part},scale=640:360,setsar=1,format=yuv420p[p{n}];")).collect();
    let joined: String = (0..parts.len()).map(|n| format!("[p{n}]")).collect();
    let graph = format!("{sources}{joined}concat=n={}:v=1:a=0{more}[v];sine=f=300:r=48000,volume=6dB,atrim=0:60[a]", parts.len());
    run_ffmpeg(&["-loglevel", "error", "-y", "-filter_complex", &graph, "-map", "[v]", "-map", "[a]", "-shortest", "-c:v", "libx264", "-crf", "16", "-c:a", "aac", &file(name)]);
    file(name)
}

fn codes(result: &serde_json::Value) -> Vec<String> {
    result["faults"].as_array().unwrap().iter().map(|f| format!("{} {}", f["level"].as_str().unwrap(), f["code"].as_str().unwrap())).collect()
}

const MOVING: &str = "mandelbrot=s=640x360:r=24:start_scale=0.4:end_scale=0.05:end_pts=100,trim=0:3";
const OTHER: &str = "testsrc2=s=640x360:r=24:d=3";

#[test]
fn scenes_finds_the_cuts_between_dark_cards() {
    setup();
    let mut cards = Vec::new();
    for (n, words) in ["ONE THING", "ANOTHER WORD", "THE END"].iter().enumerate() {
        let card = file(&format!("dark-{n}.png"));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0x0b0b12:s=1280x720", "-frames:v", "1", &card]);
        write_text(&card, &card, words, 200.0 + 150.0 * n as f64, 300.0, 90.0);
        cards.push(card);
    }
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-loop", "1", "-t", "2", "-i", &cards[0], "-loop", "1", "-t", "1.6", "-i", &cards[1], "-loop", "1", "-t", "2", "-i", &cards[2],
        "-filter_complex", "[0][1][2]concat=n=3:v=1:a=0,format=yuv420p", &file("dark-cards.mp4"),
    ]);
    let result = ok_json(&["look", "scenes", &file("dark-cards.mp4")]);
    assert_eq!(result["cuts"], serde_json::json!([2, 3.6]), "{result}");
}

#[test]
fn review_stays_quiet_on_a_sound_film_and_writes_its_pictures() {
    setup();
    let shots = file("clean-shots.json");
    fs::write(&shots, r#"[{ "id": "zoom", "start": 0, "end": 3, "see": "" }, { "id": "test", "start": 3, "end": 6 }]"#).unwrap();
    let folder = file("clean-review");
    let result = ok_json(&["look", "review", &film("clean.mp4", &[MOVING, OTHER], ""), "--shots", &shots, "--output", &folder]);
    // The tone never ends: that is its one fault.
    assert!(codes(&result).iter().all(|c| c.ends_with("sound-cut-off") || c.starts_with("P2")), "{result}");
    for name in ["shots", "cuts", "phone", "timeline"] {
        assert!(Path::new(result["pictures"][name].as_str().unwrap()).exists(), "{name}: {result}");
    }
    assert!(!result["unseen"].as_array().unwrap().is_empty() && result.get("passed").is_none(), "{result}");
}

#[test]
fn review_measures_planted_faults_and_a_hold_excuses_a_still() {
    setup();
    // 3 s moving, 1.5 s black, 3 s of another picture with one stray frame in it, then 5 s of nothing changing.
    let parts = [MOVING, "color=black:r=24:d=1.5", OTHER, "testsrc=r=24:d=0.05,loop=119:1,trim=0:5,setpts=N/24/TB"];
    let film = film("faults.mp4", &parts, ",drawbox=c=black:t=fill:enable='eq(n,140)'");
    let shots = file("fault-shots.json");
    let plan = |hold: &str| format!(r#"[{{ "id": "a", "start": 0, "end": 4.5 }}, {{ "id": "b", "start": 4.5, "end": 7.5 }}, {{ "id": "c", "start": 7.5, "end": 12.5{hold} }}]"#);
    fs::write(&shots, plan("")).unwrap();
    let result = ok_json(&["look", "review", &film, "--shots", &shots, "--output", &file("fault-review")]);
    let found = codes(&result);
    for code in ["P0 black", "P1 flash-frame", "P1 frozen"] {
        assert!(found.iter().any(|c| c == code), "{code}: {result}");
    }
    let still = result["faults"].as_array().unwrap().iter().find(|f| f["code"] == "frozen").unwrap();
    assert_eq!(still["shot"], "c", "{still}");
    assert!(still["evidence"].as_str().unwrap().contains("5 s"), "{still}");
    fs::write(&shots, plan(r#", "hold": 5"#)).unwrap();
    let held = ok_json(&["look", "review", &film, "--shots", &shots, "--output", &file("fault-review")]);
    assert!(!codes(&held).iter().any(|c| c.ends_with("frozen")), "{held}");
    // A plan that names a field it does not have says so.
    fs::write(&shots, r#"[{ "id": "a", "start": 0, "end": 2, "sees": "x" }]"#).unwrap();
    assert!(cli(&["look", "review", &film, "--shots", &shots]).stderr.contains("sees"));
}

#[test]
fn a_cut_in_upright_footage_between_black_bars_is_told() {
    setup();
    // A quarter of the frame shows footage, and in the middle of the shot it becomes another one.
    let film = file("upright.mp4");
    let part = |left: u32, frames: &str| format!("crop=132:288:{left}:200,trim={frames},setpts=PTS-STARTPTS");
    let graph = format!("mandelbrot=s=1280x720:r=24,trim=start_frame=30:end_frame=31,loop=95:1,setpts=N/24/TB,split[a][b];[a]{}[x];[b]{}[y];[x][y]concat,pad=512:288:190:0[v]", part(100, "end_frame=48"), part(700, "start_frame=48"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-filter_complex", &graph, "-map", "[v]", "-pix_fmt", "yuv420p", &film]);
    let shots = file("upright-shots.json");
    fs::write(&shots, r#"[{ "id": "phone", "start": 0, "end": 4, "hold": 4 }]"#).unwrap();
    let result = ok_json(&["look", "review", &film, "--shots", &shots, "--output", &file("upright-review")]);
    assert!(codes(&result).contains(&"P1 unplanned-cut".into()), "{result}");
}

#[test]
fn a_hold_excuses_black_in_its_own_shot_only() {
    setup();
    let film = film("black-next.mp4", &[MOVING, "color=black:r=24:d=1", "color=black:r=24:d=2", OTHER], "");
    let shots = file("black-shots.json");
    let review = |end: f64| {
        fs::write(&shots, format!(r#"[{{ "id": "a", "start": 0, "end": 3 }}, {{ "id": "card", "start": 3, "end": {end}, "hold": 3 }}, {{ "id": "next", "start": {end}, "end": 9 }}]"#)).unwrap();
        let result = ok_json(&["look", "review", &film, "--shots", &shots, "--output", &file("black-review")]);
        result["faults"].as_array().unwrap().iter().filter(|f| f["code"] == "black").cloned().collect::<Vec<_>>()
    };
    let found = review(4.0);
    assert_eq!((found.len(), found[0]["shot"].as_str(), found[0]["at"][0].as_f64()), (1, Some("next"), Some(4.0)), "{found:?}");
    assert_eq!(review(6.0), Vec::<serde_json::Value>::new(), "all of it is the card's");
}

#[test]
fn review_looks_at_shots_of_one_frame() {
    setup();
    let shots = file("frame-shots.json");
    let frame = 1.0 / 24.0;
    // A film that is one frame, and one that ends on one.
    fs::write(&shots, format!(r#"[{{ "id": "only", "start": 0, "end": {frame} }}]"#)).unwrap();
    let one = film("one-frame.mp4", &["testsrc2=s=640x360:r=24:d=3,trim=end_frame=1"], "");
    ok_json(&["look", "review", &one, "--shots", &shots, "--output", &file("frame-review")]);
    fs::write(&shots, format!(r#"[{{ "id": "a", "start": 0, "end": 3 }}, {{ "id": "last", "start": 3, "end": {}, "hold": 1 }}]"#, 3.0 + frame)).unwrap();
    let last = film("last-frame.mp4", &[MOVING, "testsrc2=s=640x360:r=24:d=3,trim=end_frame=1"], "");
    let result = ok_json(&["look", "review", &last, "--shots", &shots, "--output", &file("frame-review")]);
    assert!(!codes(&result).iter().any(|c| c.ends_with("unplanned-cut") || c.ends_with("length-off")), "{result}");
}

#[test]
fn review_measures_words_on_screen() {
    if !has_model("read") {
        return skip("read model not installed");
    }
    setup();
    let card = file("words-card.png");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0x334455:s=1280x720", "-frames:v", "1", &card]);
    write_text(&card, &card, "Open every day of the week", 100.0, 200.0, 70.0);
    write_text(&card, &card, "from seven until nine", 100.0, 500.0, 14.0);
    let words = film("words.mp4", &[MOVING, &format!("movie='{}',loop=24:1,trim=0:1,setpts=N/24/TB,fps=24", card.replace('\\', "/").replace(':', "\\:")), OTHER], "");
    let shots = file("word-shots.json");
    fs::write(&shots, r#"[{ "id": "a", "start": 0, "end": 3 }, { "id": "words", "start": 3, "end": 4, "text": "Open every day of the week\nfrom seven until nine" }, { "id": "none", "start": 4, "end": 7, "text": "Come and see us" }]"#).unwrap();
    let result = ok_json(&["look", "review", &words, "--shots", &shots, "--output", &file("word-review")]);
    let has = |code: &str, words: &str| result["faults"].as_array().unwrap().iter().any(|f| f["code"] == code && f["evidence"].as_str().unwrap().contains(words));
    assert!(has("text-too-fast", "Open every day"), "{result}");
    assert!(has("text-small", "from seven"), "{result}");
    assert!(!has("text-small", "Open every day"), "{result}");
    assert!(has("text-missing", "Come and see us"), "{result}");
}

#[test]
fn take_finds_a_cut_and_a_picture_that_stops() {
    setup();
    let good = ok_json(&["look", "take", &film("take-good.mp4", &[OTHER], ""), "--output", &file("take-good")]);
    assert!(codes(&good).is_empty(), "{good}");
    assert!(Path::new(good["strip"].as_str().unwrap()).exists());
    let cut = ok_json(&["look", "take", &film("take-cut.mp4", &[MOVING, OTHER], ""), "--output", &file("take-cut")]);
    assert_eq!(codes(&cut), ["P0 unasked-cut"], "{cut}");
    let stops = ok_json(&["look", "take", &film("take-stops.mp4", &[OTHER, "testsrc2=s=640x360:r=24:d=3,trim=start_frame=71,loop=48:1,setpts=N/24/TB"], ""), "--output", &file("take-stops")]);
    assert_eq!(codes(&stops), ["P1 frozen"], "{stops}");
    let to = stops["use"]["to"].as_f64().unwrap();
    assert!((2.8..3.2).contains(&to), "{stops}");
}

#[test]
fn models_answer_the_same_on_the_gpu_and_the_cpu() {
    if !has_model("read") {
        return skip("read model not installed");
    }
    let sign = file("same-sign.png");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0x334455:s=1280x720", "-frames:v", "1", &sign]);
    write_text(&sign, &sign, "GRAND OPENING", 100.0, 150.0, 90.0);
    let home = file("empty-home");
    fs::create_dir_all(&home).unwrap();
    let cpu = std::process::Command::new(env!("CARGO_BIN_EXE_joedit")).args(["look", "read", &sign]).env("JOEDIT_HOME", lib()).env("JOEDIT_AI_CPU", "1").env("HOME", &home).output().unwrap();
    assert_eq!(serde_json::from_slice::<serde_json::Value>(&cpu.stdout).unwrap(), ok_json(&["look", "read", &sign]));
    // ONNX Runtime's usage data for Microsoft is off: it leaves no device ID or log in the home folder.
    assert_eq!(fs::read_dir(&home).unwrap().count(), 0, "a model run wrote into the home folder");
}
