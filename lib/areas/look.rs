//! Look: lets the agent see results. Contact sheets and strips, scene cuts, picture comparison, colors,
//! search by meaning (SigLIP 2), objects and tracking (D-FINE), faces (YuNet), reading text (PP-OCRv6),
//! a one-file index of a folder of footage, watch: everything about one video in one answer, and review: what is
//! wrong with a finished film or one generated take, measured. AI models run with ONNX Runtime from .models/.
//!
//! An agent cannot watch a video, but it can read `look watch`: the shots, how much moves each second, text, things
//! and faces with their times, and a contact sheet and close-up strips to read.
//! CLI:     joedit look <command> ...
//! Library: joedit::areas::look::sheet(...)

use crate::areas::listen::{lock, unit};
use crate::areas::{listen, sound, video};
use crate::core::shared::*;
use base64::prelude::{BASE64_STANDARD, Engine};
use image::RgbaImage;
use image::imageops::FilterType;
use ort::value::Tensor;
use sha2::{Digest, Sha256};
use skia_safe::{Canvas, Paint, PaintStyle, Rect};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Instant, UNIX_EPOCH};

const PICTURE_FILES: &[&str] = &["png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff", "heic"];
const VIDEO_FILES: &[&str] = &["mp4", "mov", "m4v", "mkv", "webm", "avi"];

fn is_picture(path: &str) -> bool {
    has_extension(path, PICTURE_FILES)
}

fn is_video(path: &str) -> bool {
    has_extension(path, VIDEO_FILES)
}

fn is_sound(path: &str) -> bool {
    has_extension(path, sound::SOUND_FILES)
}

// The file name of a path ("clips/a.mp4" → "a.mp4").
fn base_name(path: &str) -> String {
    Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

// ---------- Boards: pictures laid out in a grid ----------

/// One picture on a board, with its label.
#[derive(Debug, Clone, PartialEq)]
pub struct Tile {
    pub pixels: Vec<u8>, // RGBA
    pub width: u32,
    pub height: u32,
    pub label: String,
}

/// Lay pictures out in a grid on a dark background, each labelled underneath, with a title on top, and save it.
pub fn board(tiles: &[Tile], columns: usize, output: &str, title: Option<&str>) -> Result<()> {
    if tiles.is_empty() {
        bail!("There is nothing to put on the board.");
    }
    let columns = columns.max(1);
    let gap = 8.0;
    let label_height = 22.0;
    let cell_width = f64::from(tiles.iter().map(|t| t.width).max().unwrap_or(0));
    let cell_height = f64::from(tiles.iter().map(|t| t.height).max().unwrap_or(0)) + label_height;
    let rows = tiles.len().div_ceil(columns) as f64;
    let width = columns as f64 * cell_width + (columns as f64 + 1.0) * gap;
    // The title wraps onto more lines when the grid is narrow.
    let title_style = TextStyle {
        size: Some(16.0),
        weight: Some(Weight::Number(600.0)),
        align: Some("center".into()),
        max_width: Some(width - 16.0),
        ..Default::default()
    };
    let title_height = title.map(|t| measure_text(t, &title_style).height + 12.0).unwrap_or(0.0);
    let mut surface = new_surface(width as u32, (title_height + rows * cell_height + (rows + 1.0) * gap) as u32)?;
    let canvas = surface.canvas();
    canvas.clear(parse_color("#202020")?);
    if let Some(title) = title {
        draw_text(canvas, title, width / 2.0, 8.0, &title_style)?;
    }
    let label_style = TextStyle { size: Some(14.0), weight: Some(Weight::Number(500.0)), align: Some("center".into()), ..Default::default() };
    for (n, tile) in tiles.iter().enumerate() {
        let x = gap + (n % columns) as f64 * (cell_width + gap) + (cell_width - f64::from(tile.width)) / 2.0;
        let y = title_height + gap + (n / columns) as f64 * (cell_height + gap);
        put_pixels(canvas, &tile.pixels, tile.width, tile.height, js_round(x), y.trunc())?;
        draw_text(canvas, &tile.label, x + f64::from(tile.width) / 2.0, y + f64::from(tile.height) + 3.0, &label_style)?;
    }
    save_canvas(&mut surface, output, 0)
}

// Copy RGBA pixels onto a canvas at (x, y), replacing what is there (like putImageData).
fn put_pixels(canvas: &Canvas, pixels: &[u8], width: u32, height: u32, x: f64, y: f64) -> Result<()> {
    let info = skia_safe::ImageInfo::new((width as i32, height as i32), skia_safe::ColorType::RGBA8888, skia_safe::AlphaType::Unpremul, None);
    let image = skia_safe::images::raster_from_data(&info, skia_safe::Data::new_copy(pixels), width as usize * 4).context("Wrong pixel count for a tile.")?;
    let mut paint = Paint::default();
    paint.set_blend_mode(skia_safe::BlendMode::Src);
    canvas.draw_image(&image, (x as f32, y as f32), Some(&paint));
    Ok(())
}

// A picture scaled to `width`, the height keeping its shape (sharp's resize(width)).
fn resize_width(picture: &RgbaImage, width: u32) -> RgbaImage {
    let width = width.max(1);
    let height = js_round(f64::from(picture.height()) * f64::from(width) / f64::from(picture.width())).max(1.0) as u32;
    if (width, height) == picture.dimensions() {
        return picture.clone();
    }
    image::imageops::resize(picture, width, height, FilterType::Lanczos3)
}

// A picture as a tile, scaled to `width`.
fn tile_of(picture: &RgbaImage, width: u32, label: String) -> Tile {
    let small = resize_width(picture, width);
    Tile { width: small.width(), height: small.height(), pixels: small.into_raw(), label }
}

// A picture file as a tile, scaled to `width`.
fn picture_tile(file: &str, width: u32, label: String) -> Result<Tile> {
    Ok(tile_of(&open_picture(file)?, width, label))
}

// The frame on screen at each time, `width` wide (None after the picture's end), in the order asked for. Times are the
// player's: 0 is the start of the file, and a picture that starts after its sound shows its first frame until then.
// Every look at a video goes through here, so all of them agree. Times close to each other come from one ffmpeg that
// reads on; for a far one, another ffmpeg jumps there (4 open at once).
fn frames_at(input: &str, times: &[f64], width: u32) -> Result<impl Iterator<Item = Result<Option<Frame>>> + use<>> {
    const JUMP: f64 = 5.0; // seconds: reading on costs less than jumping, which starts at the key frame before
    const MOST: usize = 400; // times for one ffmpeg: Windows takes commands of up to 32,000 letters
    const EARLY: f64 = 0.006; // a time is often a frame's own, rounded to 10 ms
    let mut runs: Vec<Vec<f64>> = Vec::new();
    for time in times {
        match runs.last_mut() {
            Some(run) if run.len() < MOST && run.last().is_some_and(|last| (0.0..=JUMP).contains(&(time - last))) => run.push(*time),
            _ => runs.push(vec![*time]),
        }
    }
    let end = match picture_length(input) {
        0.0 => f64::INFINITY,
        end => end + EARLY,
    };
    let input = input.to_string();
    let open = move |run: &[f64]| {
        let start = (run[0] - 0.2).max(0.0);
        // Every frame gets the number of the first time it can be on screen at. The fps filter then keeps the last frame of
        // each number, and repeats it for the numbers that have none: that is the frame on screen, however long it stays.
        let limits: Vec<f64> = run.iter().map(|time| time - start + EARLY).collect();
        let pick = format!("settb=AVTB,setpts='({})/TB',fps=1:start_time=0:round=near:eof_action=pass", times_passed(&limits, 0));
        read_frames(&input, &FrameOptions { start: Some(start), width: Some(width), count: Some(run.len() as u32), pick: Some(pick), ..Default::default() })
    };
    let (send, receive) = std::sync::mpsc::sync_channel(2);
    std::thread::spawn(move || {
        let mut left = runs.as_slice();
        while !left.is_empty() {
            // A long run keeps ffmpeg busy by itself.
            let together = left.iter().take(4).take_while(|run| run.len() <= 10).count().max(1);
            let (some, rest) = left.split_at(together);
            left = rest;
            let readers: Vec<_> = some.iter().map(|run| open(run)).collect();
            for (run, reader) in some.iter().zip(readers) {
                let mut reader = match reader {
                    Ok(reader) => reader,
                    Err(error) => return drop(send.send(Err(error))),
                };
                let mut last: Option<Frame> = None;
                for time in run {
                    match reader.next().transpose() {
                        Ok(Some(frame)) => last = Some(frame),
                        Ok(None) => {} // the video's last frame stays on screen until its end
                        Err(error) => return drop(send.send(Err(error))),
                    }
                    let shown = last.as_ref().filter(|_| *time <= end).map(|frame| Frame { time: *time, ..frame.clone() });
                    if send.send(Ok(shown)).is_err() {
                        return; // nobody reads any more
                    }
                }
            }
        }
    });
    Ok(receive.into_iter())
}

// An ffmpeg expression for how many of these times (rising) a frame's own time T has passed, plus `before`. It asks for
// the middle one first, so it stays shallow: ffmpeg refuses deep ones.
fn times_passed(times: &[f64], before: usize) -> String {
    if times.is_empty() {
        return before.to_string();
    }
    let middle = times.len() / 2;
    format!("if(gt(T,{:.4}),{},{})", times[middle], times_passed(&times[middle + 1..], before + middle + 1), times_passed(&times[..middle], before))
}

// One frame at each time, as tiles labelled with their timestamps.
fn frame_tiles(input: &str, times: &[f64], width: u32) -> Result<Vec<Tile>> {
    let mut tiles = Vec::new();
    for (frame, time) in frames_at(input, times, width)?.zip(times) {
        add_tile(&mut tiles, input, frame?, *time, width)?;
    }
    Ok(tiles)
}

// Add a frame to a sheet's tiles. A time with no frame to read (past the picture's end, or a gap) shows the last frame
// before it, so a sheet never fails over one missing frame.
fn add_tile(tiles: &mut Vec<Tile>, input: &str, frame: Option<Frame>, time: f64, width: u32) -> Result<()> {
    let frame = match frame {
        None if tiles.is_empty() => grab_frame(input, 0.0, Some(width))?,
        frame => frame,
    };
    tiles.push(match (frame, tiles.last()) {
        (Some(frame), _) if frame.width <= width + 1 => Tile { pixels: frame.pixels, width: frame.width, height: frame.height, label: format_time(time) },
        (Some(frame), _) => tile_of(&picture_of(frame)?, width, format_time(time)),
        (None, Some(last)) => Tile { label: format!("{} (held)", format_time(time)), ..last.clone() },
        (None, None) => bail!("Could not read a frame at {}.", format_time(time)),
    });
    Ok(())
}

// A frame as a picture.
fn picture_of(frame: Frame) -> Result<RgbaImage> {
    RgbaImage::from_raw(frame.width, frame.height, frame.pixels).context("Wrong frame size.")
}

/// When a video's picture ends, in seconds from the start of the file, as a player counts (the picture may start after
/// the sound). The file may go on after it with sound, so frames are taken from here. For a file that does not say how long
/// it is (a live recording), and one that is cut off, it is where the last frame that is there ends. 0 when there is no
/// picture.
pub fn picture_length(input: &str) -> f64 {
    // One look asks for it a few times: it is measured again when the file has changed.
    static KNOWN: LazyLock<Mutex<HashMap<String, f64>>> = LazyLock::new(Default::default);
    let bytes = fs::metadata(input).map_or(0, |file| file.len());
    let key = format!("{input} {bytes} {}", modified_ms(input));
    if let Some(length) = KNOWN.lock().unwrap_or_else(|error| error.into_inner()).get(&key) {
        return *length;
    }
    // (Raw video does not say: its pictures are counted.)
    let raw = || probe(input).ok().filter(is_raw).and_then(|data| held(input, &data).ok()).map_or(0.0, |held| held.picture);
    let length = measure_picture_length(input).filter(|length| *length > 0.0).unwrap_or_else(raw);
    KNOWN.lock().unwrap_or_else(|error| error.into_inner()).insert(key, length);
    length
}

fn measure_picture_length(input: &str) -> Option<f64> {
    let mut command = std::process::Command::new(FFPROBE.as_str());
    // V:0 is the first picture that is not cover art. What the file says, and the packets from the last key frame on.
    command.args(["-v", "error", "-select_streams", "V:0", "-read_intervals", "99999%", "-show_entries"]);
    command.args(["stream=index,start_time,duration:stream_tags=DURATION:format=start_time,duration:packet=pts_time,duration_time", "-of", "json", input]);
    let data: Value = serde_json::from_slice(&output_safely(command.stdin(std::process::Stdio::null())).ok()?.stdout).ok()?;
    // Seconds ("2.000000"), or a clock time in the tags ("00:00:02.000000000", Matroska and WebM).
    let seconds = |value: &Value| value.as_str()?.split(':').try_fold(0.0, |sum, part| part.parse::<f64>().ok().map(|n| sum * 60.0 + n));
    let long = |value: &Value| seconds(value).filter(|length| *length > 0.0);
    let video = data["streams"].get(0)?;
    let zero = seconds(&data["format"]["start_time"]).unwrap_or(0.0);
    let start = (seconds(&video["start_time"]).unwrap_or(zero) - zero).max(0.0);
    let after = |packet: &Value| Some(seconds(&packet["pts_time"])? + seconds(&packet["duration_time"]).unwrap_or(0.0) - zero);
    let last = data["packets"].as_array().into_iter().flatten().filter_map(after).reduce(f64::max);
    // The tag is the length in some files and the end in others, which is the same when the picture starts at 0.
    let tag = || long(&video["tags"]["DURATION"]).or_else(|| long(&data["format"]["duration"])).filter(|_| start < 0.05);
    let says = long(&video["duration"]).map(|length| start + length).or_else(tag);
    match (says.or_else(|| long(&data["format"]["duration"])), last) {
        (Some(all), Some(last)) if last + 0.25 >= all => says.or(Some(last)),
        (None, last) => last,
        // Frames may be missing at the end, or the sound goes on after the picture.
        _ => real_picture_end(input).or(says).or(last),
    }
}

// How long the picture lasts, or what the file says when that cannot be measured.
fn shown_length(input: &str, details: &video::VideoInfo) -> f64 {
    match picture_length(input) {
        0.0 => details.duration,
        length => length,
    }
}

// The last moment a frame can be read from (a frame before the picture's end).
fn last_frame_time(input: &str, details: &video::VideoInfo) -> f64 {
    let length = shown_length(input, details);
    let frame = if details.fps > 0.0 { 1.0 / details.fps } else { 0.04 };
    (length - frame).max(0.0)
}

// A frame width of at least `width` at which the picture is still 2 px or more tall (a 7680x90 video 64 wide would
// be 0 px).
fn frame_width(details: &video::VideoInfo, width: u32) -> u32 {
    width.max((2 * details.width).div_ceil(details.height.max(1)))
}

// A helpful error if the file has no picture (for example an mp3).
fn require_video(input: &str) -> Result<video::VideoInfo> {
    let details = file_info(input)?;
    if details.width == 0 {
        bail!("This file has no picture. For sound, use: listen wave");
    }
    Ok(details)
}

// What `video info` says, with the length measured when the file does not say it.
fn file_info(input: &str) -> Result<video::VideoInfo> {
    let mut details = video::info(input)?;
    if details.duration <= 0.0 {
        details.duration = picture_length(input);
    }
    Ok(details)
}

// ---------- Sheets, strips, cuts and comparisons ----------

/// The moments a sheet or strip shows.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Times {
    pub times: Vec<f64>,
}

/// A contact sheet: `count` frames spread over the video, each `width` wide (0: as big as fits on a page an agent sees at
/// its own size), with their times. This is the main way for an agent to "watch" a video.
pub fn sheet(input: &str, output: &str, count: usize, width: u32) -> Result<Times> {
    let details = require_video(input)?;
    let (times, title) = sheet_plan(input, &details, count)?;
    let width = frame_width(&details, if width == 0 { tile_width(&details, count) } else { width });
    board(&frame_tiles(input, &times, width)?, sheet_columns(&details, count), output, Some(&title))?;
    Ok(Times { times: times.into_iter().map(round).collect() })
}

// The times and the title of a contact sheet.
fn sheet_plan(input: &str, details: &video::VideoInfo, count: usize) -> Result<(Vec<f64>, String)> {
    if count < 1 {
        bail!("--count must be 1 or more.");
    }
    // Take each frame from the middle of its slice of the picture (which may end before the sound does).
    let last = last_frame_time(input, details);
    let span = last + if details.fps > 0.0 { 1.0 / details.fps } else { 0.04 };
    let times = (0..count).map(|n| ((n as f64 + 0.5) * span / count as f64).min(last)).collect();
    // The header names the picture's real file (a movie's sheet is made while it still has its temporary name) and
    // the picture's length (not the sound's, which may go on longer).
    Ok((times, format!("{}   {}   {}x{}", base_name(&final_output(input)), format_time(span), details.width, details.height)))
}

// How many frames of a sheet stand side by side: more for upright ones.
fn sheet_columns(details: &video::VideoInfo, count: usize) -> usize {
    let shape = f64::from(details.width) / f64::from(details.height.max(1));
    ((count as f64 / shape.clamp(0.1, 1.0)).sqrt().ceil() as usize).min(count)
}

// How wide each frame of a sheet is, so the sheet fits on a page and no frame is made bigger than it is.
fn tile_width(details: &video::VideoInfo, count: usize) -> u32 {
    let columns = sheet_columns(details, count);
    // Gaps of 8 px; under each row its times (22 px), above all the title (32 px).
    let room = |tiles: usize, title: f64, label: f64| (f64::from(PAGE) - 8.0 - title) / tiles as f64 - 8.0 - label;
    let shape = f64::from(details.width) / f64::from(details.height.max(1));
    room(columns, 0.0, 0.0).min(room(count.div_ceil(columns), 36.0, 22.0) * shape).clamp(64.0, f64::from(details.width.max(64))) as u32 / 2 * 2
}

/// A strip of `count` frames between start and end, in one row.
/// Use it to check a cut, a transition or a moment closely.
pub fn strip(input: &str, output: &str, start: f64, end: f64, count: usize, width: u32) -> Result<Times> {
    if end <= start {
        bail!("--end must be bigger than --start.");
    }
    if count < 2 {
        bail!("--count must be 2 or more.");
    }
    let details = require_video(input)?;
    // Stay before the picture's last frame (the sound may go on after it), where there may be no frame to read.
    let last = end.min(last_frame_time(input, &details));
    if last <= start {
        bail!("--start {start} is after the picture ends ({}).", format_time(last));
    }
    let times: Vec<f64> = (0..count).map(|n| start + n as f64 * (last - start) / (count - 1) as f64).collect();
    let title = format!("{}   {} - {}", base_name(input), format_time(start), format_time(end));
    board(&frame_tiles(input, &times, frame_width(&details, width))?, count, output, Some(&title))?;
    Ok(Times { times: times.into_iter().map(round).collect() })
}

/// Where the shots change.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Scenes {
    pub cuts: Vec<f64>,
    pub count: usize,
}

/// Find the cuts between shots (where the picture suddenly becomes another one, on dark cards too).
/// threshold: 0.1 (sensitive) .. 0.6 (only hard cuts).
pub fn scenes(input: &str, threshold: f64) -> Result<Scenes> {
    let details = require_video(input)?;
    let scan = Scan::read(input)?;
    if scan.length() + 0.25 < details.duration {
        picture_length(input); // it tells about a file that is cut off
    }
    let cuts = scan.cuts(threshold);
    Ok(Scenes { count: cuts.len(), cuts })
}

// A video read once from start to end, very small: where it cuts, and how much it moves.
struct Scan {
    fps: f64,
    meter: CutMeter,
    moves: Vec<([f64; 2], f64)>, // from and to (a quarter of a second), and how much the brightness changed (0..1)
}

impl Scan {
    fn read(input: &str) -> Result<Scan> {
        const SAMPLES: f64 = 4.0; // a second
        let mut reader = read_frames(input, &FrameOptions { fps: steady_fps(input)?, width: Some(160), ..Default::default() })?;
        let (fps, width, height) = (reader.fps, reader.width as usize, reader.height as usize);
        let mut scan = Scan { fps, meter: CutMeter::new(fps), moves: Vec::new() };
        let mut pixels = Vec::new();
        let mut last: Option<(f64, Vec<f32>)> = None;
        while let Some(time) = reader.read_into(&mut pixels)? {
            let small = small_light(&pixels, width, height);
            if last.as_ref().is_none_or(|(before, _)| time - before >= 1.0 / SAMPLES - 0.5 / fps) {
                if let Some((before, light)) = &last {
                    let change = small.light.iter().zip(light).map(|(a, b)| f64::from((a - b).abs())).sum::<f64>() / (light.len() as f64 * 255.0);
                    scan.moves.push(([*before, time], change));
                }
                last = Some((time, small.light.clone()));
            }
            scan.meter.add(small);
        }
        Ok(scan)
    }

    // How many seconds of picture were read.
    fn length(&self) -> f64 {
        self.meter.flat.len() as f64 / self.fps
    }

    // The times of the cuts. A picture that starts within the first moments (one black frame, a title that appears) is
    // the first shot's start.
    fn cuts(&self, threshold: f64) -> Vec<f64> {
        self.meter.cuts(threshold).into_iter().map(|frame| round(frame as f64 / self.fps)).filter(|time| *time >= 0.1).collect()
    }

    // How much the picture moves: the average change of each pixel's brightness (0..1) between small frames taken 4
    // times a second, averaged over every `every` seconds. 0 is a still picture; about 0.01 is someone talking or a slow
    // pan; 0.05 and more is fast movement. A change across a cut is left out, so cuts do not count as movement.
    fn motion(&self, length: f64, every: f64, cuts: &[f64]) -> Vec<f64> {
        let count = ((length / every - 0.001).ceil() as usize).max(1);
        let (mut sums, mut seen) = (vec![0.0; count], vec![0usize; count]);
        for ([from, to], change) in &self.moves {
            if !cuts.iter().any(|cut| *cut > from - 0.02 && *cut <= to + 0.02) {
                let slot = (((from + to) / 2.0 / every) as usize).min(count - 1);
                sums[slot] += change;
                seen[slot] += 1;
            }
        }
        sums.iter().zip(&seen).map(|(sum, n)| if *n > 0 { round_to(sum / *n as f64, 3) } else { 0.0 }).collect()
    }
}

// The frame rate to read a video at: its own (None), or its average when the rate changes (phones), so a frame's
// number gives its time. At least 25: in a video with few frames, a short one would be left out.
fn steady_fps(input: &str) -> Result<Option<f64>> {
    Ok(probe(input)?.video().filter(|video| video.is_vfr()).map(|video| round_to(video.avg_fps().max(25.0), 3)))
}

// The brightness (0..255) of a frame as a small picture, SMALL wide.
#[derive(Default)]
struct SmallLight {
    light: Vec<f32>,
    rows: usize,
}

const SMALL: usize = 80;

fn small_light(rgba: &[u8], width: usize, height: usize) -> SmallLight {
    let rows = ((SMALL * height) as f64 / width as f64).round().max(2.0) as usize;
    SmallLight { light: light_of(rgba, width, height, SMALL, rows), rows }
}

// A frame's brightness (0..255) as a picture of `columns` x `rows`: the average of the pixels under each.
fn light_of(rgba: &[u8], width: usize, height: usize, columns: usize, rows: usize) -> Vec<f32> {
    let mut light = Vec::with_capacity(columns * rows);
    for row in 0..rows {
        let (top, bottom) = (row * height / rows, ((row + 1) * height / rows).max(row * height / rows + 1));
        for column in 0..columns {
            let (left, right) = (column * width / columns, ((column + 1) * width / columns).max(column * width / columns + 1));
            let mut sum = 0u32;
            for y in top..bottom {
                sum += rgba[(y * width + left) * 4..(y * width + right) * 4].chunks_exact(4).map(luma).sum::<u32>();
            }
            light.push(sum as f32 / ((bottom - top) * (right - left)) as f32);
        }
    }
    light
}

// A pixel's brightness, 0..255.
fn luma(p: &[u8]) -> u32 {
    (u32::from(p[0]) * 54 + u32::from(p[1]) * 183 + u32::from(p[2]) * 19) >> 8
}

impl SmallLight {
    // The middle brightness (a card's background) and how far the picture is from it in all.
    fn spread(&self) -> f32 {
        let mut sorted = self.light.clone();
        let middle = sorted.len() / 2;
        let (_, median, _) = sorted.select_nth_unstable_by(middle, f32::total_cmp);
        let median = *median;
        self.light.iter().map(|v| (v - median).abs()).sum()
    }

    // How much edge there is in each block of 4 x 4 (noise left out): a small movement stays in its block.
    fn edges(&self) -> Vec<f32> {
        let (across, down) = ((SMALL - 1) / 4, (self.rows - 1).div_ceil(4));
        let mut blocks = vec![0f32; across * down];
        for y in 0..self.rows - 1 {
            for x in 0..across * 4 {
                let at = y * SMALL + x;
                let edge = (self.light[at] - self.light[at + 1]).abs() + (self.light[at] - self.light[at + SMALL]).abs();
                blocks[y / 4 * across + x / 4] += (edge - 3.0).max(0.0) / 16.0;
            }
        }
        blocks
    }
}

// How different two pictures are, 0..1: `light` and `edges` out of the most they could be (`all_light`, `all_edges`),
// which is what both pictures hold, not white. So a cut between two dark cards counts as much as one between two
// bright shots.
#[derive(Clone, Copy)]
struct Change {
    light: f32,
    all_light: f32,
    edges: f32,
    all_edges: f32,
}

impl Change {
    fn between(a: &Look, b: &Look) -> Change {
        let light = a.small.light.iter().zip(&b.small.light).map(|(a, b)| (a - b).abs()).sum();
        let (mut edges, mut all_edges) = (0.0, 0.05 * a.edges.len() as f32);
        for (a, b) in a.edges.iter().zip(&b.edges) {
            edges += (a - b).abs();
            all_edges += a.max(*b);
        }
        Change { light, all_light: a.spread + b.spread + 0.6 * a.small.light.len() as f32, edges, all_edges }
    }

    fn size(&self) -> f32 {
        self.size_in(self)
    }

    // This change, measured against what another change's pictures hold.
    fn size_in(&self, other: &Change) -> f32 {
        ((self.light / self.all_light.max(other.all_light)).min(1.0) + self.edges / self.all_edges.max(other.all_edges)) / 2.0
    }
}

// A frame as the cut meter sees it.
struct Look {
    small: SmallLight,
    spread: f32,
    edges: Vec<f32>,
}

impl Look {
    // One flat tone: black, white, an empty card.
    fn flat(&self) -> bool {
        self.spread < 2.0 * self.small.light.len() as f32
    }

    fn light(&self) -> f32 {
        self.small.light.iter().sum()
    }
}

// A slow change from one picture to another (a dissolve, a wipe).
struct Blend {
    first: usize, // frames
    last: usize,
    middle: usize,
    change: f64, // how different the two pictures are
    moved: bool, // it is one picture that the camera moves over
}

// How the camera moved from one frame to the next.
#[derive(Clone, Copy)]
struct Move {
    across: f64, // in parts of the width
    down: f64,
    scale: f64,     // 1: the same size
    explained: f64, // how much of the difference between the two frames it explains, 0..1
}

// The move across and down, and the zoom around the middle, that make the first picture (SMALL wide) most like the second.
// before: how the camera moved until then: the search starts there too.
fn best_move(a: &[f32], b: &[f32], before: Option<Move>) -> Move {
    // At a quarter and at half the size first, which finds the big moves.
    let halved = |light: &[f32], columns: usize| -> Vec<f32> {
        let at = |x: usize, y: usize| light[y * columns + x];
        let rows = light.len() / columns;
        (0..rows / 2 * 2).step_by(2).flat_map(|y| (0..columns).step_by(2).map(move |x| (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1)) / 4.0)).collect()
    };
    let half = (halved(a, SMALL), halved(b, SMALL));
    let quarter = (halved(&half.0, SMALL / 2), halved(&half.1, SMALL / 2));
    let sizes = [(&quarter.0[..], &quarter.1[..], SMALL / 4), (&half.0, &half.1, SMALL / 2), (a, b, SMALL)];
    let (across, down) = best_shift(&quarter.0, &quarter.1, SMALL / 4);
    let found = refined([across, down, 1.0], &sizes);
    match before.filter(|_| found.explained < 0.9) {
        Some(before) => Some(refined([before.across, before.down, before.scale], &sizes)).filter(|other| other.explained > found.explained).unwrap_or(found),
        None => found,
    }
}

// The shift in whole spots, of up to 6 tenths of the picture, that makes two pictures most alike, in parts of the width.
fn best_shift(a: &[f32], b: &[f32], columns: usize) -> (f64, f64) {
    let (width, height) = (columns as isize, (a.len() / columns) as isize);
    let mut best = (f32::INFINITY, 0, 0);
    for down in -height * 6 / 10..=height * 6 / 10 {
        for across in -width * 6 / 10..=width * 6 / 10 {
            let (mut sum, mut count) = (0.0, 0);
            for y in 0.max(-down)..height.min(height - down) {
                for x in 0.max(-across)..width.min(width - across) {
                    sum += (a[((y + down) * width + x + across) as usize] - b[(y * width + x) as usize]).powi(2);
                    count += 1;
                }
            }
            // Of two that are as good, the shorter one.
            let off = sum / count as f32 * (1.0 + 0.02 * (across.abs() + down.abs()) as f32);
            if off < best.0 {
                best = (off, across, down);
            }
        }
    }
    (best.1 as f64 / width as f64, best.2 as f64 / width as f64)
}

// Improve a move (across, down, scale) step by step, on small pictures (light, light, columns) and then on bigger ones.
fn refined(mut by: [f64; 3], sizes: &[(&[f32], &[f32], usize)]) -> Move {
    let mut explained = 0.0;
    for &(a, b, columns) in sizes {
        let (width, rows) = (columns as f64, a.len() / columns);
        let middle = [(width - 1.0) / 2.0, (rows as f64 - 1.0) / 2.0];
        for round in 0..=4 {
            // The first picture, moved (NAN: outside of it).
            let mut moved = vec![f32::NAN; a.len()];
            for y in 0..rows {
                let v = middle[1] + (y as f64 - middle[1]) * by[2] + by[1] * width;
                if v < 0.0 || v >= rows as f64 - 1.0 {
                    continue;
                }
                let (top, below) = (v as usize * columns, v.fract() as f32);
                for x in 0..columns {
                    let u = middle[0] + (x as f64 - middle[0]) * by[2] + by[0] * width;
                    if u >= 0.0 && u < width - 1.0 {
                        let (at, right) = (top + u as usize, u.fract() as f32);
                        moved[y * columns + x] = (a[at] * (1.0 - right) + a[at + 1] * right) * (1.0 - below) + (a[at + columns] * (1.0 - right) + a[at + columns + 1] * right) * below;
                    }
                }
            }
            // Least squares: the products of the three slopes and of what is left, each with each.
            let mut sums = [[0.0f64; 4]; 4];
            let mut before = 0.0;
            for y in 1..rows - 1 {
                for x in 1..columns - 1 {
                    let at = y * columns + x;
                    let (across, down) = (f64::from(moved[at + 1] - moved[at - 1]) / 2.0 / by[2], f64::from(moved[at + columns] - moved[at - columns]) / 2.0 / by[2]);
                    let left = f64::from(b[at] - moved[at]);
                    if (across + down + left).is_nan() {
                        continue;
                    }
                    before += f64::from(b[at] - a[at]).powi(2);
                    let values = [across * width, down * width, across * (x as f64 - middle[0]) + down * (y as f64 - middle[1]), left];
                    for (row, one) in sums.iter_mut().zip(values) {
                        for (sum, two) in row.iter_mut().zip(values) {
                            *sum += one * two;
                        }
                    }
                }
            }
            explained = if before > 0.0 { (1.0 - sums[3][3] / before).max(0.0) } else { 0.0 };
            if round == 4 {
                break;
            }
            // Gauss: each unknown goes out of the equations after it, then the last one is known first.
            for n in 0..3 {
                let row = sums[n];
                for other in sums.iter_mut().take(3).skip(n + 1) {
                    let part = other[n] / row[n].max(1e-9);
                    other.iter_mut().zip(row).for_each(|(sum, value)| *sum -= part * value);
                }
            }
            let mut better = [0.0; 3];
            for n in (0..3).rev() {
                let known: f64 = (n + 1..3).map(|k| sums[n][k] * better[k]).sum();
                better[n] = (sums[n][3] - known) / sums[n][n].max(1e-9);
                by[n] += better[n].clamp(-0.2, 0.2);
            }
            by[2] = by[2].clamp(0.33, 3.0);
        }
    }
    Move { across: by[0], down: by[1], scale: by[2], explained }
}

// Follows the camera from frame to frame, to tell a picture that moves from one that becomes another one.
struct Camera {
    fps: f64,
    step: usize,              // frames in about 1/25 s
    tall: f64,                // the picture's height in parts of its width
    change: Vec<f64>,         // how much each frame differs from the one before it (the sum of squares)
    moves: Vec<Option<Move>>, // None: nobody asked, or the picture is too thin to tell
}

impl Camera {
    const AROUND: usize = 15; // steps before and after the middle of a blend that belong to it

    // The next frame. look: find out how the camera moved.
    fn add(&mut self, before: &SmallLight, now: &SmallLight, look: bool) {
        self.change.push(before.light.iter().zip(&now.light).map(|(a, b)| f64::from((a - b).powi(2))).sum());
        self.moves.push(None);
        self.tall = now.rows as f64 / SMALL as f64;
        if look {
            self.look(self.moves.len(), before, now);
        }
    }

    // Find out how the camera moved to a frame (from 1), if that is not known yet.
    fn look(&mut self, frame: usize, before: &SmallLight, now: &SmallLight) {
        if self.moves[frame - 1].is_none() && now.rows >= 12 {
            let last = frame.checked_sub(2).and_then(|n| self.moves[n]);
            self.moves[frame - 1] = Some(best_move(&before.light, &now.light, last));
        }
    }

    // How the camera moved to a frame, if it can have: not faster than a camera zooms, and with a part of the picture in both.
    fn real_move(&self, frame: usize) -> Option<Move> {
        let found = self.moves[frame - 1]?;
        let shown = |shift: f64| ((0.5 - shift.abs()) / found.scale + 0.5).clamp(0.0, 1.0);
        (shown(found.across) * shown(found.down / self.tall) > 0.35 && found.scale.ln().abs() * self.fps < 7.0).then_some(found)
    }

    // Did the picture jump at this frame? A camera moves smoothly: a shift or a zoom that is like none of the ones just
    // before and just after it is a cut in a moving shot. (Those of a few frames: a video can show each picture twice.)
    fn jumps(&self, frame: usize) -> bool {
        let still = Move { across: 0.0, down: 0.0, scale: 1.0, explained: 0.0 };
        let away = |a: Move, b: Move| ((a.across - b.across).powi(2) + (a.down - b.down).powi(2) + (0.5 * (a.scale / b.scale).ln()).powi(2)).sqrt();
        let Some(this) = self.real_move(frame) else { return false };
        let near = (frame.saturating_sub(2 * self.step + 1).max(1)..=frame + 2 * self.step + 1).filter(|other| *other != frame && *other <= self.moves.len());
        let nearest = near.filter_map(|other| self.real_move(other)).filter(|found| found.explained > 0.5).map(|found| away(this, found)).fold(away(this, still), f64::min);
        nearest > 0.05 && nearest > 0.75 * away(this, still)
    }

    // Is all that happens in these frames one picture that the camera moves over? Then its move explains nearly every change.
    // A picture that pushes another one out moves too, but by exactly its own size.
    fn moves_through(&self, first: usize, last: usize, middle: usize) -> bool {
        let first = first.max(1); // the first picture came from nowhere
        let change = |frame: usize| self.change[frame - 1];
        let most = (first..=last).map(change).fold(0.0, f64::max);
        let moving = |frame: usize| (1..=self.change.len()).contains(&frame) && change(frame) >= 0.1 * most;
        let explained = |frame: usize| self.real_move(frame).map_or(0.0, |found| found.explained);
        let own: Vec<usize> = (first..=last).filter(|frame| moving(*frame)).collect();
        let all: f64 = own.iter().map(|frame| change(*frame)).sum();
        if own.iter().map(|frame| change(*frame) * explained(*frame)).sum::<f64>() < 0.85 * all
            || own.iter().any(|frame| explained(*frame) < if change(*frame) > 0.7 * most { 0.88 } else { 0.5 })
        {
            return false;
        }
        let (from, to) = self.movement(first, last, middle);
        (from..=to).filter(|frame| moving(*frame)).count() >= 3 && !self.pushes(first, last, middle)
    }

    // The whole movement around some frames, before and after them too (a video can show each picture for a few frames).
    fn movement(&self, first: usize, last: usize, middle: usize) -> (usize, usize) {
        let first = first.max(1);
        let change = |frame: usize| self.change[frame - 1];
        let biggest = (first..=last).max_by(|a, b| change(*a).total_cmp(&change(*b))).unwrap_or(first);
        let moving = |frame: usize| (1..=self.change.len()).contains(&frame) && change(frame) >= 0.1 * change(biggest);
        let (mut from, mut to) = if moving(middle) { (middle, middle) } else { (biggest, biggest) };
        while (1..=self.step + 1).any(|n| from > n && moving(from - n)) {
            from -= 1;
        }
        while (1..=self.step + 1).any(|n| moving(to + n)) {
            to += 1;
        }
        (from, to)
    }

    // Does one picture push another one out around these frames? Then all moves by exactly one picture.
    fn pushes(&self, first: usize, last: usize, middle: usize) -> bool {
        let (from, to) = self.movement(first, last, middle);
        let sum = |part: fn(&Move) -> f64| (from..=to).filter_map(|frame| self.real_move(frame)).map(|found| part(&found)).sum::<f64>().abs();
        let (across, down) = (sum(|found| found.across), sum(|found| found.down) / self.tall);
        let one = |one: f64, other: f64| (one - 1.0).abs() < 0.04 && other < 0.15;
        one(across, down) || one(down, across)
    }

    // Are the last frames, `long` of them, one picture that the camera moves over or zooms into? Then each of a few
    // pictures spread over the movement is the one before it, moved. (From one frame to the next too little may change to
    // tell.)
    fn one_picture(&self, recent: &std::collections::VecDeque<Arc<Look>>, long: usize) -> bool {
        const PARTS: usize = 8;
        let changes = &self.change[self.change.len() - long..];
        // Where it moves: the still frames at its ends hold next to nothing of the change.
        let all: f64 = changes.iter().sum();
        let still = |changes: &mut dyn Iterator<Item = &f64>| {
            let mut sum = 0.0;
            changes.take_while(|change| { sum += **change; sum < 0.01 * all }).count()
        };
        let (from, to) = (still(&mut changes.iter()), long - still(&mut changes.iter().rev()));
        if from >= to {
            return false;
        }
        let (first, long) = (recent.len() - 1 - long + from, to - from);
        let pictures: Vec<&SmallLight> = (0..=PARTS.min(long)).map(|n| &recent[first + n * long / PARTS.min(long)].small).collect();
        if pictures[0].rows < 12 {
            return false;
        }
        let (mut all, mut told, mut before) = (0.0, 0.0, None);
        let mut parts = Vec::new();
        for pair in pictures.windows(2) {
            let change: f64 = pair[0].light.iter().zip(&pair[1].light).map(|(a, b)| f64::from((a - b).powi(2))).sum();
            let found = best_move(&pair[0].light, &pair[1].light, before);
            before = Some(found);
            all += change;
            told += change * found.explained;
            parts.push((change, found));
        }
        let most = parts.iter().map(|(change, _)| *change).fold(0.0, f64::max);
        told > 0.85 * all && parts.iter().all(|(change, found)| *change < 0.3 * most || found.explained > 0.8)
    }

    // Is what looks like a blend around this frame one picture that a camera or a screen zooms into or out of? Then most of
    // what changes is the picture growing or shrinking around a point in it.
    fn zooms(&self, middle: usize) -> bool {
        const FASTEST: std::ops::Range<f64> = 1.25..15.0; // how much bigger or smaller it gets: 1.25 is 125% a second
        let frames = middle.saturating_sub(Self::AROUND * self.step).max(1)..=(middle + Self::AROUND * self.step).min(self.change.len());
        let change = |frame: usize| self.change[frame - 1];
        let most = frames.clone().map(change).fold(0.0, f64::max);
        let all: f64 = frames.clone().map(change).sum();
        let zoom = |frame: usize| self.moves[frame - 1].filter(|found| found.across.abs().max(found.down.abs()) < 0.6 * (found.scale - 1.0).abs());
        let explained: f64 = frames.clone().filter_map(|frame| Some(change(frame) * zoom(frame)?.explained)).sum();
        let fastest = frames.filter(|frame| change(*frame) > 0.1 * most).filter_map(|frame| self.moves[frame - 1]).map(|found| found.scale.ln().abs() * self.fps).fold(0.0, f64::max);
        explained > 0.67 * all && FASTEST.contains(&fastest)
    }
}

// True when two pictures hold nearly the same tones, wherever they are.
fn same_tones(a: &[f32], b: &[f32]) -> bool {
    let sorted = |light: &[f32]| {
        let mut light = light.to_vec();
        light.sort_unstable_by(f32::total_cmp);
        light
    };
    let change = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>();
    change(&sorted(a), &sorted(b)) < 0.3 * change(a, b)
}

// True when one picture (SMALL wide) is the other one moved sideways or up and down.
fn moved_over(a: &[f32], b: &[f32], rows: usize) -> bool {
    let average = |across: isize, down: isize| {
        let (mut sum, mut count) = (0.0, 0);
        for y in 0.max(-down)..(rows as isize).min(rows as isize - down) {
            let (left, right) = (0.max(-across), (SMALL as isize).min(SMALL as isize - across));
            let (from, to) = (((y + down) * SMALL as isize + across + left) as usize, (y * SMALL as isize + left) as usize);
            let wide = (right - left) as usize;
            sum += a[from..from + wide].iter().zip(&b[to..to + wide]).map(|(a, b)| (a - b).abs()).sum::<f32>();
            count += wide;
        }
        sum / count.max(1) as f32
    };
    let most = 0.25 * average(0, 0);
    let (across, down) = (SMALL as isize * 3 / 4, rows as isize * 3 / 4);
    (-across..=across).any(|shift| average(shift, 0) < most) || (-down..=down).any(|shift| average(0, shift) < most)
}

// Finds cuts, frame by frame. A cut is a picture that is suddenly another one: it stands out from the frames around it,
// so fast movement and a caption that changes are not cuts. A short transition (a flash, a whip) changes many frames in
// a row: it counts when the pictures before and after it differ. In a slow one every frame between is made of both.
struct CutMeter {
    recent: std::collections::VecDeque<Arc<Look>>, // the last frames, enough for the longest blend
    changes: Vec<Change>,                          // how each frame differs from the one before it
    flat: Vec<bool>,                               // which frames are one flat tone
    light: Vec<f32>,                               // how much light each frame has
    busy: Option<(usize, Arc<Look>)>,              // frames that change a lot in a row: the first, and the picture before it
    transitions: Vec<(usize, usize, f64)>,         // the first and last frame of short transitions, and how different the pictures around them are
    held: HashSet<(usize, usize)>,                 // two sudden frames close together with one picture between them: a short shot
    flashes: Vec<(usize, usize)>,                  // the first frame of a flash, and the first after it
    blends: Vec<Blend>,
    camera: Camera,
    sudden: Option<usize>, // the last frame that changed a lot
    step: usize,  // frames in about 1/25 s
    short: usize, // frames in about 0.45 s, the longest fast transition
    shot: usize,  // frames in the shortest shot: about 0.05 s, and at least 3
}

impl CutMeter {
    const BUSY: f32 = 0.15; // a frame that changes more than this is part of a transition (or of fast movement)
    const MAYBE_CUT: f32 = 0.1;
    const HELD: f32 = 0.3; // how different the first and last frame of a short shot may be
    const LONGEST: usize = 24; // frames of a transition: longer is a scene that moves
    const BLENDS: [usize; 8] = [6, 8, 11, 15, 20, 26, 33, 42]; // the lengths of a slow change that are tried, in steps

    fn new(fps: f64) -> CutMeter {
        let step = (fps / 25.0).round().max(1.0) as usize;
        CutMeter {
            recent: Default::default(),
            changes: Vec::new(),
            flat: Vec::new(),
            light: Vec::new(),
            busy: None,
            transitions: Vec::new(),
            held: HashSet::new(),
            flashes: Vec::new(),
            blends: Vec::new(),
            camera: Camera { fps, step, tall: 1.0, change: Vec::new(), moves: Vec::new() },
            sudden: None,
            step,
            short: (fps * 0.45).round() as usize,
            shot: ((fps * 0.05).round() as usize).max(3),
        }
    }

    fn add(&mut self, small: SmallLight) {
        let now = Arc::new(Look { spread: small.spread(), edges: small.edges(), small });
        self.flat.push(now.flat());
        self.light.push(now.light());
        if let Some(last) = self.recent.back() {
            let change = Change::between(last, &now);
            let frame = self.changes.len() + 1;
            self.changes.push(change);
            if change.size() > Self::MAYBE_CUT {
                self.sudden = Some(frame);
            }
            let near = 2 * self.step + 1;
            self.camera.add(&last.small, &now.small, change.size() > 0.05 || self.sudden.is_some_and(|sudden| frame <= sudden + near));
            if self.sudden == Some(frame) {
                let count = self.recent.len();
                for back in 1..=near.min(count - 1) {
                    self.camera.look(frame - back, &self.recent[count - 1 - back].small, &self.recent[count - back].small);
                }
            }
            // Two sudden frames close together: a shot between them ends as it starts, a transition does not.
            if change.size() > Self::MAYBE_CUT {
                let count = self.recent.len();
                for long in self.shot..=self.short.min(count - 1) {
                    if self.changes[frame - long - 1].size() > Self::MAYBE_CUT && Change::between(&self.recent[count - long], last).size() < Self::HELD {
                        self.held.insert((frame - long, frame));
                    }
                }
            }
            if self.busy.is_none() && change.size() > Self::BUSY {
                self.busy = Some((frame, last.clone()));
            }
            // Three calm frames: whatever it was is over.
            let calm = self.changes.len() >= 3 && self.changes[self.changes.len() - 3..].iter().all(|c| c.size() <= Self::BUSY);
            if calm && let Some((first, before)) = self.busy.take() {
                let end = frame - 3;
                let fierce = self.changes[first - 1..end].iter().any(|c| c.size() > 0.6); // text that fades in is not
                if fierce && end > first && end - first < Self::LONGEST {
                    self.transitions.push((first, end, f64::from(Change::between(&before, &now).size())));
                }
            }
        }
        self.recent.push_back(now);
        if self.recent.len() > Self::BLENDS[Self::BLENDS.len() - 1] * self.step + 1 {
            self.recent.pop_front();
        }
        self.look_for_a_flash();
        self.look_for_a_blend();
        // How the camera moved around the newest blend, while its frames are here.
        let (count, frame) = (self.recent.len(), self.changes.len());
        let around = Camera::AROUND * self.step;
        if let Some(blend) = self.blends.last().filter(|blend| frame <= blend.last.max(blend.middle + around)) {
            for back in (0..count.saturating_sub(1)).rev().filter(|back| frame - back + around >= blend.first) {
                self.camera.look(frame - back, &self.recent[count - 2 - back].small, &self.recent[count - 1 - back].small);
            }
        }
    }

    // The same picture as a few frames ago, with only light between them.
    fn look_for_a_flash(&mut self) {
        let (count, frame) = (self.recent.len(), self.changes.len());
        for long in 1..=(8 * self.step).min(count.saturating_sub(2)) {
            let first = frame - long;
            if self.changes[first - 1].size() < 0.3 {
                continue;
            }
            let (before, now) = (&self.recent[count - 2 - long], &self.recent[count - 1]);
            let light = |look: &Look| look.light() > before.light() && (look.flat() || correlation(&before.small.light, &look.small.light).0 > 0.9);
            // Light that comes on at once and stays is another picture. In a flash it goes back, in a fade it rises bit by bit.
            let more = |n: usize| self.recent[n].light() - before.light();
            let peak = (count - 1 - long..count - 1).map(more).fold(0.0, f32::max);
            let passes = more(count - 1) < 0.5 * peak || more(count - 1 - long) < 0.7 * more(count - 1);
            if passes && alike(&before.small.light, &now.small.light) > 0.95 && (count - 1 - long..count - 1).all(|n| light(&self.recent[n])) {
                self.flashes.push((first, frame));
                return;
            }
        }
    }

    // Two different pictures a while apart, with only mixtures of the two between them.
    fn look_for_a_blend(&mut self) {
        const POINTS: usize = 9;
        let (count, frame) = (self.recent.len(), self.changes.len());
        let b = &self.recent[count - 1];
        let mut best: Option<Blend> = None;
        for long in Self::BLENDS.map(|steps| steps * self.step).into_iter().take_while(|long| *long < count) {
            let a = &self.recent[count - 1 - long];
            if a.flat() || b.flat() {
                continue;
            }
            let (one, two) = (&a.small.light, &b.small.light);
            let away: Vec<f32> = one.iter().zip(two).map(|(a, b)| a - b).collect();
            let all: f32 = away.iter().map(|d| d * d).sum();
            let level = (all / away.len() as f32).sqrt();
            // Nearly everywhere another picture: words that fade in change only their own place.
            if level < 4.0 || away.iter().filter(|d| d.abs() > 0.25 * level).count() * 10 < away.len() * 6 || alike(one, two) > 0.6 {
                continue;
            }
            // How much of the first picture is left at some moments between, as a dissolve and as a wipe.
            let points = (long - 1).min(POINTS);
            let (mut mixed, mut placed) = (vec![1.0], vec![1.0]);
            let (mut mix_off, mut place_off) = (0.0, 0.0);
            for n in 1..=points {
                let between = &self.recent[count - 1 - long + n * long / (points + 1)].small.light;
                let left = (between.iter().zip(two).zip(&away).map(|((m, b), d)| (m - b) * d).sum::<f32>() / all).clamp(0.0, 1.0);
                let (mut off, mut firsts, mut seconds, mut neither) = (0.0, 0, 0, 0);
                for ((m, b), d) in between.iter().zip(two).zip(&away) {
                    off += (m - b - left * d).powi(2);
                    // Which of the two this spot shows.
                    if d.abs() > 0.5 * level {
                        let part = (m - b) / d;
                        if (part - 1.0).abs() < 0.3 { firsts += 1 } else if part.abs() < 0.3 { seconds += 1 } else { neither += 1 }
                    }
                }
                mixed.push(left);
                mix_off += off / all / points as f32;
                placed.push(firsts as f32 / (firsts + seconds).max(1) as f32);
                place_off += neither as f32 / (firsts + seconds + neither).max(1) as f32 / points as f32;
            }
            mixed.push(0.0);
            placed.push(0.0);
            // From one to the other, a little at a time, and never back.
            let steady = |left: &[f32]| left.windows(2).all(|pair| pair[1] < pair[0] + 0.06 && pair[0] - pair[1] < 0.5) && left.iter().filter(|v| (0.1..0.9).contains(*v)).count() >= 3;
            let left = if mix_off < 0.12 && steady(&mixed) { mixed } else if place_off < 0.3 && steady(&placed) { placed } else { continue };
            // A camera that moves through one place: the same amounts of light and dark, or the same picture moved over.
            if same_tones(one, two) || moved_over(one, two, a.small.rows) {
                continue;
            }
            let change = f64::from(Change::between(a, b).size());
            if best.as_ref().is_none_or(|best| change > best.change) {
                let half = left.iter().position(|v| *v < 0.5).unwrap_or(1).max(1);
                let part = (half - 1) as f32 + (left[half - 1] - 0.5) / (left[half - 1] - left[half]).max(1e-6);
                let first = frame - long;
                best = Some(Blend { moved: false, first, last: frame, middle: first + (part * long as f32 / (points + 1) as f32).round() as usize, change });
            }
        }
        let Some(mut found) = best else { return };
        // The same blend, seen again a frame later: keep where the two pictures differ most.
        match self.blends.last_mut() {
            Some(last) if found.middle.abs_diff(last.middle) <= 8 * self.step || found.first < last.middle => {
                if found.change > last.change {
                    found.moved = self.camera.one_picture(&self.recent, found.last - found.first);
                    *last = found;
                }
            }
            _ => {
                found.moved = self.camera.one_picture(&self.recent, found.last - found.first);
                self.blends.push(found);
            }
        }
    }

    // How suddenly the picture becomes another one at a frame (counted from 0): about 0 inside a shot, up to 1 at a cut.
    fn suddenness(&self, frame: usize) -> f64 {
        let Some(step) = frame.checked_sub(1).filter(|step| *step < self.changes.len()) else { return 0.0 };
        let change = &self.changes[step];
        let around = (step.saturating_sub(2)..(step + 3).min(self.changes.len())).filter(|n| *n != step).map(|n| self.changes[n].size_in(change)).fold(0f32, f32::max);
        f64::from((change.size() - around).max(0.0))
    }

    // The first frame of every new shot. 1.35: puts the usual threshold, 0.3, where it finds the most cuts and the
    // fewest false ones.
    fn cuts(&self, threshold: f64) -> Vec<usize> {
        // The first and last frame of each: one frame for a cut, more for a transition.
        let mut cuts: Vec<(usize, usize)> = (1..=self.changes.len()).filter(|frame| self.suddenness(*frame) * 1.35 >= threshold).map(|frame| (frame, frame)).collect();
        for (first, last, change) in &self.transitions {
            if change * 1.35 >= threshold * 2.0 && !cuts.iter().any(|(cut, _)| (*first..=*last + 1).contains(cut)) {
                cuts.push((*first, *last));
            }
        }
        cuts.sort_unstable();
        let middle = |(first, last): &(usize, usize)| (first + last) / 2;
        // The picture comes back after a flash.
        cuts.retain(|cut| !self.flashes.iter().any(|(first, after)| (*first..=*after).contains(&middle(cut))));
        cuts.retain(|cut| !self.camera.moves_through(cut.0, cut.1, middle(cut)) || (cut.0 == cut.1 && self.camera.jumps(cut.0)));
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for cut in cuts {
            match merged.last_mut() {
                Some(last) if cut.0 - middle(last) <= self.short && self.one_transition(last.1, cut.0) => last.1 = cut.1,
                Some(last) if last.0 < last.1 && self.one_fade(middle(last), cut) => *last = cut,
                Some(last) if cut.0 < cut.1 && self.one_fade(middle(&cut), *last) => {}
                _ => merged.push(cut),
            }
        }
        // A blend that touches one of these, or in the middle of the fast movement one of them is part of, is the same
        // change, seen again.
        let fast: Vec<(usize, usize)> = self.transitions.iter().map(|(first, last, _)| (*first, *last)).filter(|(first, last)| merged.iter().any(|cut| (*first..=*last + 1).contains(&middle(cut)))).collect();
        let one_shot = |blend: &Blend| {
            let (first, last, middle) = (blend.first, blend.last, blend.middle);
            (blend.moved && !self.camera.pushes(first, last, middle)) || self.camera.moves_through(first, last, middle) || self.camera.zooms(middle)
        };
        for blend in self.blends.iter().filter(|blend| blend.change * 1.35 >= threshold && !one_shot(blend)) {
            if !merged.iter().any(|cut| (blend.first <= cut.1 && cut.0 <= blend.last + 1) || self.one_fade(blend.middle, *cut)) && !fast.iter().any(|(first, last)| (*first..=*last).contains(&blend.middle)) {
                merged.push((blend.middle, blend.middle));
            }
        }
        merged.sort_unstable();
        merged.iter().map(middle).collect()
    }

    // Is a blend the slow part of a fade to or from an empty picture, whose dark end is this cut? Then less than a second is
    // between them, the light goes one way all that time, and at the cut it is nearly the empty picture's (at a cut to a plain card it is not).
    // It is compared over a few frames: a video can show each picture twice.
    fn one_fade(&self, blend: usize, (first, last): (usize, usize)) -> bool {
        let few = 2 * self.step + 1;
        let out = blend < first;
        let (mut around, end) = if out { (last..=last + self.step, first - 1) } else { (first.saturating_sub(1 + self.step)..=first - 1, last) };
        let Some(empty) = around.find(|frame| self.flat.get(*frame) == Some(&true)) else { return false };
        let away = |frame: usize| (self.light[frame] - self.light[empty]).abs();
        let mut between = if out { blend..first.saturating_sub(few) } else { last..blend.saturating_sub(few) };
        blend.abs_diff(end) <= 25 * self.step && away(end) < 0.5 * away(blend) && between.all(|frame| (away(frame) > away(frame + few)) == out && away(frame) != away(frame + few))
    }

    // Are two sudden frames the two ends of one transition? A whip starts and stops, a fade goes to black and comes out of
    // it: between them the picture changes nearly as much as at its ends, or is empty. A short shot between two cuts is
    // calmer than its cuts, or a card that stays.
    fn one_transition(&self, first: usize, last: usize) -> bool {
        let change = |frame: usize| self.changes[frame - 1].size();
        let ends = change(first).min(change(last));
        let changing = (first + 1..last).all(|frame| change(frame) > 0.4 * ends);
        (changing || self.flat[first..last].contains(&true)) && !self.held.contains(&(first, last))
    }
}

/// How different two pictures are.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Comparison {
    pub difference: f64,
    pub same: bool,
}

/// Compare two pictures: saves them side by side with a third panel showing the differences in red.
/// difference: 0 = identical, 1 = completely different.
pub fn compare(first: &str, second: &str, output: &str) -> Result<Comparison> {
    // Both at the first picture's size (so pictures of different sizes can be compared).
    let a = open_picture(first)?;
    let (width, height) = a.dimensions();
    let mut b = open_picture(second)?;
    if b.dimensions() != (width, height) {
        b = image::imageops::resize(&b, width, height, FilterType::Lanczos3);
    }

    // Root-mean-square difference of red, green and blue, from 0 to 1.
    // The differences panel is the first picture faded out, with changed pixels in red.
    let mut sum = 0.0;
    let mut diff = vec![0u8; width as usize * height as usize * 4];
    for (i, (p, q)) in a.as_raw().chunks_exact(4).zip(b.as_raw().chunks_exact(4)).enumerate() {
        let mut changed = false;
        for c in 0..3 {
            let d = f64::from(p[c]) - f64::from(q[c]);
            sum += d * d;
            if d.abs() > 8.0 {
                changed = true;
            }
        }
        let faded = (255.0 - (255.0 - (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 3.0) * 0.2) as u8;
        let color = if changed { [230, 30, 30, 255] } else { [faded, faded, faded, 255] };
        diff[i * 4..i * 4 + 4].copy_from_slice(&color);
    }
    let difference = round_to((sum / (f64::from(width) * f64::from(height) * 3.0)).sqrt() / 255.0, 4);

    // Panels are shown at most 480 pixels wide.
    let panel_width = js_round(f64::from(width) * (480.0 / f64::from(width)).min(1.0)) as u32;
    let diff = RgbaImage::from_raw(width, height, diff).context("Could not make the differences panel.")?;
    let panels = [tile_of(&a, panel_width, "first".into()), tile_of(&b, panel_width, "second".into()), tile_of(&diff, panel_width, "differences".into())];
    board(&panels, 3, output, None)?;
    Ok(Comparison { difference, same: difference < 0.01 })
}

// ---------- Colors ----------

/// A main color and how much of the picture it covers (0..1).
#[derive(Debug, Clone, PartialEq, Serialize)]
struct ColorShare {
    hex: String,
    share: f64,
}

// The main colors of a picture or video, biggest share first.
fn palette(input: &str, count: usize) -> Result<Vec<ColorShare>> {
    require_file(input)?;
    // The pixels to read: a small copy of the picture, or 6 frames from across a video.
    let mut pixels: Vec<Vec<u8>> = Vec::new();
    if is_picture(input) {
        let picture = open_picture(input)?;
        let (w, h) = (f64::from(picture.width()), f64::from(picture.height()));
        // At most 200 pixels a side (never bigger); see-through edges don't pick up the color of invisible pixels.
        let scale = (200.0 / w).min(200.0 / h).min(1.0);
        let size = (js_round(w * scale).max(1.0) as u32, js_round(h * scale).max(1.0) as u32);
        let small = if size == picture.dimensions() { picture } else { crate::areas::picture::scale_picture(&picture, size.0, size.1) };
        pixels.push(small.into_raw());
    } else {
        let details = require_video(input)?;
        let last = last_frame_time(input, &details);
        for frame in frames_at(input, &color_times(last), 160)? {
            pixels.extend(frame?.map(|f| f.pixels));
        }
    }
    main_colors(&pixels, count)
}

// The moments of a video its colors are read from.
fn color_times(last: f64) -> Vec<f64> {
    (0..6).map(|n| ((f64::from(n) + 0.5) * last / 6.0).min(last)).collect()
}

// The main colors of some small pictures (RGBA pixels), biggest share first.
fn main_colors(pixels: &[Vec<u8>], count: usize) -> Result<Vec<ColorShare>> {
    // See-through pixels have no color to count (a cutout's empty background is not "black").
    let points: Vec<[f64; 3]> =
        pixels.iter().flat_map(|b| b.chunks_exact(4).filter(|p| p[3] >= 128).map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])).collect();
    if points.is_empty() {
        bail!("There are no pixels to read the colors of (the picture is see-through).");
    }

    // k-means: start from colors far apart from each other, then move each to the average of its pixels.
    let distance = |a: &[f64; 3], b: &[f64; 3]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    let mut centres = vec![points[0]];
    while centres.len() < count {
        let mut far = points[0];
        let mut best = -1.0;
        for p in &points {
            let d = centres.iter().map(|c| distance(c, p)).fold(f64::INFINITY, f64::min);
            if d > best {
                best = d;
                far = *p;
            }
        }
        if best < 1.0 {
            break; // fewer different colors than asked for
        }
        centres.push(far);
    }
    let mut sizes = vec![0usize; centres.len()];
    for _ in 0..10 {
        let mut sums = vec![[0.0; 3]; centres.len()];
        sizes = vec![0; centres.len()];
        for p in &points {
            let mut nearest = 0;
            for c in 1..centres.len() {
                if distance(&centres[c], p) < distance(&centres[nearest], p) {
                    nearest = c;
                }
            }
            sizes[nearest] += 1;
            for k in 0..3 {
                sums[nearest][k] += p[k];
            }
        }
        for n in 0..centres.len() {
            if sizes[n] > 0 {
                centres[n] = sums[n].map(|s| s / sizes[n] as f64);
            }
        }
    }
    // Merge colors that look the same (soft edges make near-copies) into the bigger one.
    let mut merged: Vec<([f64; 3], usize)> = Vec::new();
    for (n, c) in centres.iter().enumerate() {
        if sizes[n] == 0 {
            continue;
        }
        match merged.iter_mut().find(|(color, _)| distance(color, c) < 20.0) {
            Some(same) => same.1 += sizes[n],
            None => merged.push((*c, sizes[n])),
        }
    }
    merged.sort_by_key(|m| std::cmp::Reverse(m.1));
    let hex = |c: &[f64; 3]| format!("#{:02X}{:02X}{:02X}", js_round(c[0]) as u8, js_round(c[1]) as u8, js_round(c[2]) as u8);
    Ok(merged.iter().map(|(color, pixels)| ColorShare { hex: hex(color), share: round_to(*pixels as f64 / points.len() as f64, 3) }).collect())
}

/// The main colors of a picture or video, biggest share first, as hex codes (and a swatch picture). Answers { colors, swatch? }.
/// Useful to match text, titles and brand colors to the footage.
pub fn colors(input: &str, count: usize, swatch: Option<&str>) -> Result<Answer> {
    if !(1..=32).contains(&count) {
        bail!("--count must be between 1 and 32.");
    }
    let palette = palette(input, count)?;
    if let Some(swatch) = swatch {
        let mut tiles = Vec::new();
        for c in &palette {
            let [r, g, b, _] = color_rgba(&c.hex)?;
            let pixels = [r, g, b, 255].repeat(160 * 120);
            tiles.push(Tile { pixels, width: 160, height: 120, label: format!("{}  {}%", c.hex, js_round(c.share * 100.0)) });
        }
        board(&tiles, tiles.len(), swatch, None)?;
    }
    let mut result = json!({ "colors": palette });
    if let Some(swatch) = swatch {
        result["swatch"] = json!(swatch);
    }
    answer(result)
}

// ---------- Model inputs ----------

// RGB pixels (what the models want) from RGBA pixels.
fn rgb_from(rgba: &[u8]) -> Vec<u8> {
    let mut rgb = vec![0; rgba.len() / 4 * 3];
    for (to, from) in rgb.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
        to.copy_from_slice(&from[..3]);
    }
    rgb
}

// RGB pixels at another size, every new pixel the average of the ones it covers (what the models were taught on).
fn resized(rgb: &[u8], width: u32, height: u32, to_width: u32, to_height: u32) -> Result<Vec<u8>> {
    use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer, images};
    let picture = images::ImageRef::new(width, height, rgb, PixelType::U8x3).context("Wrong pixel count for an AI model.")?;
    let mut smaller = images::Image::new(to_width, to_height, PixelType::U8x3);
    Resizer::new().resize(&picture, &mut smaller, &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear)))?;
    Ok(smaller.into_vec())
}

// RGB pixels as a model reads them: value / 255, then (value - mean) / std, as a red, a green and a blue plane.
fn planes(rgb: &[u8], mean: [f64; 3], std: [f64; 3]) -> Vec<f32> {
    const RESCALE: f64 = 0.003_921_568_627_450_98; // 1 / 255, as the models' preprocessor_config.json says
    let count = rgb.len() / 3;
    let mut out = vec![0f32; rgb.len()];
    for i in 0..count {
        for c in 0..3 {
            out[c * count + i] = ((f64::from(rgb[i * 3 + c]) * RESCALE - mean[c]) / std[c]) as f32;
        }
    }
    out
}

// The values of one output as numbers, with its shape.
fn output_numbers(outputs: &ort::session::SessionOutputs, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let value = outputs.get(name).with_context(|| format!("The model gave no \"{name}\"."))?;
    let (shape, data) = value.try_extract_tensor::<f32>()?;
    Ok((shape.iter().map(|&d| d as usize).collect(), data.to_vec()))
}

// ---------- Meaning (SigLIP 2) ----------
// Pictures and words become vectors (lists of 768 numbers); a picture and a description that mean
// the same thing point the same way. score = sigmoid(similarity * SCALE + BIAS), SigLIP 2's own trained values.
const SIGLIP_SCALE: f64 = 112.6689;
const SIGLIP_BIAS: f64 = -16.7717;
const LOOKED_AT_ONCE: usize = 4; // pictures in one run of the model: 16 are no faster and take 380 MB more

// Pictures that could not be read: (number in the list, why).
type Failed = Vec<(usize, String)>;

// SigLIP vectors of the pictures that can be read; the others get an empty vector and are listed with their error.
// With cache_file, vectors are saved (only when every picture was read) and reused when the same pictures are searched again.
fn picture_vectors(pictures: &[String], cache_file: Option<&str>) -> Result<(Vec<Vec<f32>>, Failed)> {
    let names: Vec<String> = pictures.iter().map(|p| base_name(p)).collect();
    if let Some(cache) = cache_file
        && let Some(saved) = fs::read(cache).ok().and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok()) // a broken cache is made again
        && saved["names"] == json!(names)
        && let (Some(size), Some(text)) = (saved["size"].as_u64().filter(|s| *s > 0), saved["vectors"].as_str())
        && let Ok(bytes) = BASE64_STANDARD.decode(text)
    {
        let all: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        if all.len() == names.len() * size as usize {
            return Ok((all.chunks(size as usize).map(<[f32]>::to_vec).collect(), Vec::new()));
        }
    }
    require_model("vision")?;
    let mut vectors: Vec<Vec<f32>> = vec![Vec::new(); pictures.len()];
    let mut failed = Vec::new();
    for (b, batch) in pictures.chunks(LOOKED_AT_ONCE).enumerate() {
        let mut data = Vec::new();
        let mut read = Vec::new(); // the numbers of the pictures in this batch that could be read
        for (k, picture) in batch.iter().enumerate() {
            let n = b * LOOKED_AT_ONCE + k;
            match open_picture(picture) {
                Ok(picture) => {
                    data.extend(vision_input(&picture)?);
                    read.push(n);
                }
                Err(error) => failed.push((n, error.to_string().lines().next().unwrap_or("").to_string())),
            }
        }
        if read.is_empty() {
            continue;
        }
        for (vector, n) in vision_run(data)?.into_iter().zip(read) {
            vectors[n] = vector;
        }
    }
    if let Some(cache) = cache_file
        && failed.is_empty()
        && let Some(first) = vectors.first()
    {
        let bytes: Vec<u8> = vectors.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        write_json_file(cache, &json!({ "names": names, "size": first.len(), "vectors": BASE64_STANDARD.encode(&bytes) }))?;
    }
    Ok((vectors, failed))
}

// SigLIP looks at 224x224 pictures, values -1..1.
fn vision_input(picture: &RgbaImage) -> Result<Vec<f32>> {
    Ok(planes(&resized(&rgb_from(picture.as_raw()), picture.width(), picture.height(), 224, 224)?, [0.5; 3], [0.5; 3]))
}

fn vision_run(inputs: Vec<f32>) -> Result<Vec<Vec<f32>>> {
    let model = onnx_model("vision", "onnx/vision_model.onnx")?;
    let mut session = lock(&model);
    let outputs = session.run(ort::inputs!["pixel_values" => Tensor::from_array(([inputs.len() / (3 * 224 * 224), 3, 224, 224], inputs))?])?;
    let (shape, pooled) = output_numbers(&outputs, "pooler_output")?;
    Ok(pooled.chunks(shape[1]).map(unit).collect())
}

// The SigLIP vectors of pictures in memory.
fn vision_vectors(pictures: &[&RgbaImage]) -> Result<Vec<Vec<f32>>> {
    let mut vectors = Vec::new();
    for batch in pictures.chunks(LOOKED_AT_ONCE) {
        vectors.extend(vision_run(batch.iter().map(|p| vision_input(p)).collect::<Result<Vec<_>>>()?.concat())?);
    }
    Ok(vectors)
}

/// The SigLIP vectors of descriptions. SigLIP 2 was trained on lowercase text padded (and cut) to 64 tokens.
pub fn words_vectors(texts: &[&str]) -> Result<Vec<Vec<f32>>> {
    const TOKENS: usize = 64;
    let file = require_model("vision")?.join("tokenizer.json");
    // Its list of 256,000 pieces of words takes as much memory as the model, so it goes before the model comes.
    let tokenizer = tokenizers::Tokenizer::from_file(&file).map_err(|e| anyhow!("Could not load {}: {e}", file.display()))?;
    let mut all = Vec::new();
    for text in texts {
        let encoding = tokenizer.encode(text.to_lowercase(), true).map_err(|e| anyhow!("Could not read the text: {e}"))?;
        let mut ids: Vec<i64> = encoding.get_ids().iter().map(|&id| i64::from(id)).collect();
        if ids.len() > TOKENS {
            ids.drain(TOKENS - 1..ids.len() - 1); // the last one marks the end
        }
        ids.resize(TOKENS, 0);
        all.push(ids);
    }
    drop(tokenizer);
    let model = onnx_model("vision", "onnx/text_model_quantized.onnx")?;
    let mut session = lock(&model);
    all.into_iter()
        .map(|ids| {
            let outputs = session.run(ort::inputs!["input_ids" => Tensor::from_array(([1, TOKENS], ids))?])?;
            Ok(unit(&output_numbers(&outputs, "pooler_output")?.1))
        })
        .collect()
}

/// How well a picture fits a description, 0..1.
pub fn match_score(picture: &[f32], words: &[f32]) -> f64 {
    let similarity: f64 = picture.iter().zip(words).map(|(p, w)| f64::from(*p) * f64::from(*w)).sum();
    1.0 / (1.0 + (-(similarity * SIGLIP_SCALE + SIGLIP_BIAS)).exp())
}

/// A search result: a file, and the time (pictures in a video) or range, with its score.
/// time: the best frame; start / end: the whole moment that matches (videos only).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Match {
    pub file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end: Option<f64>,
    pub score: f64,
}

/// Options for `find`. Defaults: top 5, every 1 second.
#[derive(Debug, Clone, Default)]
pub struct FindOptions {
    pub top: Option<usize>,
    pub every: Option<f64>,
    pub sheet: Option<String>,
}

// The first 16 hex digits of a text's SHA-256 (cache names).
fn short_hash(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))[..16].to_string()
}

// A path made absolute (Node's resolve).
fn resolve(path: &str) -> String {
    std::path::absolute(path).map(path_string).unwrap_or_else(|_| path.to_string())
}

// When a file was last changed, in milliseconds (Node's mtimeMs).
fn modified_ms(path: &str) -> f64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as f64 * 1000.0 + f64::from(d.subsec_nanos()) / 1e6)
        .unwrap_or(0.0)
}

// One picture on disk to search: a picture file, or one frame of a video.
struct Candidate {
    picture: String,
    file: String,
    time: Option<f64>,
    span: (f64, f64), // the stretch of the video it stands for
}

/// Search a video, a picture or a folder by meaning: "a dog on a beach", "close-up of hands typing" (vision model).
/// Videos are sampled every `every` seconds. Frames and their vectors are cached in .joedit-cache/ next to the input,
/// so the next search is fast. Answers { query, searched, matches, sheet? }.
pub fn find(input: &str, query: &str, options: &FindOptions) -> Result<Answer> {
    require_file(input)?;
    if query.trim().is_empty() {
        bail!("Describe what to find with --query, e.g. --query \"a red car\".");
    }
    let (top, every) = (options.top.unwrap_or(5), seconds_between(options.every.unwrap_or(1.0))?);
    let is_folder = Path::new(input).is_dir();
    let files: Vec<String> = if is_folder {
        let mut names: Vec<String> = fs::read_dir(input)?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| is_picture(n) || is_video(n)).collect();
        names.sort();
        names.iter().map(|n| file_in(input, n)).collect()
    } else {
        vec![input.to_string()]
    };
    if files.is_empty() {
        bail!("No pictures or videos in this folder.");
    }
    let cache_root = if is_folder { Path::new(input).to_path_buf() } else { Path::new(input).parent().unwrap_or(Path::new("")).to_path_buf() }.join(".joedit-cache").join("find");

    // A file that cannot be read (broken, half-copied) is skipped and listed; the rest are still searched.
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut skipped: Vec<Value> = Vec::new();
    for file in &files {
        if is_picture(file) {
            candidates.push(Candidate { picture: file.clone(), file: file.clone(), time: None, span: (0.0, 0.0) });
            continue;
        }
        match video_candidates(file, every, &cache_root) {
            Ok(found) => candidates.extend(found),
            Err(error) if is_folder => skipped.push(json!({ "file": file, "error": error.to_string().lines().next().unwrap_or("") })),
            Err(error) => return Err(error),
        }
    }

    fs::create_dir_all(&cache_root)?;
    // Which pictures, and as they are now: another picture may have taken a name. 3: how they are made small for the model.
    let state = |c: &Candidate| format!("{}|{}|{}", resolve(&c.picture), fs::metadata(&c.picture).map_or(0, |file| file.len()), modified_ms(&c.picture));
    let key = short_hash(&format!("3|{}", candidates.iter().map(state).collect::<Vec<_>>().join("|")));
    let pictures: Vec<String> = candidates.iter().map(|c| c.picture.clone()).collect();
    let (vectors, failed) = picture_vectors(&pictures, Some(&file_in(&cache_root, &format!("{key}.json"))))?;
    if !is_folder && let Some((_, error)) = failed.first() {
        bail!("{error}");
    }
    for (n, error) in &failed {
        skipped.push(json!({ "file": candidates[*n].file, "error": error }));
    }
    forget_model("vision", "vision");
    let words = words_vectors(&[query])?.remove(0);
    // A picture that could not be read scores -1, so it is never a match.
    let scores: Vec<f64> = vectors.iter().map(|v| if v.is_empty() { -1.0 } else { match_score(v, &words) }).collect();
    let searched = scores.iter().filter(|s| **s >= 0.0).count();
    if searched == 0 && !skipped.is_empty() {
        bail!("None of the files could be read: {}", json_text(&skipped));
    }

    // Best first. For a video, a match grows into a moment (start - end) over the neighbouring frames
    // that also match well, and frames inside a moment already found are skipped.
    // Matches far weaker than the best one (under a tenth of its score) are left out.
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut chosen: Vec<(usize, Option<(f64, f64)>)> = Vec::new();
    for n in order {
        if chosen.len() == top || scores[n] < best * 0.1 {
            break;
        }
        let candidate = &candidates[n];
        let Some(time) = candidate.time else {
            chosen.push((n, None));
            continue;
        };
        if chosen.iter().any(|(m, span)| candidates[*m].file == candidate.file && span.is_some_and(|(start, end)| time >= start && time <= end)) {
            continue;
        }
        let same_moment = |m: usize| candidates[m].file == candidate.file && scores[m] >= scores[n] * 0.5;
        let (mut first, mut last) = (n, n);
        while first > 0 && same_moment(first - 1) {
            first -= 1;
        }
        while last + 1 < candidates.len() && same_moment(last + 1) {
            last += 1;
        }
        chosen.push((n, Some((round(candidates[first].span.0), round(candidates[last].span.1)))));
    }
    let matches: Vec<Match> = chosen
        .iter()
        .map(|&(n, span)| Match {
            file: candidates[n].file.clone(),
            time: candidates[n].time,
            start: span.map(|s| s.0),
            end: span.map(|s| s.1),
            score: round_to(scores[n], 4),
        })
        .collect();

    // Optional picture of the matches, best first, labelled with the file, time and score.
    if let Some(sheet) = &options.sheet
        && !chosen.is_empty()
    {
        let mut tiles = Vec::new();
        for &(n, span) in &chosen {
            let moment = span.map(|(start, end)| format!(" {}-{}", format_time(start), format_time(end))).unwrap_or_default();
            let label = format!("{}{moment}  {}", base_name(&candidates[n].file), round_to(scores[n], 3));
            tiles.push(picture_tile(&candidates[n].picture, 320, label)?);
        }
        board(&tiles, chosen.len().min(5), sheet, Some(query))?;
    }
    let mut result = json!({ "query": query, "searched": searched, "matches": matches });
    if let Some(sheet) = &options.sheet {
        result["sheet"] = json!(sheet);
    }
    if searched == 1 {
        result["note"] = json!("Only one picture was searched: a score only means something compared with other pictures' scores for the same words.");
    }
    if !skipped.is_empty() {
        result["skipped"] = json!(skipped);
    }
    answer(result)
}

// The frames of a video to search: one small frame from the middle of every `every` seconds (the last stretch may be
// shorter), cached in .joedit-cache/find (made again when the video changes).
fn video_candidates(file: &str, every: f64, cache_root: &Path) -> Result<Vec<Candidate>> {
    let details = require_video(file)?;
    let length = shown_length(file, &details);
    let spans: Vec<(f64, f64)> = (0..((length / every - 0.01).ceil() as usize).max(1)).map(|n| (n as f64 * every, length.min((n + 1) as f64 * every))).collect();
    let times: Vec<f64> = spans.iter().map(|(start, end)| round_to((start + end) / 2.0, 3)).collect();
    let folder = cache_root.join(short_hash(&format!("4|{}|{}|{}|{every}", resolve(file), fs::metadata(file)?.len(), modified_ms(file))));
    let picture = |n: usize| file_in(&folder, &format!("{n:05}.jpg"));
    if !folder.join("done").exists() {
        fs::create_dir_all(&folder)?;
        for (n, frame) in frames_at(file, &times, frame_width(&details, 384))?.enumerate() {
            if let Some(frame) = frame? {
                save_picture(&picture_of(frame)?, &picture(n), 0)?;
            }
        }
        fs::write(folder.join("done"), "")?;
    }
    let found = (0..times.len()).filter(|n| Path::new(&picture(*n)).exists());
    Ok(found.map(|n| Candidate { picture: picture(n), file: file.to_string(), time: Some(round(times[n])), span: spans[n] }).collect())
}

// ---------- Things and faces ----------

/// A thing found in a picture: its label, how sure (0..1) and its box in pixels of the original picture or video
/// (x, y = top-left corner).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Thing {
    pub label: String,
    pub score: f64,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// The 80 kinds of things the objects model knows ("person", "car", "dog", "cup" ...).
pub fn object_labels() -> Result<Vec<String>> {
    let config = require_model("objects")?.join("config.json");
    let labels = load_model("objects:labels", || {
        let config = read_json(&path_string(&config))?;
        let names = config["id2label"].as_object().context("The objects model's config.json has no labels.")?;
        let mut labels: Vec<(u64, String)> = names.iter().map(|(id, name)| (id.parse().unwrap_or(0), name.as_str().unwrap_or("").to_string())).collect();
        labels.sort_by_key(|(id, _)| *id);
        Ok(labels.into_iter().map(|(_, name)| plain_label(&name)).collect::<Vec<String>>())
    })?;
    Ok(labels.as_ref().clone())
}

// RGB pixels as the 640x640 picture D-FINE looks at: made smaller smoothly until the short side is 640 (a video's frames
// come like that), then stretched, every new pixel from its four neighbours. Of the ways tried on 229 pictures judged by
// eye this one found the most real things with the fewest that are not there.
fn squared(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    const SIZE: usize = 640;
    let picture = image::RgbImage::from_raw(width, height, rgb.to_vec()).context("Wrong pixel count for the objects model.")?;
    let shrink = SIZE as f64 / f64::from(width.min(height));
    let side = |v: u32| (f64::from(v) * shrink).round() as u32;
    let small = if shrink < 1.0 { image::imageops::resize(&picture, side(width), side(height), FilterType::CatmullRom) } else { picture };
    let (w, h) = (small.width() as usize, small.height() as usize);
    let mut out = Vec::with_capacity(SIZE * SIZE * 3);
    for row in 0..SIZE {
        let y = row as f64 * h as f64 / SIZE as f64;
        let (top, down) = (y as usize, y.fract());
        for column in 0..SIZE {
            let x = column as f64 * w as f64 / SIZE as f64;
            let (left, across) = (x as usize, x.fract());
            for c in 0..3 {
                let at = |y: usize, x: usize| f64::from(small.as_raw()[(y.min(h - 1) * w + x.min(w - 1)) * 3 + c]);
                let mixed = |y: usize| at(y, left) * (1.0 - across) + at(y, left + 1) * across;
                out.push((mixed(top) * (1.0 - down) + mixed(top + 1) * down).round() as u8);
            }
        }
    }
    Ok(out)
}

const THING: f64 = 0.505; // how sure the objects model must be
const SAME: f64 = 0.65; // two boxes that overlap more are one thing

// Things in a picture (RGB pixels), at least `min` sure, with D-FINE. what: only these kinds.
fn detect_objects(rgb: &[u8], width: u32, height: u32, min: f64, what: Option<&[String]>) -> Result<Vec<Thing>> {
    let labels = object_labels()?;
    let model = onnx_model("objects", "onnx/model.onnx")?;
    // D-FINE looks at a 640x640 picture, values 0..1.
    let data = planes(&squared(rgb, width, height)?, [0.0; 3], [1.0; 3]);
    let mut session = lock(&model);
    let outputs = session.run(ort::inputs!["pixel_values" => Tensor::from_array(([1usize, 3, 640, 640], data))?])?;
    let (shape, logits) = output_numbers(&outputs, "logits")?;
    let (_, boxes) = output_numbers(&outputs, "pred_boxes")?;
    let (queries, classes) = (shape[1], shape[2]);
    let (w, h) = (f64::from(width), f64::from(height));
    let mut things = Vec::new();
    // Each query guesses one thing: its most likely kind (softmax) and a box (centre and size, 0..1).
    for q in 0..queries {
        let scores = &logits[q * classes..(q + 1) * classes];
        let mut best = 0;
        for (k, s) in scores.iter().enumerate() {
            if *s > scores[best] {
                best = k;
            }
        }
        if best == classes - 1 {
            continue; // Transformers.js takes the last kind as "background" and skips it
        }
        let top = f64::from(scores[best]);
        let score = 1.0 / scores.iter().map(|s| (f64::from(*s) - top).exp()).sum::<f64>();
        if score < min {
            continue;
        }
        let label = labels.get(best).cloned().unwrap_or_default();
        if what.is_some_and(|what| !what.iter().any(|w| plain_label(w) == label)) {
            continue;
        }
        let b = &boxes[q * 4..q * 4 + 4];
        let (cx, cy, bw, bh) = (f64::from(b[0]), f64::from(b[1]), f64::from(b[2]), f64::from(b[3]));
        let whole = |v: f64| f64::from(v as i32); // Transformers.js keeps whole pixels
        let (x0, y0) = (whole((cx - bw / 2.0) * w), whole((cy - bh / 2.0) * h));
        let (x1, y1) = (whole((cx + bw / 2.0) * w), whole((cy + bh / 2.0) * h));
        things.push(Thing { label, score: round_to(score, 3), x: round_to(x0, 1), y: round_to(y0, 1), width: round_to(x1 - x0, 1), height: round_to(y1 - y0, 1) });
    }
    // Several queries can guess the same thing, with nearly the same box: keep the surest.
    let doubled = |n: usize| (0..things.len()).any(|k| k != n && things[k].label == things[n].label && (things[k].score, n) > (things[n].score, k) && overlap(&things[k], &things[n]) > SAME);
    let single: Vec<Thing> = (0..things.len()).filter(|n| !doubled(*n)).map(|n| things[n].clone()).collect();
    Ok(single)
}

// How much two boxes overlap: 0 = not at all, 1 = the same box.
fn overlap(a: &Thing, b: &Thing) -> f64 {
    let w = ((a.x + a.width).min(b.x + b.width) - a.x.max(b.x)).max(0.0);
    let h = ((a.y + a.height).min(b.y + b.height) - a.y.max(b.y)).max(0.0);
    let shared = w * h;
    let union = a.width * a.height + b.width * b.height - shared;
    shared / if union == 0.0 { 1.0 } else { union }
}

// Where a video's faces were looked for up close. The next check looks up close again only at those that need it to be
// seen, and at what may be a face; everywhere only when the picture is another one (a new shot, or the camera moved on).
#[derive(Default)]
struct Closer {
    light: Vec<f32>, // the picture that was looked at up close everywhere, 48 x 27
    faces: Vec<Thing>,
}

impl Closer {
    // Is this picture (RGB pixels) another one than the one that was looked at everywhere? Then it is now.
    fn is_new(&mut self, rgb: &[u8], width: u32, height: u32) -> bool {
        let (w, h) = (width as usize, height as usize);
        let light: Vec<f32> = (0..48 * 27).map(|n| (((n / 48 * 2 + 1) * h / 54) * w + (n % 48 * 2 + 1) * w / 96) * 3).map(|at| luma(&rgb[at..at + 3]) as f32).collect();
        let new = self.light.is_empty() || alike(&self.light, &light) < 0.5;
        if new {
            self.light = light;
        }
        new
    }
}

// Faces in a picture (RGB pixels), with YuNet (OpenCV's face finder). min: how sure, 0..1.
// The model looks at 640x640 pixels: the whole picture made small first, then closer and closer, piece by piece, so small
// faces in a big picture are found too. Up close a blurred shop window can look like a face, so a face that is large enough
// to show in the smaller picture before must be seen there as well: how sure the model is of both sights counts.
// closer: for the frames of a video, one after the other.
fn detect_faces(rgb: &[u8], width: u32, height: u32, min: f64, closer: Option<&mut Closer>) -> Result<Vec<Thing>> {
    const SIZE: u32 = 640;
    const SHARED: u32 = 140; // how much of a piece its neighbour shows too: a face on the seam is whole in one of them
    let mut scale = f64::from(SIZE) / f64::from(width.max(height));
    let smallest = 8.0; // the model's finest grid: smaller than this it sees no face
    let both = min + 0.05; // how sure two sights of one face must be on average
    let faint = (2.0 * both - 1.0).max(0.1).min(min); // fainter than this, no other sight makes up for it
    let mut faces: Vec<Thing> = Vec::new();
    let mut first: Option<Vec<Thing>> = None; // the faces that the whole picture made small shows
    let mut before: Option<(f64, Vec<Thing>)> = None; // the smaller picture's scale, and all it shows
    let mut closer = closer;
    // The only places to look at up close (None: everywhere).
    let mut places = closer.as_mut().and_then(|closer| (!closer.is_new(rgb, width, height)).then(|| closer.faces.clone()));
    loop {
        let mut seen = Vec::new();
        let side = |v: u32| (f64::from(v) * scale).round().max(1.0) as u32;
        let (w, h) = (side(width), side(height));
        let small = resized(rgb, width, height, w, h)?;
        // Where the pieces start: spread evenly, the last one at the edge.
        let starts = |side: u32| -> Vec<u32> {
            let count = if side <= SIZE { 1 } else { (side - SHARED).div_ceil(SIZE - SHARED) };
            (0..count).map(|n| if count == 1 { 0 } else { n * (side - SIZE) / (count - 1) }).collect()
        };
        for top in starts(h) {
            for left in starts(w) {
                let shows = |place: &Thing| {
                    let (x, y) = ((place.x + place.width / 2.0) * scale - f64::from(left), (place.y + place.height / 2.0) * scale - f64::from(top));
                    (0.0..f64::from(SIZE)).contains(&x) && (0.0..f64::from(SIZE)).contains(&y)
                };
                if before.is_some() && places.as_ref().is_some_and(|places| !places.iter().any(shows)) {
                    continue;
                }
                for face in faces_in(&small, (w, h), left, top, faint)? {
                    // A face that a seam cuts through is found whole in the next piece (or in the smaller picture).
                    let edge = 4.0;
                    let cut = (left > 0 && face.x < edge)
                        || (top > 0 && face.y < edge)
                        || (left + SIZE < w && face.x + face.width > f64::from(SIZE) - edge)
                        || (top + SIZE < h && face.y + face.height > f64::from(SIZE) - edge);
                    if !cut {
                        seen.push(scale_thing(&Thing { x: face.x + f64::from(left), y: face.y + f64::from(top), ..face }, 1.0 / scale));
                    }
                }
            }
        }
        let sure = |face: &&Thing| match &before {
            Some((scale, others)) if face.width.max(face.height) * scale >= smallest => {
                let other = others.iter().filter(|other| overlap(other, face) >= 0.3).map(|other| other.score).fold(0.0, f64::max);
                (face.score + other) / 2.0 >= both
            }
            _ => true,
        };
        faces.extend(seen.iter().filter(|face| face.score >= min).filter(sure).cloned());
        if scale > 0.6 {
            break;
        }
        if before.is_none() && let Some(places) = &mut places {
            places.extend(seen.iter().filter(|face| face.score < min).cloned());
        }
        first.get_or_insert_with(|| faces.clone());
        if places.as_ref().is_some_and(Vec::is_empty) {
            break;
        }
        before = Some((scale, seen));
        scale = (scale * 2.0).min(1.0);
    }
    // Many cells see the same face, and each size again: keep the surest box and drop the ones on it.
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Thing> = Vec::new();
    for face in faces {
        if kept.iter().all(|k| overlap(k, &face) < 0.3 && covered(k, &face) < 0.6) {
            kept.push(face);
        }
    }
    if let Some(closer) = closer {
        let first = first.unwrap_or_default();
        closer.faces = kept.iter().filter(|face| first.iter().all(|other| overlap(other, face) < 0.3)).cloned().collect();
    }
    Ok(kept)
}

// How much of the smaller of two boxes the other covers, 0..1.
fn covered(a: &Thing, b: &Thing) -> f64 {
    let w = ((a.x + a.width).min(b.x + b.width) - a.x.max(b.x)).max(0.0);
    let h = ((a.y + a.height).min(b.y + b.height) - a.y.max(b.y)).max(0.0);
    w * h / (a.width * a.height).min(b.width * b.height).max(1e-9)
}

// The faces in one 640x640 piece of a picture (RGB pixels), with boxes in the piece's pixels.
fn faces_in(rgb: &[u8], (width, height): (u32, u32), left: u32, top: u32, min: f64) -> Result<Vec<Thing>> {
    const SIZE: usize = 640;
    let model = onnx_model("faces", "face_detection_yunet_2023mar.onnx")?;
    // It wants B, G, R planes, 0..255, and black where the picture ends.
    let mut data = vec![0f32; 3 * SIZE * SIZE];
    let (left, top, w, h) = (left as usize, top as usize, width as usize, height as usize);
    for y in 0..SIZE.min(h - top) {
        for x in 0..SIZE.min(w - left) {
            let from = ((top + y) * w + left + x) * 3;
            for c in 0..3 {
                data[((2 - c) * SIZE + y) * SIZE + x] = f32::from(rgb[from + c]);
            }
        }
    }
    let mut session = lock(&model);
    let outputs = session.run(ort::inputs!["input" => Tensor::from_array(([1usize, 3, SIZE, SIZE], data))?])?;
    // Every cell of three grids (8, 16 and 32 pixels apart) guesses one face: how sure, and its box.
    let mut faces: Vec<Thing> = Vec::new();
    for step in [8usize, 16, 32] {
        let columns = SIZE / step;
        let sure = output_numbers(&outputs, &format!("cls_{step}"))?.1;
        let there = output_numbers(&outputs, &format!("obj_{step}"))?.1;
        let boxes = output_numbers(&outputs, &format!("bbox_{step}"))?.1;
        for cell in 0..sure.len() {
            let score = (f64::from(sure[cell]).clamp(0.0, 1.0) * f64::from(there[cell]).clamp(0.0, 1.0)).sqrt();
            if score < min {
                continue;
            }
            let step = step as f64;
            let cx = ((cell % columns) as f64 + f64::from(boxes[cell * 4])) * step;
            let cy = ((cell / columns) as f64 + f64::from(boxes[cell * 4 + 1])) * step;
            let (bw, bh) = (f64::from(boxes[cell * 4 + 2]).exp() * step, f64::from(boxes[cell * 4 + 3]).exp() * step);
            faces.push(Thing { label: "face".into(), score: round_to(score, 3), x: cx - bw / 2.0, y: cy - bh / 2.0, width: bw, height: bh });
        }
    }
    Ok(faces)
}

// Things or faces in RGB pixels. what: "face", or kinds of things (empty = all).
// closer: for the frames of a video, one after the other.
fn detect(rgb: &[u8], width: u32, height: u32, what: &[String], min: Option<f64>, closer: Option<&mut Closer>) -> Result<Vec<Thing>> {
    if what.iter().any(|w| w == "face") {
        return detect_faces(rgb, width, height, min.unwrap_or(0.6), closer);
    }
    detect_objects(rgb, width, height, min.unwrap_or(THING), (!what.is_empty()).then_some(what))
}

// The model's old-style COCO names ("diningtable", "tvmonitor") as people write them ("dining table", "tv").
// The old names still work in --what.
fn plain_label(name: &str) -> String {
    const NAMES: &[(&str, &str)] =
        &[("diningtable", "dining table"), ("pottedplant", "potted plant"), ("tvmonitor", "tv"), ("motorbike", "motorcycle"), ("aeroplane", "airplane"), ("sofa", "couch")];
    NAMES.iter().find(|(old, _)| *old == name).map_or(name, |(_, new)| new).to_string()
}

// Check that every name in --what is something the models know.
fn check_what(what: &[String]) -> Result<()> {
    if what.iter().any(|w| w == "face") {
        if what.len() > 1 {
            bail!("Look for faces on their own: --what face");
        }
        return Ok(());
    }
    let known = object_labels()?;
    for name in what {
        if !known.contains(&plain_label(name)) {
            bail!("\"{name}\" is not something the objects model knows. It knows: face, {}", known.join(", "));
        }
    }
    Ok(())
}

// Draw labelled boxes on a canvas `canvas_width` wide. scale: canvas pixels per original pixel. show_score: add "87%".
fn draw_things(canvas: &Canvas, (canvas_width, canvas_height): (f64, f64), things: &[Thing], scale: f64, show_score: bool) -> Result<()> {
    const COLORS: [&str; 5] = ["#FFD400", "#00E5FF", "#FF4FD8", "#7CFF4F", "#FF8A00"];
    let mut kinds: Vec<&str> = Vec::new();
    for thing in things {
        if !kinds.contains(&thing.label.as_str()) {
            kinds.push(&thing.label);
        }
    }
    let color_of = |thing: &Thing| COLORS[kinds.iter().position(|k| *k == thing.label).unwrap_or(0) % COLORS.len()];
    for thing in things {
        let mut paint = Paint::default();
        paint.set_anti_alias(true).set_style(PaintStyle::Stroke).set_stroke_width((canvas_width / 300.0).max(2.0) as f32).set_color(parse_color(color_of(thing))?);
        canvas.draw_rect(Rect::from_xywh((thing.x * scale) as f32, (thing.y * scale) as f32, (thing.width * scale) as f32, (thing.height * scale) as f32), &paint);
    }
    // Labels go on top of all the boxes. One that would cover another label moves down until it is clear,
    // so busy scenes stay readable.
    let mut placed: Vec<(f64, f64, f64, f64)> = Vec::new();
    for thing in things {
        let color = color_of(thing);
        let size = js_round(canvas_width / 45.0).max(11.0);
        let label = if show_score { format!("{} {}%", thing.label, js_round(thing.score * 100.0)) } else { thing.label.clone() };
        let style = TextStyle {
            size: Some(size),
            weight: Some(Weight::Number(700.0)),
            color: Some("#000".into()),
            box_color: Some(color.into()),
            padding: Some(3.0),
            ..Default::default()
        };
        let block = measure_text(&label, &style);
        let x = thing.x * scale;
        let mut y = (thing.y * scale - size - 6.0).max(0.0);
        let covers = |y: f64, placed: &[(f64, f64, f64, f64)]| {
            placed.iter().any(|&(px, py, pw, ph)| x < px + pw && px < x + block.width && y < py + ph && py < y + block.height)
        };
        for _ in 0..16 {
            if !covers(y, &placed) {
                break;
            }
            y += block.height + 2.0;
        }
        // Always inside the picture (a label pushed past the bottom or right edge comes back in).
        let x = x.min(canvas_width - block.width).max(0.0);
        let y = y.min(canvas_height - block.height).max(0.0);
        placed.push((x, y, block.width, block.height));
        draw_text(canvas, &label, x, y, &style)?;
    }
    Ok(())
}

// The frames on screen every `every` seconds, as wide as the objects and faces models can use (their short side 640),
// each with how many video pixels one frame pixel is. Decoded ahead on another thread while the models look.
fn sample_frames(input: &str, every: f64) -> Result<impl Iterator<Item = Result<(Frame, f64)>>> {
    let details = require_video(input)?;
    Ok(check_frames(input, &details, every, model_width(&details))?.map(move |frame| {
        let frame = frame?;
        let scale = f64::from(details.width) / f64::from(frame.width);
        Ok((frame, scale))
    }))
}

// How wide the objects and faces models want a video's frames.
fn model_width(details: &video::VideoInfo) -> u32 {
    let shrink = (640.0 / f64::from(details.width.min(details.height).max(1))).min(1.0);
    frame_width(details, (f64::from(details.width) * shrink).round() as u32)
}

// The moments a video is checked at: every `every` seconds, from its first frame to its last.
fn check_times(input: &str, details: &video::VideoInfo, every: f64) -> Result<Vec<f64>> {
    let last = last_frame_time(input, details);
    Ok((0..=(last / seconds_between(every)? + 0.01) as usize).map(|n| round_to(n as f64 * every, 3)).collect())
}

/// The seconds between two checks, when they can be that.
pub fn seconds_between(every: f64) -> Result<f64> {
    if !every.is_finite() || every < 0.001 {
        bail!("--every is seconds between checks: a number of 0.001 or more, not {every}.");
    }
    Ok(every)
}

// The frame on screen at each of those moments.
fn check_frames(input: &str, details: &video::VideoInfo, every: f64, width: u32) -> Result<impl Iterator<Item = Result<Frame>> + use<>> {
    Ok(frames_at(input, &check_times(input, details, every)?, width)?.filter_map(Result::transpose))
}

// The same box measured in the original video's pixels.
fn scale_thing(thing: &Thing, scale: f64) -> Thing {
    Thing {
        x: round_to(thing.x * scale, 1),
        y: round_to(thing.y * scale, 1),
        width: round_to(thing.width * scale, 1),
        height: round_to(thing.height * scale, 1),
        ..thing.clone()
    }
}

// A drawing of things on RGBA pixels, as a picture.
fn drawn_picture(pixels: &[u8], width: u32, height: u32, things: &[Thing], scale: f64, show_score: bool) -> Result<RgbaImage> {
    let mut surface = surface_from_pixels(pixels, width, height)?;
    draw_things(surface.canvas(), (f64::from(width), f64::from(height)), things, scale, show_score)?;
    RgbaImage::from_raw(width, height, surface_pixels(&mut surface)).context("Could not read the drawing.")
}

/// Options for `objects` and `faces`. what: only these labels. min: how sure (0..1). draw: save boxes on a picture.
#[derive(Debug, Clone, Default)]
pub struct ObjectsOptions {
    pub what: Option<Vec<String>>,
    pub min: Option<f64>,
    pub every: Option<f64>,
    pub draw: Option<String>,
}

/// Find things (or faces) in a picture or a video.
/// Picture: every thing with its box. Answers { count, things, draw? }.
/// Video: when each kind is seen (moments), how many at most, checked every `every` seconds. Answers { every, checked, seen, draw? }.
/// draw: a picture with the boxes drawn on (for a video, a sheet of up to 12 frames where something was found).
pub fn objects(input: &str, options: &ObjectsOptions) -> Result<Answer> {
    require_file(input)?;
    let what = options.what.clone().unwrap_or_default();
    check_what(&what)?;
    if is_picture(input) {
        let picture = open_picture(input)?;
        let (width, height) = picture.dimensions();
        let things = detect(&rgb_from(picture.as_raw()), width, height, &what, options.min, None)?;
        let mut result = json!({ "count": things.len(), "things": things });
        if let Some(draw) = &options.draw {
            save_picture(&drawn_picture(picture.as_raw(), width, height, &things, 1.0, true)?, draw, 0)?;
            result["draw"] = json!(draw);
        }
        return answer(result);
    }
    let every = options.every.unwrap_or(1.0);
    let mut frames: Vec<Seen> = Vec::new();
    let mut closer = Closer::default();
    let mut drawn: Vec<Tile> = Vec::new(); // frames with their boxes drawn on (only with draw)
    for frame in sample_frames(input, every)? {
        let (frame, scale) = frame?;
        let found = detect(&rgb_from(&frame.pixels), frame.width, frame.height, &what, options.min, Some(&mut closer))?;
        if options.draw.is_some() && !found.is_empty() {
            let picture = drawn_picture(&frame.pixels, frame.width, frame.height, &found, 1.0, true)?;
            drawn.push(tile_of(&picture, 320, format!("{}  {} found", format_time(frame.time), found.len())));
        }
        frames.push(Seen { time: frame.time, things: found.iter().map(|t| scale_thing(t, scale)).collect() });
    }
    let seen = seen_moments(&frames, every, shown_length(input, &require_video(input)?), 1);
    if let Some(draw) = &options.draw
        && !drawn.is_empty()
    {
        // Up to 12 of the frames where something was found, spread over the video.
        let tiles: Vec<Tile> = if drawn.len() <= 12 {
            drawn
        } else {
            (0..12).map(|k| drawn[js_round(k as f64 * (drawn.len() - 1) as f64 / 11.0) as usize].clone()).collect()
        };
        let title = if what.is_empty() { "everything found".to_string() } else { what.join(", ") };
        board(&tiles, tiles.len().min(4), draw, Some(&title))?;
    }
    let mut result = json!({ "every": every, "checked": frames.len(), "seen": seen });
    if let Some(draw) = &options.draw {
        result["draw"] = json!(draw);
    }
    answer(result)
}

// When each kind of thing is seen: its moments, and how many at once at most. A moment lasts to the next check, or to the
// video's end (`length`). least: in how many checks a moment must be seen to count.
fn seen_moments(frames: &[Seen], every: f64, length: f64, least: usize) -> Vec<Value> {
    let mut labels: Vec<&str> = frames.iter().flat_map(|f| f.things.iter().map(|t| t.label.as_str())).collect();
    labels.sort_unstable();
    labels.dedup();
    let mut seen = Vec::new();
    for label in labels {
        let mut moments: Vec<(f64, f64, usize)> = Vec::new(); // start, end, checks
        let mut most = 0;
        for frame in frames {
            let count = frame.things.iter().filter(|t| t.label == label).count();
            most = most.max(count);
            if count == 0 {
                continue;
            }
            match moments.last_mut() {
                Some((_, end, checks)) if frame.time - *end <= every * 1.5 => (*end, *checks) = (round(frame.time + every), *checks + 1),
                _ => moments.push((frame.time, round(frame.time + every), 1)),
            }
        }
        let moments: Vec<[f64; 2]> = moments.into_iter().filter(|m| m.2 >= least).map(|(start, end, _)| [start, end.min(round(length)).max(start)]).collect();
        seen.push(json!({ "label": label, "most": most, "moments": moments }));
    }
    seen
}

/// Where a tracked thing is at a moment (pixels).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrackPoint {
    pub time: f64,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Options for `track`. Defaults: every 0.2 s.
#[derive(Debug, Clone, Default)]
pub struct TrackOptions {
    pub every: Option<f64>,
    pub min: Option<f64>,
    pub draw: Option<String>,
}

// A track point as a thing (to measure overlaps and draw it).
fn point_thing(point: &TrackPoint, label: &str) -> Thing {
    Thing { label: label.to_string(), score: 1.0, x: point.x, y: point.y, width: point.width, height: point.height }
}

// JSON indented by 1 space (JSON.stringify(value, null, 1)), whole numbers without ".0".
fn json_indent1(value: &impl Serialize) -> String {
    let value: Value = serde_json::from_str(&json_text(value)).unwrap_or(Value::Null);
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, serde_json::ser::PrettyFormatter::with_indent(b" "));
    let _ = value.serialize(&mut serializer);
    String::from_utf8(out).unwrap_or_default()
}

// One thing's way through a video, while it is being followed.
struct Trail {
    points: Vec<TrackPoint>,
    sure: usize,      // how many of its points there are up to the last one the model was sure of
    colors: Vec<f32>, // what it looks like: how much of each of 64 colors
}

impl Trail {
    // Where it should be at a time, if it goes on as it did.
    fn expected(&self, time: f64) -> TrackPoint {
        let last = self.points[self.points.len() - 1];
        let Some(before) = self.points.len().checked_sub(2).map(|n| self.points[n]) else { return last };
        let ahead = ((time - last.time) / (last.time - before.time).max(1e-6)).min(2.0);
        TrackPoint { x: last.x + (last.x - before.x) * ahead, y: last.y + (last.y - before.y) * ahead, ..last }
    }

    // How much it looks like something with these colors (0..1).
    fn alike(&self, colors: &[f32]) -> f64 {
        self.colors.iter().zip(colors).map(|(a, b)| f64::from(a.min(*b))).sum()
    }

    // How likely it is that this path goes on with a thing (None: it cannot). sure: the model is sure of the thing;
    // one it is not sure of must be where this one is.
    fn fits(&self, thing: &Thing, colors: &[f32], time: f64, sure: bool) -> Option<f64> {
        let last = self.points[self.points.len() - 1];
        let alike = self.alike(colors);
        [last, self.expected(time)]
            .iter()
            .filter_map(|place| {
                let shared = overlap(&point_thing(place, ""), thing);
                let size = place.width.hypot(place.height);
                let away = ((place.x + place.width / 2.0) - (thing.x + thing.width / 2.0)).hypot((place.y + place.height / 2.0) - (thing.y + thing.height / 2.0)) / size;
                let grown = (thing.width.hypot(thing.height) / size).ln().abs();
                // Not where it was: then it must look the same and not be far.
                let goes_on = if sure { shared > 0.1 || (alike > 0.5 && away < 1.6 && grown < 0.5) } else { shared > 0.3 && grown < 0.3 };
                goes_on.then_some(shared + 0.5 * alike - 0.2 * away + if sure { 1.0 } else { 0.0 })
            })
            .reduce(f64::max)
    }
}

// How much of each of 64 colors is in the middle of a thing's box (in the frame's own pixels).
fn colors_in(frame: &Frame, thing: &Thing) -> Vec<f32> {
    const SPOTS: usize = 16;
    let mut colors = vec![0f32; 64];
    for n in 0..SPOTS * SPOTS {
        let part = |n: usize| 0.2 + 0.6 * (n as f64 + 0.5) / SPOTS as f64;
        let x = ((thing.x + thing.width * part(n % SPOTS)).max(0.0) as u32).min(frame.width - 1);
        let y = ((thing.y + thing.height * part(n / SPOTS)).max(0.0) as u32).min(frame.height - 1);
        let p = &frame.pixels[((y * frame.width + x) * 4) as usize..];
        colors[usize::from(p[0] >> 6) * 16 + usize::from(p[1] >> 6) * 4 + usize::from(p[2] >> 6)] += 1.0 / (SPOTS * SPOTS) as f32;
    }
    colors
}

// One number of a path (its left side, its width ...) made steady. An average over 5 checks takes out the trembling but
// cuts corners, so where the path really turns a curve through the same 5 checks is used.
fn steadied(values: &[f64], sizes: &[f64], n: usize) -> f64 {
    let near = &values[n.saturating_sub(2)..(n + 3).min(values.len())];
    if near.len() < 5 {
        // Its ends: a straight line through what there is.
        let count = near.len() as f64;
        let (middle, mean) = ((count - 1.0) / 2.0, near.iter().sum::<f64>() / count);
        let spread: f64 = (0..near.len()).map(|k| (k as f64 - middle).powi(2)).sum();
        let slope = near.iter().enumerate().map(|(k, v)| (k as f64 - middle) * (v - mean)).sum::<f64>() / spread.max(1e-9);
        return mean + slope * ((n - n.saturating_sub(2)) as f64 - middle);
    }
    let average = near.iter().sum::<f64>() / 5.0;
    let curve = (-3.0 * near[0] + 12.0 * near[1] + 17.0 * near[2] + 12.0 * near[3] - 3.0 * near[4]) / 35.0;
    let turns = ((curve - average).abs() / (0.03 * sizes[n].max(1.0))).min(1.0);
    average + (curve - average) * turns
}

/// Follow one thing (the main person, the dog, a face) through a video and save where it is every `every` seconds.
/// The box path is joined across short gaps and smoothed, so it can steer crops, follow-text and blur.
/// The main thing is the one seen the longest (then the biggest). Saved as JSON: { label, width, height, every, points }.
/// Answers { label, points, start, end, coverage, others }.
pub fn track(input: &str, output: &str, what: &str, options: &TrackOptions) -> Result<Answer> {
    let every = options.every.unwrap_or(0.2);
    let details = require_video(input)?;
    let (width, height, duration) = (details.width, details.height, details.duration);
    let kinds = vec![what.to_string()];
    check_what(&kinds)?;
    // 1. Things in every checked frame, joined into paths: each box goes on with the path it fits best. A thing the
    //    model is less sure of (half hidden, blurred by its own speed) can go on with a path, but not start one.
    let sure = options.min.unwrap_or(if what == "face" { 0.6 } else { THING });
    let mut paths: Vec<Trail> = Vec::new();
    let mut closer = Closer::default();
    for frame in sample_frames(input, every)? {
        let (frame, scale) = frame?;
        let found: Vec<(Thing, Vec<f32>)> =
            detect(&rgb_from(&frame.pixels), frame.width, frame.height, &kinds, Some(sure * 0.5), Some(&mut closer))?.iter().map(|t| (scale_thing(t, scale), colors_in(&frame, t))).collect();
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for (p, path) in paths.iter().enumerate().filter(|(_, path)| frame.time - path.points[path.points.len() - 1].time <= 1.5) {
            pairs.extend(found.iter().enumerate().filter_map(|(t, (thing, colors))| {
                Some((path.fits(thing, colors, frame.time, thing.score >= sure)?, p, t))
            }));
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut goes_on: HashMap<usize, usize> = HashMap::new(); // thing → path
        let mut used = HashSet::new();
        for (_, p, t) in pairs {
            if !goes_on.contains_key(&t) && used.insert(p) {
                goes_on.insert(t, p);
            }
        }
        for (t, (thing, colors)) in found.into_iter().enumerate() {
            let point = TrackPoint { time: frame.time, x: thing.x, y: thing.y, width: thing.width, height: thing.height };
            match goes_on.get(&t) {
                Some(p) => {
                    paths[*p].points.push(point);
                    if thing.score >= sure {
                        paths[*p].sure = paths[*p].points.len();
                        paths[*p].colors.iter_mut().zip(colors).for_each(|(old, new)| *old += 0.2 * (new - *old));
                    }
                }
                None if thing.score >= sure => paths.push(Trail { points: vec![point], sure: 1, colors }),
                None => {}
            }
        }
    }
    if paths.is_empty() {
        bail!("No {what} was found in this video. Try --min 0.3, or look first: {CLI} look objects {}", serde_json::to_string(input)?);
    }
    let size = |p: &Trail| p.points.iter().map(|q| q.width * q.height).sum::<f64>() / p.points.len() as f64;
    paths.sort_by(|a, b| b.points.len().cmp(&a.points.len()).then(size(b).total_cmp(&size(a))));
    // It may have been hidden for a moment: a path that starts soon after it ends (or ends before it starts), looks the
    // same and is about as big is the same thing. What a path ends with that the model was not sure of does not count:
    // it may be what the thing went behind. When it comes out, one check can see it twice, once with what hid it: then
    // one path ends with a box around the box the other starts with.
    let mut main = paths.remove(0);
    while let Some(n) = paths.iter().position(|path| {
        let (a, b) = if path.points[0].time > main.points[0].time { (&main, path) } else { (path, &main) };
        let (last, next) = (a.points[a.sure - 1], b.points[0]);
        let away = (next.x + next.width / 2.0 - last.x - last.width / 2.0).hypot(next.y + next.height / 2.0 - last.y - last.height / 2.0);
        let gap = next.time - last.time;
        let twice = gap == 0.0 && a.points[0].time < next.time && covered(&point_thing(&last, ""), &point_thing(&next, "")) > 0.8;
        (twice || (gap > 0.0 && gap <= 3.0)) && a.alike(&b.colors) > 0.6 && (size(b) / size(a)).ln().abs() < 0.7 && away < 1.5 * last.width.hypot(last.height)
    }) {
        let mut next = paths.remove(n);
        if next.points[0].time < main.points[0].time {
            std::mem::swap(&mut main, &mut next);
        }
        main.points.truncate(main.sure);
        main.points.retain(|p| p.time < next.points[0].time);
        main.sure = main.points.len() + next.sure;
        main.points.extend(next.points);
    }
    let main = &main.points;
    let others = paths.len();

    // 2. A point at every check from the first sighting to the last (gaps filled in a straight line), then steadied.
    let mut filled: Vec<TrackPoint> = Vec::new();
    for (n, a) in main.iter().enumerate() {
        filled.push(*a);
        let Some(b) = main.get(n + 1) else { break };
        let steps = js_round((b.time - a.time) / every) as i64;
        for k in 1..steps {
            let f = k as f64 / steps as f64;
            let mix = |p: f64, q: f64| p + (q - p) * f;
            filled.push(TrackPoint { time: round_to(a.time + k as f64 * every, 3), x: mix(a.x, b.x), y: mix(a.y, b.y), width: mix(a.width, b.width), height: mix(a.height, b.height) });
        }
    }
    let sizes: Vec<f64> = filled.iter().map(|p| p.width.min(p.height)).collect();
    let steady = |key: fn(&TrackPoint) -> f64| {
        let values: Vec<f64> = filled.iter().map(key).collect();
        (0..values.len()).map(|n| round_to(steadied(&values, &sizes, n), 1)).collect::<Vec<f64>>()
    };
    let (x, y, wide, tall) = (steady(|p| p.x), steady(|p| p.y), steady(|p| p.width), steady(|p| p.height));
    let points: Vec<TrackPoint> = filled.iter().enumerate().map(|(n, p)| TrackPoint { time: p.time, x: x[n], y: y[n], width: wide[n].max(1.0), height: tall[n].max(1.0) }).collect();
    fs::write(output, json_indent1(&json!({ "label": what, "width": width, "height": height, "every": every, "points": points })))?;

    // 3. Optional sheet: 8 frames along the track with its box drawn on.
    if let Some(draw) = &options.draw {
        let count = points.len().min(8);
        let chosen: Vec<TrackPoint> = (0..count).map(|k| points[js_round(k as f64 * (points.len() - 1) as f64 / (count.max(2) - 1) as f64) as usize]).collect();
        let tiles = frame_tiles(input, &chosen.iter().map(|p| p.time).collect::<Vec<_>>(), 320)?;
        let mut drawn = Vec::new();
        for (tile, point) in tiles.into_iter().zip(&chosen) {
            let picture = drawn_picture(&tile.pixels, tile.width, tile.height, &[point_thing(point, what)], f64::from(tile.width) / f64::from(width), true)?;
            drawn.push(Tile { pixels: picture.into_raw(), ..tile });
        }
        board(&drawn, 4, draw, Some(&format!("track: {what}")))?;
    }
    let start = points[0].time;
    let end = points[points.len() - 1].time;
    answer(json!({
        "label": what,
        "points": points.len(),
        "start": start,
        "end": end,
        "coverage": round((end - start + every) / duration.max(every)),
        "others": others,
    }))
}

/// The things seen at one moment.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Seen {
    pub time: f64,
    pub things: Vec<Thing>,
}

/// The things (of these labels; "face" uses the faces model) seen every `every` seconds, with boxes in the video's own pixels.
pub fn things_over_time(input: &str, what: &[String], every: f64, min: Option<f64>) -> Result<Vec<Seen>> {
    check_what(what)?;
    let mut checks = Vec::new();
    let mut closer = Closer::default();
    for frame in sample_frames(input, every)? {
        let (frame, scale) = frame?;
        let found = detect(&rgb_from(&frame.pixels), frame.width, frame.height, what, min, Some(&mut closer))?;
        checks.push(Seen { time: frame.time, things: found.iter().map(|t| scale_thing(t, scale)).collect() });
    }
    Ok(checks)
}

const FACE: f64 = 0.7; // how sure the faces model must be

/// Find faces (objects with what = ["face"]).
/// min defaults to 0.7 (lower finds more faces, and more hands and patterns that only look like faces).
pub fn faces(input: &str, options: &ObjectsOptions) -> Result<Answer> {
    objects(input, &ObjectsOptions { what: Some(vec!["face".to_string()]), min: options.min.or(Some(FACE)), ..options.clone() })
}

// ---------- Read text (OCR, PP-OCRv6) ----------

/// Why text is not read here, and the command that changes it (None: it is read). Every answer that leaves reading out
/// says this. An install from before 4.1 has another reading model, which is not used any more.
pub fn reading_left_out() -> Option<String> {
    if is_model_installed("read") {
        return None;
    }
    let old = MODELS.join("onnx-community").join("Florence-2-base-ft");
    let old = if old.exists() { format!(". The old reading model is not used any more: you can delete {}", path_string(&old)) } else { String::new() };
    Some(format!("The words in the picture were not read. To read them: {CLI} install read{old}"))
}

fn can_read() -> Result<()> {
    match reading_left_out() {
        Some(why) => bail!("{why}"),
        None => Ok(()),
    }
}

// Which AI models were not there, how to add each, and what to know about the reading model.
fn not_used(missing: &[&str]) -> String {
    let installs: Vec<String> = missing.iter().map(|model| format!("{CLI} install {model}")).collect();
    let old = reading_left_out().filter(|_| missing.contains(&"read")).map(|why| format!(". {why}")).unwrap_or_default();
    format!("AI models not installed (their parts are left out): {}. Add with: {}{old}", missing.join(", "), installs.join(", "))
}

/// A line of text found in a picture, with its box in pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextLine {
    pub text: String,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

// A line of text's place: a box that may be turned. `along` points the way the line runs (one pixel long).
struct Slanted {
    centre: [f64; 2],
    along: [f64; 2],
    width: f64,
    height: f64,
}

impl Slanted {
    // A point of the box, from (-0.5, -0.5), where the line starts, to (0.5, 0.5).
    fn at(&self, across: f64, down: f64) -> [f64; 2] {
        let ([ax, ay], (w, h)) = (self.along, (across * self.width, down * self.height));
        [self.centre[0] + ax * w - ay * h, self.centre[1] + ay * w + ax * h]
    }

    // The smallest box, turned less than 45 degrees, around points.
    fn around(points: &[[f64; 2]]) -> Slanted {
        let mut best: Option<Slanted> = None;
        let hull = hull(points);
        for (n, a) in hull.iter().enumerate() {
            let b = hull[(n + 1) % hull.len()];
            let length = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-9);
            // The side's direction, or the one across it: whichever is nearer to level.
            let [mut x, mut y] = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
            if y.abs() > x.abs() {
                (x, y) = (y, -x);
            }
            if x < 0.0 {
                (x, y) = (-x, -y);
            }
            let range = |[x, y]: [f64; 2]| hull.iter().map(|p| p[0] * x + p[1] * y).fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), v| (low.min(v), high.max(v)));
            let ((left, right), (top, bottom)) = (range([x, y]), range([-y, x]));
            let (width, height) = (right - left + 1.0, bottom - top + 1.0);
            if best.as_ref().is_none_or(|b| width * height < b.width * b.height - 1e-6) {
                let (u, v) = ((left + right + 1.0) / 2.0, (top + bottom + 1.0) / 2.0);
                best = Some(Slanted { centre: [u * x - v * y, u * y + v * x], along: [x, y], width, height });
            }
        }
        best.unwrap_or(Slanted { centre: points[0], along: [1.0, 0.0], width: 1.0, height: 1.0 })
    }
}

// The corners of the smallest rubber band around points (Andrew's monotone chain).
fn hull(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut points = points.to_vec();
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let half = |points: &mut dyn Iterator<Item = [f64; 2]>| {
        let mut side: Vec<[f64; 2]> = Vec::new();
        for p in points {
            while let [.., a, b] = side[..]
                && (b[0] - a[0]) * (p[1] - a[1]) <= (b[1] - a[1]) * (p[0] - a[0])
            {
                side.pop();
            }
            side.push(p);
        }
        side.pop();
        side
    };
    let mut all = half(&mut points.iter().copied());
    all.extend(half(&mut points.iter().rev().copied()));
    if all.is_empty() { points[..1].to_vec() } else { all }
}

// Where lines of text are in a picture. The model answers how likely each pixel is the heart of a line; every patch of
// likely pixels is one line. The numbers are the model's own (inference.yml).
fn text_places(picture: &image::RgbImage) -> Result<Vec<Slanted>> {
    const LIKELY: f32 = 0.2;
    const SURE: f32 = 0.45;
    const GROW: f64 = 1.4; // from a line's heart to its edges
    const LONGEST: f64 = 1280.0;
    let (width, height) = (f64::from(picture.width()), f64::from(picture.height()));
    let scale = (LONGEST / width.max(height)).min(1.0);
    let whole = |side: f64| ((side * scale / 32.0).round().max(1.0) * 32.0) as u32;
    let (w, h) = (whole(width), whole(height));
    let small = image::imageops::resize(picture, w, h, FilterType::Triangle);
    // The model was taught on blue, green, red.
    let mut data = planes(small.as_raw(), [0.406, 0.456, 0.485], [0.225, 0.224, 0.229]);
    let (w, h) = (w as usize, h as usize);
    swap_red_and_blue(&mut data);
    let model = onnx_model("read-boxes", "inference.onnx")?;
    let likely = {
        let mut session = lock(&model);
        let outputs = session.run(ort::inputs!["x" => Tensor::from_array(([1, 3, h, w], data))?])?;
        output_numbers(&outputs, "fetch_name_0")?.1
    };
    let mut places = Vec::new();
    let mut seen = vec![false; w * h];
    for start in 0..w * h {
        if seen[start] || likely[start] <= LIKELY {
            continue;
        }
        // One patch: its pixels that touch the outside.
        let (mut waiting, mut rim) = (vec![start], Vec::new());
        seen[start] = true;
        while let Some(at) = waiting.pop() {
            let (x, y) = (at % w, at / w);
            let mut inside = 0;
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let near = ny * w + nx;
                    if likely[near] > LIKELY {
                        inside += 1;
                        if !seen[near] {
                            seen[near] = true;
                            waiting.push(near);
                        }
                    }
                }
            }
            if inside < 9 {
                rim.push([x as f64, y as f64]);
            }
        }
        let mut place = Slanted::around(&rim);
        if place.width.min(place.height) < 3.0 {
            continue;
        }
        // How sure the model is, over the whole box.
        let (across, down) = (place.width.ceil(), place.height.ceil());
        let spots = (0..down as usize).flat_map(|y| (0..across as usize).map(move |x| ((x as f64 + 0.5) / across - 0.5, (y as f64 + 0.5) / down - 0.5)));
        let sure: f32 = spots.map(|(x, y)| place.at(x, y)).map(|[x, y]| likely[(y as usize).min(h - 1) * w + (x as usize).min(w - 1)]).sum::<f32>() / (across * down) as f32;
        if sure < SURE {
            continue;
        }
        let grow = place.width * place.height * GROW / (place.width + place.height);
        (place.width, place.height) = (place.width + grow, place.height + grow);
        // In the picture's own pixels (its shape changed a little: sides are whole 32s).
        let (sx, sy) = (width / w as f64, height / h as f64);
        place.centre = [place.centre[0] * sx, place.centre[1] * sy];
        let [ax, ay] = [place.along[0] * sx, place.along[1] * sy];
        place.width *= ax.hypot(ay);
        place.height *= (place.along[1] * sx).hypot(place.along[0] * sy);
        place.along = [ax / ax.hypot(ay), ay / ax.hypot(ay)];
        places.push(place);
    }
    Ok(places)
}

// Three planes (red, green, blue) as blue, green, red.
fn swap_red_and_blue(planes: &mut [f32]) {
    let third = planes.len() / 3;
    let (red, rest) = planes.split_at_mut(third);
    red.swap_with_slice(&mut rest[third..]);
}

// The letters the read model knows, in its order (the list at the end of its inference.yml).
fn letters() -> Result<Arc<Vec<String>>> {
    let file = require_model("read")?.join("inference.yml");
    load_model("read:letters", || {
        let text = fs::read_to_string(&file)?;
        let (_, list) = text.split_once("character_dict:").context("The read model's inference.yml has no letters.")?;
        let mut letters = vec![String::new()]; // 0: no letter
        for line in list.lines().filter_map(|l| l.trim_start_matches(' ').strip_prefix("- ")) {
            let quoted = line.len() > 2 && line.starts_with('\'') && line.ends_with('\'');
            letters.push(if quoted { line[1..line.len() - 1].replace("\'\'", "'") } else { line.to_string() });
        }
        letters.push(" ".into());
        Ok(letters)
    })
}

// The words in one line of a picture, and how sure the model is (0..1). turned: the line runs from top to bottom.
fn read_line(picture: &image::RgbImage, place: &Slanted, turned: bool) -> Result<(String, f64)> {
    const TALL: usize = 48; // the model reads lines 48 high, and 320 wide or more
    let (long, tall) = if turned { (place.height, place.width) } else { (place.width, place.height) };
    let (long, tall) = (long.round().max(1.0) as u32, tall.round().max(1.0) as u32);
    let pixel = |x: i64, y: i64| picture.get_pixel(x.clamp(0, i64::from(picture.width()) - 1) as u32, y.clamp(0, i64::from(picture.height()) - 1) as u32).0;
    let cut = image::RgbImage::from_fn(long, tall, |x, y| {
        let (u, v) = ((f64::from(x) + 0.5) / f64::from(long) - 0.5, (f64::from(y) + 0.5) / f64::from(tall) - 0.5);
        let [x, y] = if turned { place.at(-v, u) } else { place.at(u, v) };
        let (x, y) = (x - 0.5, y - 0.5);
        let (left, top, tx, ty) = (x.floor() as i64, y.floor() as i64, x - x.floor(), y - y.floor());
        let corners = [pixel(left, top), pixel(left + 1, top), pixel(left, top + 1), pixel(left + 1, top + 1)];
        image::Rgb(std::array::from_fn(|c| {
            let [a, b, d, e] = corners.map(|p| f64::from(p[c]));
            ((a * (1.0 - tx) + b * tx) * (1.0 - ty) + (d * (1.0 - tx) + e * tx) * ty).round() as u8
        }))
    });
    let wide = (f64::from(long) / f64::from(tall) * TALL as f64).ceil().clamp(1.0, 3200.0) as u32;
    let small = image::imageops::resize(&cut, wide, TALL as u32, FilterType::Triangle);
    let columns = (wide as usize).max(320);
    let mut data = vec![0f32; 3 * TALL * columns];
    for (x, y, pixel) in small.enumerate_pixels() {
        for c in 0..3 {
            data[((2 - c) * TALL + y as usize) * columns + x as usize] = f32::from(pixel.0[c]) / 127.5 - 1.0;
        }
    }
    let model = onnx_model("read", "inference.onnx")?;
    let (shape, scores) = {
        let mut session = lock(&model);
        let outputs = session.run(ort::inputs!["x" => Tensor::from_array(([1, 3, TALL, columns], data))?])?;
        output_numbers(&outputs, "fetch_name_0")?
    };
    // Every few pixels one guess: a letter, the same letter as before, or none. Between words the model often says none
    // and thinks of a space only a little, which it never does inside a word.
    const MAYBE_SPACE: f32 = 0.05;
    let letters = letters()?;
    let space = letters.len() - 1;
    let (mut text, mut sure, mut count, mut last, mut spaced) = (String::new(), 0.0, 0, 0, 0f32);
    for guess in scores.chunks_exact(shape[2]) {
        let best = (0..guess.len()).fold(0, |best, k| if guess[k] > guess[best] { k } else { best });
        if best != 0 && best != last {
            if spaced > MAYBE_SPACE && best != space && !text.ends_with(' ') {
                text.push(' ');
            }
            text += letters.get(best).map_or("", String::as_str);
            sure += f64::from(guess[best]);
            count += 1;
            spaced = 0.0;
        } else {
            spaced = spaced.max(guess.get(space).copied().unwrap_or(0.0));
        }
        last = best;
    }
    Ok((text.trim().to_string(), sure / f64::from(count.max(1))))
}

// The lines of text in RGB pixels in reading order, with PP-OCRv6: one small model finds the lines, another reads each.
fn read_lines(rgb: &[u8], width: u32, height: u32) -> Result<Vec<TextLine>> {
    can_read()?;
    let picture = image::RgbImage::from_raw(width, height, rgb.to_vec()).context("Wrong pixel count for the read model.")?;
    let mut lines = Vec::new();
    for place in text_places(&picture)? {
        let mut read = read_line(&picture, &place, false)?;
        // A box much taller than wide is one thin letter, or a line that runs down.
        if place.height > 1.5 * place.width {
            let turned = read_line(&picture, &place, true)?;
            if turned.1 > read.1 {
                read = turned;
            }
        }
        let (text, sure) = read;
        // Real lines come out at 0.93 and more; patterns that only look like letters at up to 0.87.
        if text.is_empty() || sure < 0.88 {
            continue;
        }
        // The model's box has air around the letters: a tenth of the line's height on each side.
        let air = 0.2 * place.width.min(place.height);
        let place = Slanted { width: place.width - air, height: place.height - air, ..place };
        let corners = [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)].map(|(u, v)| place.at(u, v));
        let range = |axis: usize, most: u32| {
            let (low, high) = corners.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), p| (low.min(p[axis]), high.max(p[axis])));
            (low.max(0.0), high.min(f64::from(most)))
        };
        let ((left, right), (top, bottom)) = (range(0, width), range(1, height));
        lines.push(TextLine { text, x: round_to(left, 1), y: round_to(top, 1), width: round_to(right - left, 1), height: round_to(bottom - top, 1) });
    }
    // Top to bottom; lines side by side, left to right.
    lines.sort_by(|a, b| a.y.total_cmp(&b.y));
    let mut rows: Vec<Vec<TextLine>> = Vec::new();
    for line in lines {
        let middle = |l: &TextLine| l.y + l.height / 2.0;
        match rows.last_mut() {
            Some(row) if (middle(&line) - middle(&row[0])).abs() < 0.5 * line.height.min(row[0].height) => row.push(line),
            _ => rows.push(vec![line]),
        }
    }
    rows.iter_mut().for_each(|row| row.sort_by(|a, b| a.x.total_cmp(&b.x)));
    Ok(rows.concat())
}

// A text on screen in a video, and when.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct ShownText {
    text: String,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    start: f64,
    end: f64,
}

/// Read the text in a picture or video: signs, titles, slides, screens, labels.
/// Picture: every line with its box (draw: the boxes drawn on). Answers { text, lines, draw? }.
/// Video: each text and when it is on screen, checked every `every` seconds. Answers { every, checked, texts }.
pub fn read(input: &str, every: f64, draw: Option<&str>) -> Result<Answer> {
    require_file(input)?;
    can_read()?;
    if is_picture(input) {
        let picture = open_picture(input)?;
        let (width, height) = picture.dimensions();
        let lines = read_lines(&rgb_from(picture.as_raw()), width, height)?;
        let text = lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n");
        let mut result = json!({ "text": text, "lines": lines });
        if let Some(draw) = draw {
            let things: Vec<Thing> = lines.iter().map(|l| Thing { label: l.text.clone(), score: 1.0, x: l.x, y: l.y, width: l.width, height: l.height }).collect();
            save_picture(&drawn_picture(picture.as_raw(), width, height, &things, 1.0, false)?, draw, 0)?;
            result["draw"] = json!(draw);
        }
        return answer(result);
    }
    if draw.is_some() {
        bail!("--draw works on pictures. For a video, take a frame first: {CLI} video frame <video> frame.png --time S");
    }
    let details = require_video(input)?;
    let mut reader = TextReader::default();
    let mut checks = Vec::new();
    for frame in check_frames(input, &details, every, text_width(&details))? {
        let frame = frame?;
        checks.push((frame.time, reader.read(&frame, &details)?));
    }
    answer(json!({ "every": every, "checked": checks.len(), "texts": shown_texts(&checks, every, shown_length(input, &details)) }))
}

// How wide the read model wants a video's frames.
fn text_width(details: &video::VideoInfo) -> u32 {
    frame_width(details, details.width.min(1280))
}

// Reads the text in a video's frames, one after the other. A frame that looks the same as the last one read keeps its lines.
#[derive(Default)]
struct TextReader {
    last: Option<(Vec<u8>, Vec<TextLine>)>,
}

impl TextReader {
    // The lines in a frame, in the video's own pixels.
    fn read(&mut self, frame: &Frame, details: &video::VideoInfo) -> Result<Vec<TextLine>> {
        if let Some((pixels, lines)) = &self.last
            && same_picture(pixels, &frame.pixels, frame.width, frame.height)
        {
            return Ok(lines.clone());
        }
        let scale = f64::from(details.width) / f64::from(frame.width);
        let own = |v: f64| round_to(v * scale, 1);
        let lines: Vec<TextLine> = read_lines(&rgb_from(&frame.pixels), frame.width, frame.height)?
            .into_iter()
            .map(|l| TextLine { x: own(l.x), y: own(l.y), width: own(l.width), height: own(l.height), ..l })
            .collect();
        self.last = Some((frame.pixels.clone(), lines.clone()));
        Ok(lines)
    }
}

// Each text and when it is on screen. Text that stays is one entry; it ends when a check no longer sees it.
fn shown_texts(checks: &[(f64, Vec<TextLine>)], every: f64, duration: f64) -> Vec<ShownText> {
    let until = |time: f64| round((time + every).min(duration)); // a check covers until the next one
    let mut texts: Vec<ShownText> = Vec::new();
    let mut showing: HashMap<String, usize> = HashMap::new();
    for (time, lines) in checks {
        let mut next: HashMap<String, usize> = HashMap::new();
        for line in lines {
            let key = line.text.to_lowercase();
            match showing.get(&key).or_else(|| next.get(&key)).copied() {
                Some(n) => {
                    texts[n].end = until(*time);
                    next.insert(key, n);
                }
                None => {
                    texts.push(ShownText { text: line.text.clone(), x: line.x, y: line.y, width: line.width, height: line.height, start: *time, end: until(*time) });
                    next.insert(key, texts.len() - 1);
                }
            }
        }
        showing = next;
    }
    texts
}

/// True when two RGBA frames of the same size show the same picture: no 16x16 block of their brightness differs
/// by more than a few steps on average. Video noise stays under that; a changed word or digit does not.
pub fn same_picture(a: &[u8], b: &[u8], width: u32, height: u32) -> bool {
    const BLOCK: usize = 16;
    let (width, height) = (width as usize, height as usize);
    if a.len() != b.len() || a.len() != width * height * 4 {
        return false;
    }
    for top in (0..height).step_by(BLOCK) {
        for left in (0..width).step_by(BLOCK) {
            let (mut sum, mut count) = (0u32, 0u32);
            for y in top..(top + BLOCK).min(height) {
                for x in left..(left + BLOCK).min(width) {
                    let i = (y * width + x) * 4;
                    sum += luma(&a[i..i + 3]).abs_diff(luma(&b[i..i + 3]));
                    count += 1;
                }
            }
            if sum > 6 * count {
                return false;
            }
        }
    }
    true
}

// ---------- Index: one log of all the footage ----------

/// The parts of a footage index.
pub const INDEX_PARTS: &[&str] = &["cuts", "colors", "things", "faces", "text", "speech", "sounds"];

// How the index looks at files. Make it one higher whenever its answers for an unchanged file change.
const ANALYSIS: &str = "look 3";

// The AI model a part needs (None: it needs none).
fn part_model(part: &str) -> Option<&'static str> {
    match part {
        "things" => Some("objects"),
        "faces" => Some("faces"),
        "text" => Some("read"),
        "speech" => Some("whisper"),
        "sounds" => Some("sounds"),
        _ => None,
    }
}

static LETTER: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"\p{L}").expect("regex"));

// Text worth keeping: at least 3 letters (the text model also "reads" patterns in gravel or leaves).
fn looks_like_text(text: &str) -> bool {
    LETTER.find_iter(text).count() >= 3
}

// What the AI models see in a video, every `every` seconds: each wanted part ("things", "faces", "text") in the shape of
// the index, or why it failed. Things and faces seen in one check only are guesses, and left out. The video is read once:
// the frames at `also` (rising times), `wide` or more, go to `each` with their number.
fn look_at_video(
    input: &str,
    details: &video::VideoInfo,
    every: f64,
    wanted: &[&'static str],
    also: &[f64],
    wide: u32,
    mut each: impl FnMut(usize, Option<Frame>) -> Result<()>,
) -> Result<Vec<(&'static str, Result<Value>)>> {
    let checks = if wanted.is_empty() { Vec::new() } else { check_times(input, details, every)? };
    // Every moment, with what it is for: a check (None), or a number in `also`.
    let mut moments: Vec<(f64, Option<usize>)> = checks.into_iter().map(|time| (time, None)).chain(also.iter().enumerate().map(|(n, time)| (*time, Some(n)))).collect();
    moments.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut width = frame_width(details, wide);
    if wanted.iter().any(|part| *part != "text") {
        width = width.max(model_width(details));
    }
    if wanted.contains(&"text") {
        width = width.max(text_width(details));
    }
    let times: Vec<f64> = moments.iter().map(|m| m.0).collect();
    let mut texts = Vec::new();
    let mut seen: HashMap<&str, Vec<Seen>> = HashMap::new();
    let mut failed: HashMap<&str, Error> = HashMap::new();
    let mut reader = TextReader::default();
    let mut closer = Closer::default();
    for (frame, (time, number)) in frames_at(input, &times, width)?.zip(moments) {
        let frame = frame?;
        if let Some(n) = number {
            each(n, frame)?;
            continue;
        }
        let Some(frame) = frame else { continue };
        let scale = f64::from(details.width) / f64::from(frame.width);
        for part in wanted {
            if failed.contains_key(part) {
                continue;
            }
            let mut look = || detect(&rgb_from(&frame.pixels), frame.width, frame.height, &if *part == "faces" { vec!["face".to_string()] } else { Vec::new() }, (*part == "faces").then_some(FACE), Some(&mut closer));
            let done = if *part == "text" { reader.read(&frame, details).map(|lines| texts.push((time, lines))) } else { look().map(|things| seen.entry(*part).or_default().push(Seen { time, things: things.iter().map(|t| scale_thing(t, scale)).collect() })) };
            if let Err(error) = done {
                failed.insert(*part, error);
            }
        }
    }
    let length = shown_length(input, details);
    let result = |part: &'static str| {
        if let Some(error) = failed.remove(part) {
            return (part, Err(error));
        }
        if part == "text" {
            let kept = shown_texts(&texts, every, length).into_iter().filter(|t| looks_like_text(&t.text));
            return (part, Ok(json!(kept.map(|t| json!({ "text": t.text, "start": t.start, "end": t.end })).collect::<Vec<_>>())));
        }
        let kinds = seen_moments(seen.get(part).map_or(&[], Vec::as_slice), every, length, 2);
        if part == "faces" {
            return (part, Ok(kinds.first().map_or(json!({ "most": 0, "moments": [] }), |k| json!({ "most": k["most"], "moments": k["moments"] }))));
        }
        (part, Ok(json!(kinds.into_iter().filter(|k| k["moments"].as_array().is_some_and(|m| !m.is_empty())).collect::<Vec<_>>())))
    };
    Ok(wanted.iter().copied().map(result).collect())
}

// Everything joEdit can tell about one file, using the AI models that are installed.
// Guesses the models make on weak evidence are left out: things seen in only one check of a video, and speech in sound
// that is too quiet (or, with the sounds model, does not sound like speech).
// kind: "picture", "video" or "sound".
fn index_file(file: &str, kind: &str, every: f64, cache: &Path, parts: &[String]) -> Result<Map<String, Value>> {
    let want = |part: &str| parts.iter().any(|p| p == part) && part_model(part).is_none_or(is_model_installed);
    let mut entry = Map::new();
    entry.insert("kind".into(), json!(kind));
    let details = if kind == "picture" { None } else { Some(file_info(file)?) };
    if let Some(details) = &details {
        entry.insert("duration".into(), json!(round(details.duration)));
        if kind == "video" {
            entry.insert("width".into(), json!(details.width));
            entry.insert("height".into(), json!(details.height));
            entry.insert("fps".into(), json!(details.fps));
            if want("cuts") {
                entry.insert("cuts".into(), json!(scenes(file, 0.3)?.cuts));
            }
        }
    } else {
        // The size as stored (like sharp's metadata); pictures the image library cannot read are opened in full.
        let (width, height) = match image::image_dimensions(file) {
            Ok(size) => size,
            Err(_) => open_picture(file)?.dimensions(),
        };
        entry.insert("width".into(), json!(width));
        entry.insert("height".into(), json!(height));
    }
    // What it looks like.
    match &details {
        Some(details) if kind == "video" => {
            let wanted: Vec<&str> = ["things", "faces", "text"].into_iter().filter(|part| want(part)).collect();
            let color_times = if want("colors") { color_times(last_frame_time(file, details)) } else { Vec::new() };
            let mut small = Vec::new();
            let found = look_at_video(file, details, every, &wanted, &color_times, 160, |_, frame| {
                if let Some(frame) = frame {
                    small.push(resize_width(&picture_of(frame)?, 160).into_raw());
                }
                Ok(())
            })?;
            if want("colors") {
                entry.insert("colors".into(), json!(main_colors(&small, 5)?.into_iter().map(|c| c.hex).collect::<Vec<_>>()));
            }
            for (part, value) in found {
                entry.insert(part.into(), value?);
            }
        }
        None => {
            if want("colors") {
                entry.insert("colors".into(), json!(palette(file, 5)?.into_iter().map(|c| c.hex).collect::<Vec<_>>()));
            }
            // The same shape for pictures and videos: [{label, most, moments?}] (most: how many at once).
            if want("things") {
                let mut counts: IndexMap<String, usize> = IndexMap::new();
                for thing in objects(file, &ObjectsOptions::default())?["things"].as_array().into_iter().flatten() {
                    *counts.entry(thing["label"].as_str().unwrap_or("").to_string()).or_default() += 1;
                }
                entry.insert("things".into(), json!(counts.into_iter().map(|(label, most)| json!({ "label": label, "most": most })).collect::<Vec<_>>()));
            }
            if want("faces") {
                entry.insert("faces".into(), json!({ "most": faces(file, &ObjectsOptions::default())?["count"].as_u64().unwrap_or(0) }));
            }
            if want("text") {
                let found = read(file, every, None)?;
                let lines: Vec<&str> = found["lines"].as_array().into_iter().flatten().filter_map(|l| l["text"].as_str()).filter(|t| looks_like_text(t)).collect();
                entry.insert("text".into(), json!(lines.join("\n")));
            }
        }
        Some(_) => {}
    }
    // What it sounds like.
    if kind == "sound" || details.as_ref().is_some_and(|d| d.has_audio) {
        let lufs = listen::loudness(file)?.lufs;
        entry.insert("lufs".into(), json!(lufs));
        let sounds = if want("sounds") { Some(listen::sound_tags(file, 4.0)?) } else { None };
        if let Some(sounds) = &sounds {
            entry.insert("sounds".into(), json!(sounds));
        }
        if want("speech") {
            // Speech-to-text "hears" words in wind and hum, so it only runs when there can be speech.
            let heard_speech = sounds.as_ref().is_none_or(|sounds| sounds.iter().any(|s| s.label == "speech" || s.label == "singing"));
            let speech = if lufs < -40.0 {
                json!({ "skipped": format!("too quiet for speech ({lufs} LUFS)") })
            } else if !heard_speech {
                json!({ "skipped": "no speech heard (sounds model)" })
            } else {
                let words = path_string(cache.join(format!("{}.words.json", base_name(file))));
                let said = listen::transcribe(file, &words, "", "")?;
                // One word alone over music or a tone is usually the speech model hearing things ("You").
                if said.words < 2 {
                    json!({ "skipped": format!("too few words to trust (heard {})", json_text(&said.text.trim())) })
                } else {
                    json!({ "language": said.language, "words": said.words, "text": said.text, "transcript": words })
                }
            };
            entry.insert("speech".into(), speech);
        }
    }
    Ok(entry)
}

/// Options for `index`. Defaults: every 2 seconds, all parts whose models are installed.
#[derive(Debug, Clone, Default)]
pub struct IndexOptions {
    pub every: Option<f64>,
    pub only: Option<Vec<String>>,
}

/// One JSON log of every picture, video and sound in a folder (output default: index.json in it): size, length, cuts,
/// colors, things, faces, text on screen, loudness, what is said and what can be heard. Read it to know the footage
/// without opening each file. Files that did not change since the last index are not looked at again, unless that failed or
/// was done with other AI models. Each AI part runs only when its model is installed. only: some of INDEX_PARTS.
/// Progress goes to stderr, one line per file.
/// Answers { output, files, looked, reused, notUsed? }.
pub fn index(folder: &str, output: Option<&str>, options: &IndexOptions) -> Result<Answer> {
    require_file(folder)?;
    if !Path::new(folder).is_dir() {
        bail!("index looks at a folder. For one file, use look objects, look read or listen transcribe.");
    }
    let every = seconds_between(options.every.unwrap_or(2.0))?;
    let parts: Vec<String> = options.only.clone().unwrap_or_else(|| INDEX_PARTS.iter().map(|p| p.to_string()).collect());
    if let Some(unknown) = parts.iter().find(|p| !INDEX_PARTS.contains(&p.as_str())) {
        bail!("Unknown part \"{unknown}\" for --only. Parts: {}.", INDEX_PARTS.join(", "));
    }
    let target = output.map(str::to_string).unwrap_or_else(|| file_in(folder, "index.json"));
    let cache = Path::new(folder).join(".joedit-cache").join("index");
    fs::create_dir_all(&cache)?;
    // Files already in the index are skipped when unchanged. A broken index.json is simply made again.
    let before: Map<String, Value> = if Path::new(&target).exists() {
        read_json(&target).ok().and_then(|index| index.get("files").and_then(Value::as_object).cloned()).unwrap_or_default()
    } else {
        Map::new()
    };
    let mut names: Vec<String> = fs::read_dir(folder)?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| is_picture(n) || is_video(n) || is_sound(n)).collect();
    names.sort();
    if names.is_empty() {
        bail!("No pictures, videos or sounds in this folder.");
    }
    let resolved = resolve(folder);
    let parts_key = parts.join(",");
    // What the answers were made with: they are made again when joEdit looks in another way, or has other AI models.
    let models = parts.iter().filter_map(|part| part_model(part)).filter(|model| is_model_installed(model)).map(|model| format!("{}@{}", AI_MODELS[model].repo, AI_MODELS[model].revision));
    let made_with = std::iter::once(ANALYSIS.to_string()).chain(models).collect::<Vec<_>>().join(", ");
    let hearing = crate::areas::listen::hearing_model(""); // words made by another model are heard again
    let mut files = Map::new();
    let mut looked = 0;
    for (n, name) in names.iter().enumerate() {
        let path = file_in(folder, name);
        let bytes = fs::metadata(&path)?.len();
        let modified = js_round(modified_ms(&path));
        if let Some(old) = before.get(name)
            && old["bytes"].as_f64() == Some(bytes as f64)
            && old["modified"].as_f64() == Some(modified)
            && old["every"].as_f64() == Some(every)
            && old["parts"].as_str() == Some(&parts_key)
            && old["madeWith"].as_str() == Some(&made_with)
            && old.get("error").is_none()
            && (old["hearing"] == json!(hearing) || is_picture(&path) || !parts.iter().any(|part| part == "speech"))
        {
            files.insert(name.clone(), old.clone());
            continue;
        }
        looked += 1;
        let started = Instant::now();
        eprint!("index: {}/{} {name} ...", n + 1, names.len());
        let mut record = Map::new();
        record.insert("bytes".into(), json!(bytes));
        record.insert("modified".into(), json!(modified));
        record.insert("every".into(), json!(every));
        record.insert("parts".into(), json!(parts_key));
        record.insert("madeWith".into(), json!(made_with));
        record.insert("hearing".into(), json!(hearing));
        let kind = if is_picture(&path) { "picture" } else if is_video(&path) { "video" } else { "sound" };
        match index_file(&path, kind, every, &cache, &parts) {
            Ok(entry) => record.extend(entry),
            Err(error) => {
                record.insert("error".into(), json!(error.to_string()));
            }
        }
        eprintln!(" {}s", round_to(started.elapsed().as_secs_f64(), 1));
        files.insert(name.clone(), Value::Object(record));
        write_text_file(&target, &json_indent1(&json!({ "folder": resolved, "files": files })))?; // saved after each file, so a stop loses little
    }
    write_text_file(&target, &json_indent1(&json!({ "folder": resolved, "files": files })))?;
    let missing: Vec<&str> = parts.iter().filter_map(|p| part_model(p)).filter(|m| !is_model_installed(m)).collect();
    let mut result = json!({ "output": target, "files": names.len(), "looked": looked, "reused": names.len() - looked });
    if !missing.is_empty() {
        result["notUsed"] = json!(not_used(&missing));
    }
    answer(result)
}

// ---------- Watch: everything about one video ----------

/// The folder `look watch` and `listen hear` write their pictures and files into: `output`, or a new one for every
/// run in the system's temporary folder (joedit-<kind>/<name>-<hash>-<random>), so two runs at once never share one.
/// Runs there more than a day old are removed then: only folders a run made (they hold RUN_MARK), and never through
/// a link. A read-only sandbox cannot make it, and says what to do.
pub fn run_folder(kind: &str, input: &str, output: Option<&str>) -> Result<String> {
    const RUN_MARK: &str = ".joedit-run";
    let folder = match output {
        Some(folder) => folder.to_string(),
        None => {
            let parent = std::env::temp_dir().join(format!("joedit-{kind}"));
            if fs::symlink_metadata(&parent).is_ok_and(|m| !m.is_dir()) {
                bail!("{} is a link or a file, not joEdit's folder. Remove it, or give --output.", path_string(&parent));
            }
            let day_ago = std::time::SystemTime::now() - std::time::Duration::from_secs(24 * 3600);
            for entry in fs::read_dir(&parent).into_iter().flatten().flatten() {
                let ours = entry.file_type().is_ok_and(|t| t.is_dir()) && entry.path().join(RUN_MARK).is_file();
                if ours && entry.metadata().and_then(|m| m.modified()).is_ok_and(|changed| changed < day_ago) {
                    let _ = fs::remove_dir_all(entry.path());
                }
            }
            // The name's start (a folder name holds at most 255 bytes).
            let mut name = Path::new(input).file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            while name.len() > 100 {
                name.pop();
            }
            path_string(parent.join(format!("{name}-{}-{}", &short_hash(&resolve(input))[..8], random_id(6))))
        }
    };
    fs::create_dir_all(&folder).map_err(|error| {
        anyhow!("Could not make the folder {folder} ({error}). If you run in a read-only sandbox, run this command again with write access: it writes only its own pictures and notes there.")
    })?;
    if output.is_none() {
        fs::write(file_in(&folder, RUN_MARK), "")?;
    }
    Ok(folder)
}

/// Everything joEdit can see in one video, in one answer, so an agent knows what happens and when without watching
/// it: the shots, how much moves every second (and where the picture stands still), the text on screen, things and
/// faces with their times (each only when its AI model is installed), the main colors, a contact sheet of the whole
/// video and close-up strips of the moments that move most. The pictures go into one folder (`run_folder`).
/// every: seconds between AI checks (None = every 2 s, at most 30 checks for long videos). count: frames on the sheet.
/// Answers { file, folder, duration, width, height, fps, hasAudio, sheet, sheetTimes, scenes, motion, busiest,
/// text?, objects?, faces?, colors, notUsed?, checkedEvery, next }.
pub fn watch(input: &str, output: Option<&str>, count: usize, every: Option<f64>) -> Result<Answer> {
    let details = file_info(&require_file(input)?)?;
    // Cover art in a music file is no picture to watch.
    if !probe(input)?.streams.iter().any(|s| s.codec_type == "video" && s.disposition.attached_pic == 0) {
        bail!("This file has no picture. For its sound, use: {CLI} listen hear {}", json_text(&input));
    }
    if count < 1 {
        bail!("--count must be 1 or more.");
    }
    every.map(seconds_between).transpose()?;
    let folder = run_folder("watch", input, output)?;
    let length = shown_length(input, &details);
    let mut out = json!({
        "file": input, "folder": folder, "duration": round(details.duration), "width": details.width, "height": details.height,
        "fps": round(details.fps), "hasAudio": details.has_audio,
    });
    // Two readers at the same time: one of every frame, very small, for the shots and the movement; one of the few frames
    // for the sheet, the colors and the AI models.
    let checks = every.unwrap_or_else(|| (length / 30.0).ceil().max(2.0));
    let (sheet_times, title) = sheet_plan(input, &details, count)?;
    let last = last_frame_time(input, &details);
    let mut missing = Vec::new();
    let wanted: Vec<&str> = ["text", "things", "faces"]
        .into_iter()
        .filter(|part| match part_model(part).filter(|m| !is_model_installed(m)) {
            Some(model) => {
                missing.push(model);
                false
            }
            None => true,
        })
        .collect();
    let mut also: Vec<(f64, bool)> = sheet_times.iter().map(|t| (*t, true)).chain(color_times(last).into_iter().map(|t| (t, false))).collect();
    also.sort_by(|a, b| a.0.total_cmp(&b.0));
    let wide = frame_width(&details, tile_width(&details, count));
    let (mut tiles, mut small) = (Vec::new(), Vec::new());
    let (scan, found) = std::thread::scope(|scope| {
        let scan = scope.spawn(|| Scan::read(input));
        let found = look_at_video(input, &details, checks, &wanted, &also.iter().map(|a| a.0).collect::<Vec<_>>(), wide, |n, frame| {
            let (time, on_sheet) = also[n];
            if on_sheet {
                add_tile(&mut tiles, input, frame, time, wide)?;
            } else if let Some(frame) = frame {
                small.push(resize_width(&picture_of(frame)?, 160).into_raw());
            }
            Ok(())
        });
        (scan.join().unwrap_or_else(|_| Err(anyhow!("The reader stopped."))), found)
    });
    let (scan, found) = (scan?, found?);
    // The whole video at a glance.
    let sheet_file = file_in(&folder, "sheet.png");
    board(&tiles, sheet_columns(&details, count), &sheet_file, Some(&title))?;
    out["sheet"] = json!(sheet_file);
    out["sheetTimes"] = json!(sheet_times.into_iter().map(round).collect::<Vec<_>>());
    // The shots.
    let cuts = scan.cuts(0.3);
    let mut edges = vec![0.0];
    edges.extend(cuts.iter().copied().filter(|c| *c > 0.0 && *c < length));
    edges.push(round(length));
    out["scenes"] = json!(edges.windows(2).map(|pair| json!({ "start": pair[0], "end": pair[1] })).collect::<Vec<_>>());
    // Movement each second (each few seconds for videos over 10 minutes), and stretches of 2 s or more where nothing moves.
    let every_second = (length / 600.0).ceil().max(1.0);
    let moves = scan.motion(length, every_second, &cuts);
    let average = moves.iter().sum::<f64>() / moves.len().max(1) as f64;
    let mut still = Vec::new();
    let mut run_start = None;
    for i in 0..=moves.len() {
        let quiet = moves.get(i).is_some_and(|m| *m < 0.002);
        match (quiet, run_start) {
            (true, None) => run_start = Some(i),
            (false, Some(start)) => {
                let (from, to) = (start as f64 * every_second, (i as f64 * every_second).min(round(length)));
                if to - from >= 2.0 {
                    still.push([from, to]);
                }
                run_start = None;
            }
            _ => {}
        }
    }
    out["motion"] = json!({ "every": every_second, "values": moves, "average": round_to(average, 3), "still": still });
    // Close-ups of the moments that move most (up to 3, at least 3 s apart).
    let mut order: Vec<usize> = (0..moves.len()).collect();
    order.sort_by(|a, b| moves[*b].total_cmp(&moves[*a]));
    let mut picked: Vec<usize> = Vec::new();
    for i in order {
        if picked.len() == 3 || moves[i] < 0.01 {
            break;
        }
        if picked.iter().all(|p| p.abs_diff(i) as f64 * every_second >= 3.0) {
            picked.push(i);
        }
    }
    picked.sort_unstable();
    let mut busiest = Vec::new();
    for (n, i) in picked.into_iter().enumerate() {
        let start = ((i as f64 - 0.5) * every_second).max(0.0);
        let end = ((i as f64 + 1.5) * every_second).min(last);
        if end - start < 0.2 {
            continue;
        }
        let file = file_in(&folder, &format!("strip-{}.png", n + 1));
        strip(input, &file, start, end, 6, 240)?;
        busiest.push(json!({ "start": round(start), "end": round(end), "motion": moves[i], "strip": file }));
    }
    out["busiest"] = json!(busiest);
    // What the AI models see, each only when it is installed. A model that fails is a warning: the rest still comes.
    for (part, value) in found {
        match value {
            Ok(value) => out[if part == "things" { "objects" } else { part }] = value,
            Err(error) => warn(&format!("{part} were left out: {error}")),
        }
    }
    match main_colors(&small, 5) {
        Ok(colors) => out["colors"] = json!(colors.into_iter().map(|c| c.hex).collect::<Vec<_>>()),
        Err(error) => warn(&format!("colors were left out: {error}")),
    }
    if !missing.is_empty() {
        out["notUsed"] = json!(not_used(&missing));
    }
    out["checkedEvery"] = json!(checks);
    let sound = if details.has_audio { format!(" For its sound: {CLI} listen hear {}", json_text(&input)) } else { String::new() };
    out["next"] = json!(format!("Read the sheet and the strips.{sound}"));
    answer(out)
}

// ---------- Review: what is wrong with a film, or with one take ----------
// Faults are measured, each with its shot, its time, the evidence and a fix. They never add up to "passed": `unseen`
// says what joEdit cannot judge. P0: do not deliver. P1: should be fixed. P2: a note.

/// What a reviewer is told about each shot of a film: when it is, what a stranger should see in it (`see`), for how
/// many seconds it is meant to stand still or silent (`hold`), and its words on screen (`text`, one text per line).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReviewShot {
    pub id: String,
    pub start: f64,
    pub end: f64,
    pub see: String,
    pub hold: Option<f64>,
    pub text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct Fault {
    code: &'static str,
    level: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    shot: Option<String>,
    at: [f64; 2], // seconds, from and to
    evidence: String,
    fix: String,
}

fn fault(code: &'static str, level: &'static str, shot: Option<&ReviewShot>, at: [f64; 2], evidence: String, fix: &str) -> Fault {
    Fault { code, level, shot: shot.map(|s| s.id.clone()), at: at.map(round), evidence, fix: fix.into() }
}

const DEAD_TIME: f64 = 3.0; // seconds with nothing changing that a shot may have without a `hold`
const SMALLEST_TEXT: f64 = 0.026; // of the frame's short side: about 10 px on a phone
const BLACK: u8 = 16; // the brightest spot of a black picture (0..255)

// One frame, as the review remembers it.
struct ReelFrame {
    cells: Vec<u8>, // its brightness, SMALL wide
    color: [f64; 3], // its middle red, green and blue: a tint moves them, one red thing does not
    sharp: f64, // fine detail, compared with the picture's contrast
}

impl ReelFrame {
    // The average change of brightness (0..255) from another frame.
    fn change(&self, other: &ReelFrame) -> f64 {
        self.cells.iter().zip(&other.cells).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / self.cells.len() as f64
    }

    // The same picture to a viewer: under 0.2% of it changed (noise and compression do less).
    fn same(&self, other: &ReelFrame) -> bool {
        self.cells.iter().zip(&other.cells).filter(|(a, b)| a.abs_diff(**b) > 2).count() * 500 <= self.cells.len()
    }

    // The brightness that only `share` of the picture is above.
    fn bright(&self, share: f64) -> u8 {
        let mut cells = self.cells.clone();
        let at = ((cells.len() - 1) as f64 * (1.0 - share)) as usize;
        *cells.select_nth_unstable(at).1
    }

    fn black(&self) -> bool {
        self.cells.iter().all(|c| *c < BLACK)
    }

    // One flat tone: nothing to see.
    fn flat(&self) -> bool {
        self.bright(0.002).abs_diff(self.bright(0.998)) < 8
    }
}

// Words on screen, followed through their shot: the place they were read, in half-size reel pixels.
struct Followed {
    from: usize, // frames
    to: usize,
    left: usize,
    top: usize,
    width: usize,
    height: usize,
    picture: Vec<f32>,
    shift: (i32, i32),
    seen: Vec<usize>, // the frames that show it
}

impl Followed {
    // The part of a frame `shift` away from where the words were read (outside the frame: None).
    fn part(&self, light: &[f32], columns: usize, rows: usize, shift: (i32, i32)) -> Option<Vec<f32>> {
        let left = usize::try_from(self.left as i32 + shift.0).ok()?;
        let top = usize::try_from(self.top as i32 + shift.1).ok()?;
        if left + self.width > columns || top + self.height > rows {
            return None;
        }
        Some((top..top + self.height).flat_map(|y| &light[y * columns + left..y * columns + left + self.width]).copied().collect())
    }

    // Look for the words in a frame: where they were last, then up to 8 pixels around.
    fn look(&mut self, frame: usize, light: &[f32], columns: usize, rows: usize) {
        if !(self.from..self.to).contains(&frame) {
            return;
        }
        let close = |shift| self.part(light, columns, rows, shift).is_some_and(|part| alike(&self.picture, &part) > 0.5);
        let around = || (-8..=8).flat_map(|y| (-8..=8).map(move |x| (x, y)));
        if let Some(shift) = std::iter::once(self.shift).chain(around()).find(|shift| close(*shift)) {
            self.shift = shift;
            self.seen.push(frame);
        }
    }

    // How many frames in a row show the words around `frame` (3 missed ones are a flicker of the measurement).
    fn run_at(&self, frame: usize) -> (usize, usize) {
        let runs = self.seen.chunk_by(|a, b| b - a <= 4).map(|run| (run[0], run[run.len() - 1] + 1));
        runs.min_by_key(|(from, to)| if (*from..*to).contains(&frame) { 0 } else { from.abs_diff(frame).min(to.abs_diff(frame)) }).unwrap_or((frame, frame))
    }
}

// How alike two small pictures are, -1..1 (their correlation); 0 when the second has under 60% of the first's contrast
// (words that are still fading in).
fn alike(a: &[f32], b: &[f32]) -> f32 {
    let (alike, contrast) = correlation(a, b);
    if contrast < 0.6 { 0.0 } else { alike }
}

// The correlation of two pictures, and the second one's contrast as a part of the first's.
fn correlation(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    let (ma, mb) = (mean(a), mean(b));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (a, b) in a.iter().zip(b) {
        ab += (a - ma) * (b - mb);
        aa += (a - ma).powi(2);
        bb += (b - mb).powi(2);
    }
    if aa == 0.0 || bb == 0.0 { (0.0, 0.0) } else { (ab / (aa * bb).sqrt(), (bb / aa).sqrt()) }
}

// A video read once from start to end, small: everything the review measures about the picture.
struct Reel {
    fps: f64,
    width: u32,
    height: u32,
    frames: Vec<ReelFrame>,
    meter: CutMeter,
    kept: HashMap<usize, RgbaImage>,
}

// The size a reel is read at: 640 wide, or as wide as a phone for an upright video.
fn reel_width(details: &video::VideoInfo) -> u32 {
    frame_width(details, if details.width > details.height { 640 } else { 390 })
}

impl Reel {
    // keep: the frames to keep as pictures, and how wide.
    fn read(input: &str, details: &video::VideoInfo, fps: Option<f64>, keep: &HashMap<usize, u32>, followed: &mut [Followed]) -> Result<Reel> {
        let mut reader = read_frames(input, &FrameOptions { fps, width: Some(reel_width(details)), ..Default::default() })?;
        let mut reel = Reel { fps: reader.fps, width: reader.width, height: reader.height, frames: Vec::new(), meter: CutMeter::new(reader.fps), kept: HashMap::new() };
        let (width, height) = (reader.width as usize, reader.height as usize);
        let mut pixels = Vec::new();
        while reader.read_into(&mut pixels)?.is_some() {
            let frame = reel.frames.len();
            let small = small_light(&pixels, width, height);
            reel.frames.push(ReelFrame {
                cells: small.light.iter().map(|v| v.round() as u8).collect(),
                color: middle_color(&pixels),
                sharp: sharpness(&pixels, width, height),
            });
            reel.meter.add(small);
            if followed.iter().any(|f| (f.from..f.to).contains(&frame)) {
                let light = light_of(&pixels, width, height, width / 2, height / 2);
                followed.iter_mut().for_each(|f| f.look(frame, &light, width / 2, height / 2));
            }
            if let Some(wide) = keep.get(&frame) {
                let picture = RgbaImage::from_raw(reel.width, reel.height, pixels.clone()).context("Wrong frame size.")?;
                reel.kept.insert(frame, resize_width(&picture, *wide));
            }
        }
        if reel.frames.is_empty() {
            bail!("\"{input}\" has no frame that can be read.");
        }
        Ok(reel)
    }

    fn length(&self) -> f64 {
        self.frames.len() as f64 / self.fps
    }

    fn time(&self, frame: usize) -> f64 {
        frame as f64 / self.fps
    }

    fn frame(&self, time: f64) -> usize {
        ((time * self.fps).round().max(0.0) as usize).min(self.frames.len())
    }

    // Stretches of frames in a row (from, to) for which `test` is true.
    fn runs(&self, from: usize, to: usize, test: impl Fn(&ReelFrame) -> bool) -> Vec<(usize, usize)> {
        stretches(from, to.min(self.frames.len()), |n| test(&self.frames[n]))
    }

    // Stretches where the picture stays the same as at the stretch's start (a slow move soon differs from it).
    fn still(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let to = to.min(self.frames.len());
        let (mut runs, mut start) = (Vec::new(), from);
        for frame in from + 1..=to {
            if frame == to || !self.frames[start].same(&self.frames[frame]) {
                runs.push((start, frame));
                start = frame;
            }
        }
        runs
    }

    // Is it only a number or a word that changes on a picture that stays, in the quarter seconds before and after this time?
    // Then a small part of the picture changes. A larger part can also be footage beside black bars: a drawing has shown
    // the plain ground at many of the places that change, footage has not.
    fn small_part(&self, time: f64) -> bool {
        let around = &self.frames[self.frame(time - 0.25)..=self.frame(time + 0.25).min(self.frames.len() - 1)];
        let (before, after) = (&around[0].cells, &around[around.len() - 1].cells);
        let changes = |cell: &usize| {
            let (low, high) = around.iter().map(|f| f.cells[*cell]).fold((255, 0), |(low, high), c| (c.min(low), c.max(high)));
            high - low > 2
        };
        let changed: Vec<usize> = (0..before.len()).filter(changes).collect();
        let mut tones = [0; 256];
        before.iter().for_each(|tone| tones[*tone as usize] += 1);
        let ground = (0..=255u8).max_by_key(|tone| tones[*tone as usize]).unwrap_or(0);
        let plain = changed.iter().filter(|cell| before[**cell].abs_diff(ground) <= 2 || after[**cell].abs_diff(ground) <= 2).count();
        changed.len() * 10 < before.len() || (changed.len() * 10 < before.len() * 3 && plain * 4 > changed.len())
    }

    // Where footage stops dead: the whole picture moves for 0.8 s or more, and from one frame to the next nothing does. An animation that
    // lands slows down first, and only a part of it moves.
    fn stops(&self, from: usize, to: usize) -> Option<(usize, usize)> {
        let to = to.min(self.frames.len());
        let change = |n: usize| self.frames[n].change(&self.frames[n - 1]);
        let (before, long) = ((self.fps * 0.4).ceil() as usize, (self.fps * 0.8).ceil() as usize);
        (from + 1..to).collect::<Vec<_>>().chunk_by(|a, b| (change(*a) < 0.06) == (change(*b) < 0.06)).filter(|run| change(run[0]) < 0.06).map(|run| (run[0], run[run.len() - 1] + 1)).find(|(start, end)| {
            // Footage was moving all the time; something that happened quickly and is over was not.
            if *start < from + 1 + long || self.time(end - start) < 0.5 || (start - long..*start).filter(|n| change(*n) < 0.06).count() * 10 > long {
                return false;
            }
            let moving: Vec<f64> = (start - before..*start).map(change).collect();
            let usual = moving.iter().sum::<f64>() / before as f64;
            let last = moving.iter().rev().take(3).sum::<f64>() / 3.0;
            let (a, b) = (&self.frames[start - before], &self.frames[*start]);
            let part = a.cells.iter().zip(&b.cells).filter(|(a, b)| a.abs_diff(**b) > 2).count() as f64 / a.cells.len() as f64;
            usual > 0.35 && last > 0.6 * usual && part > 0.3
        })
    }

    // 1 to 3 frames of another picture between two cuts: a stray frame. A flash (one bright tone) and a fast blend are not.
    fn strays(&self) -> Vec<(usize, usize)> {
        let change = |frame: usize| self.meter.changes.get(frame.wrapping_sub(1)).map_or(0.0, |c| f64::from(c.size()));
        let mut found = Vec::new();
        for start in 1..self.frames.len() {
            for end in start + 1..=(start + 3).min(self.frames.len() - 1) {
                let calm = |frames: std::ops::Range<usize>| frames.into_iter().all(|f| change(f) < 0.12);
                if change(start) < 0.3 || change(end) < 0.3 || !calm(start.saturating_sub(4)..start) || !calm(start + 1..end) || !calm(end + 1..end + 5) {
                    continue;
                }
                let (before, stray, after) = (&self.frames[start - 1], &self.frames[start], &self.frames[end]);
                // A flash: one bright tone, or the same picture under white.
                let light = |f: &ReelFrame| f.cells.iter().map(|c| f32::from(*c)).collect::<Vec<_>>();
                let (now, was) = (light(stray), light(before));
                let washed = now.iter().sum::<f32>() > was.iter().sum::<f32>() && correlation(&was, &now).0 > 0.9;
                let flash = washed || (stray.flat() && stray.bright(0.5) > 60);
                // A blend sits between its neighbours everywhere.
                let between = stray.cells.iter().zip(before.cells.iter().zip(&after.cells)).filter(|(s, (a, b))| (**s as i32) >= **a.min(b) as i32 - 6 && (**s as i32) <= **a.max(b) as i32 + 6).count();
                if !flash && between * 10 < stray.cells.len() * 9 {
                    found.push((start, end));
                }
            }
        }
        found
    }

    // A stretch where the light goes up and down 4 times a second or more: in the whole picture, or in a part of it.
    fn flicker(&self, from: usize, to: usize) -> Option<(usize, usize)> {
        let to = to.min(self.frames.len());
        let rows = self.frames[0].cells.len() / SMALL;
        // The light of the whole picture, then of 9 parts (3 x 3).
        for part in 0..10 {
            let (columns, lines) = if part == 0 { (0..SMALL, 0..rows) } else { let (x, y) = ((part - 1) % 3, (part - 1) / 3); (x * SMALL / 3..(x + 1) * SMALL / 3, y * rows / 3..(y + 1) * rows / 3) };
            let light = |frame: usize| lines.clone().map(|y| columns.clone().map(|x| u32::from(self.frames[frame].cells[y * SMALL + x])).sum::<u32>()).sum::<u32>() as f64 / (columns.len() * lines.len()).max(1) as f64;
            let (swing, least) = if part == 0 { (2.5, 0.75) } else { (7.0, 0.85) };
            // The turning points: where the light went `swing` one way, then `swing` back.
            let (mut turns, mut up, mut most, mut at) = (Vec::new(), None, 0.0, from);
            for frame in from..to {
                let now = light(frame);
                if frame == from {
                    most = now;
                }
                match up {
                    Some(true) if now > most => (most, at) = (now, frame),
                    Some(false) if now < most => (most, at) = (now, frame),
                    _ if (now - most).abs() >= swing => {
                        if up.is_some() {
                            turns.push(at);
                        }
                        (up, most, at) = (Some(now > most), now, frame);
                    }
                    _ => {}
                }
            }
            // Light that flickers changes everywhere at once; something that moves makes some spots brighter and others darker.
            let together = |a: usize, b: usize| {
                let (mut brighter, mut darker) = (0, 0);
                for cell in lines.clone().flat_map(|y| columns.clone().map(move |x| y * SMALL + x)) {
                    match self.frames[b].cells[cell].cmp(&self.frames[a].cells[cell]) {
                        std::cmp::Ordering::Greater => brighter += 1,
                        std::cmp::Ordering::Less => darker += 1,
                        std::cmp::Ordering::Equal => {}
                    }
                }
                brighter.max(darker) as f64 / (columns.len() * lines.len()) as f64
            };
            let second = self.fps.ceil() as usize;
            if let Some(eight) = turns.windows(8).find(|t| t[7] - t[0] <= second && t.windows(2).all(|pair| together(pair[0], pair[1]) > least)) {
                let last = turns.iter().rev().find(|t| **t >= eight[7]).copied().unwrap_or(eight[7]);
                return Some((eight[0], last));
            }
        }
        None
    }
}

// The middle red, green and blue of a picture, each by itself (0..255).
fn middle_color(rgba: &[u8]) -> [f64; 3] {
    let mut counts = [[0u32; 256]; 3];
    for p in rgba.chunks_exact(4 * 4) {
        (0..3).for_each(|c| counts[c][usize::from(p[c])] += 1);
    }
    let half = (rgba.len() / 32) as u32;
    counts.map(|count| {
        let mut sum = 0;
        count.iter().position(|n| { sum += n; sum > half }).unwrap_or(0) as f64
    })
}

// Fine detail (what a blur takes away), compared with the picture's contrast.
fn sharpness(rgba: &[u8], width: usize, height: usize) -> f64 {
    let light = |x: usize, y: usize| luma(&rgba[(y * width + x) * 4..]) as i32;
    let spots = || (1..height.saturating_sub(1)).step_by(2).flat_map(|y| (1..width.saturating_sub(1)).step_by(2).map(move |x| (x, y)));
    let count = spots().count().max(1) as i64;
    let middle = (spots().map(|(x, y)| i64::from(light(x, y))).sum::<i64>() / count) as i32;
    let (mut detail, mut contrast) = (0i64, 0i64);
    for (x, y) in spots() {
        let here = light(x, y);
        detail += i64::from((4 * here - light(x - 1, y) - light(x + 1, y) - light(x, y - 1) - light(x, y + 1)).abs());
        contrast += i64::from((here - middle).abs());
    }
    detail as f64 / (contrast + 2 * count) as f64
}

// A color as CIE Lab: lightness 0..100, green-red, blue-yellow.
fn lab(color: [f64; 3]) -> [f64; 3] {
    let [r, g, b] = color.map(|v| ((v / 255.0 + 0.055) / 1.055).powf(2.4));
    let f = |v: f64| if v > 0.008856 { v.cbrt() } else { 7.787 * v + 16.0 / 116.0 };
    let (x, y, z) = (f((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.9505), f(0.2126 * r + 0.7152 * g + 0.0722 * b), f((0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.089));
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}

// ---------- Review: words on screen ----------

// The words of a text, plain: "Hear what matters." → hear, what, matters.
fn plain_words(text: &str) -> Vec<String> {
    text.to_lowercase().replace('’', "'").split(|c: char| !c.is_alphanumeric() && c != '\'').map(|w| w.replace('\'', "")).filter(|w| !w.is_empty()).collect()
}

fn same_word(a: &str, b: &str) -> bool {
    strsim::normalized_levenshtein(a, b) >= 0.75
}

// How much of a planned text was read (0..1), and the lines that hold it. A line belongs when half its words are the
// plan's, so a caption that shares "the" with it does not.
fn find_text<'a>(wanted: &[String], lines: &'a [TextLine]) -> (f64, Vec<&'a TextLine>) {
    let mine: Vec<(&TextLine, Vec<String>)> = lines
        .iter()
        .map(|line| (line, plain_words(&line.text)))
        .filter(|(_, words)| !words.is_empty() && words.iter().filter(|w| wanted.iter().any(|p| same_word(w, p))).count() * 2 >= words.len())
        .collect();
    let read = wanted.iter().filter(|p| mine.iter().any(|(_, words)| words.iter().any(|w| same_word(w, p)))).count() as f64 / wanted.len().max(1) as f64;
    // Letters set wide apart are read as one word, or as many.
    let joined = wanted.concat();
    if read < 1.0
        && let Some((close, line)) = lines.iter().map(|l| (strsim::normalized_levenshtein(&plain_words(&l.text).concat(), &joined), l)).max_by(|a, b| a.0.total_cmp(&b.0))
        && close > read.max(0.7)
    {
        return (close, vec![line]);
    }
    (read, mine.into_iter().map(|(line, _)| line).collect())
}

// The contrast of the words in a box (WCAG, 1..21): the box's pixels fall into two groups, the letters and what is
// behind them.
fn text_contrast(frame: &Frame, line: &TextLine) -> f64 {
    let (left, top) = (line.x.max(0.0) as u32, line.y.max(0.0) as u32);
    let (right, bottom) = (((line.x + line.width) as u32).min(frame.width), ((line.y + line.height) as u32).min(frame.height));
    let mut light: Vec<u8> = (top..bottom).flat_map(|y| (left..right).map(move |x| luma(&frame.pixels[((y * frame.width + x) * 4) as usize..]) as u8)).collect();
    if light.len() < 16 {
        return 21.0;
    }
    light.sort_unstable();
    // Where the two groups part (Otsu: the split that leaves each group most alike).
    let mut sums = vec![0f64];
    light.iter().for_each(|v| sums.push(sums[sums.len() - 1] + f64::from(*v)));
    let (count, all) = (light.len(), sums[light.len()]);
    let apart = |n: usize| (sums[n] / n as f64 - (all - sums[n]) / (count - n) as f64).powi(2) * n as f64 * (count - n) as f64;
    let split = (1..count).max_by(|a, b| apart(*a).total_cmp(&apart(*b))).unwrap_or(1);
    // Thin letters are mostly soft edge: their own tone is the far end of their group.
    let (dark, bright) = if split < count - split { (light[split / 5], light[(split + count) / 2]) } else { (light[split / 2], light[count - 1 - (count - split) / 5]) };
    let linear = |v: u8| ((f64::from(v) / 255.0 + 0.055) / 1.055).powf(2.4);
    (linear(bright) + 0.05) / (linear(dark) + 0.05)
}

// A planned text of a shot, as it was read.
struct ReadText {
    shot: usize,
    words: String,
    time: f64,
    read: f64, // the part of its words that was read
    said: String,
    size: f64, // its smallest line, as a part of the frame's short side
    contrast: f64,
    area: [f64; 4], // left, top, right, bottom, as parts of the frame
    followed: Option<Followed>,
}

// The part of the picture a phone app leaves free on an upright video: left, top, right, bottom.
const PHONE_SAFE: [f64; 4] = [0.05, 0.07, 0.94, 0.82];

// Read the planned words in the middle of each shot. Words that are not there yet (or gone) are looked for at more
// moments before they are called missing.
fn read_texts(input: &str, details: &video::VideoInfo, shots: &[ReviewShot], clear: &[[f64; 2]], fps: f64) -> Result<Vec<ReadText>> {
    let mut texts: Vec<ReadText> = Vec::new();
    for (n, shot) in shots.iter().enumerate() {
        for words in shot.text.iter().flat_map(|t| t.lines()).map(str::trim).filter(|t| looks_like_text(t)) {
            texts.push(ReadText { shot: n, words: words.into(), time: 0.0, read: 0.0, said: String::new(), size: 1.0, contrast: 21.0, area: [0.5; 4], followed: None });
        }
    }
    let width = frame_width(details, details.width.min(1280));
    let columns = (reel_width(details) / 2) as usize;
    for part in [0.5, 0.8, 0.3, 0.65, 0.92, 0.15] {
        let mut waiting: Vec<usize> = texts.iter().filter(|t| t.read < 0.9).map(|t| t.shot).collect();
        waiting.dedup();
        let times: Vec<f64> = waiting.iter().map(|n| clear[*n][0] + (clear[*n][1] - clear[*n][0]) * part).collect();
        for ((frame, time), shot) in frames_at(input, &times, width)?.zip(times).zip(waiting) {
            let Some(frame) = frame? else { continue };
            let lines = read_lines(&rgb_from(&frame.pixels), frame.width, frame.height)?;
            for text in texts.iter_mut().filter(|t| t.shot == shot && t.read < 0.9) {
                let (read, mine) = find_text(&plain_words(&text.words), &lines);
                if read <= text.read {
                    continue;
                }
                let (w, h) = (f64::from(frame.width), f64::from(frame.height));
                let most = |f: fn(&TextLine) -> f64, pick: fn(f64, f64) -> f64| mine.iter().map(|l| f(l)).reduce(pick).unwrap_or(0.0);
                let area = [most(|l| l.x, f64::min) / w, most(|l| l.y, f64::min) / h, most(|l| l.x + l.width, f64::max) / w, most(|l| l.y + l.height, f64::max) / h].map(|v| v.clamp(0.0, 1.0));
                *text = ReadText {
                    time,
                    read,
                    said: mine.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(" "),
                    size: most(|l| l.height, f64::min) / w.min(h),
                    contrast: mine.iter().map(|l| text_contrast(&frame, l)).fold(21.0, f64::min),
                    area,
                    followed: None,
                    words: std::mem::take(&mut text.words),
                    shot,
                };
                // Followed through the shot at the size the reel is read.
                let rows = (js_round(f64::from(columns as u32 * 2) * h / w / 2.0)) as usize;
                let light = light_of(&frame.pixels, frame.width as usize, frame.height as usize, columns, rows);
                let (left, top) = ((area[0] * columns as f64) as usize, (area[1] * rows as f64) as usize);
                let mut followed = Followed {
                    from: (shots[shot].start * fps).round() as usize,
                    to: (shots[shot].end * fps).round() as usize,
                    left,
                    top,
                    width: ((area[2] * columns as f64).ceil() as usize).min(columns) - left,
                    height: ((area[3] * rows as f64).ceil() as usize).min(rows) - top,
                    picture: Vec::new(),
                    shift: (0, 0),
                    seen: Vec::new(),
                };
                followed.picture = followed.part(&light, columns, rows, (0, 0)).unwrap_or_default();
                text.followed = Some(followed);
            }
        }
    }
    Ok(texts)
}

fn text_faults(reel: &Reel, shots: &[ReviewShot], texts: &[ReadText], upright: bool) -> Vec<Fault> {
    let mut faults = Vec::new();
    for (n, text) in texts.iter().enumerate() {
        let shot = &shots[text.shot];
        let words = &text.words;
        let whole = [shot.start, shot.end];
        if text.read < 0.5 {
            faults.push(fault("text-missing", "P1", Some(shot), whole, format!("\"{words}\" could not be read at any of 6 moments"), "look at the shot: put the text above the picture, make it bigger, or give it more contrast"));
            continue;
        }
        let run = text.followed.as_ref().map(|f| f.run_at(reel.frame(text.time))).unwrap_or((0, 0));
        let at = [reel.time(run.0), reel.time(run.1)];
        if text.read < 0.8 {
            faults.push(fault("text-wrong", "P1", Some(shot), at, format!("\"{words}\" reads as \"{}\"", text.said), "look at it: letters drawn by a picture model must be replaced by real text, and covered letters moved"));
        }
        // The box around a line is about 1.2 times the size of its letters.
        let size = text.size / 1.2;
        if size < SMALLEST_TEXT {
            faults.push(fault("text-small", "P1", Some(shot), at, format!("\"{words}\" is {}% of the short side: about {} px high on a phone", round_to(size * 100.0, 1), js_round(size * 390.0)), "make it at least 2.6% of the short side, with fewer words if it does not fit"));
        }
        let least = if size < 0.05 { 4.5 } else { 3.0 };
        if text.contrast < least {
            let level = if text.contrast < 3.0 { "P1" } else { "P2" };
            faults.push(fault("text-contrast", level, Some(shot), at, format!("\"{words}\" has a contrast of {}:1 with what is behind it ({least}:1 is readable)", round_to(text.contrast, 1)), "use a lighter or darker color, or put a shade behind it"));
        }
        let [left, top, right, bottom] = text.area;
        if left <= 0.004 || top <= 0.004 || right >= 0.996 || bottom >= 0.996 {
            faults.push(fault("text-cut-off", "P1", Some(shot), at, format!("\"{words}\" runs off the edge of the frame"), "make it smaller, break it into two lines, or move it in"));
        } else if upright && (left < PHONE_SAFE[0] || top < PHONE_SAFE[1] || right > PHONE_SAFE[2] || bottom > PHONE_SAFE[3]) {
            let side = if bottom > PHONE_SAFE[3] { "the caption and the account name" } else if top < PHONE_SAFE[1] { "the app's top bar" } else { "the app's buttons or the screen's edge" };
            faults.push(fault("text-unsafe", "P1", Some(shot), at, format!("\"{words}\" is where {side} cover it on a phone"), "keep words between 7% and 82% of the height, and 6% off the sides"));
        }
        // Reading time: half a second, and 0.3 s a word.
        let (shown, needed) = (at[1] - at[0], 0.5 + 0.3 * words.split_whitespace().count() as f64);
        let last = n == texts.len() - 1 && shot.end > reel.length() - 0.5;
        if shown < 0.85 * needed {
            let level = if shown < 0.5 * needed { "P0" } else { "P1" };
            faults.push(fault("text-too-fast", level, Some(shot), at, format!("\"{words}\" can be read for {} s and needs {} s", round_to(shown, 1), round_to(needed, 1)), "show it longer, or say it in fewer words"));
        } else if last && shown < 1.9 {
            faults.push(fault("last-text-short", "P1", Some(shot), at, format!("the film's last words can be read for {} s", round_to(shown, 1)), "hold the last words for 2 s or more"));
        }
    }
    faults
}

// ---------- Review: the sound ----------

const STEP: usize = sound::RATE as usize / 50; // the sound is measured every 20 ms

// What the review measures in a film's sound: levels in dB every 20 ms.
struct Heard {
    level: Vec<f64>,
    speech: Vec<f64>,        // only where speech is: 300 to 4000 Hz
    loud: Vec<f64>,          // LUFS over the last 0.4 s, every 0.1 s
    hits: Vec<(f64, f64)>,   // where a sound starts, and by how many dB it jumps
    lufs: f64,
    peak: f64,
    words: Vec<listen::Word>,
}

fn hear_film(input: &str, folder: &str) -> Result<Heard> {
    let channels = sound::decode(input, 0.0, None)?;
    let levels = |parts: &[&[f32]]| -> Vec<f64> {
        let count = parts[0].len().div_ceil(STEP);
        (0..count)
            .map(|n| {
                let power: f64 = parts.iter().map(|c| c[n * STEP..((n + 1) * STEP).min(c.len())].iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()).sum();
                10.0 * (power / (STEP * parts.len()) as f64).max(1e-10).log10()
            })
            .collect()
    };
    let level = levels(&[&channels[0], &channels[1]]);
    let mono: Vec<f32> = channels[0].iter().zip(&channels[1]).map(|(l, r)| (l + r) / 2.0).collect();
    let low = listen::low_pass(&mono, 300.0, sound::RATE);
    let speech: Vec<f32> = listen::low_pass(&mono, 4000.0, sound::RATE).iter().zip(&low).map(|(a, b)| a - b).collect();
    let speech = levels(&[&speech]);
    let mut meter = ebur128::EbuR128::new(2, sound::RATE, ebur128::Mode::I | ebur128::Mode::M | ebur128::Mode::TRUE_PEAK)?;
    let mut loud = Vec::new();
    for (left, right) in channels[0].chunks(STEP * 5).zip(channels[1].chunks(STEP * 5)) {
        meter.add_frames_planar_f32(&[left, right])?;
        loud.push(meter.loudness_momentary()?.max(-70.0));
    }
    let peak = 20.0 * meter.true_peak(0)?.max(meter.true_peak(1)?).max(1e-5).log10();
    // A hit: 10 dB louder than anything in the 0.2 s before it.
    let mut hits: Vec<(f64, f64)> = Vec::new();
    for n in 1..level.len() {
        let jump = level[n] - level[n.saturating_sub(10)..n].iter().copied().fold(-100.0, f64::max).max(-60.0);
        let time = n as f64 * 0.02;
        if jump >= 10.0 && level[n] > -35.0 && hits.last().is_none_or(|(at, _)| time - at > 0.15) {
            hits.push((time, jump));
        }
    }
    // The words, when Whisper is installed.
    let mut words = Vec::new();
    if is_model_installed("whisper") && level.iter().any(|l| *l > -50.0) {
        let file = file_in(folder, "words.json");
        match listen::transcribe(input, &file, "", "") {
            Ok(_) => words = listen::transcript_words(&read_json(&file)?, &file)?,
            Err(error) => warn(&format!("the words were not heard: {error}")),
        }
    }
    let lufs = meter.loudness_global()?;
    Ok(Heard { level, speech, loud, hits, lufs: if lufs.is_finite() { round_to(lufs, 1) } else { -70.0 }, peak: round_to(peak, 1), words })
}

fn sound_faults(heard: &Heard, shots: &[ReviewShot], length: f64) -> Vec<Fault> {
    let mut faults = Vec::new();
    let whole = [0.0, length];
    if heard.lufs <= -60.0 {
        return vec![fault("silent", "P1", None, whole, "the film has no sound to hear".into(), "give it a line, sounds, ambience or music")];
    }
    let shot_at = |time: f64| shots.iter().rev().find(|s| s.start <= time + 0.01);
    if heard.lufs < -17.0 || heard.lufs > -11.0 {
        let level = if heard.lufs < -20.0 || heard.lufs > -9.0 { "P1" } else { "P2" };
        faults.push(fault("loudness", level, None, whole, format!("{} LUFS: online video plays at about -14", heard.lufs), if heard.lufs < -14.0 { "turn the mix up" } else { "turn the mix down" }));
    }
    if heard.peak > -0.5 {
        let level = if heard.peak > 0.5 { "P1" } else { "P2" };
        faults.push(fault("clipping", level, None, whole, format!("the loudest moment is {} dB: above -1 it may crackle once uploaded", heard.peak), "turn down the loudest sound, or master the mix to a peak of -1 dB"));
    }
    // Silence. The film may ring out into its last 0.75 s.
    let quiet: Vec<usize> = (0..heard.level.len()).filter(|n| heard.level[*n] < -55.0).collect();
    for run in quiet.chunk_by(|a, b| b - a == 1) {
        let (from, to) = (run[0] as f64 * 0.02, ((run[run.len() - 1] + 1) as f64 * 0.02).min(length));
        let shot = shot_at(from + 0.05);
        let meant = shot.and_then(|s| s.hold).map_or(0.0, |hold| hold + 0.1) + if to > length - 0.1 { 0.75 } else { 0.0 };
        if to - from >= 1.0 && to - from > meant {
            faults.push(fault("silence", "P1", shot, [from, to], format!("{} s with no sound at all", round_to(to - from, 1)), "give the place ambience, or let a sound run over the cut; a silence that is meant needs a `hold`"));
        }
    }
    // A sound that is still loud on the last frame was cut, not ended.
    let count = heard.level.len();
    if count > 60 {
        let average = |part: &[f64]| 10.0 * (part.iter().map(|l| 10f64.powf(l / 10.0)).sum::<f64>() / part.len() as f64).log10();
        // The very last 20 ms may be the sound format's own padding.
        let (end, before) = (average(&heard.level[count - 5..count - 2]), average(&heard.level[count - 60..count - 5]));
        if end > -32.0 && end > before - 6.0 {
            faults.push(fault("sound-cut-off", "P1", shots.last(), [length - 0.1, length], format!("the sound is still at {} dB when the film ends", js_round(end)), "let the music end or fade out over the last second"));
        }
    }
    // Speech goes up and down all the time (its level falls 20 dB and more between sounds). What plays under it fills
    // those gaps: at a fall of 11 dB the voice is about 8 dB above the rest, at 10 dB about 6 dB.
    for sentence in listen::sentences(&heard.words) {
        let part = (sentence.start * 50.0) as usize..((sentence.end * 50.0) as usize).min(heard.speech.len());
        if part.len() < 50 || sentence.text.split_whitespace().count() < 3 {
            continue;
        }
        let mut levels = heard.speech[part].to_vec();
        levels.sort_by(f64::total_cmp);
        let fall = levels[levels.len() * 85 / 100] - levels[levels.len() / 10];
        if fall < 11.0 {
            let level = if fall < 10.0 { "P1" } else { "P2" };
            faults.push(fault("voice-buried", level, shot_at((sentence.start + sentence.end) / 2.0), [sentence.start, sentence.end], format!("\"{}\": the sound falls only {} dB between its syllables, so something almost as loud plays under it (a clear voice falls 12 or more)", short(&sentence.text, 40), round_to(fall, 1)), "turn the music down under the voice (duck it), or the voice up"));
        }
    }
    if let Some(word) = heard.words.last().filter(|w| w.end >= length - 0.05 && heard.level.len() > 6 && heard.level[heard.level.len() - 6..heard.level.len() - 2].iter().any(|l| *l > -35.0)) {
        faults.push(fault("voice-cut", "P1", shots.last(), [word.start, length], format!("the film ends on the word \"{}\"", word.word), "let the last shot run until the line is over"));
    }
    faults
}

// The start of a text, with "..." when it is longer.
fn short(text: &str, most: usize) -> String {
    if text.chars().count() <= most { text.into() } else { format!("{}...", text.chars().take(most.saturating_sub(3)).collect::<String>().trim_end()) }
}

// ---------- Review: the pictures to look at ----------

const PAGE: u32 = 1544; // the widest and highest a review picture is: an agent sees it at its own size

// Boards of tiles, `columns` wide, on as many pages as they need. The first page is <name>.png, then <name>-2.png.
fn pages(tiles: &[Tile], columns: usize, folder: &str, name: &str, title: &str) -> Result<Vec<String>> {
    let tall = tiles.iter().map(|t| t.height).max().unwrap_or(1) + 30;
    let on_page = columns * ((PAGE - 40) / tall).max(1) as usize;
    let mut files = Vec::new();
    for (n, page) in tiles.chunks(on_page).enumerate() {
        let file = file_in(folder, &if n == 0 { format!("{name}.png") } else { format!("{name}-{}.png", n + 1) });
        let of = if tiles.len() > on_page { format!("   ({} of {})", n + 1, tiles.len().div_ceil(on_page)) } else { String::new() };
        board(page, columns, &file, Some(&format!("{title}{of}")))?;
        files.push(file);
    }
    Ok(files)
}

// The frames each review picture shows: (frame, label) for shots.png, cuts.png and phone.png.
struct Plan {
    shots: Vec<(usize, String)>,
    cuts: Vec<(usize, String)>,
    phone: Vec<(usize, String)>,
    wide: [u32; 3], // how wide a tile of each is
    columns: [usize; 3],
}

const CUT_TILES: usize = 8;

impl Plan {
    fn new(shots: &[ReviewShot], clear: &[[f64; 2]], fps: f64, count: usize, upright: bool) -> Plan {
        let at = |time: f64| ((time * fps + 0.01).floor().max(0.0) as usize).min(count.saturating_sub(1));
        let (wide, columns) = if upright { ([244, 184, 380], [6, CUT_TILES, 4]) } else { ([376, 184, 390], [4, CUT_TILES, 3]) };
        let mut plan = Plan { shots: Vec::new(), cuts: Vec::new(), phone: Vec::new(), wide, columns };
        let letters = (f64::from(wide[0]) / 7.2) as usize;
        // The phone picture shows up to 12 shots, spread over the film.
        let every = shots.len().div_ceil(12).max(1);
        for (n, shot) in shots.iter().enumerate() {
            let [from, to] = clear[n];
            let middle = at((from + to) / 2.0);
            plan.shots.push((at(from), format!("{} starts {}", short(&shot.id, 20), format_time(from))));
            let see = if shot.see.is_empty() { String::new() } else { format!(": {}", shot.see) };
            plan.shots.push((middle, short(&format!("{}{see}", short(&shot.id, 20)), letters)));
            if n % every == 0 {
                plan.phone.push((middle, short(&shot.id, 30)));
            }
            let Some(next) = shots.get(n + 1) else { continue };
            let (first, last) = (at(next.start.min(shot.end) + 0.5 / fps), at(shot.end.max(next.start) + 0.5 / fps));
            if last > first + 1 {
                // A transition: 8 moments across it.
                for k in 0..CUT_TILES {
                    let frame = (first as f64 - 2.0 + (last - first + 4) as f64 * k as f64 / (CUT_TILES - 1) as f64).max(0.0) as usize;
                    plan.cuts.push((frame.min(count - 1), format!("{} {:.2}", if k < CUT_TILES / 2 { short(&shot.id, 14) } else { short(&next.id, 14) }, frame as f64 / fps)));
                }
            } else {
                for k in [-10i64, -3, -2, -1, 0, 1, 2, 10] {
                    let label = if k < 0 { format!("{} {k}f", short(&shot.id, 16)) } else { format!("{} +{k}f", short(&next.id, 16)) };
                    plan.cuts.push(((last as i64 + k).clamp(0, count as i64 - 1) as usize, label));
                }
            }
        }
        plan
    }

    // Every frame to keep, and how wide.
    fn keep(&self) -> HashMap<usize, u32> {
        let mut keep = HashMap::new();
        for (tiles, wide) in [&self.shots, &self.cuts, &self.phone].into_iter().zip(self.wide) {
            for (frame, _) in tiles {
                let most = keep.entry(*frame).or_insert(0);
                *most = wide.max(*most);
            }
        }
        keep
    }

    fn save(&self, reel: &Reel, folder: &str, upright: bool) -> Result<Answer> {
        let mut kept: Vec<usize> = reel.kept.keys().copied().collect();
        kept.sort_unstable();
        let mut pictures = Answer::new();
        let mut more = Vec::new();
        for (n, (name, tiles, title)) in [
            ("shots", &self.shots, "Every shot: its start and its middle"),
            ("cuts", &self.cuts, "Every cut: frame by frame across it"),
            ("phone", &self.phone, if upright { "As big as on a phone (outside the lines, the app covers the picture)" } else { "As big as on a phone held upright" }),
        ]
        .into_iter()
        .enumerate()
        {
            let mut shown = Vec::new();
            for (frame, label) in tiles {
                // A video with fewer frames than it says shows the last one it has.
                let Some(picture) = reel.kept.get(frame).or_else(|| kept.last().and_then(|last| reel.kept.get(last))) else { continue };
                let mut tile = tile_of(picture, self.wide[n], label.clone());
                if n == 2 && upright {
                    let (width, height) = (tile.width as f32, tile.height as f32);
                    let [left, top, right, bottom] = PHONE_SAFE.map(|v| v as f32);
                    draw_on_frame(&mut tile.pixels, tile.width, tile.height, |canvas| {
                        let mut paint = Paint::default();
                        paint.set_style(PaintStyle::Stroke).set_stroke_width(1.0).set_color(skia_safe::Color::from_argb(200, 255, 60, 160));
                        canvas.draw_rect(Rect::new(left * width, top * height, right * width, bottom * height), &paint);
                    })?;
                }
                shown.push(tile);
            }
            if shown.is_empty() {
                continue;
            }
            let files = pages(&shown, self.columns[n], folder, name, title)?;
            pictures.insert(name.into(), json!(files[0]));
            more.extend_from_slice(&files[1..]);
        }
        if !more.is_empty() {
            pictures.insert("more".into(), json!(more));
        }
        Ok(pictures)
    }
}

// The film as a timeline: shots, faults, the words, what starts, what sounds under them and the loudness, with every
// cut as a line through all of it.
fn draw_timeline(output: &str, shots: &[ReviewShot], heard: Option<&Heard>, faults: &[Fault], length: f64) -> Result<()> {
    const LEFT: f64 = 112.0;
    let width = f64::from(PAGE);
    let seconds = (width - LEFT - 12.0) / length.max(0.1);
    let x = |time: f64| LEFT + time.clamp(0.0, length) * seconds;
    let marked: Vec<&Fault> = faults.iter().filter(|f| f.at[1] - f.at[0] < 0.9 * length).collect();
    let shots_top = 34.0;
    let faults_top = shots_top + 46.0;
    let voice_top = faults_top + 14.0 + 17.0 * marked.len().clamp(1, 8) as f64;
    let (hits_top, bed_top, loud_top) = (voice_top + 62.0, voice_top + 126.0, voice_top + 190.0);
    let bottom = if heard.is_some() { loud_top + 170.0 } else { voice_top + 40.0 };
    let mut surface = new_surface(PAGE, (bottom + 30.0) as u32)?;
    let canvas = surface.canvas();
    canvas.clear(parse_color("#191919")?);
    let write = |text: &str, x: f64, y: f64, size: f64, color: &str| -> Result<f64> {
        let style = TextStyle { size: Some(size), weight: Some(Weight::Number(500.0)), color: Some(color.into()), ..Default::default() };
        draw_text(canvas, text, x, y, &style)?;
        Ok(measure_text(text, &style).width)
    };
    let fill = |color: &str, left: f64, top: f64, right: f64, bottom: f64| -> Result<()> {
        let mut paint = Paint::default();
        paint.set_anti_alias(true).set_color(parse_color(color)?);
        canvas.draw_rect(Rect::new(left as f32, top as f32, right as f32, bottom as f32), &paint);
        Ok(())
    };
    const INK: &str = "#e8e8e4";
    const SOFT: &str = "#a3a29c";
    // The seconds.
    let step = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0].into_iter().find(|s| s * seconds >= 60.0).unwrap_or(600.0);
    for n in 0..=(length / step) as usize {
        let time = n as f64 * step;
        fill("#2c2c2a", x(time), shots_top, x(time) + 1.0, bottom)?;
        write(&format!("{time} s"), x(time) + 3.0, 10.0, 12.0, SOFT)?;
    }
    write("shots", 10.0, shots_top + 9.0, 14.0, INK)?;
    for (n, shot) in shots.iter().enumerate() {
        fill(if n % 2 == 0 { "#4a4a46" } else { "#383835" }, x(shot.start), shots_top, x(shot.end) - 1.0, shots_top + 32.0)?;
        let room = ((x(shot.end) - x(shot.start) - 8.0) / 7.5) as usize;
        if room >= 2 {
            write(&short(&shot.id, room.max(3)), x(shot.start) + 5.0, shots_top + 9.0, 13.0, INK)?;
        }
    }
    write("faults", 10.0, faults_top + 4.0, 14.0, INK)?;
    if marked.is_empty() {
        write("none with a place in time", LEFT + 4.0, faults_top + 5.0, 12.0, SOFT)?;
    }
    for (n, fault) in marked.iter().enumerate() {
        let y = faults_top + 5.0 + 17.0 * (n % 8) as f64;
        let color = if fault.level == "P0" { "#d03b3b" } else if fault.level == "P1" { "#ec835a" } else { "#8f8e88" };
        fill(color, x(fault.at[0]), y + 1.0, x(fault.at[1]).max(x(fault.at[0]) + 4.0), y + 13.0)?;
        let label = format!("{} {}", fault.level, fault.code);
        let right = x(fault.at[1]).max(x(fault.at[0]) + 4.0) + 5.0;
        let place = if right + label.len() as f64 * 7.0 > width { x(fault.at[0]) - label.len() as f64 * 7.0 - 4.0 } else { right };
        write(&label, place, y, 12.0, INK)?;
    }
    if let Some(heard) = heard {
        write("words heard", 10.0, voice_top + 12.0, 14.0, INK)?;
        let mut free = 0.0;
        for word in &heard.words {
            fill("#3987e5", x(word.start), voice_top + 4.0, x(word.end) - 1.0, voice_top + 18.0)?;
            if x(word.start) >= free {
                free = x(word.start) + write(&word.word, x(word.start), voice_top + 22.0, 12.0, INK)? + 5.0;
            }
        }
        if heard.words.is_empty() {
            write(if is_model_installed("whisper") { "no speech" } else { "not listened to: whisper is not installed" }, LEFT + 4.0, voice_top + 5.0, 12.0, SOFT)?;
        }
        write("sounds start", 10.0, hits_top + 22.0, 14.0, INK)?;
        for (time, jump) in &heard.hits {
            fill("#c98500", x(*time), hits_top + 50.0 - (jump.min(45.0) + 4.0), x(*time) + 2.0, hits_top + 50.0)?;
        }
        // Music and ambience: what still sounds when the words and hits are left out (the quietest fifth of each 0.6 s).
        write("under them", 10.0, bed_top + 22.0, 14.0, INK)?;
        let bed = |n: usize| {
            let mut near = heard.level[n.saturating_sub(15)..(n + 15).min(heard.level.len())].to_vec();
            near.sort_by(f64::total_cmp);
            near[near.len() / 5]
        };
        for n in (0..heard.level.len()).step_by(2) {
            let tall = ((bed(n) + 60.0) / 60.0).clamp(0.0, 1.0) * 50.0;
            let time = n as f64 * 0.02;
            fill("#199e70", x(time), bed_top + 52.0 - tall, x(time + 0.04) + 0.5, bed_top + 52.0)?;
        }
        // Loudness, -50 to 0 LUFS.
        let y = |lufs: f64| loud_top + 6.0 - lufs.clamp(-50.0, 0.0) * 3.0;
        write("loudness", 10.0, loud_top + 20.0, 14.0, INK)?;
        write(&format!("{} LUFS", heard.lufs), 10.0, loud_top + 40.0, 13.0, SOFT)?;
        write(&format!("peak {} dB", heard.peak), 10.0, loud_top + 58.0, 13.0, SOFT)?;
        for (lufs, color) in [(-14.0, "#77766f"), (-30.0, "#383835"), (-50.0, "#383835")] {
            fill(color, LEFT, y(lufs), width - 12.0, y(lufs) + 1.0)?;
            write(&format!("{lufs}"), LEFT - 28.0, y(lufs) - 7.0, 12.0, SOFT)?;
        }
        let mut line = skia_safe::PathBuilder::new();
        for (n, lufs) in heard.loud.iter().enumerate() {
            let point = (x((n + 1) as f64 * 0.1) as f32, y(*lufs) as f32);
            if n == 0 { line.move_to(point) } else { line.line_to(point) };
        }
        let mut paint = Paint::default();
        paint.set_anti_alias(true).set_style(PaintStyle::Stroke).set_stroke_width(2.0).set_color(parse_color(INK)?);
        canvas.draw_path(&line.detach(), &paint);
    }
    let line = if shots.len() > 30 { "#ffffff40" } else { "#ffffff80" };
    for shot in shots.iter().skip(1) {
        fill(line, x(shot.start), shots_top, x(shot.start) + 1.0, bottom)?;
    }
    save_canvas(&mut surface, output, 0)
}

// ---------- Review: a film, and a take ----------

// Stretches of numbers in a row (from, to) for which `test` is true.
fn stretches(from: usize, to: usize, test: impl Fn(usize) -> bool) -> Vec<(usize, usize)> {
    let hits: Vec<usize> = (from..to).filter(|n| test(*n)).collect();
    hits.chunk_by(|a, b| b - a == 1).map(|run| (run[0], run[run.len() - 1] + 1)).collect()
}

// What is wrong with the picture of a film. plan_end: where the plan ends (None: the shots are the cuts that were found).
fn picture_faults(reel: &Reel, shots: &[ReviewShot], clear: &[[f64; 2]], plan_end: Option<f64>, texts: &[ReadText]) -> Vec<Fault> {
    let mut faults = Vec::new();
    let count = reel.frames.len();
    let frame = 1.0 / reel.fps;
    let shot_at = |time: f64| shots.iter().rev().find(|s| s.start <= time + 0.5 * frame).or(shots.first());
    let held = |shot: Option<&ReviewShot>| shot.and_then(|s| s.hold).unwrap_or(0.0) + 0.1;
    if let Some(end) = plan_end.filter(|end| (end - reel.length()).abs() > 0.15) {
        faults.push(fault("length-off", "P1", None, [end.min(reel.length()), end.max(reel.length())], format!("the picture is {} s long and the plan {} s", round(reel.length()), round(end)), "render again, or correct the plan's times"));
    }
    // The first thing a viewer sees.
    let begin = reel.frame(0.3).max(1).min(count);
    let empty = reel.frames.iter().take_while(|f| f.black() || f.flat()).count();
    let opens_empty = empty >= begin;
    if opens_empty {
        let until = reel.time(empty);
        faults.push(fault("empty-opening", "P1", shots.first(), [0.0, until], format!("the first {} s show an empty frame, which is also what a feed shows before it plays", round(until)), "start on the picture: no fade in from black, and no title that waits"));
    }
    // A shot with a `hold` may be black for that long. It excuses its own frames, not black that goes on in the next shot.
    let mut black: Vec<bool> = reel.frames.iter().map(ReelFrame::black).collect();
    for (n, shot) in shots.iter().enumerate().filter(|(_, s)| s.hold.is_some()) {
        let until = shots.get(n + 1).map_or(count, |next| reel.frame(next.start));
        for (from, to) in reel.runs(reel.frame(shot.start), until, ReelFrame::black).into_iter().filter(|(from, to)| reel.time(to - from) <= held(Some(shot))) {
            black[from..to].fill(false);
        }
    }
    for (from, to) in stretches(0, count, |n| black[n]) {
        let (at, seconds) = ([reel.time(from), reel.time(to)], reel.time(to - from));
        let shot = shot_at(at[0]);
        // A film may end in black for a second.
        if seconds < if to == count { 1.2 } else { 0.4 } || (from == 0 && opens_empty && seconds < 1.0) {
            continue;
        }
        faults.push(fault("black", if seconds >= 1.0 { "P0" } else { "P1" }, shot, at, format!("black for {} s", round(seconds)), "give the shot a picture, or cut the time out; black that is meant needs a `hold`"));
    }
    for (from, to) in reel.strays() {
        let inside = |s: &[ReviewShot]| s[1].start < s[0].end - 1.5 * frame && reel.time(from) >= s[1].start - frame && reel.time(to) <= s[0].end + frame;
        if !shots.windows(2).any(inside) {
            faults.push(fault("flash-frame", "P1", shot_at(reel.time(from)), [reel.time(from), reel.time(to)], format!("{} frame{} of another picture", to - from, if to - from == 1 { "" } else { "s" }), "trim the clip there: a cut that is a frame off shows the wrong shot"));
        }
    }
    for (n, shot) in shots.iter().enumerate() {
        let (from, to) = (reel.frame(clear[n][0]), reel.frame(clear[n][1]).max(reel.frame(clear[n][0]) + 1).min(count));
        if from >= to {
            continue;
        }
        let black = |run: &(usize, usize)| reel.frames[run.0].black() || (run.0 == 0 && opens_empty && reel.time(run.1) < 1.0);
        // Nothing changes for too long; or footage that stops dead before its shot is over.
        let limit = held(Some(shot)).max(DEAD_TIME);
        for run in reel.still(from, to).into_iter().filter(|run| reel.time(run.1 - run.0) > limit && !black(run)) {
            let hold = shot.hold.map_or(String::new(), |h| format!(" (`hold` is {h} s)"));
            faults.push(fault("frozen", "P1", Some(shot), [reel.time(run.0), reel.time(run.1)], format!("nothing changes for {} s{hold}", round_to(reel.time(run.1 - run.0), 1)), "shorten the shot, move the camera or something in it, or say how long it is meant to stand still with `hold`"));
        }
        if let Some(run) = reel.stops(from, to).filter(|run| reel.time(run.1 - run.0) > held(Some(shot)).max(0.5) && !black(run) && !faults.iter().any(|f| f.code == "frozen" && f.shot.as_deref() == Some(&shot.id))) {
            faults.push(fault("frozen", "P1", Some(shot), [reel.time(run.0), reel.time(run.1)], format!("the picture moves, then stops dead for {} s", round_to(reel.time(run.1 - run.0), 1)), "the clip is shorter than its shot: shorten the shot, slow the clip down, or use a longer take"));
        }
        // Too dark to see: even its brightest spots are dark. A card with words is not (its words were read).
        let mut bright: Vec<u8> = reel.frames[from..to].iter().step_by(3).map(|f| f.bright(0.003)).collect();
        bright.sort_unstable();
        let middle = bright[bright.len() / 2];
        if middle < 40 && reel.time(to - from) >= 0.5 && !reel.frames[(from + to) / 2].black() && !reel.frames[(from + to) / 2].flat() && !texts.iter().any(|t| t.shot == n && t.read >= 0.5) {
            faults.push(fault("too-dark", "P1", Some(shot), clear[n], format!("the brightest parts are at {}% of white", js_round(f64::from(middle) / 2.55)), "light the subject, or raise the exposure: on a phone in daylight this is a black screen"));
        }
        if let Some((a, b)) = reel.flicker(from, to) {
            faults.push(fault("flicker", "P1", Some(shot), [reel.time(a), reel.time(b)], "the light goes up and down more than 4 times a second".into(), "use another take, or smooth it; a strobe that is meant can hurt viewers"));
        }
    }
    // Cuts where the plan has none (well over the size at which one is found: a planned pop or flash is smaller).
    if plan_end.is_some() {
        for cut in reel.meter.cuts(UNPLANNED).into_iter().map(|f| reel.time(f)) {
            let near = shots.windows(2).any(|s| cut >= s[0].end.min(s[1].start) - 2.5 * frame && cut <= s[0].end.max(s[1].start) + 2.5 * frame);
            // The edges of a stray frame or a black stretch are that fault, not another one.
            let known = faults.iter().any(|f| ["flash-frame", "black", "empty-opening"].contains(&f.code) && f.at.iter().any(|at| (at - cut).abs() < 0.2));
            if !near && !known && !reel.small_part(cut) && cut > 0.1 && cut < reel.length() - 0.05 {
                faults.push(fault("unplanned-cut", "P1", shot_at(cut), [cut, cut], format!("the picture changes at {} s, inside the shot", round(cut)), "look at the shot: the take has a cut in it (trim to one side of it), or the plan's times are off"));
            }
        }
    }
    faults
}

const UNPLANNED: f64 = 0.45;
const UNRELATED: f64 = 0.05; // SigLIP: under this, words and a picture have nothing to do with each other (0.07 to 0.22 when they do)

// Hard cuts between two views that hardly differ (a jump cut), or two views of one place in other colors.
fn neighbour_faults(reel: &Reel, shots: &[ReviewShot], vectors: Option<&[Vec<f32>]>) -> Vec<Fault> {
    let mut faults = Vec::new();
    for (n, pair) in shots.windows(2).enumerate() {
        let cut = reel.frame(pair[1].start);
        if pair[0].end > pair[1].start + 1.5 / reel.fps || cut < 6 || cut + 6 >= reel.frames.len() {
            continue;
        }
        // The frame where the picture changes most is the cut (a plan's time may be a frame or two off).
        let change = |frame: usize| reel.frames[frame].change(&reel.frames[frame - 1]);
        let cut = (cut - 2..=cut + 2).max_by(|a, b| change(*a).total_cmp(&change(*b))).unwrap_or(cut);
        let usual = (change(cut - 2) + change(cut - 3) + change(cut + 2) + change(cut + 3)) / 4.0;
        let (a, b) = (&reel.frames[cut - 1], &reel.frames[cut]);
        let at = [reel.time(cut), reel.time(cut)];
        let light = |s: &ReelFrame| s.cells.iter().map(|c| f32::from(*c)).collect::<Vec<_>>();
        let (la, lb) = (light(a), light(b));
        // Cards share an empty ground; a picture has detail everywhere.
        let middle = a.bright(0.5);
        let detailed = a.cells.iter().filter(|c| c.abs_diff(middle) > 8).count() * 2 > a.cells.len();
        let moved = a.cells.iter().zip(&b.cells).filter(|(a, b)| a.abs_diff(**b) > 12).count() as f64 / a.cells.len() as f64;
        let same_view = detailed && alike(&la, &lb) > 0.85;
        if same_view && moved > 0.06 && change(cut) > 3.0 * usual {
            faults.push(fault("jump-cut", "P1", Some(&pair[1]), at, format!("the shot before it has almost the same view: {}% of the picture jumps", js_round(moved * 100.0)), "change the size or the angle clearly, put another shot between them, or join them into one"));
        }
        let similar: f64 = vectors.map_or(0.0, |v| v[n].iter().zip(&v[n + 1]).map(|(a, b)| f64::from(a * b)).sum());
        let ([_, a1, b1], [_, a2, b2]) = (lab(a.color), lab(b.color));
        let apart = (a1 - a2).hypot(b1 - b2);
        // Two parts of one place may have other colors; one view may not.
        if (same_view && apart > 10.0) || (detailed && similar > 0.8 && apart > 15.0) {
            faults.push(fault("color-jump", if same_view { "P1" } else { "P2" }, Some(&pair[1]), at, format!("it looks like the same scene as the shot before, in other colors ({} apart; under 5 is not seen)", js_round(apart)), "grade the two shots to match, or make one again with the other as its reference"));
        }
    }
    faults
}

// A shot whose picture fits what another shot should show better than what it should show itself.
fn see_faults(shots: &[ReviewShot], vectors: &[Vec<f32>], clear: &[[f64; 2]]) -> Result<Vec<Fault>> {
    let described: Vec<usize> = (0..shots.len()).filter(|n| !shots[*n].see.trim().is_empty()).collect();
    if described.len() < 3 {
        return Ok(Vec::new());
    }
    forget_model("vision", "vision");
    let words = words_vectors(&described.iter().map(|n| shots[*n].see.as_str()).collect::<Vec<_>>())?;
    let fits = |picture: usize, see: usize| vectors[described[picture]].iter().zip(&words[see]).map(|(a, b)| f64::from(a * b)).sum::<f64>();
    let mut faults = Vec::new();
    for (k, n) in described.iter().enumerate() {
        // Compared with how well the other pictures fit these words: some words fit every picture.
        let others = (0..described.len()).filter(|o| *o != k).map(|o| fits(o, k));
        let usual = others.clone().sum::<f64>() / (described.len() - 1) as f64;
        if fits(k, k) < (usual - 0.02).max(UNRELATED) {
            let better = (0..described.len()).filter(|o| *o != k).max_by(|a, b| fits(*a, k).total_cmp(&fits(*b, k))).unwrap_or(k);
            faults.push(fault("see-mismatch", "P2", Some(&shots[*n]), clear[*n], if fits(better, k) > fits(k, k) { format!("\"{}\" fits \"{}\" better than this shot", short(&shots[*n].see, 60), shots[described[better]].id) } else { format!("the picture does not look like \"{}\"", short(&shots[*n].see, 60)) }, "look at it: does a stranger see what `see` says?"));
        }
    }
    Ok(faults)
}

/// Review a finished film against its plan. Writes shots.png (the start and middle of every shot), cuts.png (frame by
/// frame across every cut), phone.png (the film as big as on a phone) and timeline.png (words, sounds and loudness
/// against the cuts) into `folder`, and measures what is wrong. With no shots, the cuts that are found divide the film.
/// Answers { pictures, faults: [{ code, level, shot, at, evidence, fix }], unseen }.
pub fn review_cut(video: &str, shots: &[ReviewShot], folder: &str) -> Result<Value> {
    let details = require_video(&require_file(video)?)?;
    fs::create_dir_all(folder)?;
    let fps = steady_fps(video)?;
    let rate = fps.unwrap_or(if details.fps > 0.0 { details.fps } else { 30.0 });
    let length = shown_length(video, &details);
    let planned = !shots.is_empty();
    let plan_end = shots.last().map(|s| s.end);
    let shots: Vec<ReviewShot> = if planned {
        shots.iter().filter(|s| s.start < length - 0.5 / rate).cloned().collect() // a plan may go on after the film ends
    } else {
        let mut edges = vec![0.0];
        edges.extend(scenes(video, 0.3)?.cuts.into_iter().filter(|c| *c < length));
        edges.push(length);
        edges.windows(2).enumerate().map(|(n, pair)| ReviewShot { id: format!("{}", n + 1), start: pair[0], end: pair[1], ..Default::default() }).collect()
    };
    let shots = shots.as_slice();
    if shots.is_empty() {
        bail!("The film ends ({length} s) before the plan's first shot starts.");
    }
    if let Some(shot) = shots.iter().find(|s| s.end <= s.start) {
        bail!("Shot \"{}\" ends ({}) before it starts ({}).", shot.id, shot.end, shot.start);
    }
    // The part of each shot with no transition over it.
    let clear: Vec<[f64; 2]> = (0..shots.len())
        .map(|n| {
            let from = if n > 0 { shots[n].start.max(shots[n - 1].end) } else { shots[n].start };
            let to = shots.get(n + 1).map_or(shots[n].end, |next| shots[n].end.min(next.start));
            if to > from { [from, to] } else { [shots[n].start, shots[n].end] }
        })
        .collect();
    let upright = f64::from(details.height) > 1.5 * f64::from(details.width);
    let mut unseen: Vec<String> = Vec::new();
    let has_text = shots.iter().any(|s| s.text.as_ref().is_some_and(|t| !t.trim().is_empty()));
    let plan = Plan::new(shots, &clear, rate, (length * rate).round().max(1.0) as usize, upright);
    // The sound is heard while the picture is looked at: first the words on screen, then every frame (where the words are
    // followed).
    let (heard, looked) = std::thread::scope(|scope| {
        let sound = details.has_audio.then(|| scope.spawn(|| hear_film(video, folder)));
        let look = || -> Result<(Vec<ReadText>, Reel)> {
            let mut texts = if has_text && is_model_installed("read") { read_texts(video, &details, shots, &clear, rate)? } else { Vec::new() };
            let mut followed: Vec<Followed> = texts.iter_mut().filter_map(|t| t.followed.take()).collect();
            let reel = Reel::read(video, &details, fps, &plan.keep(), &mut followed)?;
            let mut followed = followed.into_iter();
            for text in texts.iter_mut().filter(|t| t.read > 0.0) {
                text.followed = followed.next();
            }
            Ok((texts, reel))
        };
        let looked = look();
        (sound.map(|s| s.join().unwrap_or_else(|_| Err(anyhow!("The sound check stopped.")))).transpose(), looked)
    });
    let (heard, (texts, reel)) = (heard?, looked?);

    let mut faults = picture_faults(&reel, shots, &clear, plan_end, &texts);
    faults.extend(text_faults(&reel, shots, &texts, upright));
    // What each shot's middle shows, when the vision model is installed.
    let vectors = if is_model_installed("vision") && shots.len() > 1 {
        let middles: Vec<&RgbaImage> = plan.shots.iter().skip(1).step_by(2).map(|(frame, _)| reel.kept.get(frame).or_else(|| reel.kept.values().next()).context("No frame was kept.")).collect::<Result<_>>()?;
        Some(vision_vectors(&middles)?)
    } else {
        unseen.push(format!("whether neighbouring shots match in color, and whether each fits its `see`: {CLI} install vision measures both"));
        None
    };
    faults.extend(neighbour_faults(&reel, shots, vectors.as_deref()));
    if let Some(vectors) = &vectors {
        faults.extend(see_faults(shots, vectors, &clear)?);
    }
    match &heard {
        Some(heard) => faults.extend(sound_faults(heard, shots, length)),
        None => faults.push(fault("silent", "P1", None, [0.0, length], "the file has no sound".into(), "give it a line, sounds, ambience or music")),
    }
    faults.sort_by(|a, b| a.level.cmp(b.level).then(a.at[0].total_cmp(&b.at[0])));

    let mut pictures = plan.save(&reel, folder, upright)?;
    let timeline = file_in(folder, "timeline.png");
    draw_timeline(&timeline, shots, heard.as_ref(), &faults, length)?;
    pictures.insert("timeline".into(), json!(timeline));

    if let Some(why) = reading_left_out() {
        unseen.push(format!("whether the words on screen are there, big enough, readable and long enough. {why}"));
    } else if shots.iter().filter_map(|s| s.text.as_ref()).flat_map(|t| t.lines()).any(|t| !t.trim().is_empty() && !looks_like_text(t)) {
        unseen.push("words on screen in this alphabet: read them in phone.png".into());
    } else if !planned {
        unseen.push("words on screen and shots held on purpose: give the plan (--shots) to have them checked".into());
    }
    if details.has_audio && !is_model_installed("whisper") {
        unseen.push(format!("whether the voice is covered or cut: {CLI} install speech hears the words"));
    }
    unseen.push("whether a stranger understands each shot, whether the right thing moves, hands and faces, lip sync, whether each sound fits what is seen, and whether the story lands: look at the pictures".into());
    Ok(json!({ "pictures": pictures, "faults": faults, "unseen": unseen }))
}

/// Review one take (a generated clip), against the still it was made from when there is one: black, frozen or flickering
/// stretches, a cut nobody asked for, a picture that gets soft, and one that leaves the still. Writes a strip of the take
/// next to it (<clip>-review.png), or into `folder`. Answers { duration, use, strip, faults, unseen }; `use` is the part
/// between its bad ends.
pub fn review_clip(clip: &str, still: Option<&str>) -> Result<Value> {
    review_take(clip, still, None)
}

fn review_take(clip: &str, still: Option<&str>, folder: Option<&str>) -> Result<Value> {
    let details = require_video(&require_file(clip)?)?;
    let fps = steady_fps(clip)?;
    let rate = fps.unwrap_or(if details.fps > 0.0 { details.fps } else { 30.0 });
    let count = ((picture_length(clip) * rate).round() as usize).max(1);
    // 8 frames for the strip, from the first to the last.
    let shown: Vec<usize> = (0..CUT_TILES).map(|n| n * (count - 1) / (CUT_TILES - 1)).collect();
    let keep = shown.iter().map(|n| (*n, 376)).collect();
    let reel = Reel::read(clip, &details, fps, &keep, &mut [])?;
    let count = reel.frames.len();
    let whole = [0.0, reel.length()];
    let mut faults = Vec::new();
    let mut good = (0, count); // the part between its bad ends
    let mut leave_out = |from: usize, to: usize| {
        if from <= good.0 + 2 { good.0 = to.max(good.0) } else if to + 2 >= good.1 { good.1 = from.min(good.1) }
    };
    for (from, to) in reel.runs(0, count, |f| f.black() || f.flat()) {
        if to - from >= 2 {
            faults.push(fault("black", if reel.time(to - from) >= 1.0 { "P0" } else { "P1" }, None, [reel.time(from), reel.time(to)], format!("{} s of empty picture", round(reel.time(to - from))), "make another take, or trim it off"));
            leave_out(from, to);
        }
    }
    for (from, to) in reel.still(0, count) {
        let seconds = reel.time(to - from);
        if to - from == count && count > 1 {
            faults.push(fault("frozen", "P0", None, whole, "nothing moves in the whole take".into(), "make another take, with one clear thing that moves; or use the still with a camera move"));
        } else if seconds >= 1.0 && !reel.frames[from].black() {
            faults.push(fault("frozen", "P1", None, [reel.time(from), reel.time(to)], format!("nothing moves for {} s", round_to(seconds, 1)), "trim it off, or make another take"));
            leave_out(from, to);
        }
    }
    if let Some((from, to)) = reel.stops(0, count).filter(|_| !faults.iter().any(|f| f.code == "frozen")) {
        faults.push(fault("frozen", "P1", None, [reel.time(from), reel.time(to)], format!("the picture moves, then stops dead for {} s", round_to(reel.time(to - from), 1)), "trim it off, or make another take"));
        leave_out(from, to);
    }
    for cut in reel.meter.cuts(0.3).into_iter().filter(|f| *f > 1) {
        let at = [reel.time(cut), reel.time(cut)];
        faults.push(fault("unasked-cut", "P0", None, at, format!("the picture becomes another one at {} s", round(at[0])), "use only the part before or after it, or make another take; ask for \"one continuous shot\""));
    }
    if let Some((from, to)) = reel.flicker(0, count) {
        faults.push(fault("flicker", "P1", None, [reel.time(from), reel.time(to)], "the light goes up and down more than 4 times a second".into(), "make another take with another seed"));
    }
    // A take that gets softer from its start to its end (models lose detail as they go).
    let sharp = |from: usize, to: usize| {
        let mut values: Vec<f64> = reel.frames[from..to].iter().map(|f| f.sharp).collect();
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    let light = |n: usize| reel.frames[n].cells.iter().map(|c| f32::from(*c)).collect::<Vec<_>>();
    let cut_inside = faults.iter().any(|f| f.code == "unasked-cut");
    if count >= 16 && !cut_inside && sharp(0, count / 5) > 0.02 {
        let kept = sharp(count - count / 5, count) / sharp(0, count / 5);
        // A picture that became another one (a camera that moves far) has another amount of detail.
        if kept < 0.6 && alike(&light(0), &light(count - 1)) > 0.4 {
            faults.push(fault("softens", "P1", None, [reel.time(count - count / 5), reel.length()], format!("the last part has {}% of the fine detail of the first", js_round(kept * 100.0)), "use the first part, or make a shorter take"));
        }
    }
    let mut unseen = vec!["whether the action happens, hands and faces, and things that melt or appear: look at the strip".to_string()];
    unseen.extend(reading_left_out().map(|why| format!("whether letters appear that nobody asked for. {why}")));
    let mut tiles = Vec::new();
    if let Some(still) = still {
        let picture = open_picture(still)?;
        let (width, height) = (reel.width as usize, reel.height as usize);
        // The still filling the clip's frame (a clip of another shape crops it).
        let filled = image::DynamicImage::ImageRgba8(picture.clone()).resize_to_fill(reel.width, reel.height, FilterType::Triangle).into_rgba8();
        let still_light = small_light(filled.as_raw(), width, height).light;
        let still_color = lab(middle_color(filled.as_raw()));
        let first = alike(&still_light, &light(0));
        if first < SAME_START {
            faults.push(fault("wrong-start", "P1", None, [0.0, reel.time(1)], format!("the first frame is not the still (they match {}%)", js_round(f64::from(first.max(0.0)) * 100.0)), "check that the take was made from this still"));
        }
        let last = lab(reel.frames[count - 1].color);
        let color = (still_color[1] - last[1]).hypot(still_color[2] - last[2]);
        if color > 12.0 && !cut_inside {
            faults.push(fault("color-drift", "P1", None, [0.0, reel.length()], format!("the colors end {} away from the still's (under 5 is not seen)", js_round(color)), "use the first part, or make another take"));
        }
        let ends = [reel.kept.get(&shown[CUT_TILES / 2]), reel.kept.get(&shown[CUT_TILES - 1]).or_else(|| reel.kept.values().next())];
        if is_model_installed("vision") {
            let mut looked = vec![&picture];
            looked.extend(ends.iter().flatten());
            let vectors = vision_vectors(&looked)?;
            let similar: f64 = vectors[0].iter().zip(&vectors[vectors.len() - 1]).map(|(a, b)| f64::from(a * b)).sum();
            if similar < DRIFT && first >= SAME_START && !cut_inside {
                faults.push(fault("drift", "P1", None, [reel.length() * 0.5, reel.length()], format!("the take ends on something else than the still shows (they match {} of 1)", round(similar)), "look at the strip: use the part that still matches, or make another take with a simpler action"));
            }
        } else {
            unseen.push(format!("whether the subject stays the same: {CLI} install vision measures it"));
        }
        // Letters that were not in the still: models write them into pictures.
        if is_model_installed("read") {
            let words = |picture: &RgbaImage| -> Result<Vec<TextLine>> { Ok(read_lines(&rgb_from(picture.as_raw()), picture.width(), picture.height())?.into_iter().filter(|l| looks_like_text(&l.text) && l.text.chars().count() >= 4).collect()) };
            // A still with letters of its own (signs, screens) reads another way at every moment.
            if !words(&picture)?.is_empty() {
                unseen.push("whether the letters in the picture stay right: look at the strip".into());
            } else if let Some(end) = grab_frame(clip, last_frame_time(clip, &details), Some(frame_width(&details, details.width.min(1280))))? {
                let end = RgbaImage::from_raw(end.width, end.height, end.pixels).context("Wrong frame size.")?;
                let lines = words(&end)?;
                let new: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
                if !new.is_empty() {
                    let big = lines.iter().any(|l| l.height > 0.03 * f64::from(end.width().min(end.height())));
                    faults.push(fault("unwanted-text", if big { "P1" } else { "P2" }, None, [0.0, reel.length()], format!("letters that are not in the still: \"{}\"", short(&new.join("\", \""), 80)), "make another take, or cover them; add real text in the film"));
                }
            }
        }
        tiles.push(tile_of(&picture, 376, "the still".into()));
    }
    let mut kept: Vec<usize> = reel.kept.keys().copied().collect();
    kept.sort_unstable();
    tiles.extend(kept.iter().map(|n| tile_of(&reel.kept[n], 376, format!("{:.2} s", reel.time(*n)))));
    let strip = match folder {
        Some(folder) => {
            fs::create_dir_all(folder)?;
            file_in(folder, "strip.png")
        }
        None => format!("{}-review.png", clip.rsplit_once('.').map_or(clip, |(name, _)| name)),
    };
    board(&tiles, if details.height > details.width { 9 } else { 4 }, &strip, Some(&base_name(clip)))?;
    faults.sort_by(|a, b| a.level.cmp(b.level).then(a.at[0].total_cmp(&b.at[0])));
    Ok(json!({ "duration": round(reel.length()), "use": { "from": round(reel.time(good.0)), "to": round(reel.time(good.1.max(good.0))) }, "strip": strip, "faults": faults, "unseen": unseen }))
}

const SAME_START: f32 = 0.75; // how alike (their light) the first frame and the still must be
const DRIFT: f64 = 0.78; // how alike (SigLIP) the end of a take and its still must be: 0.84 to 0.98 in real footage

// ---------- Commands ----------

pub fn commands() -> Commands {
    Commands::from([
        (
            "objects",
            Command::new("objects <picture|video> [--what person,car] [--min 0.505] [--every 1] [--draw boxes.png]  (needs: install objects)", |a| {
                let options = ObjectsOptions {
                    what: a.flag("what").map(|w| w.split(',').map(|w| w.trim().to_string()).collect()),
                    min: a.number("min")?,
                    every: Some(seconds_between(optional_number_flag(a, "every", 1.0)?)?),
                    draw: a.flag_string("draw"),
                };
                objects(&require_file(a.arg(0))?, &options)
            }),
        ),
        (
            "faces",
            Command::new("faces <picture|video> [--min 0.7] [--every 1] [--draw boxes.png]  (needs: install faces)", |a| {
                let options = ObjectsOptions { what: None, min: a.number("min")?, every: Some(seconds_between(optional_number_flag(a, "every", 1.0)?)?), draw: a.flag_string("draw") };
                faces(&require_file(a.arg(0))?, &options)
            }),
        ),
        (
            "watch",
            Command::new(
                "watch <video> [--output folder] [--count 12] [--every N]  (everything about one video: shots, motion each second, text, objects and faces with times, a contact sheet and close-up strips of the busiest moments)",
                |a| {
                    watch(a.arg(0), a.flag("output"), optional_number_flag(a, "count", 12.0)?.max(0.0) as usize, a.number("every")?)
                },
            ),
        ),
        (
            "review",
            Command::new(
                "review <film> [--shots shots.json] [--output folder]  (what is wrong with a finished film, measured, and four pictures to look at; shots.json: [{ id, start, end, see, hold, text }])",
                |a| {
                    let film = require_file(a.arg(0))?;
                    let shots: Vec<ReviewShot> = a.flag("shots").map(read_json_as).transpose()?.unwrap_or_default();
                    let folder = run_folder("review", &film, a.flag("output"))?;
                    let mut out = answer(review_cut(&film, &shots, &folder)?)?;
                    out.insert("next".into(), json!("Read the pictures, then fix P0 and P1 faults."));
                    Ok(out)
                },
            ),
        ),
        (
            "take",
            Command::new("take <clip> [--still still.png] [--output folder]  (what is wrong with one generated clip, measured, and a strip to look at)", |a| {
                let clip = require_file(a.arg(0))?;
                let folder = run_folder("take", &clip, a.flag("output"))?;
                answer(review_take(&clip, a.flag("still"), Some(&folder))?)
            }),
        ),
        (
            "index",
            Command::new(
                "index <folder> [--output index.json] [--every 2] [--only cuts,colors,things,faces,text,speech,sounds]  (one JSON log of all the footage; uses the AI models that are installed)",
                |a| {
                    let options = IndexOptions {
                        every: Some(seconds_between(optional_number_flag(a, "every", 2.0)?)?),
                        only: a.flag("only").map(|o| o.split(',').map(str::trim).filter(|p| !p.is_empty()).map(str::to_string).collect()),
                    };
                    index(&require_file(a.arg(0))?, a.flag("output"), &options)
                },
            ),
        ),
        (
            "read",
            Command::new("read <picture|video> [--every 1] [--draw boxes.png]  (the text in it, with boxes; video: when each text shows; needs: install read)", |a| {
                read(&require_file(a.arg(0))?, seconds_between(optional_number_flag(a, "every", 1.0)?)?, a.flag("draw"))
            }),
        ),
        (
            "track",
            Command::new("track <video> <track.json> [--what person|face|car|dog|...] [--every 0.2] [--min 0.505] [--draw track.png]  (needs: install objects or faces)", |a| {
                let (input, output) = in_out(a)?;
                let options = TrackOptions { every: Some(seconds_between(optional_number_flag(a, "every", 0.2)?)?), min: a.number("min")?, draw: a.flag_string("draw") };
                track(&input, &output, a.flag("what").unwrap_or("person"), &options)
            }),
        ),
        (
            "find",
            Command::new(r#"find <video|picture|folder> --query "what to find" [--top 5] [--every 1] [--sheet matches.png]  (needs: install vision)"#, |a| {
                let options = FindOptions { top: Some(optional_number_flag(a, "top", 5.0)? as usize), every: Some(seconds_between(optional_number_flag(a, "every", 1.0)?)?), sheet: a.flag_string("sheet") };
                find(&require_file(a.arg(0))?, a.flag("query").unwrap_or(""), &options)
            }),
        ),
        (
            "colors",
            Command::new("colors <picture|video> [--count 6] [--swatch palette.png]", |a| {
                colors(&require_file(a.arg(0))?, optional_number_flag(a, "count", 6.0)? as usize, a.flag("swatch"))
            }),
        ),
        (
            "sheet",
            Command::new("sheet <video> <output.png> [--count 12] [--width 376]", |a| {
                let (input, output) = in_out(a)?;
                answer(sheet(&input, &output, optional_number_flag(a, "count", 12.0)? as usize, optional_number_flag(a, "width", 0.0)? as u32)?)
            }),
        ),
        (
            "strip",
            Command::new("strip <video> <output.png> --start SECONDS --end SECONDS [--count 8] [--width 240]", |a| {
                let (input, output) = in_out(a)?;
                let (start, end) = (number_flag(a, "start")?, number_flag(a, "end")?);
                answer(strip(&input, &output, start, end, optional_number_flag(a, "count", 8.0)? as usize, optional_number_flag(a, "width", 240.0)? as u32)?)
            }),
        ),
        (
            "scenes",
            Command::new("scenes <video> [--threshold 0.1..0.6]", |a| answer(scenes(&require_file(a.arg(0))?, optional_number_flag(a, "threshold", 0.3)?)?)),
        ),
        (
            "compare",
            Command::new("compare <picture1> <picture2> <output.png>", |a| {
                if a.positional.len() < 3 {
                    bail!("Give 2 pictures and 1 output.");
                }
                answer(compare(a.arg(0), a.arg(1), a.arg(2))?)
            }),
        ),
    ])
}
