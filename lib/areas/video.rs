//! Video editing with joEdit's FFmpeg 8 (the ffmpeg add-on): trim, resize, crop, join, fades, overlays, text, color grades and
//! film effects, captions, jump cuts, filler removal, face blurring, subject-following reframes, AI upscaling and
//! interpolation (assets) and AI video generation (videogen pack).
//!
//! CLI:     joedit video <command> <input> <output> [--flags]
//! Library: joedit::areas::video::trim(...)

use crate::areas::voice::{TalkOptions, talk};
use crate::areas::graphics::CaptionPicture;
use crate::areas::{fx, graphics, listen, look, sound};
use crate::core::gpu::{self, Colour, Format, Layer, Packing, Picture, Place, Reader, Shader};
use crate::core::shared::*;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command as Process, Stdio};
use std::sync::{LazyLock, Mutex};
use std::time::{Instant, UNIX_EPOCH};

/// Duration, size, frame rate and whether there is sound, plus the details that decide how a video is edited:
/// the exact frame rate (`rate`, e.g. "30000/1001"), the average rate and whether it changes (`vfr`, phone footage),
/// HDR (`hdr`: iPhone HLG or PQ footage, turned into normal colours by every video command), the codecs and pixel format.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoInfo {
    pub duration: f64, // seconds
    pub width: u32,
    pub height: u32,
    #[serde(serialize_with = "rounded")]
    pub fps: f64, // frames per second (exact; shown rounded); the exact fraction is `rate`
    pub has_audio: bool,
    pub rate: String, // the exact frame rate as a fraction ("30000/1001"); ffmpeg filters use this
    #[serde(serialize_with = "rounded")]
    pub avg_fps: f64,  // the average frame rate, exact (lower than fps when the rate changes); shown rounded
    pub vfr: bool,     // the frame rate changes (phone footage): edits make it steady
    pub hdr: bool,     // HDR (HLG or PQ): edits turn it into normal BT.709 colours
    pub codec: String, // e.g. "h264" ("" for a sound file)
    pub pix_fmt: String,
    pub audio_codec: String, // e.g. "aac" ("" when there is no sound)
    #[serde(skip)]
    pub channels: u32, // of its sound (0: there is none)
    #[serde(skip)]
    pub alpha: bool, // see-through
    #[serde(skip)]
    pub picture_duration: f64, // how long the picture lasts (the sound can be longer); 0 when unknown
    #[serde(skip)]
    pub steady: Option<(Vec<String>, String)>, // see shared's steady_size
    #[serde(skip)]
    pub raw: bool, // see is_raw
}

// Frame rates are kept exact and only rounded when shown (JSON).
fn rounded<S: serde::Serializer>(value: &f64, serializer: S) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_f64(round(*value))
}

// A fraction like "30000/1001" as a number (0 when it is not one).
fn fraction(text: &str) -> f64 {
    let mut parts = text.split('/').map(js_number);
    let (num, den) = (parts.next().unwrap_or(0.0), parts.next().unwrap_or(1.0));
    if den != 0.0 && num.is_finite() && num > 0.0 { num / den } else { 0.0 }
}

// A file without a list of its key frames (.ts, .mts, .mpg): ffmpeg jumps to somewhere near a moment in it, and shows nothing
// until the next key frame comes.
fn unlisted(data: &Probe) -> bool {
    ["mpegts", "mpeg"].contains(&data.format.format_name.as_str())
}

// The ffmpeg arguments (before -i) that jump to `start`: reading begins at the key frame before it, at times below 0.
fn jump_to(input: &str, start: f64) -> Result<Vec<String>> {
    let data = probe(input)?;
    if !unlisted(&data) {
        return Ok(strings!["-noaccurate_seek", "-ss", start]);
    }
    // To a little before the key frame. (When there is none in the ten seconds before, from the start of the file.)
    let begins = data.streams.iter().filter_map(|stream| stream.start_time).reduce(f64::min).unwrap_or(0.0);
    let moment = begins + start;
    let near = format!("{:.3}%{:.3}", (moment - 10.0).max(0.0), moment + 0.1);
    let packets = run("ffprobe", &strings!["-v", "error", "-select_streams", "v:0", "-read_intervals", near, "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", input])?;
    let keys = packets.lines().filter_map(|line| line.split_once(',')).filter(|(_, flags)| flags.starts_with('K')).map(|(time, _)| js_number(time));
    let from = keys.filter(|time| *time <= moment + 1e-6).fold(0.0, f64::max) - begins - 0.3;
    Ok(if from > 0.0 { strings!["-noaccurate_seek", "-ss", from, "-itsoffset", from - start] } else { strings!["-itsoffset", -start] })
}

// A file to read in parts, from any place in it: this one, or a copy when its pictures do not say when they are shown (read
// once from start to end, and nearly without loss), or when it has no list of its key frames (the same pictures in an .mkv).
fn with_times(input: &str, held: &Held, folder: &Path) -> Result<String> {
    let copy = file_in(folder, "timed.mkv");
    if held.timed && unlisted(&probe(input)?) {
        // (With the sound: the picture may begin later.)
        ffmpeg(&strings!["-i", input, "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy", copy])?;
        return Ok(copy);
    }
    if held.timed {
        return Ok(input.to_string());
    }
    let source = info(input)?;
    let mut args = reads(&source, input);
    args.extend(strings!["-map", "0:v:0", "-vf", format!("{}setpts=PTS-STARTPTS", one_size(&source)), "-fps_mode", "passthrough"]);
    args.extend(video_encoder(&copy, false, false));
    args.push(copy.clone());
    ffmpeg(&args)?;
    Ok(copy)
}

// The frame rate ffmpeg gives the pictures of a raw stream: its own, or 25 when it does not say one.
fn raw_rate(stream: &Stream) -> String {
    let parts: Vec<u64> = stream.r_frame_rate.split('/').filter_map(|part| part.parse().ok()).collect();
    match parts[..] {
        _ if !(0.1..1000.0).contains(&stream.fps()) => "25/1".to_string(),
        [steps, seconds] if stream.codec_name == "h264" => if steps.is_multiple_of(2) { format!("{}/{seconds}", steps / 2) } else { format!("{steps}/{}", seconds * 2) },
        _ => stream.r_frame_rate.clone(),
    }
}

/// Duration, size, frame rate and whether there is sound (see `VideoInfo`). All from shared's probe.
pub fn info(input: &str) -> Result<VideoInfo> {
    let data = probe(input)?;
    let video = data.video();
    // (Raw H.264 and H.265 have no times, so their average is made up, and H.264 counts two steps for every picture.)
    let raw = is_raw(&data);
    let rate = video.map(|v| if raw { raw_rate(v) } else { v.r_frame_rate.clone() }).filter(|r| fraction(r) > 0.0).unwrap_or_else(|| "0/1".to_string());
    let fps = fraction(&rate);
    // A live recording or a piped file does not say how long it is: its last packet does.
    let duration = listen::length_of(input)?;
    Ok(VideoInfo {
        duration,
        width: video.map(|v| v.width).unwrap_or(0),
        height: video.map(|v| v.height).unwrap_or(0),
        fps,
        has_audio: data.audio().is_some(),
        avg_fps: video.map(Stream::avg_fps).filter(|a| *a > 0.0 && !raw).unwrap_or(fps),
        // Phone footage: the average rate is clearly below the stated one.
        vfr: !raw && video.is_some_and(Stream::is_vfr),
        hdr: video.is_some_and(Stream::is_hdr),
        alpha: video.is_some_and(Stream::has_alpha),
        codec: video.map(|v| v.codec_name.clone()).unwrap_or_default(),
        pix_fmt: video.and_then(|v| v.pix_fmt.clone()).unwrap_or_default(),
        audio_codec: data.audio().map(|a| a.codec_name.clone()).unwrap_or_default(),
        channels: data.audio().and_then(|a| a.channels).unwrap_or(0),
        picture_duration: video.and_then(|v| v.duration).unwrap_or(0.0),
        steady: video.and_then(steady_size),
        raw,
        rate,
    })
}

// ---------- How every video command writes ----------
// Every video joEdit writes plays everywhere (QuickTime, Safari, phones, TVs, browsers): 8-bit 4:2:0 H.264 with
// an even width and height (or VP9 in .webm), BT.709 colours (HDR footage is tone-mapped first), the moov atom at
// the front (+faststart) and shared's final quality (FINAL_PRESET, FINAL_CRF). Commands that change nothing in the
// picture copy it when the container allows.

// The ffmpeg arguments that read a video whose picture goes through first_filters (they belong together: see steady_size).
fn reads(source: &VideoInfo, input: &str) -> Vec<String> {
    let before = source.steady.iter().flat_map(|(before, _)| before.clone());
    before.chain(strings!["-i", input]).collect()
}

// A picture that changes size on its way gets one size, as the very first thing.
fn one_size(source: &VideoInfo) -> String {
    source.steady.as_ref().map_or_else(String::new, |(_, filter)| format!("{filter},"))
}

// The filters at the start of every picture chain: one size (see one_size), HDR footage (iPhone HLG, PQ) becomes normal BT.709 colours
// with shared's HDR_TO_SDR (the same tone-map as every other joEdit output), so it is not washed out and grey,
// and phone footage whose frame rate changes (vfr) gets a steady one (its stated rate), which every editor and
// player handles. A see-through picture is laid over black. Empty for normal video. Ends with "," when not empty.
fn first_filters(source: &VideoInfo) -> String {
    let hdr = if source.hdr { format!("{HDR_TO_SDR},") } else { String::new() };
    let steady = if source.vfr { format!("fps={},", edit_rate(source)) } else { String::new() };
    let flat = if source.alpha { "format=gbrap,premultiply=inplace=1,format=gbrp," } else { "" };
    format!("{}{hdr}{steady}{flat}", one_size(source))
}

// The same for a command that starts ffmpeg itself, on this file: with shared's front_filter (it has the HDR part).
fn all_first_filters(input: &str, source: &VideoInfo) -> Result<String> {
    let front = probe(input)?.video().and_then(front_filter).map_or_else(String::new, |filter| format!("{filter},"));
    Ok(format!("{}{front}{}", one_size(source), first_filters(&VideoInfo { hdr: false, steady: None, ..source.clone() })))
}

// True when an edit keeps a see-through picture see-through: in a .mov (ProRes 4444), a .webm (VP9 with alpha) or a .png.
fn stays_see_through(source: &VideoInfo, output: &str) -> bool {
    source.alpha && has_extension(output, &["mov", "webm", "png"])
}

// The usual frame rates of cameras, phones and screens.
const STANDARD_RATES: &[&str] = &["24000/1001", "24", "25", "30000/1001", "30", "48", "50", "60000/1001", "60", "120"];

// The standard frame rate nearest to `fps`.
fn standard_rate(fps: f64) -> String {
    let rate = STANDARD_RATES.iter().min_by(|a, b| (fraction(a) - fps).abs().total_cmp(&(fraction(b) - fps).abs()));
    rate.map_or_else(|| "30".to_string(), |r| r.to_string())
}

// The steady rate an edit of phone footage whose rate changes gets: the rate the phone states (30 or 60, so fast
// moments stay smooth), or the standard rate nearest its average when the stated one is not a usual rate.
fn edit_rate(source: &VideoInfo) -> String {
    if STANDARD_RATES.iter().any(|r| (fraction(r) - source.fps).abs() < 0.01) { source.rate.clone() } else { standard_rate(source.avg_fps) }
}

// The frame rate an edit reads and writes a video at, exactly: its own, or a steady one when it changes (see edit_rate).
fn own_rate(source: &VideoInfo) -> String {
    if source.fps <= 0.0 {
        "30".to_string()
    } else if source.vfr {
        edit_rate(source)
    } else {
        source.rate.clone()
    }
}

/// The same as a number.
pub fn edit_fps(source: &VideoInfo) -> f64 {
    fraction(&own_rate(source))
}

// The filters at the end of every picture chain, for this output: an even size and 8-bit 4:2:0 for videos
// (players refuse odd sizes, 10-bit and 4:4:4 H.264), a colour palette for a GIF, nothing for a picture. A .webm
// gets its BT.709 tags on the frames (VP9 keeps only the colour space from the output flags; WebM then said
// "unknown" for the transfer and primaries).
fn last_filters(output: &str) -> &'static str {
    if has_extension(output, &["gif"]) {
        "split[pa][pb];[pa]palettegen[pal];[pb][pal]paletteuse"
    } else if has_extension(output, PICTURE_TYPES) {
        "null"
    } else if has_extension(output, &["webm"]) {
        "crop=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
    } else {
        "crop=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p"
    }
}

// A whole -vf chain: HDR conversion, the command's filters (may be empty), then the output's end filters.
fn picture_chain(source: &VideoInfo, filters: &str, output: &str) -> String {
    let middle = if filters.is_empty() { String::new() } else { format!("{filters},") };
    if stays_see_through(source, output) {
        let first = first_filters(&VideoInfo { alpha: false, ..source.clone() });
        let last = match extension(output).as_str() {
            "webm" => last_filters(output).replace("yuv420p", "yuva420p"),
            "mov" => last_filters(output).replace("yuv420p", "yuva444p10le"),
            _ => "format=rgba".to_string(),
        };
        return format!("{first}{middle}{last}");
    }
    format!("{}{middle}{}", first_filters(source), last_filters(output))
}

// The encoder that goes with picture_chain.
fn picture_encoder(source: &VideoInfo, output: &str) -> Vec<String> {
    if stays_see_through(source, output) && !has_extension(output, PICTURE_TYPES) { video_encoder(output, true, false) } else { encoder_args(output) }
}

// Encoder settings for a video output: shared's video_encoder (H.264 FINAL_PRESET at FINAL_CRF with yuv420p and
// +faststart; fast multi-threaded VP9 for .webm). A GIF has its palette in the picture chain and no sound, and a
// still picture is one frame (sound_map leaves the sound out of both).
fn encoder_args(output: &str) -> Vec<String> {
    if has_extension(output, &["gif"]) {
        return strings!["-an", "-loop", "0"];
    }
    if has_extension(output, PICTURE_TYPES) {
        return strings!["-frames:v", "1", "-update", "1"];
    }
    video_encoder(output, false, false)
}

// Sound settings for a video output. filtered: the sound is changed (it must be encoded, with shared's
// audio_encoder: Opus in .webm, AAC in .mp4/.mov); otherwise it is copied when the container takes its codec
// (AAC/MP3 in .mp4/.mov, anything in .mkv, Opus/Vorbis in .webm).
fn sound_args(source: &VideoInfo, output: &str, filtered: bool) -> Vec<String> {
    if !source.has_audio || !takes_audio(output) {
        return Vec::new();
    }
    let codec = source.audio_codec.as_str();
    let copies = if has_extension(output, &["mkv"]) {
        true
    } else if has_extension(output, &["webm"]) {
        ["opus", "vorbis"].contains(&codec)
    } else {
        has_extension(output, &["mp4", "m4v", "mov"]) && ["aac", "mp3", "ac3", "eac3", "alac"].contains(&codec)
    };
    if !filtered && copies { strings!["-c:a", "copy"] } else { audio_encoder(output, source.channels) }
}

// The first sound track of input 0 for an output that can carry sound (shared's takes_audio); none (-an) for a
// GIF or a still picture.
fn sound_map(output: &str) -> Vec<String> {
    if takes_audio(output) { strings!["-map", "0:a:0?"] } else { strings!["-an"] }
}

// True when the picture can be copied as it is into this output (nothing changes in it).
fn picture_fits(source: &VideoInfo, output: &str) -> bool {
    if source.raw || source.hdr || source.vfr || source.pix_fmt.contains("10") || source.pix_fmt.starts_with("yuv444") || source.pix_fmt.starts_with("yuv422") {
        return false; // re-encoded so every player can play it (and a raw one because it has no times to copy)
    }
    let codec = source.codec.as_str();
    if has_extension(output, &["mkv"]) {
        true
    } else if has_extension(output, &["webm"]) {
        ["vp8", "vp9", "av1"].contains(&codec)
    } else if has_extension(output, &["mp4", "m4v", "mov"]) {
        ["h264", "hevc", "av1"].contains(&codec) && source.width.is_multiple_of(2) && source.height.is_multiple_of(2)
    } else {
        false
    }
}

// The picture settings for a command that does not change the picture: a copy when it fits, else an encode.
fn copy_or_encode(source: &VideoInfo, output: &str) -> Vec<String> {
    if picture_fits(source, output) {
        strings!["-c:v", "copy"]
    } else {
        let mut args = strings!["-vf", picture_chain(source, "", output)];
        args.extend(picture_encoder(source, output));
        args
    }
}

/// Keep only the part between start and end (in seconds). The cut is frame-exact and fast: ffmpeg jumps to the
/// start instead of decoding everything before it (a cut 50 minutes into a long file starts at once). Between two
/// frames, it begins with the one on screen.
pub fn trim(input: &str, output: &str, start: f64, end: f64) -> Result<()> {
    if start < 0.0 {
        bail!("--start must be 0 or more.");
    }
    if end <= start {
        bail!("--end must be bigger than --start.");
    }
    // Starting past the end would make an empty file, so say so instead.
    let source = require_picture(input)?;
    if start >= source.duration {
        bail!("--start {start} is after the end of the input ({}s).", round(source.duration));
    }
    let length = end.min(source.duration) - start;
    // From the key frame before the start on: what lies before it has times below 0, and is dropped here.
    let picture = format!("{},{}", fps_on_screen(edit_fps(&source)), picture_chain(&VideoInfo { vfr: false, steady: None, ..source.clone() }, "", output));
    // Up to where the picture begins there is nothing to jump over: a jump would land on the first picture, and lose the sound
    // before it. (Nor can an .avi be asked for its start.) Raw H.264 has no times to jump by, or to move: its frames get them
    // when they are decoded.
    let begins = probe(input)?.video().and_then(|picture| picture.start_time);
    let (mut args, picture) = match begins {
        None => (vec![], format!("setpts=PTS-STARTPTS-{start}/TB,{picture}")),
        Some(begins) if start <= begins => (strings!["-itsoffset", -start], picture),
        Some(_) => (jump_to(input, start)?, picture),
    };
    args.extend(reads(&source, input));
    args.extend(strings!["-t", length, "-map", "0:v:0", "-vf", one_size(&source) + &picture]);
    args.extend(sound_map(output));
    if source.has_audio && takes_audio(output) {
        args.extend(strings!["-af", "atrim=start=0"]);
    }
    args.extend(picture_encoder(&source, output));
    args.extend(sound_args(&source, output, true)); // encoded: the sound is cut to the sample, like the picture
    args.push(output.to_string());
    ffmpeg_lasting(&args, None, length.min(picture_end(input) - start))
}

// Run a simple picture edit: one -vf filter chain, the first sound track kept (copied when it can be).
fn edit_picture(input: &str, output: &str, filters: &str) -> Result<()> {
    edit_from(&require_picture(input)?, input, output, filters)
}

// The same, with the details of the input: without the sound when they say there is none.
fn edit_from(source: &VideoInfo, input: &str, output: &str, filters: &str) -> Result<()> {
    let mut args = reads(source, input);
    args.extend(strings!["-map", "0:v:0", "-vf", picture_chain(source, filters, output)]);
    args.extend(if source.has_audio { sound_map(output) } else { strings!["-an"] });
    args.extend(picture_encoder(source, output));
    args.extend(sound_args(source, output, false));
    args.push(output.to_string());
    ffmpeg(&args)
}

// edit_from for a slow filter that works on one thread: parts of the video are made at the same time, and encoded as
// one video at `rate`, `frames` frames in all. Every part begins `before` seconds early, so the filter is in its stride by
// the part's own first frame, and the result is that of one run (nearly every frame bit for bit).
// cut: what follows the filters when it is one run after all. That is so for short videos, and for all where the frames
// of a part are not certain: a file that does not say how many it has, a changing frame rate, a picture that begins later
// than the file or has gaps. (It may have more frames than it shows: a clip trimmed without encoding hides some.)
fn edit_in_parts(source: &VideoInfo, [input, output]: [&str; 2], filters: &str, cut: &str, rate: &str, frames: f64, before: f64) -> Result<()> {
    let probed = probe(input)?;
    let picture = probed.video().context("The video has no picture.")?;
    let (length, own) = (source.picture_duration, fraction(&source.rate));
    // Half as many as the processor has threads (more gained nothing), in at most a quarter of the memory: at 1080p
    // each takes about 600 MB.
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get()) / 2;
    let memory = 0.6 * f64::from(source.width) * f64::from(source.height) / (1920.0 * 1080.0);
    let workers = cores.min((hardware().ram_gb / 4.0 / memory) as usize).min(8);
    // At most 8 seconds each (they wait on the disk without loss), and never shorter than the early start.
    let parts = (length / before.max(1.0)).min((length / 8.0).max(workers as f64)).floor() as usize;
    let steady = !source.vfr && picture.start_time == Some(0.0) && picture.frames.is_some_and(|count| count as f64 > length * own - 0.5);
    if workers >= 2 && parts >= 2 && steady && !has_extension(output, PICTURE_TYPES) && !stays_see_through(source, output) {
        match parts_together(source, [input, output], filters, rate, frames, before, (parts, workers)) {
            // A part failed, or did not give the frames it should have: one run does.
            Err(error) if error.is::<PartFailed>() => {}
            result => return result,
        }
    }
    edit_from(source, input, output, &format!("{filters}{cut}"))
}

// A part of a video that could not be made, or has more or fewer frames than it should.
#[derive(Debug)]
struct PartFailed;

impl std::fmt::Display for PartFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "a part of the video could not be made")
    }
}

impl std::error::Error for PartFailed {}

fn parts_together(source: &VideoInfo, [input, output]: [&str; 2], filters: &str, rate: &str, frames: f64, before: f64, (parts, workers): (usize, usize)) -> Result<()> {
    let (fps, own) = (fraction(rate), fraction(&source.rate));
    let first = all_first_filters(input, source)?;
    // The first frame of a part (0 = the first part; after the last one: the end).
    let first_frame = |part: usize| (frames * part as f64 / parts as f64).round();
    with_temp_dir(|folder| {
        let make = |part: usize| -> Result<String> {
            // Read from halfway before a frame, so it is certain which one is the first; every frame then gets its exact time
            // in the file back (seeking moves it by part of a tick, and minterpolate minds). (settb: minterpolate counts time in frames, too coarse for the half ones where a part ends.)
            let read = ((first_frame(part) / fps - before) * own - 0.001).ceil().max(0.0);
            let start = (read - 0.5).max(0.0) / own;
            let (from, to) = ((first_frame(part) - 0.5).max(0.0) / fps, (first_frame(part + 1) - 0.5) / fps);
            let rate = &source.rate;
            let chain = format!("setpts=round(round((T+{start})*{rate})/({rate}*TB)),{first}{filters},settb=AVTB,trim=start={from}:end={to},crop=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p");
            let file = file_in(folder, &format!("{part}.h264"));
            let mut args = counted_ffmpeg();
            args.extend(strings!["-threads", "2", "-ss", start]);
            args.extend(reads(source, input));
            args.extend(strings!["-map", "0:v:0", "-vf", chain, "-fps_mode", "passthrough"]);
            args.extend(strings!["-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-threads", "2", "-f", "h264", file]);
            let said = run("ffmpeg", &args).map_err(|_| PartFailed)?;
            check_encoded(&args, true, &said, "", (first_frame(part + 1) - first_frame(part)) as u64).map_err(|_| PartFailed)?;
            Ok(file)
        };
        let mut args = strings!["-f", "h264", "-framerate", rate, "-i", "-", "-i", input, "-map", "0:v"];
        args.extend(if source.has_audio && takes_audio(output) { strings!["-map", "1:a:0"] } else { strings!["-an"] });
        args.extend(strings!["-vf", last_filters(output)]);
        args.extend(encoder_args(output));
        args.extend(sound_args(source, output, false));
        args.push(output.to_string());
        encode_from_pipe(&args, None, |mut pipe| {
            std::thread::scope(|scope| {
                let mut running = std::collections::VecDeque::new();
                for part in 0..parts + workers {
                    if part < parts {
                        running.push_back(scope.spawn(move || make(part)));
                    }
                    // The oldest part is encoded while the others are made.
                    if part + 1 >= workers && let Some(oldest) = running.pop_front() {
                        let file = oldest.join().map_err(|_| anyhow!("A part of the video failed."))??;
                        std::io::copy(&mut fs::File::open(&file)?, &mut pipe)?;
                        fs::remove_file(&file)?;
                        job_progress(&format!("part {} of {parts}", part + 2 - workers));
                    }
                }
                Ok(frames as u64)
            })
        })
    })
}

// Run ffmpeg on a picture that comes through a pipe (its input "-"): `feed` writes it there and answers how many frames it
// is. Fails unless every one of them is in the result. raw: see best_encoder.
fn encode_from_pipe(args: &[String], raw: Option<([u32; 2], u64)>, feed: impl FnOnce(fs::File) -> Result<u64>) -> Result<()> {
    let args = best_encoder(bt709(&[&counted_ffmpeg(), args].concat()), raw);
    let ((messages, stderr), (said, stdout)) = (Messages::new()?, Messages::new()?);
    let mut command = Process::new(FFMPEG.as_str());
    command.args(&args).stdout(stdout).stderr(stderr);
    let (mut encoder, pipe) = spawn_with_frames(command, true)?;
    let fed = feed(pipe);
    let stopped = |error: &Error| error.downcast_ref::<std::io::Error>().is_some_and(|error| error.kind() == std::io::ErrorKind::BrokenPipe);
    let frames = match fed {
        Ok(frames) => frames,
        Err(error) if stopped(&error) => {
            // (It counts as not done, whatever it says: when it was the video hardware, the processor does it all again.)
            encoder.wait()?;
            check_encoded(&args, false, &said.read(), &messages.read(), 0)?;
            bail!("ffmpeg failed: it stopped before the end.");
        }
        Err(error) => {
            let _ = encoder.kill(); // half a video is none
            let _ = encoder.wait();
            return Err(error);
        }
    };
    let succeeded = encoder.wait()?.success();
    // (A .gif leaves out pictures that show nothing new.)
    let said = if has_extension(args.last().map_or("", |output| output), &["gif"]) { format!("frame={frames}") } else { said.read() };
    note_damage(&args, &messages.read());
    check_encoded(&args, succeeded, &said, &messages.read(), frames)
}

/// Resize. Give width, height, or both (0 = not given). With one, the aspect ratio is kept.
pub fn resize(input: &str, output: &str, width: f64, height: f64) -> Result<()> {
    if width == 0.0 && height == 0.0 {
        bail!("Give --width, --height, or both.");
    }
    if width < 0.0 || height < 0.0 {
        bail!("--width and --height must be more than 0.");
    }
    // -2 means "keep aspect ratio, rounded to an even number" (needed by most codecs).
    let size = |n: f64| if n == 0.0 { "-2".to_string() } else { n.to_string() };
    edit_picture(input, output, &format!("scale={}:{}", size(width), size(height)))
}

/// Cut out a rectangle starting at (x, y). It must be inside the frame.
pub fn crop(input: &str, output: &str, x: f64, y: f64, width: f64, height: f64) -> Result<()> {
    let VideoInfo { width: w, height: h, .. } = require_picture(input)?;
    if x < 0.0 || y < 0.0 || width < 2.0 || height < 2.0 {
        bail!("--x and --y must be 0 or more, --width and --height at least 2.");
    }
    if x + width > f64::from(w) || y + height > f64::from(h) {
        bail!("The crop ({width}x{height} at {x},{y}) goes outside the {w}x{h} frame: x + width must be at most {w}, y + height at most {h}.");
    }
    edit_picture(input, output, &format!("crop={width}:{height}:{x}:{y}"))
}

/// Rotate clockwise by 90, 180 or 270 degrees.
pub fn rotate(input: &str, output: &str, degrees: f64) -> Result<()> {
    let filter = match degrees {
        90.0 => "transpose=clock",
        180.0 => "hflip,vflip",
        270.0 => "transpose=cclock",
        _ => bail!("--degrees must be 90, 180 or 270."),
    };
    edit_picture(input, output, filter)
}

/// Mirror the video. direction: "horizontal" (left-right) or "vertical" (top-bottom).
pub fn flip(input: &str, output: &str, direction: &str) -> Result<()> {
    let filter = match direction {
        "horizontal" => "hflip",
        "vertical" => "vflip",
        _ => bail!("--direction must be \"horizontal\" or \"vertical\"."),
    };
    edit_picture(input, output, filter)
}

/// Change playback speed. 2 = twice as fast, 0.5 = half speed. The frame rate stays the clip's own (slow motion
/// repeats frames; `slow_motion` makes new ones).
pub fn speed(input: &str, output: &str, factor: f64) -> Result<()> {
    if !(0.1..=100.0).contains(&factor) {
        bail!("--factor must be between 0.1 and 100.");
    }
    let source = require_picture(input)?;
    speed_at([input, input], output, factor, &own_rate(&source))
}

/// Slow motion with new pictures between the frames (see `interpolate`), where `speed` shows each frame several times.
pub fn slow_motion(input: &str, output: &str, factor: f64) -> Result<()> {
    if !(0.1..1.0).contains(&factor) {
        bail!("--smooth is for slow motion: a --factor from 0.1 up to 1.");
    }
    let source = require_picture(input)?;
    let rate = steady_rate(&source);
    with_temp_dir(|folder| {
        let between = file_in(folder, "between.mkv"); // (nearly without loss)
        // (Without the sound: its run-up would make the picture begin late, and ten times as late at a tenth of the speed.)
        interpolate_to(input, &between, (fraction(&rate) / factor).min(240.0), "auto", false)?;
        speed_at([&between, input], output, factor, &rate)
    })
}

// The picture of one file and the sound of another (or the same one), at another speed.
fn speed_at([picture, sound]: [&str; 2], output: &str, factor: f64, rate: &str) -> Result<()> {
    let (source, heard) = (require_picture(picture)?, info(sound)?);
    let filters = format!("setpts=PTS/{factor},fps={rate}");
    let mut args = reads(&source, picture);
    let mut encode = strings!["-map", "0:v:0", "-vf", picture_chain(&source, &filters, output)];
    encode.extend(picture_encoder(&source, output));
    encode.extend(sound_args(&heard, output, true));
    // Only change the sound's speed when there is sound (a silent video has none); it ends with the picture. From the start
    // of the video on, so that a sound which begins later begins at the right moment.
    let lasts = picture_end(picture) / factor;
    if !heard.has_audio || !takes_audio(output) {
        encode.push(output.to_string());
        return ffmpeg_lasting(&[args, encode].concat(), None, lasts);
    }
    let from_start = "aresample=async=1:first_pts=0";
    if factor >= 0.5 {
        let filters = format!("{from_start},{},atrim=end={}", tempo_filter(factor), round_to(heard.duration / factor, 4));
        args.extend(strings!["-i", sound]);
        encode.extend(strings!["-map", "1:a:0", "-filter:a", filters.replace(",,", ","), output]);
        return ffmpeg_lasting(&[args, encode].concat(), None, lasts);
    }
    // Slower than atempo goes in one step.
    with_temp_dir(|folder| {
        let channels = probe(sound)?.audio().and_then(|audio| audio.channels).unwrap_or(2).clamp(1, 8);
        let (raw, slow) = (file_in(folder, "sound.f32"), file_in(folder, "slow.f32"));
        bare_sound(sound, &raw, "", [channels, sound::RATE], heard.duration)?;
        let samples: Vec<f32> = fs::read(&raw)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let mut file = std::io::BufWriter::new(fs::File::create(&slow)?);
        slow_sound(&samples, channels as usize, factor, |sample| file.write_all(&sample.to_le_bytes()))?;
        file.flush()?;
        args.extend(strings!["-f", "f32le", "-ar", sound::RATE, "-ac", channels, "-i", slow]);
        encode.extend(strings!["-map", "1:a:0", output]);
        ffmpeg_lasting(&[args, encode].concat(), None, lasts)
    })
}

// The first sound of a file as bare samples (f32, its channels in turn) in a file of its own: exactly `length` seconds of
// it, from the start of the video on, also when the sound begins later. filter: what else is done to it (may be empty).
// It is one simple command, and the silence at the end is not ffmpeg's: when the sound changes its channels or its rate on the
// way, ffmpeg starts its filters again.
fn bare_sound(input: &str, file: &str, filter: &str, [channels, rate]: [u32; 2], length: f64) -> Result<()> {
    let data = probe(input)?;
    let starts = data.streams.iter().filter_map(|stream| stream.start_time).reduce(f64::min).unwrap_or(0.0);
    let late = data.audio().and_then(|audio| audio.start_time).is_some_and(|start| start > starts + 0.001);
    let filters = format!("aresample={rate}:async=1{}{filter}", if late { ":first_pts=0" } else { "" });
    ffmpeg(&strings!["-i", input, "-map", "0:a:0", "-vn", "-af", filters, "-ac", channels, "-c:a", "pcm_f32le", "-f", "f32le", file])?;
    fs::File::options().write(true).open(file)?.set_len(js_round(length * f64::from(rate)) as u64 * u64::from(channels) * 4)?;
    Ok(())
}

/// Sound (48 kHz, its channels in turn) at a slower speed and the same pitch. Where it jumps up or down (a beat, a clap, a
/// word), it plays as it is, at its exact place; what lies between two jumps is stretched by going back a little again and
/// again, each time to where the wave goes on alike.
pub fn slow_sound(samples: &[f32], channels: usize, speed: f64, mut write: impl FnMut(f32) -> std::io::Result<()>) -> Result<()> {
    let mono: Vec<f32> = samples.chunks_exact(channels).map(|moment| moment.iter().sum::<f32>() / channels as f32).collect();
    let alike = |a: usize, b: usize, length: usize, step: usize| -> f32 {
        let (mut both, mut one, mut other) = (0.0, 1e-9, 1e-9);
        for n in (0..length).step_by(step) {
            let (a, b) = (mono[a + n], mono[b + n]);
            (both, one, other) = (both + a * b, one + a * a, other + b * b);
        }
        both / (one * other).sqrt()
    };
    // The place from `low` to `high` that goes on most like `from`.
    let best = |from: usize, low: usize, high: usize, length: usize| {
        let most = |places: &mut dyn Iterator<Item = usize>, step: usize| places.map(|at| (alike(from, at, length, step), at)).max_by(|a, b| a.0.total_cmp(&b.0)).map_or(low, |(_, at)| at);
        let near = most(&mut (low..=high).step_by(2), 4);
        most(&mut (near.max(low + 1) - 1..=(near + 1).min(high)), 1)
    };
    let mut written = 0;
    for part in sound_jumps(&mono).windows(2) {
        let (begin, end) = (part[0], part[1]);
        // How long this part gets: up to the exact place of the next jump.
        let long = ((end as f64 / speed).round() as usize).saturating_sub(written);
        let piece = ((end - begin) * 2 / 3).min(2048);
        let (fade, last) = (piece / 2, end - piece);
        let sharp = begin + 480.min(last - begin); // its first 10 ms are heard once
        let mut put = |at: usize| samples[at * channels..(at + 1) * channels].iter().try_for_each(|sample| write(*sample));
        for at in begin..begin + fade {
            put(at)?;
        }
        let (mut at, mut done) = (begin + fade, fade);
        loop {
            // (The last piece ends where the part ends, a few milliseconds sooner or later so that it fits.)
            let closing = long.saturating_sub(done) <= piece;
            let next = if closing {
                let middle = end - long.saturating_sub(done).max(fade);
                best(at, middle.saturating_sub(fade / 2).max(begin), (middle + fade / 2).min(end - fade), fade)
            } else {
                let middle = begin + ((done + fade) as f64 * (end - begin) as f64 / long as f64) as usize;
                let low = middle.saturating_sub(fade + fade / 2).clamp(sharp, last);
                best(at, low, middle.saturating_sub(fade / 2).clamp(low, last), fade)
            };
            // From one place to the other, as loud as before however alike they are.
            let same = alike(at, next, fade, 1).max(0.0);
            for n in 0..fade {
                let new = 0.5 - 0.5 * ((n as f32 + 0.5) / fade as f32 * std::f32::consts::PI).cos();
                let old = 1.0 - new;
                let level = 1.0 / (old * old + new * new + 2.0 * old * new * same).sqrt();
                for channel in 0..channels {
                    write((samples[(at + n) * channels + channel] * old + samples[(next + n) * channels + channel] * new) * level)?;
                }
            }
            (at, done) = (next + fade, done + fade);
            if closing {
                break;
            }
        }
        for at in at..end {
            samples[at * channels..(at + 1) * channels].iter().try_for_each(|sample| write(*sample))?;
        }
        written += done + end - at;
    }
    Ok(())
}

// Where a sound (48 kHz) gets at least 12 dB louder or quieter within a few milliseconds, with its begin and its end.
fn sound_jumps(sound: &[f32]) -> Vec<usize> {
    const STEP: usize = 120; // 2.5 ms
    const LEAST: usize = 960; // jumps closer than this (20 ms) are one
    let energy: Vec<f32> = sound.chunks(STEP).map(|part| part.iter().map(|sample| sample * sample).sum::<f32>() / STEP as f32).collect();
    // How much louder the 10 ms after a step are than the 10 ms before it (below 0: quieter); under -60 dB is silence.
    let louder: Vec<f32> = (0..energy.len()).map(|n| {
        let level = |part: &[f32]| (part.iter().sum::<f32>() / 4.0 + 1e-6).ln();
        level(&energy[n..(n + 4).min(energy.len())]) - level(&energy[n.saturating_sub(4)..n])
    }).collect();
    let mut jumps = vec![0];
    let mut rose = true;
    for n in 4..energy.len().saturating_sub(4) {
        let change = louder[n];
        if change.abs() < 2.8 || louder[n - 4..n].iter().any(|other| other.abs() >= change.abs()) || louder[n + 1..=n + 4].iter().any(|other| other.abs() > change.abs()) {
            continue;
        }
        // To the sample: the first loud one, or the one after the last loud one.
        let around = &sound[(n - 4) * STEP..(n + 4) * STEP];
        let loud = around.iter().fold(0f32, |most, sample| most.max(sample.abs())) / 4.0;
        let rises = change > 0.0;
        let place = if rises { around.iter().position(|sample| sample.abs() > loud) } else { around.iter().rposition(|sample| sample.abs() > loud).map(|at| at + 1) };
        let at = (n - 4) * STEP + place.unwrap_or(4 * STEP);
        // Of two that are close, the first counts, but a rise more than a fall.
        if rises && !rose && at < jumps[jumps.len() - 1] + LEAST {
            jumps.pop();
        }
        if at >= jumps[jumps.len() - 1] + LEAST && at + LEAST <= sound.len() {
            jumps.push(at);
            rose = rises;
        }
    }
    jumps.push(sound.len());
    jumps
}

/// The sound filter for playing at `speed` (1 = normal; "" then): atempo, which takes 0.5 and up per step, so slower
/// chains a few. atempo's overlapping windows put sharp sounds (a clap, a consonant) a little early, about 9 ms of
/// the original's time per step (18 ms at half speed): the sound is delayed by that much, so lip sync holds in slow motion.
pub fn tempo_filter(speed: f64) -> String {
    if speed == 1.0 {
        return String::new();
    }
    let mut steps = Vec::new();
    let mut rest = speed;
    while rest < 0.5 {
        steps.push("atempo=0.5".to_string());
        rest /= 0.5;
    }
    steps.push(format!("atempo={}", round_to(rest, 4)));
    // Measured with flash-and-beep clips: 9.2 ms / speed for one step (0.5 to 4x), 30% more for each further step.
    let early = 9.2 / speed * (1.0 + 0.3 * (steps.len() - 1) as f64);
    format!("{},adelay=delays={}:all=1", steps.join(","), round_to(early, 1))
}

/// Remove the sound.
pub fn mute(input: &str, output: &str) -> Result<()> {
    let source = require_picture(input)?;
    let mut args = reads(&source, input);
    args.extend(strings!["-map", "0:v:0", "-an"]);
    args.extend(copy_or_encode(&source, output));
    args.push(output.to_string());
    ffmpeg(&args)
}

/// Save only the sound (format from the output extension, e.g. .mp3 or .wav).
pub fn extract_audio(input: &str, output: &str) -> Result<()> {
    if !info(input)?.has_audio {
        bail!("Input has no audio.");
    }
    ffmpeg(&["-i", input, "-map", "0:a:0", "-vn", output])
}

/// Replace the video's sound with an audio file. Output stops at the shorter of the two.
pub fn add_audio(input: &str, audio: &str, output: &str) -> Result<()> {
    let source = require_picture(input)?;
    if !info(&require_file(audio)?)?.has_audio {
        bail!("\"{audio}\" has no sound to add.");
    }
    let mut args = reads(&source, input);
    args.extend(strings!["-i", audio, "-map", "0:v:0", "-map", "1:a:0"]);
    args.extend(copy_or_encode(&source, output));
    let sound = info(audio)?;
    args.extend(sound_args(&sound, output, false));
    args.extend(strings!["-shortest", output]);
    ffmpeg(&args)
}

/// Join videos one after another, at the first one's size (other shapes get bars, never stretched).
/// If any clip has sound, the clips without sound get silence, so no sound is lost.
pub fn concat(inputs: &[String], output: &str) -> Result<()> {
    if inputs.len() < 2 {
        bail!("Give at least 2 inputs.");
    }
    let infos = inputs.iter().map(|input| require_picture(input)).collect::<Result<Vec<_>>>()?;
    let with_audio = infos.iter().any(|i| i.has_audio) && !has_extension(output, &["gif"]);
    // Clips made alike (cut from the same file, say) are joined as they are: at once, and without losing anything.
    // (On the way each picture lies in an .mp4 of its own, which holds these codecs.)
    let copies = |clip: &VideoInfo| picture_fits(clip, output) && ["h264", "hevc", "av1", "vp9"].contains(&clip.codec.as_str());
    let held = inputs.par_iter().map(|input| held_whole(input)).collect::<Result<Vec<_>>>()?;
    let copied = if infos.iter().all(copies) { alike(inputs)? } else { None };
    // (Not when a sound goes on after its picture: the last frame has to stay for it. The end of an AAC sound may be empty.)
    let copied = copied.filter(|lengths| !with_audio || held.iter().zip(lengths).all(|(held, length)| held.sound < length + 0.03));
    // How long each clip is: its sound is made exactly as long, so picture and sound stay together.
    let whole = |(clip, held): (&VideoInfo, &Held)| clip.duration.min(held.picture.max(held.sound));
    let mut lengths = copied.clone().unwrap_or_else(|| infos.iter().zip(&held).map(whole).collect());
    // Everything takes the first clip's size and exact frame rate (24000/1001 stays 24000/1001, not 23.98). Every clip begins
    // at the frame nearest to where its sound begins, however long the ones before it are. One too short for a frame of its
    // own gets one, and its sound lasts as long.
    let fps = own_rate(&infos[0]);
    let (mut end, mut drawn) = (0.0, 0);
    let mut frames = Vec::new(); // of each clip
    for length in lengths.iter_mut().filter(|_| copied.is_none()) {
        let least = (drawn + 1) as f64 / fraction(&fps);
        *length = length.max(least - end);
        end += *length;
        let last = js_round(end * fraction(&fps)) as u64;
        frames.push(last - drawn);
        drawn = last;
    }

    let mut args: Vec<String> = infos.iter().zip(inputs).flat_map(|(clip, file)| reads(clip, file)).collect();
    let mut parts: Vec<String> = Vec::new();
    with_temp_dir(|folder| {
        let mut sounds = Vec::new();
        if with_audio {
            // Every clip's sound is decoded by itself, as long as its picture, and they are one long sound: a graph for all of
            // them would wait for itself when the sound of one changes its rate or its channels.
            let bare = |n: usize| -> Result<String> {
                let file = file_in(folder, &format!("sound-{n}.f32"));
                if infos[n].has_audio {
                    bare_sound(&inputs[n], &file, &format!(",{}", sound::STEREO), [2, sound::RATE], lengths[n])?;
                } else {
                    fs::File::create(&file)?.set_len(js_round(lengths[n] * f64::from(sound::RATE)) as u64 * 8)?;
                }
                Ok(file)
            };
            let files = (0..inputs.len()).into_par_iter().map(bare).collect::<Result<Vec<_>>>()?;
            let whole = file_in(folder, "sound.f32");
            let mut joined = fs::File::create(&whole)?;
            for file in files {
                std::io::copy(&mut fs::File::open(&file)?, &mut joined)?;
                fs::remove_file(file)?;
            }
            args.extend(strings!["-f", "f32le", "-ar", sound::RATE, "-ac", 2, "-i", whole]);
            sounds = strings!["-map", format!("{}:a", inputs.len())];
            sounds.extend(sound_args(&VideoInfo { has_audio: true, channels: 2, ..infos[0].clone() }, output, true));
        }
        let mut picture = strings!["-map", "[v]"];
        if copied.is_some() {
            // From files with only the picture: ffmpeg would count the sound's run-up (0.02 s of AAC) as the start of a clip.
            let mut list = String::new();
            for (n, (input, length)) in inputs.iter().zip(&lengths).enumerate() {
                let clip = file_in(folder, &format!("clip-{n}.mp4"));
                ffmpeg(&strings!["-i", input, "-map", "0:v:0", "-c", "copy", clip])?;
                list += &format!("{}\nduration {length:.6}\n", concat_line(&clip));
            }
            let clips = file_in(folder, "clips.txt");
            fs::write(&clips, list)?;
            args.extend(strings!["-f", "concat", "-safe", "0", "-i", clips]);
            picture = strings!["-map", format!("{}:v:0", inputs.len() + usize::from(with_audio)), "-c:v", "copy"];
        } else {
            let (width, height) = (even(f64::from(infos[0].width)), even(f64::from(infos[0].height)));
            for (n, ((clip, held), frames)) in infos.iter().zip(&held).zip(&frames).enumerate() {
                parts.push(format!(
                    "[{n}:v]{}{}scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,{},tpad=stop_mode=clone:stop=-1,trim=end_frame={frames},format=yuv420p[v{n}]",
                    if held.timed { "" } else { "setpts=PTS-STARTPTS," },
                    first_filters(clip),
                    fps_on_screen(fraction(&fps))
                ));
            }
            let joined: String = (0..inputs.len()).map(|n| format!("[v{n}]")).collect();
            // (Numbered again: joined, a clip of one frame has no length, and the next one would begin at the same time.)
            parts.push(format!("{joined}concat=n={},setpts=N/({fps})/TB,{}[v]", inputs.len(), last_filters(output)));
            picture.extend(encoder_args(output));
        }
        if !parts.is_empty() {
            args.extend(strings!["-filter_complex", parts.join(";")]);
        }
        args.extend(picture);
        args.extend(sounds);
        if copied.is_some() && has_extension(output, &["mp4", "m4v", "mov"]) {
            args.extend(strings!["-movflags", "+faststart"]);
        }
        args.push(output.to_string());
        ffmpeg_lasting(&args, None, lengths.iter().sum())
    })
}

// How long the picture of each of these files lasts when they can be joined without encoding: one codec with one set
// of settings, a steady frame rate, and a key frame to begin with. None when they differ, or a file does not say.
fn alike(inputs: &[String]) -> Result<Option<Vec<f64>>> {
    const SAME: &str = "codec_name,profile,level,width,height,pix_fmt,sample_aspect_ratio,r_frame_rate,avg_frame_rate,time_base,color_range,color_space,color_transfer,color_primaries,field_order,has_b_frames,extradata_size,extradata_hash";
    let mut first = None;
    let mut lengths = Vec::new();
    for input in inputs {
        let entries = format!("stream={SAME},start_time,duration,nb_frames:stream_side_data=rotation:packet=pts_time,flags");
        let told = run("ffprobe", &strings!["-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1", "-show_data_hash", "sha256", "-show_entries", entries, "-of", "json", input])?;
        let told: Value = serde_json::from_str(&told)?;
        let (mut stream, packet) = (told["streams"][0].clone(), &told["packets"][0]);
        let number = |value: &Value| value.as_str().map_or(f64::NAN, js_number);
        let [start, duration, frames] = ["start_time", "duration", "nb_frames"].map(|key| number(&stream[key]));
        let length = frames / fraction(stream["r_frame_rate"].as_str().unwrap_or(""));
        let begins = start == 0.0 && number(&packet["pts_time"]) == 0.0 && packet["flags"].as_str().is_some_and(|flags| flags.starts_with("K_"));
        // (A length that is not that of its frames, or none at all: some of them are hidden, or the rate changes.)
        let steady = length > 0.0 && (duration - length).abs() * frames <= 0.1 * length;
        if !begins || !steady || !stream["side_data_list"].is_null() || stream["extradata_hash"].is_null() {
            return Ok(None);
        }
        for own in ["start_time", "duration", "nb_frames"] {
            stream.as_object_mut().map(|stream| stream.remove(own));
        }
        if *first.get_or_insert(stream.clone()) != stream {
            return Ok(None);
        }
        lengths.push(length);
    }
    Ok(Some(lengths))
}

// The details of a file that must have a picture (a clear error for a sound file).
fn require_picture(input: &str) -> Result<VideoInfo> {
    let details = info(&require_file(input)?)?;
    if details.width == 0 {
        bail!("\"{input}\" has no picture (it is sound only). For sound, use the sound and listen commands.");
    }
    Ok(details)
}

/// Save the frame at `time` seconds as a picture. A time at (or just before) the end gives the last frame.
pub fn frame(input: &str, output: &str, time: f64) -> Result<()> {
    let source = require_picture(input)?;
    let duration = source.duration;
    if time < 0.0 || time > duration + 0.001 {
        bail!("--time {time} is outside the video (0 to {}s).", round(duration));
    }
    // JPEG wants full-range BT.601 colours; for PNG and the rest they are computed exactly, like read_frames does (ffmpeg's quick
    // way is up to 5 steps of 255 off on Intel and AMD processors). Not with bicublin: from 10-bit 4:2:0 to the 16-bit
    // PNG it leads to, ffmpeg makes wrong colours with it.
    let filters = if has_extension(output, &["jpg", "jpeg"]) { "scale=out_range=pc:out_color_matrix=bt601,format=yuvj420p" } else { "scale=flags=bicubic+accurate_rnd+full_chroma_int" };
    let chain = picture_chain(&source, filters, output);
    let _ = fs::remove_file(output); // so a missing frame is noticed below
    let frame_length = 1.0 / if source.fps > 0.0 { source.fps } else { 30.0 };
    // The picture can end before the sound: past its end, its last frame is the answer.
    let end = if source.picture_duration > 0.0 { source.picture_duration.min(duration) } else { duration };
    // A raw stream is read from its beginning: ffmpeg cannot jump in it.
    let from = |time: f64| if source.raw { (Vec::new(), format!("setpts=PTS-STARTPTS,trim=start={time},{chain}")) } else { (strings!["-ss", time], chain.clone()) };
    if time > end - 1.5 * frame_length {
        // The last frame: decode the last second and keep overwriting the picture, so the final one stays.
        let (seek, chain) = from((end - 1.0).max(0.0));
        let shown = strings!["-map", "0:v:0", "-vf", chain, "-update", "1", output];
        ffmpeg(&[seek, reads(&source, input), shown].concat())?;
    } else {
        let (seek, chain) = from(time);
        let mut shown = strings!["-map", "0:v:0", "-vf", chain, "-frames:v", "1", "-update", "1"];
        if has_extension(output, &["png"]) {
            shown.extend(strings!["-compression_level", "1"]); // the command takes half the time, the file is 20% bigger
        }
        shown.push(output.to_string());
        ffmpeg(&[seek, reads(&source, input), shown].concat())?;
    }
    if fs::metadata(output).map(|m| m.len()).unwrap_or(0) == 0 {
        bail!("There is no frame at --time {time} (the picture ends earlier). Try a smaller --time.");
    }
    Ok(())
}

/// Fade in from a color at the start and/or out to it at the end, picture and sound together.
pub fn fade(input: &str, output: &str, fade_in: f64, fade_out: f64, color: &str) -> Result<()> {
    if fade_in < 0.0 || fade_out < 0.0 {
        bail!("--in and --out are seconds, 0 or more.");
    }
    if fade_in <= 0.0 && fade_out <= 0.0 {
        bail!("Give --in and/or --out (seconds).");
    }
    let [r, g, b, _] = color_rgba(color)?;
    let color = format!("0x{r:02X}{g:02X}{b:02X}");
    let source = require_picture(input)?;
    let duration = source.duration;
    if fade_in + fade_out > duration {
        bail!("The fades ({}s) are longer than the video ({}s).", fade_in + fade_out, round(duration));
    }
    let mut picture = Vec::new();
    let mut sound = Vec::new();
    if fade_in > 0.0 {
        picture.push(format!("fade=t=in:st=0:d={fade_in}:color={color}"));
        sound.push(format!("afade=t=in:st=0:d={fade_in}"));
    }
    if fade_out > 0.0 {
        let start = round_to(duration - fade_out, 3);
        picture.push(format!("fade=t=out:st={start}:d={fade_out}:color={color}"));
        sound.push(format!("afade=t=out:st={start}:d={fade_out}"));
    }
    let mut args = reads(&source, input);
    args.extend(strings!["-map", "0:v:0", "-vf", picture_chain(&source, &picture.join(","), output)]);
    args.extend(sound_map(output));
    if source.has_audio && takes_audio(output) {
        args.extend(strings!["-af", sound.join(",")]);
    }
    args.extend(picture_encoder(&source, output));
    args.extend(sound_args(&source, output, true));
    args.push(output.to_string());
    ffmpeg(&args)
}

// How many bytes of decoded picture `reverse` holds at once.
const REVERSE_BYTES: u64 = 200_000_000;

/// Play backwards, picture and sound: the whole file, from its end to its start. Where the sound goes on after the
/// picture, the last picture stays, as a player shows it: reversed, that is what comes first. The picture is decoded a few
/// frames at a time, from the end, straight into the encoder: memory stays small however long the video is, and nothing
/// is encoded twice.
pub fn reverse(input: &str, output: &str) -> Result<()> {
    let source = require_picture(input)?;
    let held = held_whole(input)?;
    let fps = edit_fps(&source);
    let (width, height) = ((source.width & !1).max(2), (source.height & !1).max(2));
    let see_through = stays_see_through(&source, output);
    let (raw, bits) = if see_through { ("yuva444p10le", 64) } else { ("yuv420p", 12) };
    let bytes = (u64::from(width) * u64::from(height) * bits / 8) as usize; // of one frame
    let together = (REVERSE_BYTES / bytes as u64).clamp(8, 1000);
    with_temp_dir(|folder| {
        let sounds = source.has_audio && takes_audio(output);
        let timed = with_times(input, &held, folder)?;
        let from = VideoInfo { steady: info(&timed)?.steady, vfr: false, alpha: source.alpha && !see_through, ..source.clone() };
        let front = all_first_filters(&timed, &VideoInfo { steady: None, ..from.clone() })?;
        let frames = ((held.picture * fps - 0.05).ceil() as u64).max(1);
        // How often the next picture is shown again: the last one for as long as the sound goes on after it.
        let mut again = if sounds { ((held.sound - held.picture) * fps).round().max(0.0) as u64 } else { 0 };
        let decode = |piece: u64| -> Result<Reading> {
            let first = piece * together;
            let count = together.min(frames - first);
            let filters = format!(
                "{}{},{front}crop={width}:{height}:0:0,scale=out_color_matrix=bt709:out_range=tv,format={raw},trim=end_frame={count},reverse",
                one_size(&from),
                fps_on_screen(fps)
            );
            let mut args = strings!["-hide_banner", "-loglevel", "error"];
            if first > 0 {
                args.extend(strings!["-noaccurate_seek", "-ss", first as f64 / fps]);
            }
            args.extend(reads(&from, &timed));
            args.extend(strings!["-map", "0:v:0", "-vf", filters, "-f", "rawvideo", "-"]);
            let (messages, stderr) = Messages::new()?;
            let mut command = Process::new(FFMPEG.as_str());
            command.args(reading_alpha(&args)).stdin(Stdio::null()).stderr(stderr);
            let (ffmpeg, pictures) = spawn_with_frames(command, false)?;
            Ok(Reading { ffmpeg, pictures, args, messages })
        };
        let mut args = strings!["-f", "rawvideo", "-pix_fmt", raw];
        args.extend(strings!["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]);
        args.extend(strings!["-s", format!("{width}x{height}"), "-r", fps, "-i", "-"]);
        if sounds {
            args.extend(reversed_sound(input, &file_in(folder, "sound.raw"), (frames + again) as f64 / fps)?);
            args.extend(strings!["-map", "0:v", "-map", "1:a"]);
            args.extend(sound_args(&source, output, true));
        }
        let ready_made = VideoInfo { vfr: false, hdr: false, alpha: see_through, steady: None, ..source.clone() };
        args.extend(strings!["-vf", picture_chain(&ready_made, "", output)]);
        args.extend(picture_encoder(&ready_made, output));
        args.push(output.to_string());
        encode_from_pipe(&args, Some(([width, height], frames + again)), |mut into| {
            // While a piece is encoded, the one before it is decoded.
            let last = (frames - 1) / together;
            let mut ready = Some(decode(last)?);
            let mut pictures = Vec::new();
            let mut sent = 0;
            for piece in (0..=last).rev() {
                let Some(mut reading) = ready.take() else { break };
                if piece > 0 {
                    ready = Some(decode(piece - 1)?);
                }
                pictures.clear();
                reading.pictures.read_to_end(&mut pictures)?;
                let (ended_well, problems) = (reading.ffmpeg.wait()?.success(), reading.messages.read());
                let missing = together.min(frames - piece * together) - (pictures.len() / bytes) as u64;
                // (A picture may end a little before its file says, and is then shown for longer. More is missing for a reason.)
                if !ended_well || missing as f64 > (fps * 0.1).max(1.5) {
                    bail!("ffmpeg failed: {missing} frames of \"{input}\" cannot be read. {}", problems.trim());
                }
                note_damage(&reading.args, &problems);
                again += missing;
                if let Some(first) = pictures.get(..bytes) {
                    sent += again + (pictures.len() / bytes) as u64;
                    for _ in 0..std::mem::take(&mut again) {
                        into.write_all(first)?;
                    }
                    into.write_all(&pictures)?;
                }
            }
            Ok(sent)
        })
    })
}

// An ffmpeg that gives pictures through a pipe. It is stopped when nobody wants them any more.
struct Reading {
    ffmpeg: Child,
    pictures: fs::File,
    args: Vec<String>,
    messages: Messages,
}

impl Drop for Reading {
    fn drop(&mut self) {
        let _ = self.ffmpeg.kill();
        let _ = self.ffmpeg.wait();
    }
}

// Writes the sound of a video backwards, exactly `length` seconds of it, as bare samples; returns the ffmpeg input
// that reads them. They change places in the file, a block from each end at a time, so an hour needs no memory.
fn reversed_sound(input: &str, file: &str, length: f64) -> Result<Vec<String>> {
    let probed = probe(input)?;
    let audio = probed.audio().context("no sound")?;
    let rate = audio.sample_rate.as_ref().and_then(|rate| rate.parse().ok()).unwrap_or(sound::RATE);
    let channels = audio.channels.unwrap_or(2).max(1);
    bare_sound(input, file, "", [channels, rate], length)?;
    let moment = channels as usize * 4; // bytes: one sample of every channel
    let block = moment * 65_536;
    let mut samples = fs::File::options().read(true).write(true).open(file)?;
    let (mut left, mut right) = (0, samples.metadata()?.len() as usize / moment * moment);
    let turned = |bytes: Vec<u8>| -> Vec<u8> { bytes.chunks_exact(moment).rev().flatten().copied().collect() };
    while left < right {
        // The middle is one block turned around; before it, two blocks change places.
        let size = if right - left <= 2 * block { right - left } else { block };
        let mut read = |at: usize| -> Result<Vec<u8>> {
            let mut bytes = vec![0; size];
            samples.seek(SeekFrom::Start(at as u64))?;
            samples.read_exact(&mut bytes)?;
            Ok(turned(bytes))
        };
        let (first, last) = (read(left)?, read(right - size)?);
        samples.seek(SeekFrom::Start(left as u64))?;
        samples.write_all(&last)?;
        samples.seek(SeekFrom::Start((right - size) as u64))?;
        samples.write_all(&first)?;
        (left, right) = (left + size, right - size);
    }
    Ok(strings!["-f", "f32le", "-ar", rate, "-ac", channels, "-i", file])
}

/// What `stabilize` did: how far the shake moved the picture (pixels, at its worst), how much each shot was enlarged
/// to hide the moving edges (the most, 0.05 = 5%), and how many shots it found.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Stabilized {
    pub shake: f64,
    pub zoom: f64,
    pub shots: usize,
}

// How far a shot is enlarged at most to hide its moving edges, when --zoom does not say.
const MOST_ZOOM: f64 = 0.15;

/// Calm down shaky handheld video: the camera's movement (shifts, turns and small zooms) is followed through every
/// frame, and replaced by a calm one that still goes where the camera went. Shots are found and treated one by one.
/// strength 0..1: how calm (0.5 smooths what is quicker than about 3 seconds). zoom: how much to enlarge to hide the
/// moving edges (None: as much as each shot needs, up to 15%; 0 keeps the whole picture and fills the edges by
/// mirroring). The picture never moves further than the enlargement hides.
pub fn stabilize(input: &str, output: &str, strength: f64, zoom: Option<f64>) -> Result<Stabilized> {
    let source = require_picture(input)?;
    if !(0.0..=1.0).contains(&strength) {
        bail!("--strength is 0..1.");
    }
    if zoom.is_some_and(|zoom| !(0.0..=0.5).contains(&zoom)) {
        bail!("--zoom is 0..0.5 (0.05 = 5% bigger).");
    }
    held_whole(input)?;
    // Without a graphics chip: ffmpeg's deshake, which looks for shifts only (16, 32 or 48 pixels) and calms them less.
    if gpu::gpu().is_err() {
        let (search, zoom) = (16.0 * js_round(1.0 + strength * 2.0), zoom.unwrap_or(0.05));
        let crop = if zoom > 0.0 { format!(",crop=iw/{0}:ih/{0},scale={1}:{2}", 1.0 + zoom, even(f64::from(source.width)), even(f64::from(source.height))) } else { String::new() };
        // It smooths the camera's path over the frames before: after 120 of them a part follows the same path.
        let frames = js_round(source.picture_duration * fraction(&source.rate));
        edit_in_parts(&source, [input, output], &format!("deshake=rx={search}:ry={search}:edge=mirror{crop},setsar=1"), "", &source.rate, frames, 120.0 / source.fps.max(1.0))?;
        return Ok(Stabilized { shake: search, zoom, shots: 1 });
    }
    let fps = edit_fps(&source);
    let (width, height) = (f64::from(source.width & !1), f64::from(source.height & !1));
    let calm = 0.8 * 14f64.powf(strength); // seconds: movement quicker than this is shake
    let mut moves = camera_moves(input, &source, fps, None)?;
    // A shot under half a second (or a flash) goes with the one before it: too short to be calmed and enlarged by itself.
    let shortest = (fps / 2.0).ceil() as usize;
    let mut begins = 0;
    for n in 1..moves.len() {
        if moves[n].is_none() {
            if n - begins < shortest || moves.len() - n < shortest {
                moves[n] = Some([0.0; 4]);
            } else {
                begins = n;
            }
        }
    }
    let mut answer = Stabilized { shake: 0.0, zoom: 0.0, shots: 0 };
    let mut frames: Vec<Steadied> = Vec::with_capacity(moves.len());
    for shot in moves.chunk_by(|_, next| next.is_some()) {
        let steadied = steady_shot(shot, width, height, (calm * fps / std::f64::consts::TAU).powi(4), zoom);
        answer.shake = steadied.iter().map(|s| round_to(s.shift[0].hypot(s.shift[1]), 1)).fold(answer.shake, f64::max);
        answer.zoom = steadied.iter().map(|s| round_to(s.zoom, 3)).fold(answer.zoom, f64::max);
        answer.shots += 1;
        frames.extend(steadied);
    }
    // Nothing shakes: the picture as it is.
    if frames.iter().all(|frame| *frame == Steadied::default()) {
        edit_picture(input, output, "")?;
        return Ok(answer);
    }
    let shader = steady_shader()?;
    let size = [(source.width & !1).max(2), (source.height & !1).max(2)];
    move_frames([input, output], &source, size, FrameOptions { width: Some(size[0]), height: Some(size[1]), ..Default::default() }, |number| {
        let steady = frames.get(number).or(frames.last()).copied().filter(|steady| *steady != Steadied::default());
        let shader = &shader;
        Ok(steady.map(|steady| move |picture: Picture| {
            let (sin, cos) = steady.turn.sin_cos();
            let shift = steady.shift.map(|v| v as f32);
            let numbers: [(&str, &[f32]); 3] = [("shift", &shift), ("turn", &[cos as f32, sin as f32]), ("size", &[((1.0 + steady.zoom) * (1.0 + steady.grow)) as f32])];
            shader.draw(picture.width, picture.height, &[&picture], &numbers)
        }))
    })?;
    Ok(answer)
}

// Writes a video whose frames the graphics chip moves. size: of the new frames. read: how to read the old ones. place: how a
// frame (by its number) is drawn, None for one that stays as it is. Frames that hold 4:2:0 colour go to the chip as they are,
// and in BT.709 yuv to the encoder: ffmpeg converts nothing, and a BT.709 frame that stays is not touched at all.
fn move_frames<D: Fn(Picture) -> Result<Picture>>([input, output]: [&str; 2], source: &VideoInfo, [width, height]: [u32; 2], read: FrameOptions, mut place: impl FnMut(usize) -> Result<Option<D>>) -> Result<()> {
    let transparent = stays_see_through(source, output);
    let own = if transparent || has_extension(output, &["gif"]) { None } else { probe(input)?.video().and_then(fx::own_yuv) };
    let yuv = own.is_some();
    // (Not `even`, which is for frames that stay where they are.)
    let given = own.map_or(Format::RGBA, |own| Format { even: false, ..own });
    let format = if yuv { Format::video(Packing::Yuv420p, Colour::VIDEO) } else { Format::RGBA };
    let fps = edit_fps(source);
    let audio = source.has_audio.then(|| input.to_string());
    let audio_copy = sound_args(source, output, false).iter().any(|arg| arg == "copy");
    let mut writer = write_video(output, &VideoOptions { width, height, fps, audio, audio_copy, seconds: source.duration, transparent, yuv, ..Default::default() })?.behind(3);
    let mut readback = Reader::new(width, height, &format, 3)?;
    let mut frames = read_frames(input, &FrameOptions { fps: Some(fps), on_screen: true, whole: true, yuv, ..read })?.ahead(3);
    let mut number = 0;
    while let Some(frame) = frames.next().transpose()? {
        let draw = place(number)?;
        if draw.is_some() || given != format {
            let picture = Picture::from_frame(&frame.pixels, frame.width, frame.height, &given)?;
            let picture = draw.map_or(Ok(picture.clone()), |draw| draw(picture))?;
            frames.recycle(frame.pixels);
            if let Some(pixels) = readback.read(&picture)? {
                writer.write(pixels)?;
                readback.recycle(writer.spare(0));
            }
        } else {
            while let Some(pixels) = readback.last()? {
                writer.write(pixels)?;
            }
            writer.write(frame.pixels)?;
        }
        number += 1;
    }
    while let Some(pixels) = readback.last()? {
        writer.write(pixels)?;
    }
    writer.finish()
}

// A frame moved by `shift` (pixels) and `turn` around its middle, `size` times bigger; mirrored past its edges. Drawn on
// less than the frame, it is a crop around its middle.
// Catmull-Rom on display values: as sharp as it was, without dark lines along bright edges.
const STEADY_SHADER: &str = "
fn pixel(at: vec2i) -> vec4f {
  let size = vec2i(textureDimensions(source));
  let turned = ((at % (2 * size)) + 2 * size) % (2 * size);
  let light = textureLoad(source, min(turned, 2 * size - 1 - turned), 0);
  return vec4f(toDisplay(max(light.rgb, vec3f(0.0)) / max(light.a, 0.0001)) * light.a, light.a);
}
fn weights(t: f32) -> vec4f {
  return vec4f(((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0, ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t);
}
fn shade(uv: vec2f) -> vec4f {
  let away = (uv - 0.5) * n.resolution / n.size - n.shift;
  let p = vec2f(textureDimensions(source)) * 0.5 + vec2f(n.turn.x * away.x + n.turn.y * away.y, n.turn.x * away.y - n.turn.y * away.x) - 0.5;
  let first = vec2i(floor(p));
  let across = weights(fract(p.x));
  let down = weights(fract(p.y));
  var sum = vec4f(0.0);
  for (var y = 0; y < 4; y++) {
    for (var x = 0; x < 4; x++) { sum += pixel(first + vec2i(x - 1, y - 1)) * across[x] * down[y]; }
  }
  let alpha = clamp(sum.a, 0.0, 1.0);
  return vec4f(toLight(max(sum.rgb, vec3f(0.0)) / max(alpha, 0.0001)) * alpha, alpha);
}";

fn steady_shader() -> Result<Shader> {
    Shader::wgsl("steady", STEADY_SHADER, &["source"], &[("shift", "vec2"), ("turn", "vec2"), ("size", "float")])
}

// Where a steadied frame goes: moved by `shift` (pixels), turned (radians) and grown (a part), then the shot's zoom.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Steadied {
    shift: [f64; 2],
    turn: f64,
    grow: f64,
    zoom: f64,
}

// One shot's frames, steadied. moves: how the picture moved up to each frame (x and y as parts of the width and height,
// turn, growth). stiff: how much bends in the new path cost (see smooth_path).
fn steady_shot(moves: &[Option<[f64; 4]>], width: f64, height: f64, stiff: f64, zoom: Option<f64>) -> Vec<Steadied> {
    // The camera's path: where the picture's content is in every frame, from the first one on.
    let mut at = [0.0; 4];
    let mut paths: [Vec<f64>; 4] = Default::default();
    for (n, moved) in moves.iter().enumerate() {
        let [x, y, turn, grow] = moved.filter(|_| n > 0).unwrap_or_default();
        for ((path, at), step) in paths.iter_mut().zip(&mut at).zip([x * width, y * height, turn, grow]) {
            *at += step;
            path.push(*at);
        }
    }
    let [x, y, turn, grow] = &paths;
    // The part of the frame at each side that turning and growing need, on top of a shift.
    let sides = |turn: f64, grow: f64| [turn.abs() * height / 2.0 + grow.abs() * width / 2.0, turn.abs() * width / 2.0 + grow.abs() * height / 2.0];
    // How much of the frame may be lost at its sides (0.1 = a tenth, half of it on each side).
    let free = vec![f64::INFINITY; moves.len()];
    let lost = match zoom {
        Some(zoom) if zoom > 0.0 => 1.0 - 1.0 / (1.0 + zoom),
        Some(_) => 0.2, // mirrored edges, so nothing is lost
        None => {
            let [x, y, turn, grow] = [x, y, turn, grow].map(|path| corrections(path, &free, stiff));
            let needs = (0..moves.len()).map(|n| {
                let [across, down] = sides(turn[n], grow[n]);
                (2.0 * (x[n].abs() + across) / width).max(2.0 * (y[n].abs() + down) / height)
            });
            needs.fold(0.0, f64::max).min(1.0 - 1.0 / (1.0 + MOST_ZOOM))
        }
    };
    // A shot that was still already stays as it is, to the pixel.
    if lost * width.max(height) < 2.0 {
        return vec![Steadied::default(); moves.len()];
    }
    let turn = corrections(turn, &vec![0.4 * lost * (height / width).min(width / height); moves.len()], stiff);
    let grow = corrections(grow, &vec![0.2 * lost; moves.len()], stiff);
    let left: Vec<[f64; 2]> = turn.iter().zip(&grow).map(|(turn, grow)| sides(*turn, *grow)).collect();
    let x = corrections(x, &left.iter().map(|sides| lost * width / 2.0 - sides[0]).collect::<Vec<_>>(), stiff);
    let y = corrections(y, &left.iter().map(|sides| lost * height / 2.0 - sides[1]).collect::<Vec<_>>(), stiff);
    let zoom = if zoom == Some(0.0) { 0.0 } else { 1.0 / (1.0 - lost) - 1.0 };
    (0..moves.len()).map(|n| Steadied { shift: [x[n], y[n]], turn: turn[n], grow: grow[n], zoom }).collect()
}

// How far each point of a path has to move to be on a calm one, at most `most` away.
fn corrections(path: &[f64], most: &[f64], stiff: f64) -> Vec<f64> {
    // Where the calm path strays too far, it is held closer to the old one, a little more each round, until it fits:
    // so it bends early and gently, instead of running into a wall.
    let mut hold = vec![1.0; path.len()];
    let mut away = Vec::new();
    for _ in 0..80 {
        away = smooth_path(path, &hold, stiff).iter().zip(path).map(|(calm, own)| calm - own).collect();
        let mut fits = true;
        for ((hold, away), most) in hold.iter_mut().zip(&away).zip(most) {
            let part = away.abs() / most.max(1e-9);
            fits &= part <= 1.01;
            *hold = (*hold * part * part).max(1.0);
        }
        if fits {
            break;
        }
    }
    away.iter().zip(most).map(|(away, most)| away.clamp(-most.max(0.0), most.max(0.0))).collect()
}

// The path that is close to this one (each point as much as its `hold`) and bends little (`stiff`): the lowest sum of
// hold * distance² + stiff * bend². Solved exactly (each point only touches the two on either side of it).
fn smooth_path(path: &[f64], hold: &[f64], stiff: f64) -> Vec<f64> {
    let n = path.len();
    let (mut own, mut one, mut two) = (hold.to_vec(), vec![0.0; n], vec![0.0; n]); // the matrix: its diagonal, and the two under it
    for k in 0..n.saturating_sub(2) {
        own[k] += stiff;
        own[k + 1] += 4.0 * stiff;
        own[k + 2] += stiff;
        one[k + 1] -= 2.0 * stiff;
        one[k + 2] -= 2.0 * stiff;
        two[k + 2] += stiff;
    }
    let mut calm: Vec<f64> = path.iter().zip(hold).map(|(p, h)| p * h).collect();
    for k in 0..n {
        if k >= 2 {
            let part = two[k] / own[k - 2];
            one[k] -= two[k] * one[k - 1];
            own[k] -= part * two[k];
            calm[k] -= part * calm[k - 2];
            two[k] = part;
        }
        if k >= 1 {
            let part = one[k] / own[k - 1];
            own[k] -= part * one[k];
            calm[k] -= part * calm[k - 1];
            one[k] = part;
        }
    }
    for k in (0..n).rev() {
        calm[k] /= own[k];
        if k + 1 < n {
            calm[k] -= one[k + 1] * calm[k + 1];
        }
        if k + 2 < n {
            calm[k] -= two[k + 2] * calm[k + 2];
        }
    }
    calm
}

// A small grey picture, for following movement.
struct Grey {
    width: usize,
    height: usize,
    light: Vec<f32>,
}

impl Grey {
    fn of(frame: &Frame) -> Grey {
        let light = frame.pixels.chunks_exact(4).map(|p| (0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2])) / 255.0).collect();
        Grey { width: frame.width as usize, height: frame.height as usize, light }
    }

    fn half(&self) -> Grey {
        let (width, height) = (self.width / 2, self.height / 2);
        let at = |x: usize, y: usize| self.light[y * self.width + x];
        let light = (0..height).flat_map(|y| (0..width).map(move |x| (x * 2, y * 2))).map(|(x, y)| (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1)) / 4.0).collect();
        Grey { width, height, light }
    }

    // The light between pixels. The point must be inside.
    fn at(&self, x: f32, y: f32) -> f32 {
        let (left, top) = (x as usize, y as usize);
        let (across, down) = (x - left as f32, y - top as f32);
        let row = |y: usize| {
            let at = y * self.width + left;
            self.light[at] + (self.light[at + 1] - self.light[at]) * across
        };
        let (upper, lower) = (row(top), row(top + 1));
        upper + (lower - upper) * down
    }

    fn holds(&self, x: f32, y: f32, edge: f32) -> bool {
        x >= edge && y >= edge && x < self.width as f32 - 1.0 - edge && y < self.height as f32 - 1.0 - edge
    }
}

// Points that are easy to follow (corners and texture), one from every part of the picture that has one, so the scene
// decides and not one busy thing in it.
fn good_points(picture: &Grey) -> Vec<[f32; 2]> {
    const CELL: usize = 16;
    const EDGE: usize = 9; // follow_point looks 8 pixels to every side
    let (width, height) = (picture.width, picture.height);
    let at = |x: usize, y: usize| picture.light[y * width + x];
    let mut points = Vec::new();
    for top in (CELL / 2..height.saturating_sub(CELL)).step_by(CELL) {
        for left in (CELL / 2..width.saturating_sub(CELL)).step_by(CELL) {
            let mut best = (4e-4, None); // flatter than this is noise
            for y in (top..(top + CELL).min(height - EDGE)).step_by(3) {
                for x in (left..(left + CELL).min(width - EDGE)).step_by(3) {
                    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
                    for v in y - 3..=y + 3 {
                        for u in x - 3..=x + 3 {
                            let (gx, gy) = (at(u + 1, v) - at(u - 1, v), at(u, v + 1) - at(u, v - 1));
                            (xx, xy, yy) = (xx + gx * gx, xy + gx * gy, yy + gy * gy);
                        }
                    }
                    let weakest = ((xx + yy) - ((xx - yy) * (xx - yy) + 4.0 * xy * xy).sqrt()) / 98.0;
                    if weakest > best.0 {
                        best = (weakest, Some([x as f32, y as f32]));
                    }
                }
            }
            points.extend(best.1);
        }
    }
    points
}

// Where a point of one picture is in the next (Lucas and Kanade: from the smallest copy of the pictures to the biggest),
// or None when it cannot be followed. sizes: the pictures from big to small, each half the one before.
fn follow_point(before: &[Grey], after: &[Grey], [x, y]: [f32; 2], start: [f32; 2]) -> Option<[f32; 2]> {
    const REACH: i32 = 7;
    let mut moved = start.map(|v| v / 2.0);
    let mut seen = Vec::with_capacity(225);
    for level in (0..before.len()).rev() {
        moved = moved.map(|v| v * 2.0);
        let scale = 1.0 / (1 << level) as f32;
        let (px, py) = ((x + 0.5) * scale - 0.5, (y + 0.5) * scale - 0.5);
        let (from, to) = (&before[level], &after[level]);
        if !from.holds(px, py, REACH as f32 + 1.0) {
            continue; // too near the edge of a small copy: the bigger ones can still find it
        }
        seen.clear();
        let (mut xx, mut xy, mut yy, mut mean) = (0.0, 0.0, 0.0, 0.0);
        for v in -REACH..=REACH {
            for u in -REACH..=REACH {
                let (u, v) = (px + u as f32, py + v as f32);
                let (gx, gy) = ((from.at(u + 1.0, v) - from.at(u - 1.0, v)) / 2.0, (from.at(u, v + 1.0) - from.at(u, v - 1.0)) / 2.0);
                let light = from.at(u, v);
                (xx, xy, yy, mean) = (xx + gx * gx, xy + gx * gy, yy + gy * gy, mean + light);
                seen.push([u, v, light, gx, gy]);
            }
        }
        let count = seen.len() as f32;
        mean /= count;
        let whole = xx * yy - xy * xy;
        if whole < 1e-9 {
            continue;
        }
        let mut off = f32::INFINITY;
        for _ in 0..12 {
            if !to.holds(px + moved[0], py + moved[1], REACH as f32) {
                return None;
            }
            // Light is compared from its middle, so a camera that opens up does not look like movement.
            let now = |[u, v, ..]: [f32; 5]| to.at(u + moved[0], v + moved[1]);
            let bright = seen.iter().map(|s| now(*s)).sum::<f32>() / count - mean;
            let (mut bx, mut by) = (0.0, 0.0);
            off = 0.0;
            for s in &seen {
                let other = s[2] - now(*s) + bright;
                (bx, by, off) = (bx + other * s[3], by + other * s[4], off + other.abs());
            }
            let step = [(yy * bx - xy * by) / whole, (xx * by - xy * bx) / whole];
            moved = [moved[0] + step[0], moved[1] + step[1]];
            if step[0].abs() + step[1].abs() < 0.01 {
                break;
            }
        }
        // It looks different there: something else, or a blur.
        let contrast = seen.iter().map(|s| (s[2] - mean).abs()).sum::<f32>();
        if level == 0 && off > (0.6 * contrast).max(0.02 * count) {
            return None;
        }
    }
    Some(moved)
}

// How the camera moved the picture from one frame to the next: x and y (parts of its width and height), its turn
// (radians) and its growth (a part); None when there is no telling. Things that move on their own are left out: it is
// the one movement most points agree on.
fn camera_move(before: &[Grey], after: &[Grey], start: [f32; 2]) -> Option<[f64; 4]> {
    let (width, height) = (before[0].width as f64, before[0].height as f64);
    let points = good_points(&before[0]);
    // Each point from the middle of the picture, and how it moved.
    let moved: Vec<[f64; 4]> = points
        .iter()
        .filter_map(|p| follow_point(before, after, *p, start).map(|m| [f64::from(p[0]) + 0.5 - width / 2.0, f64::from(p[1]) + 0.5 - height / 2.0, f64::from(m[0]), f64::from(m[1])]))
        .collect();
    if moved.len() < 12 || moved.len() * 4 < points.len() {
        return None;
    }
    let off = |[x, y, turn, grow]: [f64; 4], p: &[f64; 4]| (x + grow * p[0] - turn * p[1] - p[2]).hypot(y + turn * p[0] + grow * p[1] - p[3]);
    // Two points give a movement: the pair that the most others agree with.
    let mut seed = 1u64;
    let mut pick = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        moved[(seed >> 33) as usize % moved.len()]
    };
    let mut best = (0, [0.0; 4]);
    for _ in 0..150 {
        let (a, b) = (pick(), pick());
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let apart = dx * dx + dy * dy;
        if apart < 400.0 {
            continue;
        }
        let (mx, my) = (b[2] - a[2], b[3] - a[3]);
        let (grow, turn) = ((dx * mx + dy * my) / apart, (dx * my - dy * mx) / apart);
        let guess = [a[2] - grow * a[0] + turn * a[1], a[3] - turn * a[0] - grow * a[1], turn, grow];
        let agree = moved.iter().filter(|p| off(guess, p) < 0.8).count();
        if agree > best.0 {
            best = (agree, guess);
        }
    }
    if best.0 < 10 || best.0 * 4 < moved.len() {
        return None;
    }
    // Then the best fit to all that agree, twice.
    let mut found = best.1;
    for _ in 0..2 {
        let agree: Vec<&[f64; 4]> = moved.iter().filter(|p| off(found, p) < 0.8).collect();
        let count = agree.len() as f64;
        let mean = |n: usize| agree.iter().map(|p| p[n]).sum::<f64>() / count;
        let [cx, cy, mx, my] = [mean(0), mean(1), mean(2), mean(3)];
        let (mut spread, mut grow, mut turn) = (1e-9, 0.0, 0.0);
        for p in &agree {
            let [x, y, u, v] = [p[0] - cx, p[1] - cy, p[2] - mx, p[3] - my];
            spread += x * x + y * y;
            grow += x * u + y * v;
            turn += x * v - y * u;
        }
        (grow, turn) = (grow / spread, turn / spread);
        found = [mx - grow * cx + turn * cy, my - turn * cx - grow * cy, turn, grow];
    }
    Some([found[0] / width, found[1] / height, found[2], found[3]])
}

// How far a small copy moved as a whole, in its pixels: the shift, up to an eighth of it, at which it is most like the
// next one.
fn jolt(before: &Grey, after: &Grey) -> [f32; 2] {
    let (width, height) = (before.width as i32, before.height as i32);
    let (across, down) = (width / 8, height / 8);
    let unlike = |x: i32, y: i32| -> f32 {
        let rows = (y.max(0)..height + y.min(0)).step_by(2);
        let off = rows.flat_map(|v| (x.max(0)..width + x.min(0)).step_by(2).map(move |u| (u, v)));
        let (sum, count) = off.fold((0.0, 0), |(sum, count), (u, v)| (sum + (after.light[(v * width + u) as usize] - before.light[((v - y) * width + u - x) as usize]).abs(), count + 1));
        sum / count.max(1) as f32
    };
    let shifts = (-down..=down).flat_map(|y| (-across..=across).map(move |x| (x, y)));
    let best = shifts.map(|(x, y)| (unlike(x, y), x, y)).min_by(|a, b| a.0.total_cmp(&b.0));
    best.map_or([0.0; 2], |(_, x, y)| [x as f32, y as f32])
}

// How a picture without points to follow (dark, blurred, hardly any detail) moved as a whole: the shift, in pixels, that
// makes it most like the next one (found in the middle copies: thin lines are lost in the smallest). And how unlike they
// still are then: 0 = the same, about 1 = another picture.
fn whole_move(before: &[Grey], after: &[Grey]) -> ([f32; 2], f32) {
    let mut moved = jolt(&before[1], &after[1]);
    let mut unlike = 1.0;
    for level in [1, 0] {
        let (from, to) = (&before[level], &after[level]);
        let step = if level == 0 { 2 } else { 1 };
        let light = |x: usize, y: usize| from.light[y * from.width + x];
        let mean = from.light.iter().sum::<f32>() / from.light.len().max(1) as f32;
        let contrast = from.light.iter().map(|light| (light - mean).abs()).sum::<f32>() / from.light.len().max(1) as f32;
        let mut best = (f32::INFINITY, moved);
        for _ in 0..12 {
            // Light is compared from its middle (see follow_point): the rows are gradient across, gradient down, difference.
            let mut seen: Vec<[f32; 3]> = Vec::new();
            for y in (1..from.height.saturating_sub(1)).step_by(step) {
                for x in (1..from.width.saturating_sub(1)).step_by(step) {
                    let (u, v) = (x as f32 + moved[0], y as f32 + moved[1]);
                    if to.holds(u, v, 0.0) {
                        seen.push([(light(x + 1, y) - light(x - 1, y)) / 2.0, (light(x, y + 1) - light(x, y - 1)) / 2.0, light(x, y) - to.at(u, v)]);
                    }
                }
            }
            if seen.len() < 16 {
                break;
            }
            let middle = [0, 1, 2].map(|n| seen.iter().map(|s| s[n]).sum::<f32>() / seen.len() as f32);
            let (mut xx, mut xy, mut yy, mut bx, mut by, mut off) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for s in &seen {
                let [gx, gy, other] = [s[0] - middle[0], s[1] - middle[1], s[2] - middle[2]];
                (xx, xy, yy, bx, by, off) = (xx + gx * gx, xy + gx * gy, yy + gy * gy, bx + gx * other, by + gy * other, off + other.abs());
            }
            off /= seen.len() as f32;
            let whole = xx * yy - xy * xy;
            if off >= best.0 * 0.999 || whole < 1e-9 {
                break;
            }
            best = (off, moved);
            moved = [moved[0] + (yy * bx - xy * by) / whole, moved[1] + (xx * by - xy * bx) / whole];
        }
        moved = best.1;
        if level == 1 {
            unlike = best.0 / contrast.max(0.004); // (less contrast than this is noise)
            moved = moved.map(|v| v * 2.0);
        }
    }
    (moved, unlike)
}

// A frame in three sizes, each half the one before it: what the camera is followed in.
fn three_sizes(frame: &Frame) -> Vec<Grey> {
    let big = Grey::of(frame);
    let middle = big.half();
    let small = middle.half();
    vec![big, middle, small]
}

// How the camera moved from one picture to the next (see camera_move), None when that is another shot.
fn camera_step(before: &[Grey], after: &[Grey]) -> Option<[f64; 4]> {
    // (After a jolt the points are too far away to be found, unless it is known about where to look.)
    camera_move(before, after, [0.0; 2]).or_else(|| camera_move(before, after, jolt(&before[2], &after[2]))).or_else(|| {
        // Too few points to hold on to: the picture as a whole. Another picture is another shot, a fade is not.
        let ([x, y], unlike) = whole_move(before, after);
        let (a, b) = (&before[2].light, &after[2].light);
        let change = a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.len().max(1) as f32;
        if unlike < 0.5 {
            Some([f64::from(x) / before[0].width as f64, f64::from(y) / before[0].height as f64, 0.0, 0.0])
        } else {
            (change < 0.06).then_some([0.0; 4])
        }
    })
}

// How the camera moved up to each frame of a video (see camera_move), None where a new shot begins.
fn camera_moves(input: &str, source: &VideoInfo, fps: f64, range: Option<[f64; 2]>) -> Result<Vec<Option<[f64; 4]>>> {
    let small = (640.0 / f64::from(source.width.max(source.height))).min(1.0);
    let options = FrameOptions { fps: Some(fps), width: Some(even(f64::from(source.width) * small).max(2)), start: range.map(|r| r[0]), duration: range.map(|r| r[1] - r[0]), on_screen: true, whole: range.is_none(), ..Default::default() };
    let mut frames = read_frames(input, &options)?.ahead(8);
    let mut moves = Vec::new();
    let mut last: Option<Vec<Grey>> = None;
    loop {
        // A few frames at a time, on every core.
        let batch = frames.by_ref().take(32).collect::<Result<Vec<_>>>()?;
        if batch.is_empty() {
            break;
        }
        let mut sizes: Vec<Vec<Grey>> = last.take().into_iter().collect();
        let first = sizes.is_empty();
        sizes.par_extend(batch.par_iter().map(three_sizes));
        if first {
            moves.push(None);
        }
        moves.par_extend(sizes.par_windows(2).map(|pair| camera_step(&pair[0], &pair[1])));
        last = sizes.pop();
    }
    Ok(moves)
}

/// Where and when a layer shows in `overlay` (x, y: its centre as fractions of the frame; width: fraction of the frame width).
#[derive(Debug, Clone, Default)]
pub struct OverlayOptions {
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub width: Option<f64>,
    pub at: Option<f64>,
    pub duration: Option<f64>,
    pub opacity: Option<f64>,
    pub fade: Option<f64>,
}

/// Put a picture (a logo, a sticker, a see-through PNG) or a video on top of a video.
/// at / duration: when it shows (seconds). fade: seconds to fade in and out. The main video's sound is kept.
pub fn overlay(input: &str, layer: &str, output: &str, options: &OverlayOptions) -> Result<()> {
    let main = require_picture(input)?;
    require_file(layer)?;
    let is_picture = has_extension(layer, &["png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff"]);
    let at = options.at.unwrap_or(0.0);
    let end = match options.duration.filter(|d| *d != 0.0 && !d.is_nan()) {
        Some(duration) => main.duration.min(at + duration),
        None => main.duration,
    };
    if at >= main.duration {
        bail!("--at {at} is after the end of the video ({}s).", round(main.duration));
    }
    let opacity = options.opacity.unwrap_or(1.0);
    if opacity <= 0.0 || opacity > 1.0 {
        bail!("--opacity is more than 0, up to 1.");
    }
    if at < 0.0 || options.fade.is_some_and(|f| f < 0.0) {
        bail!("--at and --fade are seconds, 0 or more.");
    }
    // A layer the size of the video (a lower third or title from graphics) covers the frame by default;
    // anything else (a logo, a sticker) is 30% of the width. 0 = the layer's own size.
    let layer_info = probe(layer)?;
    let layer_size = layer_info.video().map(|v| (v.width, v.height)).unwrap_or((0, 0));
    // An HDR video on top becomes normal colours too (like the main video), so both match.
    let layer_sdr = if !is_picture && layer_info.video().is_some_and(Stream::is_hdr) { format!("{HDR_TO_SDR},") } else { String::new() };
    let (before, layer_one_size) = layer_info.video().filter(|_| !is_picture).and_then(steady_size).unwrap_or((vec![], "null".to_string()));
    let full = layer_size == (main.width, main.height);
    let width = options.width.unwrap_or(if full { 1.0 } else { 0.3 });
    if !(0.0..=1.0).contains(&width) {
        bail!("--width is a part of the video's width, more than 0 up to 1 (0 = the layer's own size).");
    }
    let fade = options.fade.unwrap_or(0.0).min((end - at) / 2.0);
    // A picture is made ready once, then repeated for the whole video; a video layer starts at `at`. (A GIF moves.)
    let repeated = is_picture && !has_extension(layer, &["gif"]);
    let source = if repeated {
        strings!["-i", layer]
    } else if has_extension(layer, &["gif"]) {
        strings!["-stream_loop", "-1", "-itsoffset", at, "-t", main.duration, "-i", layer] // it plays again and again
    } else {
        [strings!["-itsoffset", at], before, strings!["-i", layer]].concat()
    };
    let scale = if width == 0.0 { "scale=iw:ih".to_string() } else { format!("scale={}:-2", even(f64::from(main.width) * width)) };
    let mut look = vec![format!("{layer_one_size},{layer_sdr}{scale}:flags=bicubic{EXACT_COLOURS}"), "format=rgba".to_string()];
    if opacity < 1.0 {
        look.push(format!("colorchannelmixer=aa={opacity}"));
    }
    if repeated {
        look.push(format!("loop=-1:1,settb=AVTB,setpts=N/{}/TB,trim=end={}", edit_fps(&main), main.duration));
    }
    if fade > 0.0 {
        look.push(format!("fade=t=in:st={at}:d={fade}:alpha=1"));
        look.push(format!("fade=t=out:st={}:d={fade}:alpha=1", round_to(end - fade, 3)));
    }
    let x = format!("{}-w/2", f64::from(main.width) * options.x.unwrap_or(0.5));
    let y = format!("{}-h/2", f64::from(main.height) * options.y.unwrap_or(0.5));
    let graph = format!(
        "[0:v]{}null[main];[1:v]{}[layer];[main][layer]overlay=x={x}:y={y}:enable='between(t,{at},{end})':eof_action=pass,{}[v]",
        first_filters(&main),
        look.join(","),
        last_filters(output)
    );
    let mut args = reads(&main, input);
    args.extend(source);
    args.extend(strings!["-filter_complex", graph, "-map", "[v]"]);
    args.extend(sound_map(output));
    args.extend(encoder_args(output));
    args.extend(sound_args(&main, output, false));
    args.extend(strings!["-t", main.duration, output]);
    ffmpeg(&args)
}

/// Make an animated GIF.
pub fn gif(input: &str, output: &str, fps: f64, width: f64) -> Result<()> {
    let source = require_picture(input)?;
    if fps <= 0.0 || width < 2.0 {
        bail!("--fps must be more than 0 and --width at least 2.");
    }
    let base = format!("[0:v]{}fps={fps},scale={width}:-1:flags=lanczos{EXACT_COLOURS}", first_filters(&source));
    // Build a color palette first so the GIF looks good.
    let filter = format!("{base},split[a][b];[a]palettegen[p];[b][p]paletteuse");
    ffmpeg(&[reads(&source, input), strings!["-filter_complex", filter, "-an", output]].concat())
}

/// When `text` shows: from `at` for `duration` seconds (None = to the end), fading in and out over `fade` seconds.
#[derive(Debug, Clone, Default)]
pub struct TextTiming {
    pub at: Option<f64>,
    pub duration: Option<f64>,
    pub fade: Option<f64>,
}

/// Put text on the video. (x, y) is the top of the text, and its left edge (or centre / right edge with align).
/// The text is drawn with Skia into a see-through picture the size of the video, then laid over it,
/// for the whole video or only from `timing.at` for `timing.duration` seconds, fading in and out.
pub fn text(input: &str, output: &str, words: &str, x: f64, y: f64, style: &TextStyle) -> Result<()> {
    text_timed(input, output, words, x, y, style, &TextTiming::default())
}

/// `text` shown only for a while (see `TextTiming`).
pub fn text_timed(input: &str, output: &str, words: &str, x: f64, y: f64, style: &TextStyle, timing: &TextTiming) -> Result<()> {
    let VideoInfo { width, height, .. } = require_picture(input)?;
    let mut surface = new_surface(width, height)?;
    let style = TextStyle { size: Some(style.size.unwrap_or(32.0)), ..style.clone() };
    draw_text(surface.canvas(), words, x, y, &style)?;
    with_temp_dir(|folder| {
        let picture = file_in(folder, "text.png");
        save_canvas(&mut surface, &picture, 0)?;
        // The picture is the video's size, so it sits exactly over the frame (centre 0.5, 0.5, full width).
        let options = OverlayOptions { x: Some(0.5), y: Some(0.5), width: Some(1.0), at: timing.at, duration: timing.duration, fade: timing.fade, opacity: None };
        overlay(input, &picture, output, &options)
    })
}

// ---------- Looks and film effects (these also work on pictures) ----------

// ---------- Looks (on the graphics chip, in light) ----------
// What films do to footage: light is graded, spills around highlights (halation, diffusion), goes through a film's
// curve and dyes, and gets grain. The film looks are joEdit's own curves in the manner of those stocks, not
// measurements of them.

/// What a look does to footage. The default changes nothing.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Look {
    pub exposure: f64,    // in stops: 1 is twice the light
    pub warmth: f64,      // -1 (blue) to 1 (amber)
    pub tint: f64,        // -1 (green) to 1 (magenta)
    pub curve: [f64; 3],  // the film curve's steepness for red, green and blue: 1.1 is soft, 1.6 hard, 0 no curve
    pub black: [f64; 3],  // the darkest it gets, as light
    pub white: [f64; 3],  // the paper: the brightest it gets, as light
    pub saturation: f64,  // of the dyes: 0 is black and white, 1 as it was
    pub grey: [f64; 3],   // how much red, green and blue make a black and white picture
    pub palette: [Option<[f64; 3]>; 3], // colours (display values) that shadows, middle tones and highlights lean to
    pub palette_strength: f64,
    pub halation: f64,    // 0..1 red light spilling around highlights, from the film's back
    pub diffusion: f64,   // 0..1 a mist filter: highlights bloom, detail softens a little
    pub glow: f64,        // 0..1 the "glow" effect: bright parts shine around them
    pub chromatic: f64,   // pixels of red and blue split, at the frame's own size
    pub sharpen: f64,     // 0..1
    pub vignette: f64,    // 0..1 darker corners
    pub grain: f64,       // 0..1 film grain
    pub lut: Option<String>, // a .cube file, on what comes out of all this but the grain
    pub strength: f64,    // 0..1 how much of the grade (not of vignette, glow, sharpen, chromatic or grain)
}

impl Default for Look {
    fn default() -> Look {
        Look {
            exposure: 0.0,
            warmth: 0.0,
            tint: 0.0,
            curve: [0.0; 3],
            black: [0.0; 3],
            white: [1.0; 3],
            saturation: 1.0,
            grey: [0.2126, 0.7152, 0.0722],
            palette: [None; 3],
            palette_strength: 0.25,
            halation: 0.0,
            diffusion: 0.0,
            glow: 0.0,
            chromatic: 0.0,
            sharpen: 0.0,
            vignette: 0.0,
            grain: 0.0,
            lut: None,
            strength: 1.0,
        }
    }
}

/// The looks by name, with what each is like.
pub const LOOK_NOTES: &[(&str, &str)] = &[
    ("cinematic", "gentle contrast, cool shadows, warm light"),
    ("teal-orange", "the blockbuster: teal shadows, orange skin and lamps"),
    ("noir", "hard black and white"),
    ("vintage", "faded blacks, yellowed whites"),
    ("warm", "an hour later in the day"),
    ("cool", "an overcast morning"),
    ("bleach", "bleach bypass: silver left in, hard and nearly colourless"),
    ("vivid", "strong, clean colour"),
    ("film-print", "a cinema print: deep, rich, creamy whites, a touch of halation"),
    ("film-night", "tungsten film at night: cool shadows, lamps that glow red at the edge"),
    ("film-portrait", "soft portrait negative: low contrast, kind to skin, daylight"),
    ("film-slide", "slide film: clean, saturated, deep blacks"),
    ("film-silver", "black and white film: long greys, soft highlights"),
    ("film-faded", "an old print: milky blacks, warm paper"),
];

/// The look names, for messages.
pub fn look_names() -> Vec<&'static str> {
    LOOK_NOTES.iter().map(|(name, _)| *name).collect()
}

/// A look by name.
pub fn look(name: &str) -> Option<Look> {
    let base = Look::default();
    let hex = |rgb: u32| Some([f64::from(rgb >> 16) / 255.0, f64::from(rgb >> 8 & 255) / 255.0, f64::from(rgb & 255) / 255.0]);
    Some(match name {
        "cinematic" => Look { curve: [1.36, 1.31, 1.24], black: [0.002, 0.0026, 0.0036], white: [1.0, 0.985, 0.95], saturation: 0.96, palette: [hex(0x1c3a46), None, hex(0xffe2b8)], palette_strength: 0.16, diffusion: 0.12, halation: 0.12, ..base },
        "teal-orange" => Look { curve: [1.5, 1.4, 1.26], black: [0.001, 0.0022, 0.0034], white: [1.0, 0.975, 0.92], saturation: 1.12, palette: [hex(0x0d4a55), None, hex(0xffb676)], palette_strength: 0.3, halation: 0.12, ..base },
        "noir" => Look { exposure: -0.15, curve: [1.75; 3], black: [0.0012; 3], saturation: 0.0, grey: [0.34, 0.5, 0.16], diffusion: 0.1, ..base },
        "vintage" => Look { warmth: 0.18, curve: [1.16, 1.12, 0.98], black: [0.013, 0.0105, 0.0125], white: [0.96, 0.9, 0.76], saturation: 0.82, palette: [hex(0x3a2c3c), None, hex(0xffe3a6)], palette_strength: 0.16, diffusion: 0.15, ..base },
        "warm" => Look { warmth: 0.42, curve: [1.08, 1.06, 1.04], saturation: 1.05, ..base },
        "cool" => Look { warmth: -0.42, curve: [1.06, 1.07, 1.08], saturation: 0.98, ..base },
        "bleach" => Look { curve: [1.62; 3], black: [0.0015; 3], white: [0.99, 0.985, 0.97], saturation: 0.42, ..base },
        "vivid" => Look { curve: [1.26; 3], saturation: 1.38, ..base },
        "film-print" => Look { warmth: 0.05, curve: [1.42, 1.36, 1.29], black: [0.0022, 0.0024, 0.0032], white: [1.0, 0.975, 0.915], saturation: 1.12, halation: 0.3, diffusion: 0.08, ..base },
        "film-night" => Look { warmth: -0.16, curve: [1.4, 1.33, 1.22], black: [0.001, 0.0021, 0.0034], white: [1.0, 0.965, 0.9], saturation: 1.05, palette: [hex(0x123944), None, None], palette_strength: 0.22, halation: 0.65, diffusion: 0.18, ..base },
        "film-portrait" => Look { exposure: 0.12, warmth: 0.1, tint: 0.03, curve: [1.13, 1.11, 1.06], black: [0.0052, 0.0056, 0.0062], white: [0.995, 0.98, 0.935], saturation: 0.94, halation: 0.18, diffusion: 0.14, ..base },
        "film-slide" => Look { curve: [1.56, 1.52, 1.5], black: [0.0006, 0.0006, 0.0009], white: [1.0, 0.99, 0.965], saturation: 1.28, ..base },
        "film-silver" => Look { curve: [1.34; 3], black: [0.0026; 3], white: [0.985, 0.98, 0.965], saturation: 0.0, grey: [0.3, 0.58, 0.12], halation: 0.1, diffusion: 0.12, ..base },
        "film-faded" => Look { warmth: 0.08, curve: [1.08, 1.05, 0.98], black: [0.017, 0.0145, 0.0165], white: [0.94, 0.89, 0.79], saturation: 0.84, palette: [hex(0x3b2f45), None, hex(0xffe9bd)], palette_strength: 0.14, halation: 0.2, diffusion: 0.12, ..base },
        _ => return None,
    })
}

/// The settings a look can have, for messages.
pub const LOOK_SETTINGS: &str = "name, lut, strength, exposure, contrast, warmth, tint, saturation, palette (shadows, middle, highlights), paletteStrength, halation, diffusion, grain";

/// A look as a movie.json or film.json gives it: a name, a .cube file, or settings on top of a named look (or of none).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LookSpec {
    Name(String),
    Settings(Box<LookSettings>),
}

/// Settings of a look. exposure, contrast, warmth and tint are added to the named look's; the others replace them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LookSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lut: Option<String>, // a .cube file
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>, // 0..1
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure: Option<f64>, // stops
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrast: Option<f64>, // -1..1
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmth: Option<f64>, // -1..1
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tint: Option<f64>, // -1 (green) .. 1 (magenta)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saturation: Option<f64>, // 0..2, 1 = as filmed
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub palette: Option<Palette>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub palette_strength: Option<f64>, // 0..1
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halation: Option<f64>, // 0..1
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diffusion: Option<f64>, // 0..1
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain: Option<f64>, // 0..1
}

/// The colours a picture leans to, where it is dark, in between and bright.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Palette {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadows: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub middle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub highlights: Option<String>,
}

impl LookSpec {
    /// The .cube file it uses (it changes the picture when the file changes).
    pub fn lut(&self) -> Option<&str> {
        match self {
            LookSpec::Name(name) => Some(name.as_str()).filter(|name| has_extension(name, &["cube"])),
            LookSpec::Settings(settings) => settings.lut.as_deref().or(settings.name.as_deref().filter(|name| has_extension(name, &["cube"]))),
        }
    }

    /// The look worked out. Unknown names, colours that are not colours and numbers out of range are errors.
    pub fn look(&self) -> Result<Look> {
        let named = |name: &str| -> Result<Look> {
            if has_extension(name, &["cube"]) {
                return Ok(Look { lut: Some(name.to_string()), ..Look::default() });
            }
            look(name).with_context(|| format!("unknown look \"{name}\". Looks: {}, or a .cube file", look_names().join(", ")))
        };
        let settings = match self {
            LookSpec::Name(name) => return named(name),
            LookSpec::Settings(settings) => settings,
        };
        let mut look = settings.name.as_deref().map(named).transpose()?.unwrap_or_default();
        let within = |what: &str, value: Option<f64>, low: f64, high: f64| -> Result<Option<f64>> {
            if value.is_some_and(|v| !(low..=high).contains(&v)) {
                bail!("look: \"{what}\" is a number from {low} to {high}.");
            }
            Ok(value)
        };
        look.lut = settings.lut.clone().or(look.lut);
        look.strength = within("strength", settings.strength, 0.0, 1.0)?.unwrap_or(look.strength);
        look.exposure += within("exposure", settings.exposure, -4.0, 4.0)?.unwrap_or(0.0);
        look.warmth += within("warmth", settings.warmth, -1.0, 1.0)?.unwrap_or(0.0);
        look.tint += within("tint", settings.tint, -1.0, 1.0)?.unwrap_or(0.0);
        if let Some(contrast) = within("contrast", settings.contrast, -1.0, 1.0)?.filter(|c| *c != 0.0) {
            // 0.86 is the steepness at which the film curve is closest to no curve at all.
            look.curve = look.curve.map(|c| ((if c > 0.0 { c } else { 0.86 }) * (1.0 + 0.6 * contrast)).max(0.72));
        }
        look.saturation = within("saturation", settings.saturation, 0.0, 2.0)?.unwrap_or(look.saturation);
        if let Some(palette) = &settings.palette {
            for (own, given) in look.palette.iter_mut().zip([&palette.shadows, &palette.middle, &palette.highlights]) {
                if let Some(colour) = given {
                    let [r, g, b, _] = color_rgba(colour).map_err(|_| anyhow!("look: \"{colour}\" in the palette is not a color."))?;
                    *own = Some([r, g, b].map(|v| f64::from(v) / 255.0));
                }
            }
            look.palette_strength = 0.35;
        }
        look.palette_strength = within("paletteStrength", settings.palette_strength, 0.0, 1.0)?.unwrap_or(look.palette_strength);
        look.halation = within("halation", settings.halation, 0.0, 1.0)?.unwrap_or(look.halation);
        look.diffusion = within("diffusion", settings.diffusion, 0.0, 1.0)?.unwrap_or(look.diffusion);
        look.grain = within("grain", settings.grain, 0.0, 1.0)?.unwrap_or(look.grain);
        Ok(look)
    }
}

impl Look {
    /// The look with film effects on top (all but letterbox, which frames a picture instead of grading it).
    pub fn with_effects(mut self, effects: &Effects) -> Look {
        let given = |value: Option<f64>, own: f64| value.filter(|v| !v.is_nan()).unwrap_or(own);
        self.grain = given(effects.grain, self.grain);
        self.vignette = given(effects.vignette, self.vignette);
        self.glow = given(effects.glow, self.glow);
        self.chromatic = given(effects.chromatic, self.chromatic);
        self.sharpen = given(effects.sharpen, self.sharpen);
        self
    }

    /// It changes nothing.
    pub fn is_plain(&self) -> bool {
        *self == Look::default()
    }

    /// Get the look ready to draw. unit: the picture's size as a part of the film's full size (drafts are 1/3).
    pub fn prepare(&self, unit: f64) -> Result<LookPainter> {
        let lut = self.lut.as_ref().map(|lut| fx::prepare_effects(&["lut".to_string()], &Default::default(), Some(lut))).transpose()?;
        let shader = Shader::wgsl("look", LOOK_SHADER, &["source", "near", "wide"], LOOK_NUMBERS)?;
        let finish = Shader::wgsl("grain", GRAIN_SHADER, &["source", "noise"], &[("grain", "float"), ("dyes", "float"), ("cell", "float"), ("shift", "vec4")])?;
        Ok(LookPainter { look: self.clone(), unit, lut, shader, finish })
    }
}

/// A look ready to draw on frames.
pub struct LookPainter {
    look: Look,
    unit: f64,
    lut: Option<Vec<fx::Step>>,
    shader: Shader,
    finish: Shader,
}

impl LookPainter {
    /// The picture with the look on it. frame: the number of the film's frame (each has its own grain).
    pub fn draw(&self, picture: &Picture, frame: u64) -> Result<Picture> {
        let look = &self.look;
        let (width, height) = (picture.width, picture.height);
        let side = width.min(height) as f32; // sizes go by the shorter side, so a phone film looks like a wide one
        // Highlights, brighter than the screen can show them, out of focus: close by (halation) and wide (mist, glow).
        let (near, wide) = if look.halation > 0.0 || look.diffusion > 0.0 || look.glow > 0.0 {
            let small = |n: u32| n.div_ceil(2);
            let bright = Shader::wgsl("highlights", HIGHLIGHTS, &["source"], &[])?.draw(small(width), small(height), &[picture], &[])?;
            let near = if look.halation > 0.0 { bright.blurred(side * 0.0032)? } else { bright.clone() };
            (near, bright.blurred(side * 0.012)?)
        } else {
            (picture.clone(), picture.clone())
        };
        let three = |v: [f64; 3]| v.map(|v| v as f32);
        let tone = |n: usize| look.palette[n].map_or([0.0; 4], |c| [c[0] as f32, c[1] as f32, c[2] as f32, look.palette_strength as f32]);
        let gain = {
            let stops = [look.exposure + 0.32 * look.warmth + 0.08 * look.tint, look.exposure - 0.18 * look.tint, look.exposure - 0.5 * look.warmth + 0.08 * look.tint];
            let gain = stops.map(|s| 2f64.powf(s));
            // White balance keeps a grey as bright as it was.
            let kept = 2f64.powf(look.exposure) / (0.2126 * gain[0] + 0.7152 * gain[1] + 0.0722 * gain[2]);
            gain.map(|g| (g * kept) as f32)
        };
        let one = |v: f64| [v as f32];
        let numbers: [(&str, &[f32]); 17] = [
            ("gain", &gain),
            ("curve", &three(look.curve)),
            ("black", &three(look.black)),
            ("white", &three(look.white)),
            ("grey", &three(look.grey)),
            ("saturation", &one(look.saturation)),
            ("shadows", &tone(0)),
            ("middle", &tone(1)),
            ("highlights", &tone(2)),
            ("halation", &one(look.halation)),
            ("diffusion", &one(look.diffusion)),
            ("glow", &one(look.glow)),
            ("chromatic", &one(look.chromatic * self.unit)),
            ("sharpen", &one(look.sharpen)),
            ("vignette", &one(look.vignette)),
            ("strength", &one(look.strength)),
            ("side", &[side]),
        ];
        let mut done = self.shader.draw(width, height, &[picture, &near, &wide], &numbers)?;
        if let Some(lut) = &self.lut {
            done = fx::run_effects(&done, lut, fx::Moment { amount: Some(look.strength), ..Default::default() })?;
        }
        if look.grain > 0.0 {
            // Another part of the noise for every frame, from its number (so a film comes out the same every time).
            let mut seed = frame.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut next = || {
                seed = (seed ^ (seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                seed ^= seed >> 27;
                (seed % NOISE as u64) as f32
            };
            let shift = [next(), next(), next(), next()];
            // A crystal is a pixel of a 1080 frame: bigger on a bigger frame, and averaged away on a smaller one.
            let cell = side / 1080.0;
            // Black and white film has silver in it, no dyes.
            let dyes = if look.saturation <= 0.0 && look.strength >= 1.0 { 0.0 } else { 0.3 };
            let numbers: [(&str, &[f32]); 4] = [("grain", &[look.grain as f32 * cell.min(1.0).powf(0.6)]), ("dyes", &[dyes]), ("cell", &[cell.max(1.0)]), ("shift", &shift)];
            done = self.finish.draw(width, height, &[&done, noise()?], &numbers)?;
        }
        Ok(done)
    }
}

const NOISE: u32 = 512;

// Even, slightly soft noise around 0 (spread 1), different in every channel: the grain's crystals. Made once.
fn noise() -> Result<&'static Picture> {
    static MADE: LazyLock<Result<Picture, String>> = LazyLock::new(|| {
        let side = NOISE as usize;
        let mut seed = 7u32;
        let mut random = || {
            // mulberry32
            seed = seed.wrapping_add(0x6d2b_79f5);
            let mut x = (seed ^ (seed >> 15)).wrapping_mul(1 | seed);
            x = x.wrapping_add((x ^ (x >> 7)).wrapping_mul(61 | x)) ^ x;
            f64::from(x ^ (x >> 14)) / 4_294_967_296.0
        };
        // Box and Muller: from even to bell-shaped.
        let raw: Vec<f32> = (0..side * side * 4).map(|_| ((-2.0 * (1.0 - random()).ln()).sqrt() * (std::f64::consts::TAU * random()).cos()) as f32).collect();
        // Crystals touch their neighbours: a small blur that wraps around, back to spread 1.
        let at = |x: usize, y: usize, c: usize| raw[((y % side) * side + x % side) * 4 + c];
        let mut soft = Vec::with_capacity(raw.len());
        for y in 0..side {
            for x in 0..side {
                for c in 0..4 {
                    let sides = at(x + 1, y, c) + at(x + side - 1, y, c) + at(x, y + 1, c) + at(x, y + side - 1, c);
                    let corners = at(x + 1, y + 1, c) + at(x + side - 1, y + 1, c) + at(x + 1, y + side - 1, c) + at(x + side - 1, y + side - 1, c);
                    soft.push((at(x, y, c) + 0.28 * sides + 0.08 * corners) / (1.0f32 + 4.0 * 0.28 * 0.28 + 4.0 * 0.08 * 0.08).sqrt());
                }
            }
        }
        Picture::from_numbers(&soft, NOISE, NOISE).map_err(|error| error.to_string())
    });
    MADE.as_ref().map_err(|error| anyhow!("{error}"))
}

// The bright parts, as bright as they were before the camera clipped them (white is taken as 2.5 times white).
const HIGHLIGHTS: &str = "fn shade(uv: vec2f) -> vec4f {
  let c = max(see(source, uv).rgb, vec3f(0.0));
  let top = max(c.r, max(c.g, c.b));
  return vec4f(c / max(1.0 - 0.6 * min(top, 1.0), 0.4) * smoothstep(0.45, 1.0, top), 1.0);
}";

const LOOK_NUMBERS: &[(&str, &str)] = &[
    ("gain", "vec3"),
    ("curve", "vec3"),
    ("black", "vec3"),
    ("white", "vec3"),
    ("grey", "vec3"),
    ("saturation", "float"),
    ("shadows", "vec4"),
    ("middle", "vec4"),
    ("highlights", "vec4"),
    ("halation", "float"),
    ("diffusion", "float"),
    ("glow", "float"),
    ("chromatic", "float"),
    ("sharpen", "float"),
    ("vignette", "float"),
    ("strength", "float"),
    ("side", "float"),
];

const LOOK_SHADER: &str = "
// The film curve, 0 to 1 in light: a toe, a steep middle that keeps 18% grey where it is, and a long shoulder. Light is
// first spread back out over the highlights the camera squeezed (white becomes 2.5).
fn film(x: vec3f, steep: vec3f) -> vec3f {
  let spread = x / max(1.0 - 0.6 * min(x, vec3f(1.0)), vec3f(0.4)) + max(x - 1.0, vec3f(0.0));
  let white = pow(vec3f(2.5), steep);
  let grey = pow(vec3f(0.18 / (1.0 - 0.6 * 0.18)), steep);
  let half_ = 0.82 * white * grey / (0.18 * white - grey);
  let v = pow(spread, steep);
  return min(v / (v + half_) * (white + half_) / white, vec3f(1.0));
}
// A curve on each dye, and deeper dyes, turn ambers red and skies purple: most of the hue the light had is put back.
fn hue(before: vec3f, after: vec3f) -> vec3f {
  let a = toDisplay(max(before, vec3f(0.0)));
  let b = toDisplay(max(after, vec3f(0.0)));
  let low = min(a.r, min(a.g, a.b));
  let wide_ = max(a.r, max(a.g, a.b)) - low;
  let floor_ = min(b.r, min(b.g, b.b));
  let kept = floor_ + (a - low) / max(wide_, 0.0001) * (max(b.r, max(b.g, b.b)) - floor_);
  return toLight(mix(b, kept, 0.8 * smoothstep(0.02, 0.15, wide_)));
}
// Towards a colour, as bright as it was. Greys lean the most; what has a strong colour of its own keeps it.
fn lean(c: vec3f, tone: vec4f, much: f32) -> vec3f {
  let to = toLight(tone.rgb);
  let top = max(c.r, max(c.g, max(c.b, 0.0001)));
  let own = 1.0 - smoothstep(0.35, 0.95, (top - min(c.r, min(c.g, c.b))) / top);
  return mix(c, to * luma(c) / max(luma(to), 0.004), tone.a * much * own);
}
fn shade(uv: vec2f) -> vec4f {
  let pixel = 1.0 / n.resolution;
  let own = see(source, uv);
  if (own.a <= 0.0) { return own; }
  var c = own.rgb / own.a;
  if (n.chromatic > 0.0) {
    let away = vec2f(n.chromatic * pixel.x, 0.0);
    c = vec3f(see(source, uv + away).r / own.a, c.g, see(source, uv - away).b / own.a);
  }
  if (n.sharpen > 0.0) {
    // Detail finer than a few pixels, stronger, on display values (dark and bright edges alike).
    let r = pixel * max(n.side / 1080.0, 0.5) * 1.2;
    let around = see(source, uv + r * vec2f(1.0, 0.4)).rgb + see(source, uv + r * vec2f(-0.4, 1.0)).rgb + see(source, uv + r * vec2f(-1.0, -0.4)).rgb + see(source, uv + r * vec2f(0.4, -1.0)).rgb;
    let detail = luma(toDisplay(max(c, vec3f(0.0)))) - luma(toDisplay(max(around * 0.25, vec3f(0.0))));
    c = toLight(max(toDisplay(c) + clamp(detail * n.sharpen * 1.6, -0.15, 0.15), vec3f(0.0)));
  }
  let plain = c;
  // Light: exposure and white balance, then what the lens and the film's back spread around.
  c = max(c, vec3f(0.0)) * n.gain;
  let mist = see(wide, uv).rgb * n.gain;
  c = mix(c, c * 0.94 + mist * 0.55, n.diffusion);
  c += see(near, uv).rgb * n.gain * vec3f(0.36, 0.075, 0.012) * n.halation;
  // The film's curve for each dye, between its black and its paper.
  let light = c;
  if (n.curve.x > 0.0) { c = film(c, n.curve); }
  // Dyes: colour as density, so strong colours get deeper instead of brighter.
  if (n.saturation <= 0.0) {
    c = vec3f(dot(c, n.grey));
  } else if (n.saturation != 1.0) {
    let density = log(max(c, vec3f(0.0005)));
    let middle = dot(density, vec3f(0.3, 0.55, 0.15));
    c = exp(middle + (density - middle) * n.saturation) - 0.0005 * (1.0 - step(vec3f(0.0005), c));
  }
  if (n.curve.x > 0.0 || n.saturation != 1.0) { c = hue(light, c); }
  c = n.black + (n.white - n.black) * c;
  // Colours for the shadows, the middle and the highlights.
  let seen = clamp(toDisplay(vec3f(luma(c))).r, 0.0, 1.0);
  c = lean(c, n.shadows, (1.0 - smoothstep(0.0, 0.62, seen)));
  c = lean(c, n.middle, smoothstep(0.08, 0.42, seen) * (1.0 - smoothstep(0.5, 0.92, seen)));
  c = lean(c, n.highlights, smoothstep(0.42, 1.0, seen));
  if (n.strength < 1.0) { c = toLight(mix(toDisplay(plain), toDisplay(c), n.strength)); }
  // Bright parts that shine: added as a screen, so nothing gets brighter than white.
  if (n.glow > 0.0) {
    let shine = clamp(toDisplay(see(wide, uv).rgb), vec3f(0.0), vec3f(1.0)) * n.glow;
    let now = clamp(toDisplay(c), vec3f(0.0), vec3f(1.0));
    c = toLight(now + shine - now * shine);
  }
  if (n.vignette > 0.0) {
    // A lens gives less light towards the corners (the fourth power of the cosine).
    let out = (uv - 0.5) * n.resolution / length(n.resolution * 0.5);
    let fall = cos(n.vignette * length(out));
    c *= fall * fall * fall * fall;
  }
  return vec4f(c * own.a, own.a);
}";

// Grain: most in the shadows and middle tones, none in pure black and white, a little of it in colour.
const GRAIN_SHADER: &str = "
fn crystal(at: vec2i) -> vec4f { let side = vec2i(textureDimensions(noise)); return textureLoad(noise, (at % side + side) % side, 0); }
fn shade(uv: vec2f) -> vec4f {
  let c = see(source, uv);
  let p = uv * n.resolution / n.cell - 0.5;
  let low = vec2i(floor(p)) + vec2i(n.shift.xy);
  let f = fract(p);
  let g = mix(mix(crystal(low), crystal(low + vec2i(1, 0)), f.x), mix(crystal(low + vec2i(0, 1)), crystal(low + vec2i(1, 1)), f.x), f.y);
  let shown = toDisplay(c.rgb);
  let y = clamp(luma(shown), 0.0, 1.0);
  let much = 0.2 * n.grain * sqrt(y) * (1.0 - y);
  return vec4f(toLight(shown + (vec3f(g.a) + n.dyes * g.rgb) * much), c.a);
}";

pub const PICTURE_TYPES: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"];

/// Apply a color grade: a look by name (or a .cube file). strength 0..1 mixes it with the original.
pub fn grade(input: &str, output: &str, look_name: &str, strength: f64) -> Result<()> {
    let look = Look { strength: strength.clamp(0.0, 1.0), ..LookSpec::Name(look_name.to_string()).look()? };
    run_look(input, output, &look, None)
}

/// Film effects; each is only applied if given.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Effects {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grain: Option<f64>, // 0..1 film grain
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vignette: Option<f64>, // 0..1 darker corners
    #[serde(skip_serializing_if = "Option::is_none")]
    pub letterbox: Option<f64>, // e.g. 2.39 for black cinema bars
    #[serde(skip_serializing_if = "Option::is_none")]
    pub glow: Option<f64>, // 0..1 soft bloom on bright parts
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chromatic: Option<f64>, // pixels of red/blue color split
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sharpen: Option<f64>, // 0..1
}

impl Effects {
    // An effect that is 0 is not there.
    fn given(value: Option<f64>) -> Option<f64> {
        value.filter(|v| *v != 0.0 && !v.is_nan())
    }

    /// The letterbox's shape, when there is one.
    pub fn frame(&self) -> Option<f64> {
        Effects::given(self.letterbox)
    }

    /// Fails when no effect is given.
    pub fn check(&self) -> Result<()> {
        if [self.grain, self.vignette, self.letterbox, self.glow, self.chromatic, self.sharpen].into_iter().all(|value| Effects::given(value).is_none()) {
            bail!("Give at least one effect: --grain, --vignette, --letterbox, --glow, --chromatic, --sharpen");
        }
        Ok(())
    }
}

/// Add film effects. Each effect is only applied if given.
pub fn effects(input: &str, output: &str, chosen: &Effects) -> Result<()> {
    chosen.check()?;
    run_look(input, output, &Look::default().with_effects(chosen), chosen.frame())
}

// Every frame of a video (or one picture) through a look.
fn run_look(input: &str, output: &str, look: &Look, letterbox: Option<f64>) -> Result<()> {
    let painter = look.prepare(1.0)?;
    fx::on_every_frame(input, output, None, look.grain, |picture, number, _| letterboxed(painter.draw(&picture, number)?, letterbox))?;
    Ok(())
}

/// Black bars above and below, so the picture between them has this shape (2.39 is a cinema screen).
pub fn letterboxed(picture: Picture, shape: Option<f64>) -> Result<Picture> {
    let Some(shape) = shape else { return Ok(picture) };
    let (width, height) = (picture.width as f32, picture.height as f32);
    let bar = ((height - width / shape as f32) / 2.0).max(0.0).floor();
    if bar < 1.0 {
        return Ok(picture);
    }
    let black = Picture::filled(4, 4, [0.0, 0.0, 0.0, 1.0])?;
    gpu::compose(picture, &[Layer::new(&black, Place::rect(0.0, 0.0, width, bar)), Layer::new(&black, Place::rect(0.0, height - bar, width, bar))])
}

// ---------- Captions ----------

/// Options for `captions`.
#[derive(Debug, Clone, Default)]
pub struct CaptionsOptions {
    pub transcript: Option<String>,
    pub style: Option<graphics::CaptionStyle>,
    pub position: Option<String>,
    pub model: Option<String>,
    pub brand: Option<String>,
    pub speakers: bool,
    pub layout: graphics::CaptionLayout, // font, size, colours, box, capitals, length, lines, margin, animation
}

/// What `captions` made.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Captioned {
    pub words: usize,
    pub groups: usize,
}

// Draws a picture of each caption, as high as the highest one, into `folder`. Returns an ffmpeg "concat" list of when
// each is on screen, and how far down the frame they go.
fn caption_pictures(painter: &mut graphics::CaptionPainter, look: &graphics::CaptionsOverlayOptions, folder: &Path) -> Result<(String, usize)> {
    let (width, height) = (look.width as usize, look.height as usize);
    let frames = (look.duration * look.fps - 0.05).ceil().max(1.0) as u64;
    // The rows that captions are drawn on.
    let mut rows = height..0;
    let mut before = None;
    for frame in 0..frames {
        let time = frame as f64 / look.fps;
        if let CaptionPicture::New(pixels) = painter.at(time, before)? {
            let drawn = |row: &usize| pixels[row * width * 4..(row + 1) * width * 4].iter().any(|p| *p > 0);
            rows.start = (0..rows.start).find(drawn).unwrap_or(rows.start);
            rows.end = (rows.end..height).rev().find(drawn).map_or(rows.end, |row| row + 1);
        }
        before = Some(time);
    }
    // Even, as the picture's colours are.
    let rows = if rows.is_empty() { 0..2.min(height) } else { rows.start / 2 * 2..rows.end.next_multiple_of(2).min(height) };
    let size = [width as u32, rows.len() as u32];
    let save = |pixels: Vec<u8>, name: &str| save_picture(&image::RgbaImage::from_raw(size[0], size[1], pixels).context("a caption of the wrong size")?, &file_in(folder, name), 0);
    save(vec![0; width * rows.len() * 4], "none.png")?;
    let mut shown: Vec<(u64, String)> = Vec::new(); // from which frame on
    let mut before = None;
    for frame in 0..frames {
        let time = frame as f64 / look.fps;
        let name = match painter.at(time, before)? {
            CaptionPicture::Same => None,
            CaptionPicture::Nothing => Some("none.png".to_string()).filter(|none| shown.last().is_none_or(|(_, last)| last != none)),
            CaptionPicture::New(pixels) => {
                let mut pixels = pixels[rows.start * width * 4..rows.end * width * 4].to_vec();
                for pixel in pixels.chunks_exact_mut(4).filter(|pixel| (1..255).contains(&pixel[3])) {
                    let alpha = u32::from(pixel[3]);
                    pixel[..3].iter_mut().for_each(|c| *c = ((u32::from(*c) * 255 + alpha / 2) / alpha).min(255) as u8);
                }
                let name = format!("{frame}.png");
                save(pixels, &name)?;
                Some(name)
            }
        };
        shown.extend(name.map(|name| (frame, name)));
        before = Some(time);
    }
    let mut list = String::new();
    // From half a frame before its first one, so that rounding never brings a caption a frame late.
    let starts = |n: usize| if n == 0 { 0.0 } else { shown.get(n).map_or(frames as f64, |state| state.0 as f64 - 0.5) };
    for (n, (_, name)) in shown.iter().enumerate() {
        // (A picture's times go in steps of its own frame rate: 25 a second, unless told.)
        list += &format!("{}\noption framerate 90000\nduration {:.6}\n", concat_line(&file_in(folder, name)), (starts(n + 1) - starts(n)) / look.fps);
    }
    let file = file_in(folder, "captions.txt");
    fs::write(&file, list)?;
    Ok((file, rows.start))
}

/// Burn animated captions into a video. Uses a transcript from `listen transcribe`, or makes one (whisper model).
pub fn captions(input: &str, output: &str, options: &CaptionsOptions) -> Result<Captioned> {
    let details = info(input)?;
    if details.width == 0 {
        bail!("This file has no picture to put captions on.");
    }
    with_temp_dir(|folder| {
        let heard = transcript_words(input, folder, options.transcript.as_deref(), options.model.as_deref(), "")?;
        if heard.words.is_empty() {
            bail!("No speech was found, so there are no captions to add.");
        }
        check_transcript_fits(&heard, &details)?;
        let words = heard.words;
        // A word is on screen for at most 1.5 s, so a long held word (or a pause Whisper stretched a word over)
        // does not keep a caption up for many seconds.
        let words: Vec<listen::Word> = words.into_iter().map(|w| listen::Word { end: w.end.min(w.start + 1.5), ..w }).collect();
        let look = graphics::CaptionsOverlayOptions {
            width: details.width,
            height: details.height,
            fps: edit_fps(&details),
            duration: details.duration,
            style: options.style,
            position: options.position.clone(),
            brand: Some(load_brand(options.brand.as_deref())?),
            speaker_colors: options.speakers,
        };
        let mut painter = graphics::CaptionPainter::new(&words, &look, &options.layout)?;
        let groups = painter.groups();
        let (list, top) = caption_pictures(&mut painter, &look, folder)?;
        // A picture stays until the next one comes, so ffmpeg reads each of them once.
        let graph = format!("[0:v]{}null[main];[main][1:v]overlay=0:{top}:eof_action=repeat,{}[v]", first_filters(&details), last_filters(output));
        let mut args = reads(&details, input);
        args.extend(strings!["-f", "concat", "-safe", "0", "-i", list, "-filter_complex", graph, "-map", "[v]"]);
        args.extend(sound_map(output));
        args.extend(encoder_args(output));
        args.extend(sound_args(&details, output, false));
        args.push(output.to_string());
        ffmpeg(&args)?;
        Ok(Captioned { words: words.len(), groups })
    })
}

// A transcript made for another (or an uncut, or a trimmed) file gives cuts and captions at the wrong times: refuse
// it. Transcripts from listen transcribe say how long their file was (`duration`); one written by hand may not, and
// then only words past the end give it away.
fn check_transcript_fits(heard: &Heard, details: &VideoInfo) -> Result<()> {
    let duration = details.duration;
    let frame = if details.fps > 0.0 { 1.0 / details.fps } else { 0.0 };
    if let Some(made_for) = heard.duration
        && duration > 0.0
        && (made_for - duration).abs() > 0.1 + frame
    {
        bail!(
            "The transcript was made for a file {}s long, but this one is {}s: it belongs to another (or an uncut) version. Make one for this file: {CLI} listen transcribe <this file> words.json (or keep your fixed transcript in step: remove-fillers and remove-silence take --transcript-out)",
            round(made_for),
            round(duration)
        );
    }
    let last = heard.words.iter().map(|w| w.start).fold(0.0, f64::max);
    if duration > 0.0 && last > duration + 0.5 {
        bail!(
            "The transcript has words at {}s but this file is only {}s long: it belongs to another (or an uncut) version. Make one for this file: {CLI} listen transcribe <this file> words.json",
            round(last),
            round(duration)
        );
    }
    Ok(())
}

// A transcript's words, with the length of the file it was made from and its language (when it says).
struct Heard {
    words: Vec<listen::Word>,
    duration: Option<f64>,
    language: Option<String>,
}

// The words of a transcript (words.json from listen transcribe), or of a new one made into `folder` (whisper model).
fn transcript_words(input: &str, folder: &Path, transcript: Option<&str>, model: Option<&str>, language: &str) -> Result<Heard> {
    let transcript = match transcript {
        Some(transcript) => transcript.to_string(),
        None => {
            let made = file_in(folder, "words.json");
            listen::transcribe(input, &made, model.unwrap_or(""), language)?;
            made
        }
    };
    let json = read_json(&transcript)?;
    Ok(Heard { words: listen::transcript_words(&json, &transcript)?, duration: json.get("duration").and_then(Value::as_f64), language: json.get("language").and_then(Value::as_str).map(String::from) })
}

/// The words of a transcript moved to where they are after a cut that kept only `ranges` (seconds of the original,
/// in order, as keep_only snaps them). A word whose middle was cut away is left out (a removed "um").
pub fn words_after_cut(words: &[listen::Word], ranges: &[[f64; 2]]) -> Vec<listen::Word> {
    let mut moved = Vec::new();
    for word in words {
        let middle = (word.start + word.end) / 2.0;
        let mut offset = 0.0;
        for [a, b] in ranges {
            if middle >= *a && middle < *b {
                let place = |t: f64| round_to(offset + t.clamp(*a, *b) - a, 3);
                moved.push(listen::Word { start: place(word.start), end: place(word.end), ..word.clone() });
                break;
            }
            offset += b - a;
        }
    }
    moved
}

// Save a transcript for the cut file: its words moved to their new times, with its new length.
fn save_cut_transcript(heard: &Heard, ranges: &[[f64; 2]], length: f64, output: &str) -> Result<()> {
    let words = words_after_cut(&heard.words, ranges);
    let transcript = listen::Transcript { language: heard.language.clone().unwrap_or_default(), text: listen::joined(&words), segments: listen::sentences(&words), words };
    if let Some(folder) = Path::new(output).parent().filter(|f| !f.as_os_str().is_empty()) {
        fs::create_dir_all(folder)?;
    }
    write_text_file(output, &json_pretty(&listen::transcript_json(&transcript, length)))
}

// --transcript-out must not be the video or sound itself: it would be gone.
fn check_transcript_out(input: &str, output: &str, transcript: Option<&str>) -> Result<()> {
    // Its folder is made first: only then is it certain where "new/../talk.wav" is.
    if let Some(folder) = transcript.and_then(|file| Path::new(file).parent()).filter(|folder| !folder.as_os_str().is_empty()) {
        fs::create_dir_all(folder)?;
    }
    let place = |file: &str| {
        let file = PathBuf::from(link_target(file));
        let folder = file.parent().filter(|folder| !folder.as_os_str().is_empty()).unwrap_or(Path::new("."));
        Some(dunce::canonicalize(folder).ok()?.join(file.file_name()?))
    };
    match transcript {
        Some(file) if same_file(file, input) || place(file) == place(&final_output(output)) => bail!("--transcript-out \"{file}\" is the video or sound itself. Give the transcript a name of its own, like cut.json."),
        _ => Ok(()),
    }
}

// ---------- Cutting and framing ----------

/// Automatic jump cuts: remove every pause longer than `min` seconds.
/// db: how quiet counts as a pause. pad: seconds of pause kept on each side so words are not clipped.
/// Answers { cuts, before, after, removed }.
pub fn remove_silence(input: &str, output: &str, min: f64, db: f64, pad: f64) -> Result<Answer> {
    remove_silence_with(input, output, min, db, pad, &TranscriptOut::default())
}

/// A transcript to keep in step with a cut: `transcript` (from listen transcribe, maybe with fixed spellings; made
/// with whisper `model` when not given) is saved to `output` with its words at their new times.
#[derive(Debug, Clone, Default)]
pub struct TranscriptOut {
    pub transcript: Option<String>,
    pub output: Option<String>,
    pub model: Option<String>,
}

/// `remove_silence`, also saving the transcript for the cut file (see TranscriptOut).
pub fn remove_silence_with(input: &str, output: &str, min: f64, db: f64, pad: f64, words: &TranscriptOut) -> Result<Answer> {
    let details = info(input)?;
    if !details.has_audio {
        bail!("This video has no sound to find pauses in.");
    }
    if words.transcript.is_some() && words.output.is_none() {
        bail!("--transcript goes with --transcript-out (where to save it for the cut file).");
    }
    check_transcript_out(input, output, words.output.as_deref())?;
    let heard = match &words.output {
        Some(_) => Some(with_temp_dir(|folder| transcript_words(input, folder, words.transcript.as_deref(), words.model.as_deref(), ""))?),
        None => None,
    };
    if let Some(heard) = &heard {
        check_transcript_fits(heard, &details)?;
    }
    // A quiet word is under the limit too, but a word in the transcript is never silence: the pause goes around it.
    let mut silences: Vec<[f64; 2]> = listen::silences(input, db, min)?.silences.iter().map(|s| [s.start, s.end]).collect();
    for word in heard.iter().flat_map(|heard| &heard.words) {
        let around = |[start, end]: [f64; 2]| if word.end <= start || word.start >= end { vec![[start, end]] } else { vec![[start, word.start], [word.end, end]] };
        silences = silences.into_iter().flat_map(around).filter(|[start, end]| end > start).collect();
    }
    // What lies between the pauses stays whole.
    let ends = silences.iter().map(|[start, _]| *start).chain([details.duration]);
    let stays: Vec<[f64; 2]> = [0.0].into_iter().chain(silences.iter().map(|[_, end]| *end)).zip(ends).map(|(start, end)| [start, end]).collect();
    // Keep everything except the middle of each pause.
    let mut keep: Vec<[f64; 2]> = Vec::new();
    let mut start = 0.0;
    let mut cuts = 0;
    for [from, to] in silences {
        let cut_from = if from <= 0.0 { 0.0 } else { from + pad };
        let cut_to = if to >= details.duration { details.duration } else { to - pad };
        if cut_to - cut_from < 0.05 {
            continue;
        }
        if cut_from > start {
            keep.push([start, cut_from]);
        }
        start = cut_to;
        cuts += 1;
    }
    if start < details.duration {
        keep.push([start, details.duration]);
    }
    if keep.is_empty() {
        bail!("The whole file is silent. Try a lower --db (e.g. -50).");
    }
    let (kept, ranges) = keep_parts(input, output, &keep, &stays)?;
    if let (Some(heard), Some(path)) = (&heard, &words.output) {
        save_cut_transcript(heard, &ranges, kept, path)?;
    }
    answer(json!({
        "cuts": cuts,
        "before": round(details.duration),
        "after": round(kept),
        "removed": round(details.duration - kept),
    }))
}

/// Keep only these [start, end] parts of a video (or sound) and join them. Returns the new length (measured).
/// Picture and sound stay in sync through any number of cuts: every edit point is moved to the nearest frame,
/// the picture keeps whole frames, and the sound is cut at exactly the same moments, to the sample, with a
/// 5 ms fade at each cut so it never clicks.
pub fn keep_only(input: &str, output: &str, keep: &[[f64; 2]]) -> Result<f64> {
    Ok(keep_parts(input, output, keep, &[])?.0)
}

// `keep_only`, also answering the ranges really kept (moved to the frame grid). No cut is moved into what `stays`.
fn keep_parts(input: &str, output: &str, keep: &[[f64; 2]], stays: &[[f64; 2]]) -> Result<(f64, Vec<[f64; 2]>)> {
    let source = info(&require_file(input)?)?;
    let has_picture = source.width > 0;
    let rate = if source.fps > 0.0 { source.rate.clone() } else { "30".to_string() };
    let step = if has_picture { 1.0 / fraction(&rate) } else { 0.0 };
    let ranges = snap_ranges(keep, stays, source.duration, step);
    if ranges.is_empty() {
        bail!("Nothing would be left after the cuts.");
    }
    with_temp_dir(|folder| {
        // ffmpeg runs inside the temp folder, where ranges.txt is.
        let [input, output] = [input, output].map(|file| std::path::absolute(file).map(path_string));
        let (input, output) = (&input?, &output?);
        let mut args = reads(&source, input);
        if source.has_audio {
            // The sound as raw numbers, cut in Rust (reading and writing a little at a time, so memory stays small). From
            // the start of the video, also when the sound begins later, and the track the pauses and words were found in.
            let channels = listen::heard_track(input)?.and_then(|track| track.channels).unwrap_or(2).clamp(1, 8);
            let (raw, cut) = (file_in(folder, "sound.f32"), file_in(folder, "cut.f32"));
            ffmpeg(&strings!["-i", input, "-vn", "-af", format!("aresample={}:async=1:first_pts=0", sound::RATE), "-ac", channels, "-f", "f32le", raw])?;
            cut_sound(&raw, &cut, channels as usize, &ranges, source.duration)?;
            args.extend(strings!["-f", "f32le", "-ar", sound::RATE, "-ac", channels, "-i", cut]);
        }
        if has_picture {
            // A steady frame rate first (phone footage changes it), then every frame whose time is inside a range.
            // (The ranges are read from a file: a long talk has more of them than a command line can hold.)
            fs::write(folder.join("ranges.txt"), in_ranges(&ranges, step / 2.0))?;
            let filters = format!("{},select=/expr=ranges.txt,setpts=N/FRAME_RATE/TB", fps_on_screen(fraction(&rate)));
            args.extend(strings!["-map", "0:v:0", "-vf", picture_chain(&source, &filters, output)]);
            args.extend(picture_encoder(&source, output));
        }
        if source.has_audio {
            args.extend(strings!["-map", "1:a:0"]);
            if has_picture {
                args.extend(sound_args(&source, output, true));
            } else if has_extension(output, &["wav"]) {
                args.extend(strings!["-c:a", "pcm_s16le"]);
            }
        }
        args.push(output.to_string());
        let end = picture_end(input);
        ffmpeg_lasting(&args, Some(&path_string(folder)), ranges.iter().map(|[from, to]| (to.min(end) - from).max(0.0)).sum())
    })?;
    Ok((probe(output)?.duration(), ranges))
}

// An ffmpeg expression that is true for times inside these ranges, `early` seconds sooner. It halves them until one is left,
// so it stays quick and shallow with thousands of them.
fn in_ranges(ranges: &[[f64; 2]], early: f64) -> String {
    if let [[a, b]] = ranges {
        return format!("between(t,{},{})", to_fixed(a - early, 6), to_fixed(b - early, 6));
    }
    let (before, after) = ranges.split_at(ranges.len() / 2);
    format!("if(lt(t,{}),{},{})", to_fixed(after[0][0] - early, 6), in_ranges(before, early), in_ranges(after, early))
}

// Edit ranges inside 0..duration, moved to the frame grid (step = one frame, 0 = no picture), joined where they touch.
// That is the nearest frame, or the one on the other side where the nearest would cut into something that `stays`.
fn snap_ranges(keep: &[[f64; 2]], stays: &[[f64; 2]], duration: f64, step: f64) -> Vec<[f64; 2]> {
    let inside = |t: f64| if duration > 0.0 { t.clamp(0.0, duration) } else { t.max(0.0) };
    let cuts_into = |from: f64, to: f64| stays.iter().any(|[start, end]| start.max(from) + 1e-6 < end.min(to));
    let snap = |t: f64, starts: bool| {
        if step <= 0.0 {
            return t;
        }
        let near = (t / step).round() * step;
        match starts {
            true if cuts_into(t, near) => near - step,
            false if cuts_into(near, t) => near + step,
            _ => near,
        }
    };
    let mut ranges: Vec<[f64; 2]> = Vec::new();
    for [a, b] in keep {
        let (a, b) = (snap(inside(*a), true), snap(inside(*b), false));
        if b - a < step.max(0.001) * 0.5 {
            continue;
        }
        match ranges.last_mut() {
            Some(last) if a <= last[1] + 1e-6 => last[1] = last[1].max(b),
            _ => ranges.push([a, b]),
        }
    }
    ranges
}

// Copy the [start, end] ranges of a raw f32 sound (sound::RATE, `channels` interleaved) into `cut`, one after
// another, with a 5 ms fade out and in at every cut (not at the very start or end of the sound).
fn cut_sound(raw: &str, cut: &str, channels: usize, ranges: &[[f64; 2]], duration: f64) -> Result<()> {
    use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
    let frame = channels * 4;
    let total = (fs::metadata(raw)?.len() as usize / frame) as i64;
    let mut reader = BufReader::new(fs::File::open(raw)?);
    let mut writer = BufWriter::new(fs::File::create(cut)?);
    let fade = (f64::from(sound::RATE) * 0.005) as i64;
    let at = |t: f64| (t * f64::from(sound::RATE)).round() as i64;
    const BLOCK: i64 = 4096; // sound frames read at a time
    let mut buffer = vec![0u8; BLOCK as usize * frame];
    for [a, b] in ranges {
        let (first, last) = (at(*a), at(*b));
        let fade_in = *a > 0.001;
        let fade_out = duration <= 0.0 || *b < duration - 0.001;
        reader.seek(SeekFrom::Start((first.clamp(0, total) as usize * frame) as u64))?;
        let mut position = first;
        while position < last {
            let count = BLOCK.min(last - position);
            let block = &mut buffer[..count as usize * frame];
            // Past the end of the sound (the picture is a little longer): silence, so both stay the same length.
            let available = (total - position).clamp(0, count) as usize * frame;
            reader.read_exact(&mut block[..available])?;
            block[available..].fill(0);
            for (k, samples) in block.chunks_exact_mut(frame).enumerate() {
                let n = position + k as i64;
                let mut gain = 1.0f32;
                if fade_in && n - first < fade {
                    gain = (n - first) as f32 / fade as f32;
                }
                if fade_out && last - n <= fade {
                    gain = gain.min((last - n - 1) as f32 / fade as f32);
                }
                if gain < 1.0 {
                    for sample in samples.chunks_exact_mut(4) {
                        let value = f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]) * gain.max(0.0);
                        sample.copy_from_slice(&value.to_le_bytes());
                    }
                }
            }
            writer.write_all(block)?;
            position += count;
        }
    }
    writer.flush()?;
    Ok(())
}

/// Filler sounds people say while thinking, in English. ("Mhm" and "mm" are answers: yes.)
pub const FILLERS: &[&str] = &["um", "umm", "uh", "uhh", "uhm", "erm", "er", "ah", "hmm"];

// Those that are a word in no language.
const SHARED_FILLERS: &[&str] = &["uhm", "uhmm", "hmm", "hmmm"];

// The filler sounds of each language, as they are written there. "er" and "um" are words in German, "um" in Portuguese.
const FILLERS_OF: &[(&str, &[&str])] = &[
    ("en", FILLERS),
    ("de", &["äh", "ähh", "ähm", "ähmm", "öh", "öhm", "ehm"]),
    ("fr", &["euh", "euhh", "heu", "euhm"]),
    ("es", &["ehm", "eeh", "eem"]),
    ("it", &["ehm", "eeh"]),
    ("pt", &["ahn", "ãhn", "hum"]),
    ("nl", &["uh", "uhh", "ehm", "euh", "euhm"]),
    ("sv", &["öh", "öhm", "ehm"]),
    ("da", &["øh", "øhm"]),
    ("no", &["øh", "øhm", "ehm"]),
    ("fi", &["öö", "ööö", "öm"]),
    ("pl", &["yyy", "eee"]),
    ("ru", &["ээ", "эээ", "эм", "эмм"]),
    ("uk", &["еее", "емм"]),
    ("ja", &["えー", "えーと", "えっと", "えーっと"]),
];

// Words said twice in a row only by mistake ("the the", "ich ich"), never on purpose as "that that", "had had", "very very"
// and "no no" are.
const STUMBLES: &[(&str, &[&str])] = &[
    ("en", &["the", "a", "an", "and", "but", "or", "if", "i", "we", "he", "she", "they", "our", "your", "their", "i'm", "it's", "we're", "they're", "he's", "she's", "there's", "i've", "we've"]),
    ("de", &["ich", "wir", "und", "aber", "oder", "ein", "eine"]),
    ("fr", &["je", "j'ai", "le", "les", "un", "une", "et", "mais", "il", "elle", "c'est"]),
    ("es", &["yo", "el", "los", "las", "un", "una", "y", "pero"]),
    ("it", &["io", "il", "un", "una", "e", "ma"]),
    ("pt", &["eu", "os", "as", "um", "uma", "e", "mas"]),
    ("nl", &["ik", "de", "een", "en", "maar"]),
];

// The commonest words of languages, to tell which one a transcript is in. A word that several have is with each of them:
// "er" and "um" speak for German, whoever may have meant them as fillers. (Hungarian and Icelandic have no list of fillers.)
const COMMON_WORDS: &[(&str, &str)] = &[
    ("en", "the and you that this with have what they there then would think yes i'm it's we is are was were be been of to in on for not but so it he she my your our me us do don't did know just like about from well maybe go can could will here how when why who good now today tomorrow really very some because want if or at as by an had has her him them no all out up one time right"),
    ("de", "er um ich du es sie wir ihr das der die den dem ein eine einen ist sind war hat haben nicht und oder aber auf mit von zu im in am an so was wie wo wann warum noch nach nur auch schon ja nein hier da dann wenn weil dass kommt geht gibt uhr heute morgen mal sehr doch bei für kann will muss all her"),
    ("nl", "er het de een en van is was in op te dat die dit niet ik je jij hij ze zij we wij ons met voor naar aan maar of om ook al als dan nog hier daar wat wie waar wel geen heeft heb had hebben zijn ben bent kan moet wil want me mijn zo nu ja nee gaat komt morgen vandaag"),
    ("da", "er der det den en et og at ikke jeg du han hun vi de som med på til af for fra har have var kan skal vil men eller hvad hvor så nu her om by to be over time like dag meget også ja nej mig min kommer klokken"),
    ("no", "er der det den en et og at ikke jeg du han hun vi de som med på til av for fra har var kan skal vil men eller hva hvor så nå her om by to over time like dag veldig også ja nei meg min kommer klokken"),
    ("sv", "är det den en ett och att inte jag du han hon vi de som med på till av för från har var kan ska vill men eller vad hur så nu här om all mycket också ja nej mig min kommer klockan"),
    ("is", "er um og að það ég þú hann hún við sem með fyrir til en ekki var frá hvað hér já nei þetta eru hafa klukkan"),
    ("pt", "um uma os as de do da dos das no na em que não é eu ele ela você com para por mais mas se me foi ser está tem isso este muito bem sim quero dia aqui quando como são ao"),
    ("es", "el la los las un una de del en que no es yo él ella con para por más pero se me fue ser está tiene has he eso este muy bien sí quiero día aquí cuando como son al lo hay"),
    ("it", "il la lo gli le un una di del della in che non è io lui lei con per più ma se me so do sono ho ha questo molto bene sì no qui quando come dove anche ci mi"),
    ("fr", "le la les un une des du de et en que qui ne pas est je tu il elle on nous vous avec pour plus mais se me an or as au aux ce cette c'est j'ai dans sur très bien oui non ici quand comme où"),
    ("fi", "on ei ja se hän minä sinä me he te oli olen mutta että kun niin kuin tämä mitä missä nyt myös vain no hyvin kyllä sitten joka"),
    ("pl", "on to do my go we was by no nie że jest się tak co jak ale czy tego być mam dla już po na za od ten ta jestem bardzo dobrze tu kiedy"),
    ("hu", "az egy és is nem hogy ez van de ha be he el ki meg igen jó már csak mint volt én te ő mi ti itt ott most nagyon"),
    ("ru", "и в не на что он она это как я мы вы но да нет так то у по из за был для уже вот если или очень здесь когда есть"),
    ("uk", "і в не на що він вона це як я ми ви але так ні то у по з за був для вже ось якщо або дуже тут коли є та"),
];

// The languages a transcript can be in, by its words: one when it is clear, else all that fit (none for an unknown one).
fn guessed_languages(words: &[String]) -> Vec<&'static str> {
    let has = |list: &str, word: &str| list.split(' ').any(|common| common == word);
    let mut scores = vec![0; COMMON_WORDS.len()];
    for word in words {
        let with: Vec<usize> = (0..scores.len()).filter(|n| has(COMMON_WORDS[*n].1, word)).collect();
        // A word that only one language has says more.
        for n in &with {
            scores[*n] += if with.len() == 1 { 2 } else { 1 };
        }
    }
    let best = scores.iter().copied().max().unwrap_or(0);
    // (A language is out when another has more than twice as much for it.)
    COMMON_WORDS.iter().zip(scores).filter(|(_, score)| *score > 0 && score * 2 >= best).map(|((code, _), _)| *code).collect()
}

/// Options for `remove_fillers` (repeats: also cut stutters; default true). transcript_out: save the transcript for
/// the cut file there (its words at their new times, without the cut ones). language: what is spoken (a code or name), for
/// a transcript that does not say it.
#[derive(Debug, Clone)]
pub struct FillerOptions {
    pub transcript: Option<String>,
    pub words: Option<Vec<String>>,
    pub repeats: bool,
    pub model: Option<String>,
    pub language: Option<String>,
    pub transcript_out: Option<String>,
}

impl Default for FillerOptions {
    fn default() -> Self {
        FillerOptions { transcript: None, words: None, repeats: true, model: None, language: None, transcript_out: None }
    }
}

/// Cut filler words ("um", "uh") and stutters ("I I think" → "I think") out of speech, using the word times.
/// transcript: from listen transcribe (made here if not given). words: your own list of words to cut instead of the filler
/// sounds of the language spoken.
/// Answers { removed, count, before, after }, with a note when the words do not tell the language.
pub fn remove_fillers(input: &str, output: &str, options: &FillerOptions) -> Result<Answer> {
    let details = info(input)?;
    if !details.has_audio {
        bail!("This file has no sound to find words in.");
    }
    check_transcript_out(input, output, options.transcript_out.as_deref())?;
    let language = options.language.as_deref().map(listen::whisper_language_code).transpose()?;
    let mut heard = with_temp_dir(|folder| transcript_words(input, folder, options.transcript.as_deref(), options.model.as_deref(), language.as_deref().unwrap_or("")))?;
    heard.language = language.or(heard.language);
    check_transcript_fits(&heard, &details)?;
    let words = &heard.words;
    // A word without its punctuation, in lowercase ("Um," → "um").
    let not_letters = regex::Regex::new(r"[^\p{L}\p{N}']").expect("pattern");
    let plain = |word: &str| not_letters.replace_all(&word.to_lowercase(), "").into_owned();
    let said: Vec<String> = words.iter().map(|word| plain(&word.word)).collect();
    let audio = listen::mono_samples(input, 16000, 0.0, None)?;
    let pauses = listen::speech_pauses(&audio);
    // Without a language, only what is a filler (or a stumble) in every language that fits the words.
    let told = heard.language.as_deref().and_then(|language| listen::whisper_language_code(language).ok());
    let languages = told.as_deref().map_or_else(|| guessed_languages(&said), |language| vec![language]);
    let in_all = |lists: &[(&str, &[&str])], word: &str| !languages.is_empty() && languages.iter().all(|language| lists.iter().any(|(code, words)| code == language && words.contains(&word)));
    let note = (languages.len() != 1 && !words.is_empty()).then_some("The words do not tell for certain which language this is, so only what is a filler in every language that fits was cut. --language <code> makes it certain (en, de, nl, ...).");
    // A word goes when it is one of your own list, else a filler sound of its language ("ER" and "Hmm?" are none).
    let is_filler = |n: usize| match &options.words {
        Some(own) => own.iter().any(|word| word.to_lowercase() == said[n]),
        None => {
            let written = &words[n].word;
            let is_name = written.chars().filter(|c| c.is_uppercase()).count() > 1;
            (in_all(FILLERS_OF, &said[n]) || SHARED_FILLERS.contains(&said[n].as_str())) && !written.ends_with('?') && !is_name
        }
    };
    // And (repeats) when the speaker stumbled: a little word said again right after it ("I I think"), or one broken off
    // ("th- the"). With a comma or a full stop between them it is said twice on purpose.
    let is_stumble = |n: usize| {
        let Some(next) = words.get(n + 1).filter(|next| options.repeats && next.start - words[n].end < 0.5) else { return false };
        let broken_off = words[n].word.ends_with('-') && !said[n].is_empty() && plain(&next.word).starts_with(&said[n]);
        broken_off || (words[n].word.ends_with(char::is_alphanumeric) && said[n] == said[n + 1] && in_all(STUMBLES, &said[n]))
    };
    // Not while somebody else speaks too: their words would go with it.
    let goes = |n: usize| -> Result<bool> { Ok((is_filler(n) || is_stumble(n)) && !listen::is_talked_over(&audio, [words[n].start, words[n].end])?) };
    // The cut starts at the quietest moment around the word's start and runs to the end of the pause after it (word times
    // can be a little off; pauses are exact), or, when the speaker runs straight on, to the quietest moment before the
    // next word. It never reaches into a word that stays: a filler left in is better than a word lost. Of a long pause the
    // rest stays (remove-silence takes those): somebody may murmur in it what the transcript does not have.
    const LONGEST_PAUSE: f64 = 2.0; // seconds
    const LEAST: f64 = 0.5; // a filler can last this long, however short its word time is (some transcripts end it as it starts)
    let mut removed = Vec::new();
    let mut stays: Vec<[f64; 2]> = Vec::new();
    let mut gaps: Vec<[f64; 2]> = Vec::new();
    for (n, word) in words.iter().enumerate() {
        if !goes(n)? {
            stays.push([word.start, word.end]);
            continue;
        }
        removed.push(json!({ "word": word.word, "at": word.start }));
        let before = n.checked_sub(1).map_or(0.0, |p| words[p].end.min(word.start));
        let next = words.get(n + 1).map_or(f64::INFINITY, |next| next.start.max(word.start));
        // (The word before it can end up to 0.12 s after the filler's time begins.)
        let from = quietest(&audio, before.max(word.start - 0.25), (word.start + 0.12).min(next), word.start + 0.05).clamp(before, next);
        let pause = pauses.iter().find(|[start, _]| *start >= word.start + 0.05 && *start <= next.min(word.end.max(word.start + LEAST) + 0.3));
        let to = match pause {
            Some([start, end]) => start.max((end - 0.03).min(start + LONGEST_PAUSE)),
            None if next.is_finite() => {
                let near = next.min(word.end + 0.5); // (what comes later is somebody the transcript does not have)
                // (The next word can begin up to 0.2 s before its time. Not in the quiet the filler itself begins with.)
                quietest(&audio, (near - 0.2).max(word.start + 0.1).min(near - 0.03), near, near - 0.01)
            }
            None => word.end.max((word.start + LEAST).min(details.duration)),
        };
        gaps.push([from, to.clamp(from, next)]);
    }
    let with_note = |mut result: Value| {
        if let Some(note) = note {
            result["note"] = json!(note);
        }
        result
    };
    if removed.is_empty() {
        ffmpeg(&["-i", input, "-c", "copy", output])?;
        if let Some(path) = &options.transcript_out {
            save_cut_transcript(&heard, &[[0.0, f64::INFINITY]], details.duration, path)?;
        }
        return answer(with_note(json!({ "removed": removed, "count": 0, "before": round(details.duration), "after": round(details.duration) })));
    }
    let mut keep: Vec<[f64; 2]> = Vec::new();
    let mut start = 0.0;
    for [from, to] in gaps {
        if from > start {
            keep.push([start, from]);
        }
        start = f64::max(start, to);
    }
    if start < details.duration {
        keep.push([start, details.duration]);
    }
    let (kept, ranges) = keep_parts(input, output, &keep, &stays)?;
    if let Some(path) = &options.transcript_out {
        save_cut_transcript(&heard, &ranges, kept, path)?;
    }
    answer(with_note(json!({ "removed": removed, "count": removed.len(), "before": round(details.duration), "after": round(kept) })))
}

// The quietest moment between `from` and `to` seconds of 16 kHz sound (10 ms loudness, in 5 ms steps).
// When several are about as quiet (silence), the one nearest `prefer`.
fn quietest(audio: &[f32], from: f64, to: f64, prefer: f64) -> f64 {
    let from = from.max(0.0);
    if to <= from || audio.is_empty() {
        return prefer.max(0.0);
    }
    let level = |t: f64| {
        let a = ((t - 0.005) * 16000.0).max(0.0) as usize;
        let b = (((t + 0.005) * 16000.0) as usize).min(audio.len());
        if b <= a {
            return 0.0;
        }
        (audio[a..b].iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / (b - a) as f64).sqrt()
    };
    let times: Vec<f64> = (0..).map(|k| from + f64::from(k) * 0.005).take_while(|t| *t <= to + 1e-9).collect();
    let levels: Vec<f64> = times.iter().map(|t| level(*t)).collect();
    let lowest = levels.iter().copied().fold(f64::INFINITY, f64::min);
    times
        .iter()
        .zip(&levels)
        .filter(|(_, l)| **l <= lowest * 1.2 + 1e-4)
        .map(|(t, _)| *t)
        .min_by(|a, b| (a - prefer).abs().total_cmp(&(b - prefer).abs()))
        .unwrap_or(prefer)
}

/// Options for `blur_faces`.
#[derive(Debug, Clone, Default)]
pub struct BlurFacesOptions {
    pub every: Option<f64>,
    pub strength: Option<f64>,
    pub pad: Option<f64>,
    pub min: Option<f64>,
}

/// Blur every face in a video (privacy). Faces are found every `every` seconds (faces model) and followed between
/// the checks: a face seen in two checks glides from one place to the next (one blur, never two ovals), a face
/// seen once is covered until the next check. A weak detection (score under 0.85) counts only when it is seen in
/// three checks in a row (an arm, a shoulder or a big title letter can look like a face for a moment). Blurs fade
/// in and out over a few frames instead of popping.
/// strength: 1 = strong blur, 2 = stronger. pad: how much bigger than the face the blur is (0.3 = 30%).
/// Answers { checks, mostFaces, framesBlurred }.
pub fn blur_faces(input: &str, output: &str, options: &BlurFacesOptions) -> Result<Answer> {
    let every = options.every.unwrap_or(0.2);
    let strength = options.strength.unwrap_or(1.0);
    let pad = options.pad.unwrap_or(0.3);
    if every <= 0.0 || !(0.1..=4.0).contains(&strength) || !(0.0..=2.0).contains(&pad) {
        bail!("--every must be more than 0, --strength 0.1..4 and --pad 0..2.");
    }
    let details = require_picture(input)?;
    held_whole(input)?;
    let checks = look::things_over_time(input, &["face".to_string()], every, options.min)?;
    let tracks = face_tracks(&checks);
    // Players need an even size: an odd one loses its last row or column.
    let (width, height) = (details.width / 2 * 2, details.height / 2 * 2);
    let rate = edit_fps(&details);
    let audio = details.has_audio.then(|| input.to_string());
    // Decoding and encoding run on their own threads, so decoding, blurring and encoding overlap.
    // (read_frames tone-maps HDR footage itself.)
    let mut writer = write_video(output, &VideoOptions { width, height, fps: rate, audio, seconds: details.duration, transparent: stays_see_through(&details, output), ..Default::default() })?.behind(3);
    let frames = read_frames(input, &FrameOptions { fps: Some(rate), width: Some(width), height: Some(height), on_screen: true, whole: true, ..Default::default() })?.ahead(3);
    let mut blurred = 0;
    for frame in frames {
        let mut frame = frame?;
        let boxes = tracks.boxes_at(frame.time, 3.0 / rate);
        for (face, weight) in &boxes {
            blur_oval(&mut frame.pixels, width as usize, height as usize, face, pad, strength, *weight);
        }
        if !boxes.is_empty() {
            blurred += 1;
        }
        writer.write(frame.pixels)?;
    }
    writer.finish()?;
    let most = checks.iter().map(|c| c.things.len()).max().unwrap_or(0);
    answer(json!({ "checks": checks.len(), "mostFaces": most, "framesBlurred": blurred }))
}

/// The blurs blur-faces draws at each of `times` (seconds) for these checks of the faces model: the box (x, y, width,
/// height in pixels) and how strongly (0..1), following its rules (a weak face must last three checks, a blur fades in
/// and out over `fade` seconds). For checking a video's faces before blurring, and for tests.
pub fn face_blurs(checks: &[look::Seen], times: &[f64], fade: f64) -> Vec<Vec<([f64; 4], f64)>> {
    let tracks = face_tracks(checks);
    times.iter().map(|time| tracks.boxes_at(*time, fade).into_iter().map(|(face, weight)| ([face.x, face.y, face.w, face.h], weight)).collect()).collect()
}

// A face box: x, y = top-left corner, in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FaceBox {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

impl FaceBox {
    fn of(thing: &look::Thing) -> FaceBox {
        FaceBox { x: thing.x, y: thing.y, w: thing.width, h: thing.height }
    }

    // The same face a moment later: the centres are close for the size, and the sizes alike.
    fn matches(&self, other: &FaceBox) -> bool {
        let size = self.w.max(self.h).max(other.w).max(other.h);
        let distance = (self.x + self.w / 2.0 - other.x - other.w / 2.0).hypot(self.y + self.h / 2.0 - other.y - other.h / 2.0);
        let ratio = self.w.max(1.0) / other.w.max(1.0);
        distance < 0.75 * size && (0.5..2.0).contains(&ratio)
    }

    fn mix(&self, other: &FaceBox, t: f64) -> FaceBox {
        let at = |a: f64, b: f64| a + (b - a) * t;
        FaceBox { x: at(self.x, other.x), y: at(self.y, other.y), w: at(self.w, other.w), h: at(self.h, other.h) }
    }
}

// The faces of every check, with which face of the next check each one is (None: it left), and weak detections
// that do not last taken out.
struct FaceTracks {
    times: Vec<f64>,
    faces: Vec<Vec<FaceBox>>,
    next: Vec<Vec<Option<usize>>>,
}

fn face_tracks(checks: &[look::Seen]) -> FaceTracks {
    let all: Vec<Vec<(FaceBox, f64)>> = checks.iter().map(|c| c.things.iter().map(|t| (FaceBox::of(t), t.score)).collect()).collect();
    let seen_in = |k: Option<usize>, face: &FaceBox| k.and_then(|k| all.get(k)).is_some_and(|faces| faces.iter().any(|(other, _)| face.matches(other)));
    // A sure face (score 0.85+) is kept even on its own; a weak one must be seen in three checks in a row (this one
    // and two neighbours), or in every check when there are fewer than three.
    let lasts = |k: usize, face: &FaceBox| {
        let (before, after) = (seen_in(k.checked_sub(1), face), seen_in(Some(k + 1), face));
        (before && after) || (after && seen_in(Some(k + 2), face)) || (before && seen_in(k.checked_sub(2), face)) || (all.len() < 3 && (before || after || all.len() == 1))
    };
    let faces: Vec<Vec<FaceBox>> = all
        .iter()
        .enumerate()
        .map(|(k, faces)| faces.iter().filter(|(face, score)| *score >= 0.85 || lasts(k, face)).map(|(face, _)| *face).collect())
        .collect();
    let next = (0..faces.len())
        .map(|k| {
            faces[k]
                .iter()
                .map(|face| {
                    let later = faces.get(k + 1)?;
                    // The nearest match.
                    later.iter().enumerate().filter(|(_, other)| face.matches(other)).min_by(|a, b| distance(face, a.1).total_cmp(&distance(face, b.1))).map(|(n, _)| n)
                })
                .collect()
        })
        .collect();
    FaceTracks { times: checks.iter().map(|c| c.time).collect(), faces, next }
}

fn distance(a: &FaceBox, b: &FaceBox) -> f64 {
    (a.x - b.x).hypot(a.y - b.y)
}

impl FaceTracks {
    // The faces to blur at `time`, each with how strongly (0..1): between two checks, each face moves from where it
    // was to where it is next. A face that leaves fades out over `fade` seconds before the next check, and one that
    // comes fades in over `fade` seconds after the check before it.
    fn boxes_at(&self, time: f64, fade: f64) -> Vec<(FaceBox, f64)> {
        let after = self.times.partition_point(|t| *t <= time);
        let Some(before) = after.checked_sub(1) else { return self.faces.first().into_iter().flatten().map(|f| (*f, 1.0)).collect() };
        if after >= self.times.len() {
            return self.faces[before].iter().map(|f| (*f, 1.0)).collect();
        }
        let span = self.times[after] - self.times[before];
        let t = if span > 0.0 { ((time - self.times[before]) / span).clamp(0.0, 1.0) } else { 0.0 };
        let fade = fade.min(span / 2.0).max(1e-6);
        let mut boxes: Vec<(FaceBox, f64)> = Vec::new();
        for (face, next) in self.faces[before].iter().zip(&self.next[before]) {
            boxes.push(match next {
                Some(n) => (face.mix(&self.faces[after][*n], t), 1.0),
                None => (*face, ((self.times[after] - time) / fade).clamp(0.0, 1.0)), // it leaves: covered where it was, fading out
            });
        }
        // Faces that appear by the next check: covered where they will be from now on, fading in.
        for (n, face) in self.faces[after].iter().enumerate() {
            if !self.next[before].contains(&Some(n)) {
                boxes.push((*face, ((time - self.times[before]) / fade).clamp(0.0, 1.0)));
            }
        }
        boxes.retain(|(_, weight)| *weight > 0.0);
        boxes
    }
}

// Blur one face (plus padding) inside an oval with a soft edge. Fast at any size: the area is shrunk 8 times
// (16 at strength 2), softened and stretched back, which hides a face far better than a light blur would.
// weight: how much of the blur shows (0..1, for fading it in and out).
#[allow(clippy::too_many_arguments)]
fn blur_oval(pixels: &mut [u8], width: usize, height: usize, face: &FaceBox, pad: f64, strength: f64, weight: f64) {
    let x = (face.x - face.w * pad).floor().max(0.0);
    let y = (face.y - face.h * pad).floor().max(0.0);
    let w = (width as f64 - x).min((face.w * (1.0 + 2.0 * pad)).ceil());
    let h = (height as f64 - y).min((face.h * (1.0 + 2.0 * pad)).ceil());
    if w < 2.0 || h < 2.0 {
        return;
    }
    let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
    let mut region = image::RgbaImage::new(w as u32, h as u32);
    for row in 0..h {
        let from = ((y + row) * width + x) * 4;
        region.as_mut()[row * w * 4..(row + 1) * w * 4].copy_from_slice(&pixels[from..from + w * 4]);
    }
    let shrink = 8.0 * strength;
    let (small_w, small_h) = (((w as f64 / shrink).round() as u32).max(2), ((h as f64 / shrink).round() as u32).max(2));
    let small = image::imageops::resize(&region, small_w, small_h, image::imageops::FilterType::Triangle);
    let small = image::imageops::fast_blur(&small, 1.0);
    let soft = image::imageops::resize(&small, w as u32, h as u32, image::imageops::FilterType::Triangle);
    for row in 0..h {
        for col in 0..w {
            let dx = (col as f64 + 0.5) / w as f64 - 0.5;
            let dy = (row as f64 + 0.5) / h as f64 - 0.5;
            // 1 inside the oval, fading to 0 over its outer 10%.
            let inside = ((0.5 - (dx * dx + dy * dy).sqrt()) / 0.05).clamp(0.0, 1.0) * weight;
            if inside <= 0.0 {
                continue;
            }
            let at = ((y + row) * width + x + col) * 4;
            let blurred = soft.get_pixel(col as u32, row as u32).0;
            for c in 0..3 {
                pixels[at + c] = (f64::from(pixels[at + c]) * (1.0 - inside) + f64::from(blurred[c]) * inside).round() as u8;
            }
        }
    }
}

/// Parse "9:16" or "1.78" into a number (width / height).
pub fn parse_aspect(aspect: &str) -> Result<f64> {
    let parts: Vec<f64> = aspect.split(':').map(js_number).collect();
    let value = match parts.get(1) {
        Some(h) if *h != 0.0 && !h.is_nan() => parts[0] / h,
        _ => parts[0],
    };
    if value.is_nan() || value <= 0.0 {
        bail!("Aspect \"{aspect}\" should look like 9:16, 1:1, 16:9 or 1.78.");
    }
    Ok(value)
}

/// Crop to a new shape, e.g. 9:16 for phones. x, y: where to crop (0 = left/top, 0.5 = middle, 1 = right/bottom).
pub fn reframe(input: &str, output: &str, aspect: &str, x: f64, y: f64) -> Result<()> {
    reframe_to(input, output, aspect, x, y, None)
}

// The scale filter for a reframe's output width (",scale=W:H"), or nothing. The height comes from the shape, not
// from the crop (whose size was rounded down to even numbers), so 9:16 at 1080 wide is exactly 1080x1920.
fn output_width(width: Option<f64>, aspect: f64) -> Result<String> {
    match width {
        None => Ok(String::new()),
        Some(w) if (16.0..=8192.0).contains(&w) => Ok(format!(",scale={}:{}:flags=lanczos", even(w), even(f64::from(even(w)) / aspect))),
        Some(_) => bail!("--width is the output width in pixels, 16 to 8192 (e.g. 1080 for a 1080x1920 phone video)."),
    }
}

/// `reframe`, then resized to `width` pixels wide (None = the crop's own size), e.g. 1080 for 1080x1920.
pub fn reframe_to(input: &str, output: &str, aspect: &str, x: f64, y: f64, width: Option<f64>) -> Result<()> {
    let a = parse_aspect(aspect)?;
    // The largest even-sized box of that shape that fits.
    let w = format!("trunc(min(iw\\,ih*{a})/2)*2");
    let h = format!("trunc(min(ih\\,iw/{a})/2)*2");
    edit_picture(input, output, &format!("crop={w}:{h}:(iw-{w})*{x}:(ih-{h})*{y}{},setsar=1", output_width(width, a)?))
}

/// Crop to a new shape while following the main subject (a person, a product) as it moves (objects model).
/// The subject is found every `every` seconds, its path is smoothed like a camera operator would,
/// and the crop glides along it. smooth: seconds of smoothing (bigger = calmer camera).
/// Answers { width, height, samples, found, cached, path }.
pub fn reframe_follow(input: &str, output: &str, aspect: &str, every: f64, smooth: f64) -> Result<Answer> {
    reframe_follow_to(input, output, aspect, every, smooth, None)
}

/// `reframe_follow`, then resized to `width` pixels wide (None = the crop's own size).
pub fn reframe_follow_to(input: &str, output: &str, aspect: &str, every: f64, smooth: f64, width: Option<f64>) -> Result<Answer> {
    if every <= 0.0 || smooth < 0.0 {
        bail!("--every must be more than 0 and --smooth 0 or more.");
    }
    let source = require_picture(input)?;
    let scale = output_width(width, parse_aspect(aspect)?)?;
    let options = FollowOptions { from: 0.0, to: source.duration.max(source.picture_duration), every: Some(every), smooth: Some(smooth) };
    let answer_for = |path: Vec<Centre>, found: usize, cached: usize| {
        let made = probe(output)?;
        let (width, height) = made.video().map(|v| (v.width, v.height)).unwrap_or_default();
        answer(json!({ "width": width, "height": height, "samples": path.len(), "found": found, "cached": cached, "path": path }))
    };
    let crop = FollowCrop::new(&source, aspect, &options)?;
    // The frames are made while the subject is still being found: each one as soon as the looks it goes by are there.
    std::thread::scope(|scope| {
        let (tell, told) = std::sync::mpsc::channel();
        let looking = scope.spawn(move || {
            // (After a failure nobody listens any more, and the looking ends too.)
            subject_path(input, options.from, options.to, every, &|look| tell.send(look).map_err(|_| anyhow!("The video was not made.")))
        });
        held_whole(input)?;
        let all_looks = |looking: std::thread::ScopedJoinHandle<Result<SubjectPath>>| looking.join().map_err(|_| anyhow!("The subject could not be followed."))?;
        // Without a graphics chip, ffmpeg's crop: it moves in steps of 2 pixels.
        if gpu::gpu().is_err() || has_extension(output, &["gif"]) {
            let looks = all_looks(looking)?;
            return with_temp_dir(|folder| {
                let folder = path_string(folder);
                let follow = crop_filter(&crop, &looks, &options, edit_fps(&source), &folder)?;
                // ffmpeg runs inside the temp folder, so the filter names its command file without a "C:" path.
                let (input, output) = (path_string(std::path::absolute(input)?), path_string(std::path::absolute(output)?));
                let chain = picture_chain(&source, &format!("{}{scale},setsar=1", follow.filter), &output);
                let mut args = reads(&source, &input);
                args.extend(strings!["-vf", chain, "-map", "0:v:0"]);
                args.extend(sound_map(&output));
                args.extend(picture_encoder(&source, &output));
                args.extend(sound_args(&source, &output, false));
                args.push(output);
                ffmpeg_in(&args, Some(&folder))?;
                answer_for(follow.path, follow.found, follow.cached)
            });
        }
        let (across, down) = (crop.width as u32, crop.height as u32);
        let (made_width, made_height) = match width {
            Some(width) => (even(width), even(f64::from(even(width)) / parse_aspect(aspect)?)),
            None => (across, down),
        };
        let shader = steady_shader()?;
        let fps = edit_fps(&source);
        let mut looks = SubjectPath { centres: Vec::new(), cuts: Vec::new(), found: 0, cached: 0 };
        let mut looking = Some(looking);
        move_frames([input, output], &source, [made_width, made_height], FrameOptions::default(), |number| {
            let time = number as f64 / fps;
            while looks.centres.last().is_none_or(|last| last.time < time + crop.ahead()) {
                match (told.recv(), looking.take()) {
                    (Ok(look), still) => {
                        looks.centres.push(look);
                        looking = still;
                    }
                    (Err(_), Some(done)) => looks = all_looks(done)?,
                    (Err(_), None) => break,
                }
            }
            let [x, y] = crop.corner(&looks, time);
            let shift = [(f64::from(source.width) - crop.width) / 2.0 - x, (f64::from(source.height) - crop.height) / 2.0 - y].map(|v| v as f32);
            let shader = &shader;
            Ok(Some(move |picture: Picture| {
                let cropped = shader.draw(across, down, &[&picture], &[("shift", &shift), ("turn", &[1.0, 0.0]), ("size", &[1.0])])?;
                if (made_width, made_height) == (across, down) { Ok(cropped) } else { cropped.resized(made_width, made_height) }
            }))
        })?;
        if let Some(looking) = looking {
            looks = all_looks(looking)?;
        }
        answer_for(crop.path(&looks, &options), looks.found, looks.cached)
    })
}

/// Where the subject is at a moment (x, y: 0..1 across and down).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Centre {
    pub time: f64,
    pub x: f64,
    pub y: f64,
}

/// Where the subject is at times on a grid of `every` seconds, for from..to of a video (cached in .joedit-cache/follow/).
/// found: how many of those times the subject was seen (the others keep the nearest centre seen).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SubjectPath {
    pub centres: Vec<Centre>,
    pub cuts: Vec<f64>, // when a new shot begins, in seconds (only where the subject jumps)
    pub found: usize,
    pub cached: usize,
}

/// What following a subject needs (the objects model), or an error that says how to install it.
pub fn require_follow() -> Result<()> {
    if !is_model_installed("objects") {
        bail!("Following the subject needs the objects model (small, about 0.1 s a look). Run: {CLI} install objects");
    }
    Ok(())
}

/// Saved per video in .joedit-cache/follow/ next to it: a retimed or re-trimmed shot reuses the samples it already has,
/// and only the missing times are looked at. The subject is found with the objects model (a person first, else the
/// biggest thing: about 0.1 s a look and little memory). Where nothing is seen, the crop keeps the last place it had.
/// tell: hears the looks one after the other while they are made, up to the first place where there may be a cut. Its error ends them.
pub fn subject_path(input: &str, from: f64, to: f64, every: f64, tell: &dyn Fn(Centre) -> Result<()>) -> Result<SubjectPath> {
    require_follow()?;
    let full = std::path::absolute(require_file(input)?)?;
    let stat = fs::metadata(&full)?;
    let modified = stat.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_nanos() as f64 / 1e6).unwrap_or(0.0);
    // How the subject is found is part of the key, so a better finder looks again.
    let size = before_compressed(&path_string(&full)).map_or(stat.len(), |(size, _)| size);
    let id = format!("{}|{size}|{modified}|{every}|objects-2", full.display());
    let key = hex::encode(Sha256::digest(id.as_bytes()))[..16].to_string();
    let cache_file = full.parent().unwrap_or(Path::new(".")).join(".joedit-cache").join("follow").join(format!("{key}.json"));
    // Grid time → [x, y] of the subject (null: none there). No samples yet (or a broken file): start fresh.
    let save = |saved: &Map<String, Value>| {
        // A folder we cannot write to (a camera card, a shared drive): it works, just without the cache.
        if cache_file.parent().is_some_and(|folder| fs::create_dir_all(folder).is_ok()) {
            let _ = fs::write(&cache_file, json_text(saved));
        }
    };
    let mut saved: Map<String, Value> = fs::read(&cache_file).ok().and_then(|bytes| serde_json::from_slice(&bytes).ok()).unwrap_or_default();

    // Grid times that cover the range, one step either side so the smoothing has context.
    let first = ((from / every).floor() - 1.0).max(0.0) as i64;
    let last = (to / every).ceil() as i64 + 1;
    let times: Vec<f64> = (first..=last).map(|k| round_to(k as f64 * every, 3)).collect();
    let missing: Vec<f64> = times.iter().copied().filter(|t| !saved.contains_key(&t.to_string())).collect();
    let cached = times.len() - missing.len();

    if !missing.is_empty() {
        // The missing times as runs of neighbouring grid times: only these are looked at, not the cached ones between them.
        let mut runs: Vec<Vec<f64>> = Vec::new();
        for &t in &missing {
            match runs.last_mut() {
                Some(run) if js_round((t - run[run.len() - 1]) / every) == 1.0 => run.push(t),
                _ => runs.push(vec![t]),
            }
        }
        let source = info(input)?;
        let total = missing.len();
        let mut looked = 0;
        let mut previous: Option<[f64; 2]> = None;
        let mut missed = 0; // looks since the subject was last seen
        let mut telling = cached == 0;
        let mut untold: Vec<f64> = Vec::new(); // looks from before the subject was first seen
        for run in &runs {
            // One pass per run: a frame every `every` seconds, starting on the grid, 640 wide (what the objects model sees).
            with_temp_dir(|folder| {
                let start = run[0];
                let span = run[run.len() - 1] - start + every / 2.0;
                let from = if source.raw { format!("setpts=PTS-STARTPTS-{start}/TB,trim=start=0,") } else { String::new() }; // ffmpeg cannot jump in it
                let filter = format!("{}{from}fps=1/{every}:round=near,scale=640:-2:out_range=pc", one_size(&source));
                let pictures = strings!["-map", "0:v:0", "-vf", filter, "-q:v", "3", file_in(folder, "%05d.jpg")];
                let args = if source.raw { [reads(&source, input), strings!["-t", span], pictures].concat() } else { [strings!["-ss", start, "-t", span], reads(&source, input), pictures].concat() };
                std::thread::scope(|scope| -> Result<()> {
                    let making = scope.spawn(|| ffmpeg(&args));
                    onnx_model("objects", "onnx/model.onnx")?; // it loads while the first pictures are made
                    let [mut picture, mut next] = [1, 2].map(|n| folder.join(format!("{n:05}.jpg")));
                    let mut before: Option<(PathBuf, f64)> = None; // the look before this one
                    for n in 0.. {
                        // A picture is whole when the one after it is begun.
                        while !next.exists() && !making.is_finished() {
                            sleep_ms(2);
                        }
                        if !picture.exists() {
                            break;
                        }
                        looked += 1;
                        job_progress(&format!("finding the subject: {looked} of {total} looks"));
                        let centre = subject_centre(&path_string(&picture), previous, missed)?.map(|at| at.map(|v| round_to(v, 4)));
                        let time = round_to(start + f64::from(n) * every, 3);
                        if let (Some(from), Some(to), Some((picture_before, time_before))) = (previous, centre, &before)
                            && jumps(from, to)
                        {
                            // The subject jumped in a picture that is the same otherwise: it is quick, and there is no cut.
                            if camera_step(&three_sizes(&picture_frame(picture_before)?), &three_sizes(&picture_frame(&picture)?)).is_some() {
                                saved.insert(cut_key(*time_before, time), json!([]));
                            } else {
                                telling = false;
                            }
                        }
                        if centre.is_some() {
                            (previous, missed) = (centre, 0);
                        } else {
                            missed += 1;
                        }
                        untold.push(time);
                        if let Some([x, y]) = previous.filter(|_| telling) {
                            untold.drain(..).try_for_each(|time| tell(Centre { time, x, y }))?;
                        }
                        before = Some((picture.clone(), time));
                        // null = no subject here
                        let value = centre.map_or(Value::Null, |at| json!(at));
                        saved.insert(time.to_string(), value);
                        picture = std::mem::replace(&mut next, folder.join(format!("{:05}.jpg", n + 3)));
                    }
                    making.join().map_err(|_| anyhow!("The frames could not be read."))?
                })?;
                Ok(())
            })?;
        }
        for t in &missing {
            saved.entry(t.to_string()).or_insert(Value::Null); // past the end of the video
        }
        save(&saved);
    }

    // Frames with no subject keep the last centre (before the subject first shows up: where it first shows up; the
    // middle when it never does), so the camera holds still instead of searching.
    let seen: Vec<Option<[f64; 2]>> = times.iter().map(|time| saved.get(&time.to_string()).and_then(|v| serde_json::from_value::<[f64; 2]>(v.clone()).ok())).collect();
    let found = seen.iter().flatten().count();
    let mut held = seen.iter().flatten().next().copied().unwrap_or([0.5, 0.5]);
    let centres: Vec<Centre> = times
        .iter()
        .zip(&seen)
        .map(|(&time, centre)| {
            if let Some(centre) = centre {
                held = *centre;
            }
            Centre { time, x: held[0], y: held[1] }
        })
        .collect();
    // The crop gets a path of its own in every shot: where the subject jumps from one look to the next, there may be a cut.
    let at = |look: &Centre| [look.x, look.y];
    let jumped: Vec<[f64; 2]> = centres.windows(2).filter(|pair| jumps(at(&pair[0]), at(&pair[1]))).map(|pair| [pair[0].time, pair[1].time]).collect();
    // The frames in between are searched, those of neighbouring looks in one go: ffmpeg reads from the key frame before them.
    let unknown: Vec<[f64; 2]> = jumped.iter().copied().filter(|[a, b]| !saved.contains_key(&cut_key(*a, *b))).collect();
    for pairs in unknown.chunk_by(|one, next| one[1] == next[0]) {
        let source = info(input)?;
        let (fps, begin) = (edit_fps(&source), pairs[0][0]);
        let moves = camera_moves(input, &source, fps, Some([begin, pairs[pairs.len() - 1][1] + 2.0 / fps]))?;
        let found: Vec<f64> = moves.iter().enumerate().skip(1).filter(|(_, moved)| moved.is_none()).map(|(n, _)| round_to(begin + n as f64 / fps, 4)).collect();
        for (n, [a, b]) in pairs.iter().enumerate() {
            let (from, to) = (if n == 0 { 0.0 } else { *a }, if n == pairs.len() - 1 { f64::INFINITY } else { *b });
            saved.insert(cut_key(*a, *b), json!(found.iter().filter(|cut| **cut > from && **cut <= to).collect::<Vec<_>>()));
        }
        save(&saved);
    }
    let mut cuts: Vec<f64> = jumped.iter().filter_map(|[a, b]| serde_json::from_value::<Vec<f64>>(saved.get(&cut_key(*a, *b))?.clone()).ok()).flatten().collect();
    cuts.dedup();
    Ok(SubjectPath { centres, cuts, found, cached })
}

// True when the subject is so far from where it was a look ago that there may be a cut in between.
fn jumps([x, y]: [f64; 2], [to_x, to_y]: [f64; 2]) -> bool {
    (to_x - x).hypot(to_y - y) > 0.08
}

// Where the cuts between two looks are saved (see subject_path).
fn cut_key(from: f64, to: f64) -> String {
    format!("cuts {from} {to}")
}

// A picture file as a frame.
fn picture_frame(file: &Path) -> Result<Frame> {
    let picture = open_picture(&path_string(file))?;
    let (width, height) = picture.dimensions();
    Ok(Frame { time: 0.0, pixels: picture.into_raw(), width, height })
}

// Where the main subject is in a picture (0..1 across and down), or None, with the objects model (one look, about
// 0.1 s): the biggest person (aiming a little above the middle of the body, where the face is; when two people are
// about as big, the one nearest `previous`, so the camera does not jump between them), else the biggest thing that
// is not tiny (at least 1% of the frame; the one nearest `previous` among the big ones). Sure finds (score 0.4+) come
// first; when there are none, weaker ones (0.25+) near the last place are used (a quarter of the frame away at most,
// more for each look in between that saw nothing: `missed`), so a ball or a product the model is less sure of is still
// followed, but a doubtful find across the frame does not pull the camera away. None when nothing is seen: the crop
// then keeps its place.
fn subject_centre(picture: &str, previous: Option<[f64; 2]>, missed: usize) -> Result<Option<[f64; 2]>> {
    let (width, height) = image::image_dimensions(picture)?;
    let (width, height) = (f64::from(width), f64::from(height));
    let found = look::objects(picture, &look::ObjectsOptions { min: Some(0.25), ..Default::default() })?;
    let things: Vec<look::Thing> = found.get("things").and_then(|t| serde_json::from_value(t.clone()).ok()).unwrap_or_default();
    let area = |t: &look::Thing| t.width * t.height;
    let centre_of = |t: &look::Thing| [(t.x + t.width / 2.0) / width, (t.y + t.height * if t.label == "person" { 0.35 } else { 0.5 }) / height];
    let near = |t: &look::Thing, [px, py]: [f64; 2]| (centre_of(t)[0] - px).hypot(centre_of(t)[1] - py);
    // Of these candidates, the ones about as big as the biggest (by `size`): the one nearest `previous`, else the biggest.
    let pick = |candidates: Vec<&look::Thing>, size: &dyn Fn(&look::Thing) -> f64| -> Option<[f64; 2]> {
        let biggest = candidates.iter().map(|t| size(t)).fold(0.0, f64::max);
        let big = candidates.into_iter().filter(|t| size(t) >= 0.6 * biggest);
        let chosen = match previous {
            Some(previous) => big.min_by(|a, b| near(a, previous).total_cmp(&near(b, previous))),
            None => big.max_by(|a, b| size(a).total_cmp(&size(b))),
        };
        chosen.map(centre_of)
    };
    // Sure finds anywhere; weak ones only near the last place (or when there is none yet).
    let trusted = |t: &&look::Thing, sure: f64| t.score >= sure && (sure >= 0.4 || previous.is_none_or(|previous| near(t, previous) <= 0.25 * (missed + 1) as f64));
    for sure in [0.4, 0.25] {
        let people: Vec<&look::Thing> = things.iter().filter(|t| t.label == "person" && trusted(t, sure)).collect();
        if !people.is_empty() {
            return Ok(pick(people, &area));
        }
    }
    for sure in [0.4, 0.25] {
        let others: Vec<&look::Thing> = things.iter().filter(|t| trusted(t, sure) && area(t) >= 0.01 * width * height).collect();
        if !others.is_empty() {
            return Ok(pick(others, &|t: &look::Thing| area(t) * t.score));
        }
    }
    Ok(None)
}

/// Options for `follow_filter`: the range of the input (seconds), how often to look (default 0.5) and smoothing (default 2).
#[derive(Debug, Clone, Default)]
pub struct FollowOptions {
    pub from: f64,
    pub to: f64,
    pub every: Option<f64>,
    pub smooth: Option<f64>,
}

/// An ffmpeg filter that crops to `aspect` and follows the subject, plus what it found.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Follow {
    pub filter: String, // run ffmpeg with `folder` as its working folder (it reads follow.txt there)
    pub width: u32,
    pub height: u32,
    pub found: usize, // how many looks saw the subject (the path's samples and one look on each side)
    pub cached: usize,
    pub path: Vec<Centre>, // the crop's top-left corner, in pixels
}
// A crop of some shape that follows the subject like a calm camera operator, on its own in every shot. A one-look mistake
// (the model picking something else for a moment) is dropped first (the middle value of 5 looks), then the places around
// each moment count the more the nearer they are, so the crop glides. It is kept inside the frame.
struct FollowCrop {
    size: [f64; 2], // of the video's picture
    width: f64,
    height: f64,
    every: f64, // seconds from look to look
    reach: f64, // how far away a look still counts, in seconds
}

impl FollowCrop {
    fn new(source: &VideoInfo, aspect: &str, options: &FollowOptions) -> Result<Self> {
        let size @ [width, height] = [f64::from(source.width), f64::from(source.height)];
        let a = parse_aspect(aspect)?;
        let every = options.every.unwrap_or(0.5);
        let whole = |side: f64| (side / 2.0).floor() * 2.0;
        Ok(Self { size, width: whole(width.min(height * a)), height: whole(height.min(width / a)), every, reach: options.smooth.unwrap_or(2.0) * 0.8 + every })
    }

    // The looks this many seconds after a moment are the last ones that count for it.
    fn ahead(&self) -> f64 {
        self.reach + 2.0 * self.every
    }

    // Its top left corner at a moment of the video, in pixels and parts of them.
    fn corner(&self, looks: &SubjectPath, time: f64) -> [f64; 2] {
        let shot_of = |time: f64| looks.cuts.partition_point(|cut| *cut <= time + 0.001);
        let shot = shot_of(time);
        let [begin, end] = [shot, shot + 1].map(|shot| looks.centres.partition_point(|look| shot_of(look.time) < shot));
        // (A shot too short for a look of its own: as in the first look.)
        let shot = if begin < end { &looks.centres[begin..end] } else { &looks.centres[..1] };
        // Outside the looks of its shot, the nearest one counts.
        let time = time.clamp(shot[0].time, shot[shot.len() - 1].time);
        let middle = |mut values: Vec<f64>| {
            values.sort_by(f64::total_cmp);
            values[values.len() / 2]
        };
        let mut sum = [0.0; 3];
        for k in shot.partition_point(|look| look.time <= time - self.reach)..shot.partition_point(|look| look.time < time + self.reach) {
            let near = &shot[k.saturating_sub(2)..(k + 3).min(shot.len())];
            let weight = ((shot[k].time - time) / self.reach * std::f64::consts::FRAC_PI_2).cos().powi(2);
            sum = [sum[0] + weight * middle(near.iter().map(|n| n.x).collect()), sum[1] + weight * middle(near.iter().map(|n| n.y).collect()), sum[2] + weight];
        }
        let [width, height] = self.size;
        let [x, y] = [sum[0] / sum[2], sum[1] / sum[2]];
        [(x * width - self.width / 2.0).clamp(0.0, width - self.width), (y * height - self.height / 2.0).clamp(0.0, height - self.height)]
    }

    // Its top left corner at every look, in whole pixels.
    fn path(&self, looks: &SubjectPath, options: &FollowOptions) -> Vec<Centre> {
        let inside = looks.centres.iter().filter(|look| (options.from..=options.to).contains(&look.time));
        inside
            .map(|look| {
                let [x, y] = self.corner(looks, look.time);
                Centre { time: round(look.time - options.from), x: js_round(x), y: js_round(y) }
            })
            .collect()
    }
}

/// The follow filter for from..to of the input. Times in the filter start at 0 = `from` (the input is expected
/// to be trimmed to from..to). It writes follow.txt into `folder`: run ffmpeg with that folder as its working folder.
pub fn follow_filter(input: &str, aspect: &str, folder: &str, options: &FollowOptions) -> Result<Follow> {
    let source = info(input)?;
    let crop = FollowCrop::new(&source, aspect, options)?;
    let looks = subject_path(input, options.from, options.to, crop.every, &|_| Ok(()))?;
    crop_filter(&crop, &looks, options, edit_fps(&source), folder)
}

// ffmpeg's sendcmd moves the crop in every frame. (Said half a frame early, so it is in time.)
fn crop_filter(crop: &FollowCrop, looks: &SubjectPath, options: &FollowOptions, fps: f64, folder: &str) -> Result<Follow> {
    let frames = ((options.to - options.from) * fps).ceil().max(1.0) as usize;
    let corners: Vec<[f64; 2]> = (0..frames).map(|n| crop.corner(looks, options.from + n as f64 / fps).map(js_round)).collect();
    let moved = (0..frames).filter(|n| *n == 0 || corners[*n] != corners[n - 1]);
    let commands: String = moved.map(|n| format!("{} crop@follow x {}, crop@follow y {};\n", to_fixed((n as f64 - 0.5).max(0.0) / fps, 4), corners[n][0], corners[n][1])).collect();
    fs::write(Path::new(folder).join("follow.txt"), commands)?;
    let (width, height, [x, y]) = (crop.width, crop.height, corners[0]);
    let filter = format!("sendcmd=f=follow.txt,crop@follow={width}:{height}:{x}:{y}");
    Ok(Follow { filter, width: width as u32, height: height as u32, found: looks.found, cached: looks.cached, path: crop.path(looks, options) })
}

/// What `generate` makes. Defaults: seconds 5, 1280x720, a new seed every time, model "auto", upscale "sharp", memory "auto".
#[derive(Debug, Clone, Default)]
pub struct GenerateVideo {
    pub prompt: String,
    pub image: Option<String>,     // the first picture
    pub end_image: Option<String>, // the last one
    pub seconds: Option<f64>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub seed: Option<f64>,
    pub model: Option<String>, // auto | wan-5b | wan-14b
    pub sound: bool,
    pub draft: bool,
    pub upscale: Option<String>, // sharp | photo | art | fast | none
    pub memory: Option<String>,  // NVIDIA: auto | full | gpu | offload | small
}

/// Can `generate` run here: { installed, engine (the model it takes for a picture), models, endImage (it can go to a last
/// picture: only wan-14b), install (with the 14B model, the one to have for pictures), secondsPerItem (what 5 seconds
/// of clip take, going by the last one made here) }. The pack keeps that time in .packs/videogen/clips.json.
pub fn can_generate() -> Value {
    let models: Vec<&str> = ["wan-5b", "wan-14b"].into_iter().filter(|model| has_pack_model("videogen", model)).collect();
    let installed = is_pack_installed("videogen") && models.contains(&"wan-5b");
    let facts = read_json(&path_string(PACK_ENVIRONMENTS.join("videogen").join("clips.json"))).unwrap_or_default();
    let engine = if models.contains(&"wan-14b") { "wan-14b" } else { "wan-5b" };
    json!({
        "installed": installed,
        "engine": engine,
        "models": models,
        "endImage": installed && engine == "wan-14b",
        "install": format!("{CLI} install videogen --extra 14b"),
        "secondsPerItem": if installed { facts["seconds"][engine].clone() } else { Value::Null },
    })
}

/// Bring a picture to life, go from a first picture to a last one, or make a clip from a description alone (videogen
/// pack: Wan 2.2, see packs/videogen/run.py). It renders as big as this computer does well, then the clip is upscaled to
/// width x height (upscale: "sharp", a clean resize that stays true to photographed clips; "photo", "art" or "fast" with
/// the upscaler asset: "fast" and "art" draw outlines, which suits drawn clips only; or "none" to keep it as rendered).
/// Longer than 5 seconds: made in 5-second pieces that continue from each other; "a | b | c" gives each piece its own prompt.
/// sound: the words after "Sound:" in the prompt become the clip's sound (`sound generate`).
/// Answers the pack's result plus { rendered, width, height, upscaled, duration } (bench reads seconds, loadSeconds, ramGb, vramGb).
pub fn generate(output: &str, options: &GenerateVideo) -> Result<Answer> {
    let (prompt, sound_words) = match options.prompt.split_once("Sound:") {
        Some((prompt, words)) => (prompt.trim(), words.trim()),
        None => (options.prompt.trim(), ""),
    };
    if options.end_image.is_some() && options.image.is_none() {
        bail!("--end-image needs a first picture too: --image first.png");
    }
    if prompt.is_empty() {
        bail!("Describe the clip with --prompt, e.g. --prompt \"waves rolling onto a beach at sunset, slow camera push\".");
    }
    let width = even(options.width.unwrap_or(1280.0));
    let height = even(options.height.unwrap_or(720.0));
    let seconds = options.seconds.unwrap_or(5.0);
    let style = options.upscale.as_deref().unwrap_or("sharp");
    if !["sharp", "photo", "art", "fast", "none"].contains(&style) {
        bail!("--upscale must be sharp, photo, art, fast or none.");
    }
    with_temp_dir(|folder| {
        let frames = folder.join("frames");
        let mut args = strings![
            path_string(&frames), "--prompt", prompt, "--seconds", seconds, "--width", width, "--height", height,
            "--model", options.model.as_deref().unwrap_or("auto"), "--memory", options.memory.as_deref().unwrap_or("auto"),
        ];
        for (flag, picture) in [("--image", &options.image), ("--end-image", &options.end_image)] {
            if let Some(picture) = picture {
                // Absolute: the pack's worker may run in another folder (started by an earlier command).
                args.extend(strings![flag, path_string(std::path::absolute(require_file(picture)?)?)]);
            }
        }
        if let Some(seed) = options.seed {
            args.extend(strings!["--seed", seed]);
        }
        if options.draft {
            args.push("--draft".into());
        }
        // The sound first: when it cannot be made, that is known before the long wait for the picture.
        let sound = file_in(folder, "sound.wav");
        if options.sound {
            if sound_words.is_empty() {
                bail!("Say what is heard at the end of --prompt, after \"Sound:\", e.g. \"... Sound: waves breaking on rocks, distant gulls, wind\".");
            }
            make_sound(&sound, sound_words, seconds, options.seed)?;
        }
        let result = run_pack("videogen", &args)?;
        result["warnings"].as_array().into_iter().flatten().filter_map(Value::as_str).for_each(warn);
        let number = |name: &str| result[name].as_f64().unwrap_or(0.0);
        let (rendered_width, rendered_height, fps) = (number("width"), number("height"), number("fps"));
        // Every step on the way is an .mkv, which joEdit writes nearly without loss: the clip is only really encoded once.
        let mut clip = file_in(folder, "raw.mkv");
        let mut raw = strings!["-framerate", fps, "-i", file_in(&frames, "%05d.png")];
        raw.extend(video_encoder(&clip, false, false));
        raw.push(clip.clone());
        ffmpeg(&raw)?;
        fs::remove_dir_all(&frames)?;
        // The 14B model makes 16 frames a second: the ones between are added, so the clip fits a 24 fps film.
        if fps < 24.0 && !options.draft {
            let smooth = file_in(folder, "smooth.mkv");
            interpolate(&clip, &smooth, 24.0, "auto")?;
            clip = smooth;
        }
        let mut upscaled = "no".to_string();
        let (w, h) = (f64::from(width), f64::from(height));
        let bigger = (w / rendered_width).max(h / rendered_height); // 1280x704 for 1280x720 is as good as there
        if bigger > 1.1 && style != "none" && !options.draft {
            if style == "sharp" {
                upscaled = style.to_string();
            } else if is_asset_installed("upscaler") {
                let big = file_in(folder, "big.mkv");
                upscale(&clip, &big, &UpscaleOptions { width: Some(rendered_width * bigger.min(4.0)), style: Some(style.to_string()), scale: None })?;
                clip = big;
                upscaled = style.to_string();
            } else {
                upscaled = format!("resized ({CLI} install upscaler for AI detail)");
            }
        }
        // The model works in blocks of 32 pixels (960x540 renders as 960x544): fill exactly the frame asked for, cropping the edges.
        let mut finish = strings!["-i", clip];
        if options.sound {
            finish.extend(strings!["-i", sound, "-map", "0:v:0", "-map", "1:a:0", "-af", "apad", "-shortest"]);
            finish.extend(audio_encoder(output, channels_of(&sound)));
        }
        if style != "none" && (rendered_width, rendered_height) != (w, h) {
            let sharpen = if upscaled == "sharp" { ",cas=0.6" } else { "" };
            let fill = format!("scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}{sharpen}");
            finish.extend(strings!["-vf", fill]);
        }
        finish.extend(strings!["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]);
        finish.push(output.to_string());
        ffmpeg(&finish)?;
        // The pack's result, then what was made (width and height replace the rendered size, in place).
        let made_clip = info(output)?;
        let mut made = answer(&result)?;
        made.insert("rendered".into(), json!({ "width": result["width"], "height": result["height"], "fps": fps, "frames": result["frames"] }));
        made.insert("width".into(), json!(made_clip.width));
        made.insert("height".into(), json!(made_clip.height));
        made.insert("fps".into(), json!(round(made_clip.fps)));
        made.insert("upscaled".into(), json!(upscaled));
        made.insert("frames".into(), json!(js_round(made_clip.picture_duration * made_clip.fps)));
        made.insert("duration".into(), json!(round(made_clip.duration)));
        Ok(made)
    })
}

// The sound of a generated clip, as long as the clip: `sound generate`, from the words after "Sound:", repeated when the
// clip is longer than the model's longest sound.
fn make_sound(output: &str, words: &str, seconds: f64, seed: Option<f64>) -> Result<()> {
    let once = seconds.min(sound::longest_generated());
    let options = sound::GenerateSound { prompt: words.to_string(), duration: Some(once), seed, model: None };
    if once == seconds {
        return sound::generate(output, &options).map(|_| ());
    }
    let part = format!("{output}.once.wav");
    sound::generate(&part, &options)?;
    sound::lengthen(&part, output, seconds)
}

/// Picture-in-picture: a small video in a corner of the main one. Sound comes from the main video.
/// size: width of the small video as a part of the main width. corner: top-left|top-right|bottom-left|bottom-right.
pub fn pip(main: &str, small: &str, output: &str, corner: &str, size: f64, margin: f64) -> Result<()> {
    let small_info = require_picture(small)?;
    let source = require_picture(main)?;
    if !(0.05..=1.0).contains(&size) {
        bail!("--size is the small video's width as a part of the main one: 0.05 to 1.");
    }
    let (width, height) = (f64::from(source.width), f64::from(source.height));
    let w = js_round(width * size / 2.0) * 2.0;
    let m = js_round(width.min(height) * margin);
    let positions = [
        ("top-left", format!("{m}:{m}")),
        ("top-right", format!("W-w-{m}:{m}")),
        ("bottom-left", format!("{m}:H-h-{m}")),
        ("bottom-right", format!("W-w-{m}:H-h-{m}")),
    ];
    let Some((_, position)) = positions.iter().find(|(name, _)| *name == corner) else {
        bail!("--corner must be one of: {}", positions.map(|(name, _)| name).join(", "));
    };
    let graph = format!(
        "[0:v]{}null[main];[1:v]{}scale={w}:-2,setsar=1[s];[main][s]overlay={position}:eof_action=pass,{}[v]",
        first_filters(&source),
        first_filters(&VideoInfo { alpha: false, ..small_info.clone() }), // a see-through one lies on the main one as it is
        last_filters(output)
    );
    let mut args = [reads(&source, main), reads(&small_info, small)].concat();
    args.extend(strings!["-filter_complex", graph, "-map", "[v]"]);
    args.extend(sound_map(output));
    args.extend(encoder_args(output));
    args.extend(sound_args(&source, output, false));
    args.push(output.to_string());
    ffmpeg(&args)
}

// A program inside an installed asset (.exe on Windows), or an error that says how to install it.
fn asset_program(asset: &str, program: &str, purpose: &str) -> Result<String> {
    let path = ASSETS.join(asset).join(exe_name(program));
    if !path.exists() {
        bail!("{purpose} needs the {asset}. Run: {CLI} install {asset}");
    }
    Ok(path_string(path))
}

// Run a frame-by-frame AI program that writes pictures into `folder`, telling how far the whole video is (and about how
// long is left) on stderr every 5 seconds, and in the background job's progress. Upscaling a long clip takes minutes.
// before: how many of the `total` pictures were made already, since `started`.
fn run_with_progress(program: &str, args: &[String], folder: &str, (before, total): (usize, usize), started: Instant, what: &str) -> Result<()> {
    static TOLD: Mutex<Option<Instant>> = Mutex::new(None);
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(std::sync::atomic::Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(100));
                let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
                if told.unwrap_or(started).elapsed().as_secs_f64() < 5.0 {
                    continue;
                }
                *told = Some(Instant::now());
                let made = (before + fs::read_dir(folder).map(|d| d.count()).unwrap_or(0)).min(total);
                let left = if made > 0 { format!(", about {} s left", js_round(started.elapsed().as_secs_f64() * (total - made) as f64 / made as f64)) } else { String::new() };
                let text = format!("{what}: {made} of {total} frames{left}");
                // In a background job job_progress writes the line (once); otherwise it goes to stderr here.
                if std::env::var_os("JOEDIT_JOB").is_some() { job_progress(&text) } else { eprintln!("{text}") }
            }
        });
        let result = run(program, args);
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        result.map(|_| ())
    })
}

// The steady frame rate a video's frames are taken at (and put back at) for frame-by-frame AI work: its own
// exact rate, or for phone footage whose rate changes, the standard rate nearest its average (about as many frames
// to work on as it has, and a rate every player knows; the length stays the clip's).
fn steady_rate(source: &VideoInfo) -> String {
    if source.fps <= 0.0 {
        "30".to_string()
    } else if source.vfr {
        standard_rate(source.avg_fps)
    } else {
        source.rate.clone()
    }
}

// One part of a video for a frame-by-frame AI program: it reads this many frames and writes this many pictures. The part
// after it begins `moves` frames and `keeps` pictures further on: what is past that only shows the program what comes next.
struct AiPart {
    reads: usize,
    moves: usize,
    writes: usize,
    keeps: usize,
}

// Run a frame-by-frame AI program (`what` it does, for messages) over a video, with its sound. These programs work on
// folders of PNGs, which are big (one 8K picture is 50 MB), so the video goes through in parts, and a part is made while
// the one before it is encoded and deleted. rates: of the frames it reads and of the pictures it writes. part: the part
// that begins at a frame. args: the program's arguments for a folder to read, one to write and how many pictures to make.
// own: the video's own frame to show in the place of a picture, if any. filter: for the pictures (may be empty).
#[allow(clippy::too_many_arguments)]
fn frames_by_ai(
    [input, output]: [&str; 2],
    source: &VideoInfo,
    [program, what]: [&str; 2],
    rates: [&str; 2],
    part: impl Fn(usize) -> AiPart,
    args: impl Fn(&str, &str, usize) -> Vec<String>,
    own: impl Fn(usize) -> Option<usize>,
    filter: &str,
) -> Result<()> {
    let [rate, new_rate] = rates.map(fraction);
    let held = held_whole(input)?;
    let total = js_round(held.picture * new_rate).max(1.0) as usize;
    let started = Instant::now();
    let mut encode = strings!["-f", "image2pipe", "-c:v", "png", "-framerate", rates[1], "-i", "-", "-i", input, "-map", "0:v"];
    encode.extend(if source.has_audio && takes_audio(output) { strings!["-map", "1:a:0"] } else { strings!["-an"] });
    encode.extend(strings!["-vf", format!("{filter}{}", last_filters(output))]);
    encode.extend(encoder_args(output));
    encode.extend(sound_args(source, output, false));
    encode.push(output.to_string());
    with_temp_dir(|folder| {
        let timed = with_times(input, &held, folder)?;
        encode_from_pipe(&encode, None, |mut into| std::thread::scope(|scope| {
            let (send, receive) = std::sync::mpsc::sync_channel::<(Vec<String>, [String; 2])>(0);
            let sender = scope.spawn(move || -> Result<()> {
                for (pictures, folders) in receive {
                    for picture in &pictures {
                        let picture = fs::read(picture).with_context(|| format!("The picture {picture} cannot be read"))?;
                        into.write_all(&picture)?;
                    }
                    folders.iter().for_each(|folder| remove_folder(Path::new(folder)));
                }
                Ok(())
            });
            let (mut frame, mut picture) = (0, 0); // where this part begins
            loop {
                let mut part = part(frame);
                let folders = ["in", "out"].map(|name| file_in(folder, &format!("{name}-{frame}")));
                for folder in &folders {
                    fs::create_dir(folder)?;
                }
                let [small, big] = &folders;
                let from = VideoInfo { steady: info(&timed)?.steady, vfr: false, hdr: source.hdr && held.timed, ..source.clone() }; // (the copy is SDR)
                let first = first_filters(&VideoInfo { steady: None, ..from.clone() });
                let filters = format!("{}{},{first}trim=end_frame={}", one_size(&from), fps_on_screen(rate), part.reads);
                let mut read = if frame > 0 { strings!["-noaccurate_seek", "-ss", frame as f64 / rate] } else { vec![] };
                read.extend(reads(&from, &timed));
                read.extend(strings!["-map", "0:v:0", "-vf", filters, file_in(Path::new(small), "%08d.png")]);
                ffmpeg(&read)?;
                let found = fs::read_dir(small)?.count();
                let last = found < part.reads;
                if last {
                    // The video ends here: all that is left. (Its last frame may be on screen for less than the others.)
                    let missing = held.picture * rate - (frame + found) as f64;
                    if missing > (rate * 0.1).max(1.5) {
                        bail!("Only {} of the {} seconds of \"{input}\" can be read.", round((frame + found) as f64 / rate), round(held.picture));
                    }
                    let end = (js_round((frame + found) as f64 * new_rate / rate) as usize).min(total);
                    part = AiPart { reads: found, moves: found, writes: end.max(picture) - picture, keeps: end.max(picture) - picture };
                }
                if part.keeps > 0 {
                    // (The interpolator needs two frames: the only one that is left stays as it is.)
                    let alone = found == 1 && new_rate != rate;
                    if !alone {
                        run_with_progress(program, &args(small, big, part.writes), big, (picture, total), started, what)?;
                        if fs::read_dir(big)?.count() != part.writes {
                            bail!("The {what} did not make every frame (is the GPU driver up to date? Vulkan is needed on Windows and Linux).");
                        }
                    }
                    let pictures = (0..part.keeps).map(|n| match own(picture + n).filter(|own| (frame..frame + found).contains(own)).or(alone.then_some(frame)) {
                        Some(own) => file_in(Path::new(small), &format!("{:08}.png", own - frame + 1)),
                        None => file_in(Path::new(big), &format!("{:08}.png", n + 1)),
                    });
                    if send.send((pictures.collect(), folders)).is_err() {
                        break; // the encoder stopped, or a picture cannot be read
                    }
                }
                (frame, picture) = (frame + part.moves, picture + part.keeps);
                if last {
                    break;
                }
            }
            drop(send);
            sender.join().map_err(|_| anyhow!("The pictures could not be sent to ffmpeg."))??;
            Ok(picture as u64)
        }))
    })
}

/// Options for `upscale`: scale (2-4) or the final width; style "photo" | "art" | "fast".
#[derive(Debug, Clone, Default)]
pub struct UpscaleOptions {
    pub scale: Option<f64>,
    pub width: Option<f64>,
    pub style: Option<String>,
}

/// Make a video bigger with AI-restored detail, frame by frame (upscaler asset, Real-ESRGAN on the GPU).
/// Give scale (2-4) or the final width. style: "photo" (real footage, best), "art" (drawn, anime, graphics) or
/// "fast" (a small model trained on animation: about 10x quicker, and it draws outlines on real footage). Answers { width, height, style, seconds }.
pub fn upscale(input: &str, output: &str, options: &UpscaleOptions) -> Result<Answer> {
    let source = require_picture(input)?;
    let program = asset_program("upscaler", "realesrgan-ncnn-vulkan", "Upscaling")?;
    let VideoInfo { width, height, .. } = source;
    let target_width = even(options.width.unwrap_or(f64::from(width) * options.scale.unwrap_or(2.0)));
    let target_height = even(f64::from(height) * f64::from(target_width) / f64::from(width));
    if target_width <= width {
        bail!("The video is already {width}x{height}; ask for a bigger --width or a --scale of 2-4.");
    }
    if target_width > width * 4 {
        bail!("At most 4 times bigger ({} wide) in one go.", width * 4);
    }
    let style = options.style.as_deref().unwrap_or("photo");
    let models = [("photo", "realesrgan-x4plus"), ("art", "realesrgan-x4plus-anime"), ("fast", "realesr-animevideov3")];
    let Some((_, model)) = models.iter().find(|(name, _)| *name == style) else {
        bail!("--style must be one of: {}", models.map(|(name, _)| name).join(", "));
    };
    // The photo and art models only make 4x; the fast one makes 2, 3 or 4x. The result is resized to the exact size.
    let factor = if style == "fast" { (f64::from(target_width) / f64::from(width)).ceil().clamp(2.0, 4.0) } else { 4.0 };
    let started = Instant::now();
    let rate = steady_rate(&source);
    let models_folder = path_string(ASSETS.join("upscaler").join("models"));
    // About 2 GB of unpacked pictures at a time.
    let together = (2e9 / (f64::from(width) * f64::from(height) * factor * factor * 3.0)).clamp(8.0, 240.0) as usize;
    let part = |_| AiPart { reads: together, moves: together, writes: together, keeps: together };
    let args = |small: &str, big: &str, _: usize| strings!["-i", small, "-o", big, "-n", model, "-s", factor, "-f", "png", "-m", models_folder];
    let filter = format!("scale={target_width}:{target_height}:flags=lanczos,");
    frames_by_ai([input, output], &source, [&program, "upscaling"], [&rate, &rate], part, args, |_| None, &filter)?;
    answer(json!({ "width": target_width, "height": target_height, "style": style, "seconds": round(started.elapsed().as_secs_f64()) }))
}

/// Smooth slow motion or higher frame rates by inventing in-between frames. With the interpolator asset (RIFE, AI)
/// the new frames follow real motion; without it, ffmpeg's motion interpolation is used (quicker, can smear).
/// method: auto | ai | motion. Answers { method, fps }.
pub fn interpolate(input: &str, output: &str, fps: f64, method: &str) -> Result<Answer> {
    interpolate_to(input, output, fps, method, true)
}

fn interpolate_to(input: &str, output: &str, fps: f64, method: &str, with_sound: bool) -> Result<Answer> {
    let mut source = require_picture(input)?;
    source.has_audio &= with_sound;
    if !["auto", "ai", "motion"].contains(&method) {
        bail!("--method must be auto, ai or motion.");
    }
    if !(1.0..=240.0).contains(&fps) {
        bail!("--fps is 1 to 240.");
    }
    let ai = method == "ai" || (method == "auto" && is_asset_installed("interpolator"));
    if !ai {
        // The filter never shows the last frames of a clip (it waits for the ones after them): 4 copies of the last frame
        // follow, and the result is cut to the clip's own length.
        let length = if source.picture_duration > 0.0 { source.picture_duration } else { source.duration };
        let frames = js_round(length * fps).max(1.0);
        let filter = format!("tpad=stop_mode=clone:stop=4,minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1");
        edit_in_parts(&source, [input, output], &filter, &format!(",trim=end_frame={frames}"), &fps.to_string(), frames, 6.0 / source.fps.max(1.0))?;
        return answer(json!({ "method": "motion", "fps": fps }));
    }
    let program = asset_program("interpolator", "rife-ncnn-vulkan", "AI interpolation")?;
    let rate = steady_rate(&source);
    if fps <= fraction(&rate) + 0.01 {
        bail!("The video is already {} fps; ask for more with --fps.", source.fps);
    }
    // rife-v4.6 can put in any number of frames between two (not just doubling). It spreads the pictures of a folder evenly
    // from its first frame on, so a part begins where a picture falls on a frame (as good as: 1/50 of a frame off).
    let step = fraction(&rate) / fps; // frames from one picture to the next
    let meets = |from: usize| (from..from + 200).min_by_key(|frame| {
        let picture = *frame as f64 / step;
        ((picture - picture.round()).abs() * step * 50.0) as usize
    });
    let part = |frame: usize| {
        let next = meets(frame + 60).unwrap_or(frame + 60);
        let after = meets(next + 1).unwrap_or(next + 1);
        let pictures = |frames: usize| js_round(frames as f64 / step) as usize;
        AiPart { reads: after - frame, moves: next - frame, writes: pictures(after) - pictures(frame), keeps: pictures(next) - pictures(frame) }
    };
    let model = path_string(ASSETS.join("interpolator").join("rife-v4.6"));
    // Threads that read, work and write: PNGs keep the graphics chip waiting (twice as fast as its own 1:2:2 in 1080p). In 4K
    // every one of them holds much more memory.
    let many = source.width * source.height <= 1920 * 1088 && std::thread::available_parallelism().is_ok_and(|cores| cores.get() >= 8);
    let threads = if many { "4:3:10" } else { "2:2:4" };
    let args = |small: &str, big: &str, writes: usize| strings!["-i", small, "-o", big, "-m", model, "-n", writes, "-f", "%08d.png", "-j", threads];
    // Nothing is made up between two shots: the last frame before the cut stays until the next shot begins.
    let cuts: Vec<bool> = camera_moves(input, &source, fraction(&rate), None)?.iter().map(Option::is_none).collect();
    let own = |picture: usize| {
        let before = (picture as f64 * step + 0.02) as usize;
        cuts.get(before + 1).is_some_and(|cut| *cut).then_some(before)
    };
    frames_by_ai([input, output], &source, [&program, "interpolating"], [&rate, &fps.to_string()], part, args, own, "")?;
    answer(json!({ "method": "ai", "fps": fps }))
}

/// Change format based on the output file extension (e.g. .mov -> .mp4). Videos come out playable everywhere
/// (see "How every video command writes"); a picture stream that already fits the new container is copied.
pub fn convert(input: &str, output: &str) -> Result<()> {
    let source = info(&require_file(input)?)?;
    if source.width == 0 || has_extension(output, &["mp3", "wav", "m4a", "aac", "flac", "ogg", "opus"]) {
        return ffmpeg(&["-i", input, "-map", "0:a:0", "-vn", output]);
    }
    let mut args = reads(&source, input);
    args.extend(strings!["-map", "0:v:0"]);
    args.extend(sound_map(output));
    args.extend(copy_or_encode(&source, output));
    args.extend(sound_args(&source, output, false));
    args.push(output.to_string());
    ffmpeg(&args)
}

/// Read the effect flags (used by video effects and picture effects).
pub fn effect_flags(a: &Args) -> Result<Effects> {
    Ok(Effects {
        grain: a.number("grain")?,
        vignette: a.number("vignette")?,
        letterbox: a.number("letterbox")?,
        glow: a.number("glow")?,
        chromatic: a.number("chromatic")?,
        sharpen: a.number("sharpen")?,
    })
}

// ---------- Commands ----------

// ---------- Smaller files ----------

/// Make videos smaller now, instead of later in the background (see "Smaller files later" in shared.rs). joEdit's own are
/// replaced: this one, or all in this folder and those in it. With an output any video will do, and stays as it is.
fn compress_now(given: &str, output: &str, codec: &str) -> Result<Answer> {
    if !["h264", "hevc", "av1"].contains(&codec) {
        bail!("--codec is h264, hevc or av1 (not \"{codec}\").");
    }
    let megabytes = |bytes: u64| format!("{} MB", round_to(bytes as f64 / 1024.0 / 1024.0, 1));
    if !output.is_empty() {
        let input = require_file(given)?;
        if !has_extension(output, &["mp4", "m4v", "mov", "mkv"]) {
            bail!("--output is an .mp4, .mov or .mkv.");
        }
        if same_place(Path::new(&input), Path::new(output)) {
            bail!("--output is the video itself. Give it another name.");
        }
        let folder = std::path::absolute(output)?.parent().map(Path::to_path_buf).unwrap_or_default();
        fs::create_dir_all(&folder).with_context(|| format!("Could not make the folder {}", path_string(&folder)))?;
        replace_together(output, |output| compress(&input, output, codec, false), &[])?;
        let size = |file: &str| fs::metadata(file).map(|facts| facts.len());
        return answer(json!({ "output": output, "before": megabytes(size(&input)?), "after": megabytes(size(output)?) }));
    }
    let folder = Path::new(given).is_dir();
    if !folder && !is_hardware_made(&require_file(given)?) {
        bail!("\"{given}\" is not a video that joEdit can make smaller without asking: it was not made with the video hardware, or is compressed already. Give --output <smaller.mp4> to write a smaller copy.");
    }
    let mut files = Vec::new();
    if folder { big_videos(Path::new(given), &mut files) } else { files.push(given.to_string()) }
    let (mut list, mut saved) = (Vec::new(), 0);
    for file in &files {
        list.push(match make_smaller(file, codec, false) {
            Ok(Smaller::Done { was, size }) => {
                saved += was - size;
                json!({ "file": file, "before": megabytes(was), "after": megabytes(size) })
            }
            Ok(Smaller::Kept(why)) => json!({ "file": file, "kept": why }),
            Ok(Smaller::Changed) => json!({ "file": file, "kept": "it was changed meanwhile" }),
            // One bad file does not stop the others.
            Err(error) if folder => json!({ "file": file, "kept": format!("{error:#}") }),
            Err(error) => return Err(error),
        });
    }
    answer(json!({ "files": list, "saved": megabytes(saved) }))
}

// The videos in a folder, and in those in it, that can be made smaller. Not in hidden ones: caches.
fn big_videos(folder: &Path, found: &mut Vec<String>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(folder).into_iter().flatten().flatten().map(|entry| entry.path()).collect();
    entries.sort();
    for path in entries.into_iter().filter(|path| !path.file_name().is_some_and(|name| name.to_string_lossy().starts_with('.'))) {
        if path.is_dir() && !path.is_symlink() {
            big_videos(&path, found);
        } else if is_hardware_made(&path_string(&path)) {
            found.push(path_string(&path));
        }
    }
}

pub fn commands() -> Commands {
    Commands::from([
        ("info", Command::new("info <input>", |a| answer(info(&require_file(a.arg(0))?)?))),
        (
            "trim",
            Command::new("trim <input> <output> --start SECONDS --end SECONDS", |a| {
                let (input, output) = in_out(a)?;
                trim(&input, &output, number_flag(a, "start")?, number_flag(a, "end")?)?;
                answer(())
            }),
        ),
        (
            "resize",
            Command::new("resize <input> <output> [--width N] [--height N]", |a| {
                let (input, output) = in_out(a)?;
                resize(&input, &output, optional_number_flag(a, "width", 0.0)?, optional_number_flag(a, "height", 0.0)?)?;
                answer(())
            }),
        ),
        (
            "crop",
            Command::new("crop <input> <output> --x N --y N --width N --height N", |a| {
                let (input, output) = in_out(a)?;
                crop(&input, &output, number_flag(a, "x")?, number_flag(a, "y")?, number_flag(a, "width")?, number_flag(a, "height")?)?;
                answer(())
            }),
        ),
        (
            "rotate",
            Command::new("rotate <input> <output> --degrees 90|180|270", |a| {
                let (input, output) = in_out(a)?;
                rotate(&input, &output, number_flag(a, "degrees")?)?;
                answer(())
            }),
        ),
        (
            "flip",
            Command::new("flip <input> <output> --direction horizontal|vertical", |a| {
                let (input, output) = in_out(a)?;
                flip(&input, &output, &string_flag(a, "direction")?)?;
                answer(())
            }),
        ),
        (
            "speed",
            Command::new("speed <input> <output> --factor 0.1..100 [--smooth]  (below 1 is slow motion; --smooth makes new pictures between its frames)", |a| {
                let (input, output) = in_out(a)?;
                let change = if a.is_true("smooth") { slow_motion } else { speed };
                change(&input, &output, number_flag(a, "factor")?)?;
                answer(())
            }),
        ),
        (
            "mute",
            Command::new("mute <input> <output>", |a| {
                let (input, output) = in_out(a)?;
                mute(&input, &output)?;
                answer(())
            }),
        ),
        (
            "extract-audio",
            Command::new("extract-audio <input> <output.mp3|.wav|.m4a>", |a| {
                let (input, output) = in_out(a)?;
                extract_audio(&input, &output)?;
                answer(())
            }),
        ),
        (
            "add-audio",
            Command::new("add-audio <input> <output> --audio FILE", |a| {
                let (input, output) = in_out(a)?;
                add_audio(&input, &string_flag(a, "audio")?, &output)?;
                answer(())
            }),
        ),
        (
            "concat",
            Command::new("concat <input1> <input2> [more inputs...] <output>", |a| {
                let files = &a.positional;
                if files.len() < 3 {
                    bail!("Give at least 2 inputs and 1 output.");
                }
                concat(&files[..files.len() - 1], &files[files.len() - 1])?;
                answer(())
            }),
        ),
        (
            "fade",
            Command::new("fade <input> <output> [--in SECONDS] [--out SECONDS] [--color black|white]  (picture and sound)", |a| {
                let (input, output) = in_out(a)?;
                fade(&input, &output, optional_number_flag(a, "in", 0.0)?, optional_number_flag(a, "out", 0.0)?, a.flag("color").unwrap_or("black"))?;
                answer(())
            }),
        ),
        (
            "reverse",
            Command::new("reverse <input> <output>  (plays backwards, picture and sound)", |a| {
                let (input, output) = in_out(a)?;
                reverse(&input, &output)?;
                answer(())
            }),
        ),
        (
            "stabilize",
            Command::new("stabilize <input> <output> [--strength 0..1] [--zoom 0.05]  (calms shaky handheld video; zoom hides the moving edges: by itself as much as each shot needs, 0 keeps the whole picture)", |a| {
                let (input, output) = in_out(a)?;
                answer(stabilize(&input, &output, optional_number_flag(a, "strength", 0.5)?, a.number("zoom")?)?)
            }),
        ),
        (
            "overlay",
            Command::new(
                "overlay <input> <picture|video> <output> [--x 0..1] [--y 0..1] [--width 0..1] [--at S] [--duration S] [--opacity 0..1] [--fade S]  (logo, watermark, sticker; x/y = its centre)",
                |a| {
                    if a.positional.len() < 3 {
                        bail!("Give the video, the picture or video to put on top, and the output.");
                    }
                    let options = OverlayOptions {
                        x: a.number("x")?,
                        y: a.number("y")?,
                        width: a.number("width")?,
                        at: a.number("at")?,
                        duration: a.number("duration")?,
                        opacity: a.number("opacity")?,
                        fade: a.number("fade")?,
                    };
                    overlay(a.arg(0), a.arg(1), a.arg(2), &options)?;
                    answer(())
                },
            ),
        ),
        (
            "frame",
            Command::new("frame <input> <output.png|.jpg> --time SECONDS", |a| {
                let (input, output) = in_out(a)?;
                frame(&input, &output, number_flag(a, "time")?)?;
                answer(())
            }),
        ),
        (
            "gif",
            Command::new("gif <input> <output.gif> [--fps N] [--width N]", |a| {
                let (input, output) = in_out(a)?;
                gif(&input, &output, optional_number_flag(a, "fps", 10.0)?, optional_number_flag(a, "width", 480.0)?)?;
                answer(())
            }),
        ),
        (
            "text",
            Command::new(format!("text <input> <output> --text \"words\" [--x N] [--y N] [--at S] [--duration S] [--fade S] {TEXT_FLAGS}"), |a| {
                let (input, output) = in_out(a)?;
                let timing = TextTiming { at: a.number("at")?, duration: a.number("duration")?, fade: a.number("fade")? };
                let (x, y) = (optional_number_flag(a, "x", 10.0)?, optional_number_flag(a, "y", 10.0)?);
                text_timed(&input, &output, &string_flag(a, "text")?, x, y, &text_style(a, 32.0)?, &timing)?;
                answer(())
            }),
        ),
        (
            "grade",
            Command::new("grade <input> <output> --look cinematic|teal-orange|noir|vintage|warm|cool|bleach|vivid|film-print|film-night|film-portrait|film-slide|film-silver|film-faded|look.cube [--strength 0..1]", |a| {
                let (input, output) = in_out(a)?;
                grade(&input, &output, &string_flag(a, "look")?, optional_number_flag(a, "strength", 1.0)?)?;
                answer(())
            }),
        ),
        (
            "effects",
            Command::new("effects <input> <output> [--grain 0..1] [--vignette 0..1] [--letterbox 2.39] [--glow 0..1] [--chromatic PX] [--sharpen 0..1]", |a| {
                let (input, output) = in_out(a)?;
                effects(&input, &output, &effect_flags(a)?)?;
                answer(())
            }),
        ),
        (
            "captions",
            Command::new(
                "captions <input> <output> [--transcript words.json] [--style karaoke|pop|bold|minimal] [--position bottom|center|top] [--animation none|fade|pop] [--font \"Bebas Neue\"] [--size N] [--color white] [--highlight \"#FFD166\"] [--box \"rgba(0,0,0,0.6)\"|none] [--uppercase] [--max-chars N] [--max-lines 2] [--margin 0.12] [--speakers] [--brand brand.json] [--model auto]  (--speakers: a color per speaker; use a transcript from listen speakers)",
                |a| {
                    let (input, output) = in_out(a)?;
                    let layout = graphics::CaptionLayout {
                        font: a.flag_string("font"),
                        size: a.number("size")?,
                        color: a.flag_string("color"),
                        highlight: a.flag_string("highlight"),
                        background: a.flag_string("box"),
                        uppercase: a.flag("uppercase").map(|v| v != "false"),
                        max_chars: a.number("max-chars")?.map(|n| n.max(1.0) as usize),
                        max_lines: a.number("max-lines")?.map(|n| n.max(1.0) as usize),
                        margin: a.number("margin")?,
                        animation: a.flag_string("animation"),
                    };
                    let options = CaptionsOptions {
                        transcript: a.flag_string("transcript"),
                        style: a.flag("style").map(graphics::CaptionStyle::parse).transpose()?,
                        position: a.flag_string("position"),
                        model: a.flag_string("model"),
                        brand: a.flag_string("brand"),
                        speakers: a.is_true("speakers"),
                        layout,
                    };
                    answer(captions(&input, &output, &options)?)
                },
            ),
        ),
        (
            "remove-fillers",
            Command::new(
                format!(
                    "remove-fillers <input> <output> [--transcript words.json] [--transcript-out cut.json] [--words {},...] [--repeats true|false] [--model auto] [--language en]  (cuts um, uh and stutters; --transcript-out saves the transcript for the cut file)",
                    FILLERS[..3].join(",")
                ),
                |a| {
                    let (input, output) = in_out(a)?;
                    let options = FillerOptions {
                        transcript: a.flag_string("transcript"),
                        words: a.flag("words").map(|w| w.split(',').map(|w| w.trim().to_string()).collect()),
                        repeats: a.flag("repeats") != Some("false"),
                        model: a.flag_string("model"),
                        language: a.flag_string("language"),
                        transcript_out: a.flag_string("transcript-out"),
                    };
                    remove_fillers(&input, &output, &options)
                },
            ),
        ),
        (
            "blur-faces",
            Command::new("blur-faces <input> <output> [--every 0.2] [--strength 1] [--pad 0.3] [--min 0.6]  (needs: install faces)", |a| {
                let (input, output) = in_out(a)?;
                let options = BlurFacesOptions {
                    every: Some(look::seconds_between(optional_number_flag(a, "every", 0.2)?)?),
                    strength: Some(optional_number_flag(a, "strength", 1.0)?),
                    pad: Some(optional_number_flag(a, "pad", 0.3)?),
                    min: a.number("min")?,
                };
                blur_faces(&input, &output, &options)
            }),
        ),
        (
            "remove-silence",
            Command::new(
                "remove-silence <input> <output> [--min 0.6] [--db -35] [--pad 0.1] [--transcript words.json] [--transcript-out cut.json] [--model auto]  (automatic jump cuts; --transcript-out saves the transcript for the cut file)",
                |a| {
                    let (input, output) = in_out(a)?;
                    let words = TranscriptOut { transcript: a.flag_string("transcript"), output: a.flag_string("transcript-out"), model: a.flag_string("model") };
                    let (min, db, pad) = (optional_number_flag(a, "min", 0.6)?, optional_number_flag(a, "db", -35.0)?, optional_number_flag(a, "pad", 0.1)?);
                    remove_silence_with(&input, &output, min, db, pad, &words)
                },
            ),
        ),
        (
            "reframe",
            Command::new(
                "reframe <input> <output> --aspect 9:16|1:1|4:5|16:9 [--x 0..1] [--y 0..1]  (0.5 = centre)  |  --follow [--smooth 2] [--every 0.5]  (follows the subject; needs: install objects)  [--width 1080]  (output width)",
                |a| {
                    let (input, output) = in_out(a)?;
                    let width = a.number("width")?;
                    if a.is_true("follow") {
                        let (every, smooth) = (look::seconds_between(optional_number_flag(a, "every", 0.5)?)?, optional_number_flag(a, "smooth", 2.0)?);
                        return reframe_follow_to(&input, &output, &string_flag(a, "aspect")?, every, smooth, width);
                    }
                    reframe_to(&input, &output, &string_flag(a, "aspect")?, optional_number_flag(a, "x", 0.5)?, optional_number_flag(a, "y", 0.5)?, width)?;
                    answer(())
                },
            ),
        ),
        (
            "generate",
            Command::new(
                r#"generate <output.mp4> --prompt "what happens, camera move, style" [--image first.png] [--end-image last.png] [--seconds 5] [--width 1280] [--height 720] [--seed N] [--model auto|wan-14b|wan-5b] [--draft] [--sound] [--upscale sharp|photo|art|fast|none] [--memory auto|full|gpu|offload|small]  (with --image and wan-14b the clip stays true to the picture: make a still first, then bring it to life; --end-image needs wan-14b; --draft: small and quick, to judge the motion; --sound: from the words after "Sound:" in the prompt; --memory: NVIDIA only; needs: install videogen [--extra 14b], a Mac with Apple Silicon or an NVIDIA GPU with 8 GB+)"#,
                |a| {
                    if a.arg(0).is_empty() {
                        bail!("Missing output path.");
                    }
                    let options = GenerateVideo {
                        prompt: a.flag("prompt").unwrap_or("").to_string(),
                        image: a.flag_string("image"),
                        end_image: a.flag_string("end-image"),
                        seconds: a.number("seconds")?,
                        width: a.number("width")?,
                        height: a.number("height")?,
                        seed: a.number("seed")?,
                        model: a.flag_string("model"),
                        sound: a.is_true("sound"),
                        draft: a.is_true("draft"),
                        upscale: a.flag_string("upscale"),
                        memory: a.flag_string("memory"),
                    };
                    generate(a.arg(0), &options)
                },
            ),
        ),
        (
            "talk",
            Command::new(r#"talk <photo> <voice.wav> <output.mp4> --consent "who is pictured, and that they agreed" [--emotion neutral|happy|sad|angry|surprise|fear|disgust|contempt] [--motion 1] [--seed N]  (only the face and head move; best: a face towards the camera with its mouth closed or nearly; needs: install talk)"#, |a| {
                if a.positional.len() < 3 {
                    bail!("Give the photo, the voice recording and the output.");
                }
                let options = TalkOptions { emotion: a.flag_string("emotion"), motion: a.number("motion")?, seed: a.number("seed")? };
                talk(a.arg(0), a.arg(1), a.arg(2), a.flag("consent").unwrap_or(""), &options)
            }),
        ),
        (
            "pip",
            Command::new("pip <main> <small> <output> [--corner bottom-right] [--size 0.3]", |a| {
                if a.positional.len() < 3 {
                    bail!("Give the main video, the small video and the output.");
                }
                pip(&require_file(a.arg(0))?, a.arg(1), a.arg(2), a.flag("corner").unwrap_or("bottom-right"), optional_number_flag(a, "size", 0.3)?, 0.03)?;
                answer(())
            }),
        ),
        (
            "interpolate",
            Command::new("interpolate <input> <output> [--fps 60] [--method auto|ai|motion]  (smooth motion by inventing in-between frames; ai = install interpolator)", |a| {
                let (input, output) = in_out(a)?;
                interpolate(&input, &output, optional_number_flag(a, "fps", 60.0)?, a.flag("method").unwrap_or("auto"))
            }),
        ),
        (
            "upscale",
            Command::new("upscale <input> <output> [--scale 2|3|4] [--width 1920] [--style photo|art|fast]  (AI detail, needs: install upscaler)", |a| {
                let (input, output) = in_out(a)?;
                upscale(&input, &output, &UpscaleOptions { scale: a.number("scale")?, width: a.number("width")?, style: a.flag_string("style") })
            }),
        ),
        (
            "convert",
            Command::new("convert <input> <output>", |a| {
                let (input, output) = in_out(a)?;
                convert(&input, &output)?;
                answer(())
            }),
        ),
        (
            "compress",
            Command::new("compress <file or folder> [--output smaller.mp4] [--codec h264|hevc|av1]  → joEdit's own videos, smaller, now (it does so by itself 10 minutes after they were made); any other video needs --output", |a| {
                compress_now(a.arg(0), a.flag("output").unwrap_or(""), a.flag("codec").unwrap_or("h264"))
            }),
        ),
    ])
}
