//! Listen: lets the agent hear results. `hear` describes one sound in one answer (words, loudness, silences, beats,
//! and speech, music, silence or noise stretch by stretch). Waveform and spectrum pictures, loudness, silences, beats, tonal balance,
//! energy, transcripts (Parakeet and Whisper via ONNX Runtime, also straight to .srt/.vtt), subtitles, sound search (CLAP)
//! and who speaks when (pyannote and WeSpeaker).
//! Works on audio files and on the sound of video files.
//! CLI:     joedit listen <command> ...

use crate::areas::sound;
use crate::core::shared::*;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, ValueType};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashSet;
use std::io::Read;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

// ---------- Pictures of sound ----------

/// The sound track of a file that ffmpeg takes by itself, as every measurement here does: the one the file plays by
/// default, else the one with the most channels (the first of equals).
pub fn heard_track(input: &str) -> Result<Option<Stream>> {
    let data = probe(input)?;
    let tracks = data.streams.iter().filter(|stream| stream.codec_type == "audio").rev();
    Ok(tracks.max_by_key(|stream| (stream.disposition.default, stream.channels)).cloned())
}

fn track_number(input: &str) -> Result<u32> {
    Ok(heard_track(input)?.map_or(0, |track| track.index))
}

/// Waveform picture with a time ruler underneath. Loud parts are tall, silence is flat.
pub fn wave(input: &str, output: &str, width: u32, height: u32) -> Result<()> {
    sound::info(input)?; // a clear message when there is no sound
    let duration = length_of(input)?;
    with_temp_dir(|folder| {
        let plain = file_in(folder, "wave.png");
        // From the start of the file to its end. (The picture needs more samples than columns: a very short sound gets them.)
        let finer = if duration > 0.0 && duration < 1.0 { format!("aresample={},", (f64::from(width) * 4.0 / duration).ceil()) } else { String::new() };
        let filter = format!("[0:{}]{FROM_THE_START},{finer}apad=whole_dur={duration},aformat=channel_layouts=mono,showwavespic=s={width}x{height}:colors=0x4FC3F7", track_number(input)?);
        ffmpeg(&strings!["-i", input, "-filter_complex", filter, "-frames:v", "1", plain])?;
        // The wave on a dark background, with time labels at the start, 1/4, 1/2, 3/4 and end.
        let mut surface = new_surface(width, height + 24)?;
        let canvas = surface.canvas();
        let mut background = skia_safe::Paint::default();
        background.set_color(parse_color("#202020")?);
        canvas.draw_rect(skia_safe::Rect::from_wh(width as f32, (height + 24) as f32), &background);
        canvas.draw_image(load_image(&plain)?, (0, 0), None);
        for part in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let (align, nudge) = if part == 0.0 {
                ("left", 4.0)
            } else if part == 1.0 {
                ("right", -4.0)
            } else {
                ("center", 0.0)
            };
            let style = TextStyle { size: Some(14.0), weight: Some(Weight::Number(500.0)), align: Some(align.into()), ..Default::default() };
            draw_text(canvas, &format_time(part * duration), part * f64::from(width) + nudge, f64::from(height) + 4.0, &style)?;
        }
        save_canvas(&mut surface, output, 0)
    })
}

/// Spectrogram picture: time left to right, pitch bottom to top, brightness = loudness.
/// Good for seeing hum, hiss, music vs speech, and where sounds start.
/// The pitch axis is logarithmic (like hearing: each octave the same height), so speech and music fill the picture
/// instead of the bottom few rows.
pub fn spectrum(input: &str, output: &str) -> Result<()> {
    sound::info(input)?; // fails early with a clear message if there is no sound
    let filter = format!("[0:{}]{FROM_THE_START},showspectrumpic=s=1200x400:legend=1:fscale=log:mode=combined:color=intensity", track_number(input)?);
    ffmpeg(&strings!["-i", input, "-lavfi", filter, "-frames:v", "1", output])
}

// ---------- Numbers about sound ----------

/// A problem found, with the joEdit command that fixes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Issue {
    pub problem: String,
    pub fix: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Loudness {
    pub lufs: f64,  // average loudness. Online video aims for about -14
    pub peak: f64,  // loudest moment in dB. Above -1 may distort
    pub range: f64, // how much the loudness changes (LU)
    pub verdict: String,
    pub issues: Vec<Issue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rms: Option<f64>, // for a sound too short for LUFS (under 0.4 s): its average level in dB
}

// The first number after a label in ffmpeg's ebur128 summary, e.g. "I:  -23.0 LUFS".
fn summary_number(summary: &str, pattern: &str) -> Option<String> {
    regex::Regex::new(pattern).ok()?.captures(summary).map(|c| c[1].to_string())
}

/// Measure loudness the way broadcasters and YouTube do (EBU R128).
pub fn loudness(input: &str) -> Result<Loudness> {
    sound::info(input)?; // a clear message when there is no sound
    let duration = length_of(input)?;
    // EBU R128 needs 0.4 s: a shorter sound (a click, a pop) gets its peak and average level instead.
    if duration > 0.0 && duration < 0.4 {
        let log = analyze(input, "audio", "astats=metadata=0")?;
        let number = |label: &str| regex::Regex::new(&format!(r"{label} dB: (-?[\d.]+|-inf)")).ok()?.captures_iter(&log).last().map(|c| if &c[1] == "-inf" { -100.0 } else { js_number(&c[1]) });
        let (peak, rms) = (number("Peak level").unwrap_or(-100.0), number("RMS level").unwrap_or(-100.0));
        let verdict = if peak <= -90.0 { "the sound is silent" } else { "too short to measure loudness (EBU R128 needs 0.4 s): see peak and rms" };
        return Ok(Loudness { lufs: -70.0, peak: round_to(peak, 1), range: 0.0, verdict: verdict.into(), issues: vec![], rms: Some(round_to(rms, 1)) });
    }
    let log = analyze(input, "audio", "ebur128=peak=true")?;
    let summary = &log[log.rfind("Summary:").unwrap_or(0)..];
    let lufs = summary_number(summary, r"I:\s+(-?[\d.]+) LUFS").map(|t| js_number(&t)).unwrap_or(-70.0);
    let range = summary_number(summary, r"LRA:\s+([\d.]+) LU").map(|t| js_number(&t)).unwrap_or(0.0);
    let peak_text = summary_number(summary, r"Peak:\s+(-?[\d.]+|-inf) dBFS").unwrap_or_else(|| "-inf".into());
    let peak = if peak_text == "-inf" { -100.0 } else { js_number(&peak_text) };

    let mut issues = Vec::new();
    let file = serde_json::to_string(input)?;
    let normalize = format!("{CLI} sound normalize {file} fixed-sound.wav");
    let issue = |problem: String, fix: String| Issue { problem, fix };
    if lufs <= -60.0 {
        issues.push(issue("the sound is silent".into(), format!("add sound: {CLI} video add-audio, or remove it: {CLI} video mute")));
    } else {
        if lufs < -20.0 {
            issues.push(issue(format!("too quiet ({lufs} LUFS, online video aims for -14)"), normalize.clone()));
        }
        if lufs > -9.0 {
            issues.push(issue(format!("too loud ({lufs} LUFS, online video aims for -14)"), normalize.clone()));
        }
        if peak > -1.0 {
            issues.push(issue(format!("peaks at {peak} dB may distort (clip)"), normalize));
        }
    }
    let verdict = if issues.is_empty() { "good".to_string() } else { issues.iter().map(|i| i.problem.as_str()).collect::<Vec<_>>().join("; ") };
    Ok(Loudness { lufs, peak, range, verdict, issues, rms: None })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Silence {
    pub start: f64,
    pub end: f64,
    pub duration: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Silences {
    pub silences: Vec<Silence>,
    pub count: usize,
    pub total: f64,
}

/// Find quiet parts. db: how quiet counts as silence (-35 is good for speech). min: shortest gap in seconds.
pub fn silences(input: &str, db: f64, min: f64) -> Result<Silences> {
    sound::info(input)?; // a clear message when there is no sound
    let duration = length_of(input)?;
    let log = analyze(input, "audio", &format!("{FROM_THE_START},silencedetect=n={db}dB:d={min}"))?;
    let numbers = |pattern: &str| -> Vec<f64> {
        let pattern = regex::Regex::new(pattern).expect("pattern");
        pattern.captures_iter(&log).map(|c| js_number(&c[1])).collect()
    };
    let starts: Vec<f64> = numbers(r"silence_start: (-?[\d.]+)").into_iter().map(|s| s.max(0.0)).collect();
    let ends = numbers(r"silence_end: ([\d.]+)");
    // If the file ends while silent, there is no silence_end, so the end of the file is used.
    let list: Vec<Silence> = starts
        .iter()
        .enumerate()
        .map(|(n, start)| {
            let end = ends.get(n).copied().unwrap_or(duration);
            Silence { start: round(*start), end: round(end), duration: round(end - start) }
        })
        .collect();
    let total = round(list.iter().map(|s| s.duration).sum());
    Ok(Silences { count: list.len(), silences: list, total })
}

// ---------- Beats ----------

const RATE: u32 = 11025; // samples per second used for beat finding (plenty for drums and clicks)
const HOP: usize = 128; // samples between measurements (about 12 ms)
const WINDOW: usize = 256; // samples in each loudness measurement

// Decode any sound to mono numbers between -1 and 1, at RATE.
fn samples(input: &str) -> Result<Vec<f32>> {
    sound::info(input)?; // a clear message when the file has no sound
    mono_samples(input, RATE, 0.0, None)
}

// The position of the largest number (the first one if several are equal), like indexOf(Math.max(...values)).
fn index_of_max(values: &[f64]) -> usize {
    let mut best = 0;
    for (n, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = n;
        }
    }
    best
}

/// Loudness of each video frame, from 0 (silent) to 1 (loudest moment). Used for audio-reactive graphics.
pub fn levels(input: &str, fps: f64) -> Result<Vec<f64>> {
    let data = samples(input)?;
    let per_frame = f64::from(RATE) / fps;
    let frames = (data.len() as f64 / per_frame).floor() as usize;
    let mut values = Vec::with_capacity(frames);
    for f in 0..frames {
        let start = (f as f64 * per_frame).floor() as usize;
        let end = ((f + 1) as f64 * per_frame).floor() as usize;
        let sum: f64 = data[start..end].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        values.push((sum / (end - start) as f64).sqrt()); // RMS = average strength
    }
    let loudest = values.iter().copied().fold(1e-9, f64::max);
    Ok(values.iter().map(|v| round_to(v / loudest, 3)).collect())
}

// How much the sound suddenly gets louder at each moment. Peaks are drum hits, notes and claps.
fn onset_strength(data: &[f32]) -> Vec<f64> {
    let frames = data.len().saturating_sub(WINDOW) / HOP;
    let mut strength = Vec::with_capacity(frames);
    let mut previous = 0.0;
    for f in 0..frames {
        let energy: f64 = data[f * HOP..f * HOP + WINDOW].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let level = (1.0 + 1000.0 * energy).ln(); // log makes quiet and loud songs comparable
        strength.push((level - previous).max(0.0)); // only count sound getting louder
        previous = level;
    }
    strength
}

// Find the beat length (in frames) by checking which spacing lines the hits up best.
fn beat_period(strength: &[f64], frames_per_second: f64) -> usize {
    let mut best_lag = 0;
    let mut best_score = -1.0;
    // Try every tempo from 60 to 200 BPM.
    let min_lag = (frames_per_second * 60.0 / 200.0).floor() as usize;
    let max_lag = (frames_per_second * 60.0 / 60.0).ceil() as usize;
    for lag in min_lag..=max_lag {
        let mut score = 0.0;
        for i in 0..strength.len().saturating_sub(lag) {
            score += strength[i] * strength[i + lag];
        }
        score /= strength.len() as f64 - lag as f64;
        // Prefer tempos near 120 BPM, so a song is not reported at half or double speed.
        let bpm = frames_per_second * 60.0 / lag as f64;
        score *= (-0.5 * ((bpm / 120.0).log2() / 0.9).powi(2)).exp();
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }
    best_lag
}

// The strength at a frame position (rounded like Math.round), 0 outside the sound.
fn strength_at(strength: &[f64], f: f64) -> f64 {
    let n = js_round(f);
    if n < 0.0 { 0.0 } else { strength.get(n as usize).copied().unwrap_or(0.0) }
}

// How well a beat grid (period and first beat, in frames) lines up with the hits: the strength under each beat.
fn grid_score(strength: &[f64], period: f64, offset: f64) -> f64 {
    let mut score = 0.0;
    let mut f = offset;
    while f < strength.len() as f64 {
        score += strength_at(strength, f);
        f += period;
    }
    score
}

// Find where the first beat is, so the beat grid lines up with the actual hits.
fn beat_offset(strength: &[f64], period: f64) -> f64 {
    let mut best_offset = 0.0;
    let mut best_score = -1.0;
    let mut offset = 0.0;
    while offset < period {
        let score = grid_score(strength, period, offset);
        if score > best_score {
            best_score = score;
            best_offset = offset;
        }
        offset += 1.0;
    }
    best_offset
}

// The beat length in whole frames is only roughly right (140 BPM would read as 139.7). Try lengths between
// the neighbouring frames, in small steps, and keep the one that lines up best over the whole song.
fn fine_period(strength: &[f64], period: usize) -> (f64, f64) {
    let period = period as f64;
    let (mut best_period, mut best_offset, mut best_score) = (period, beat_offset(strength, period), -1.0);
    let mut p = period - 1.0;
    while p <= period + 1.0 {
        let offset = beat_offset(strength, p);
        let score = grid_score(strength, p, offset);
        if score > best_score {
            (best_period, best_offset, best_score) = (p, offset, score);
        }
        p += 0.01;
    }
    (best_period, best_offset)
}

/// Tempo (BPM), the time of every beat, and the downbeats (the first beat of each bar).
/// confidence: how clearly the sound has a steady pulse (0..1; music with drums about 0.4+, speech and ambience
/// under 0.15). With no beat (silence, speech, free-time sound) bpm is 0 and there are no beats, and `note` says why.
/// tempo: when the tempo changes (live music, a song that speeds up), [time, bpm] every 4 seconds; the beats follow it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Beats {
    pub bpm: f64,
    pub beats: Vec<f64>,
    pub count: usize,
    pub downbeats: Vec<f64>,
    pub bars: usize,
    pub confidence: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tempo: Vec<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

// The lowest confidence that counts as a beat.
const BEAT_CONFIDENCE: f64 = 0.15;

// How clearly the onsets repeat every `period` frames: their correlation with themselves one period later
// (mean taken out), from 0 (no pulse) to 1 (a perfect click track).
fn pulse_strength(strength: &[f64], period: f64) -> f64 {
    let mean = strength.iter().sum::<f64>() / strength.len().max(1) as f64;
    let centred: Vec<f64> = strength.iter().map(|s| s - mean).collect();
    let energy: f64 = centred.iter().map(|v| v * v).sum();
    if energy <= 0.0 {
        return 0.0;
    }
    // The best of the lags around the period (it is fractional).
    [period.floor(), period.ceil()]
        .iter()
        .map(|&lag| {
            let lag = lag as usize;
            (0..centred.len().saturating_sub(lag)).map(|i| centred[i] * centred[i + lag]).sum::<f64>() / energy
        })
        .fold(0.0, f64::max)
        .clamp(0.0, 1.0)
}

// The beat length (frames) around `period` in a stretch of onsets: the lag from 0.7 to 1.4 periods that lines up best.
fn local_period(strength: &[f64], period: f64) -> f64 {
    let (low, high) = ((period * 0.7).floor() as usize, (period * 1.4).ceil() as usize);
    let mut best = (period, f64::NEG_INFINITY);
    for lag in low.max(1)..=high {
        let score = (0..strength.len().saturating_sub(lag)).map(|i| strength[i] * strength[i + lag]).sum::<f64>() / (strength.len() - lag.min(strength.len() - 1)) as f64;
        if score > best.1 {
            best = (lag as f64, score);
        }
    }
    // Between whole frames: the fractional length whose grid catches the most onsets.
    let mut fine = best.0;
    let mut fine_score = f64::NEG_INFINITY;
    let mut p = best.0 - 1.0;
    while p <= best.0 + 1.0 {
        let score = grid_score(strength, p, beat_offset(strength, p)) * p;
        if score > fine_score {
            (fine, fine_score) = (p, score);
        }
        p += 0.05;
    }
    fine
}

// Beats that follow a changing tempo: from the first beat, each next one is looked for around one local beat length
// later (the strongest onset near there, else the predicted time), and the beat length is updated as it goes.
fn track_beats(strength: &[f64], first: f64, local: &dyn Fn(f64) -> f64) -> Vec<f64> {
    let loudest = strength.iter().copied().fold(0.0, f64::max);
    let mut beats = vec![first];
    let mut period = local(first);
    loop {
        let last = beats[beats.len() - 1];
        let predicted = last + period;
        if predicted >= strength.len() as f64 {
            break;
        }
        let reach = (period * 0.2).max(1.0);
        let (from, to) = ((predicted - reach).max(0.0) as usize, ((predicted + reach) as usize).min(strength.len() - 1));
        let near = |f: usize| strength[f] * (-0.5 * ((f as f64 - predicted) / (period * 0.1)).powi(2)).exp();
        let best = (from..=to).max_by(|a, b| near(*a).total_cmp(&near(*b))).unwrap_or(from);
        let next = if strength[best] > 0.1 * loudest { best as f64 } else { predicted };
        beats.push(next);
        period = 0.5 * local(next) + 0.5 * (next - last).clamp(period * 0.8, period * 1.25);
    }
    beats
}

// What the beat model hears.
struct HeardBeats {
    beats: Vec<f64>, // seconds
    down: Vec<f32>,  // every 20 ms: how much it sounds like the first beat of a bar (over 0 = yes)
    sure: f64,       // 0..1
}

// The beats of music by the beat model (Beat This!): it knows music, so it also finds the pulse of a song without drums,
// where loudness alone says little.
fn heard_beats(input: &str) -> Result<HeardBeats> {
    const FRAME: usize = 441; // samples between measurements at 22050 a second: 50 a second
    const PART: usize = 1000; // frames the model hears at once: 20 s (30 s takes half as much memory again, for the same beats)
    const EDGE: usize = 50; // frames at a part's ends that the neighbouring part hears better
    let model = onnx_model("beats", "beat_this_small0.onnx")?;
    let filters = mel_filter_bank(513, 128, 30.0, 11000.0, 22050.0, false);
    let window = hann_window(1024);
    let mut reader = MonoReader::open(input, 22050, 0.0, None)?;
    let (mut sound, mut first) = (Vec::new(), 0); // the sound from frame `first` on
    let length; // seconds
    let (mut beat, mut down) = (Vec::new(), Vec::new()); // for every frame: is there a beat, the first of a bar (over 0 = yes)
    loop {
        let wanted = PART * FRAME - sound.len();
        let more = reader.read(&mut sound, wanted)? == wanted;
        let (frames, mel) = mel_spectrogram(&sound, &window, FRAME, &filters, f32::sqrt);
        let frames = frames.min(PART);
        let numbers = mel[..frames * 128].iter().map(|sum| (1000.0 / 32.0 * sum).ln_1p()).collect();
        let heard = run_model(&model, vec![("spect".into(), tensor(&[1, frames, 128], numbers)?.into())], &["beat", "downbeat"])?;
        let from = if first == 0 { 0 } else { EDGE };
        let to = if more { frames - EDGE } else { frames };
        beat.extend_from_slice(&output_numbers(&heard[0])?.1[from.min(to)..to]);
        down.extend_from_slice(&output_numbers(&heard[1])?.1[from.min(to)..to]);
        if !more {
            length = (first * FRAME + sound.len()) as f64 / 22050.0;
            break;
        }
        sound.drain(..(PART - 2 * EDGE) * FRAME);
        first += PART - 2 * EDGE;
    }
    drop(model);
    forget_model("beats", "beats"); // small, but it keeps a gigabyte to work in
    // A beat is where the number is over 0 and the highest within 60 ms.
    let peaks = |values: &[f32]| -> Vec<f64> {
        let mut found: Vec<usize> = Vec::new();
        for (f, value) in values.iter().enumerate() {
            let near = &values[f.saturating_sub(3)..(f + 4).min(values.len())];
            if *value > 0.0 && near.iter().all(|v| v <= value) && found.last().is_none_or(|last| f - last > 3) {
                found.push(f);
            }
        }
        found.into_iter().map(|f| f as f64 / 50.0).filter(|time| *time < length).collect()
    };
    let sure = |beats: &[f64]| beats.iter().map(|t| 1.0 / (1.0 + f64::from(-beat[(t * 50.0).round() as usize]).exp())).sum::<f64>() / beats.len().max(1) as f64;
    // Only where beats follow each other and are clear: in speech and noise it hears one now and then, and is unsure.
    let beats: Vec<f64> = peaks(&beat).chunk_by(|a, b| b - a <= 2.5).filter(|run| run.len() >= 8 && sure(run) >= 0.7).flatten().copied().collect();
    let sure = sure(&beats);
    Ok(HeardBeats { beats, down, sure })
}

// The usual time from one beat to the next, without gaps and slips.
fn beat_length(beats: &[f64]) -> f64 {
    let mut lengths: Vec<f64> = beats.windows(2).map(|pair| pair[1] - pair[0]).collect();
    lengths.sort_by(f64::total_cmp);
    let Some(middle) = lengths.get(lengths.len() / 2).copied() else { return 0.0 };
    lengths.retain(|length| (length - middle).abs() <= 0.12 * middle);
    lengths.iter().sum::<f64>() / lengths.len() as f64
}

// Music on a steady tempo: the even grid that runs through the beats heard (beats that were missed are filled in), which
// is more exact than each of them. The model can miss the first and last ones, so up to 8 beats more are added at each
// end where a sound begins on them. None when the tempo moves, as when people play.
fn steady_grid(beats: &[f64], strength: &[f64]) -> Option<(Vec<f64>, f64)> {
    let length = beat_length(beats);
    let mut numbers = vec![0.0]; // which beat of the grid each one is
    for pair in beats.windows(2) {
        numbers.push(numbers[numbers.len() - 1] + ((pair[1] - pair[0]) / length).round().max(1.0));
    }
    let count = beats.len() as f64;
    let (middle_number, middle_time) = (numbers.iter().sum::<f64>() / count, beats.iter().sum::<f64>() / count);
    let period = numbers.iter().zip(beats).map(|(n, t)| (n - middle_number) * (t - middle_time)).sum::<f64>() / numbers.iter().map(|n| (n - middle_number).powi(2)).sum::<f64>();
    let time = |n: f64| middle_time + (n - middle_number) * period;
    let on_it = numbers.iter().zip(beats).filter(|(n, t)| (time(**n) - **t).abs() <= 0.03).count();
    if (on_it as f64) < 0.95 * count {
        return None;
    }
    let begins = |n: f64| time(n) > -0.03 && loudest_onset(strength, time(n) - 0.04, time(n) + 0.04) > 0.45;
    let further = |from: f64, step: f64| {
        let mut n = from;
        while let Some(next) = (1..=4).map(|more| n + step * f64::from(more)).find(|next| begins(*next)).filter(|next| (next - from).abs() <= 8.0) {
            n = next;
        }
        n
    };
    let (first, last) = (further(0.0, -1.0), further(numbers[numbers.len() - 1], 1.0));
    Some(((0..=(last - first) as usize).map(|n| time(first + n as f64).max(0.0)).collect(), period))
}

// The biggest onset between two times (seconds). Each strength value describes the sound at the end of its window.
fn loudest_onset(strength: &[f64], from: f64, to: f64) -> f64 {
    let frame = |time: f64| (((time * f64::from(RATE) - WINDOW as f64) / HOP as f64).round().max(0.0) as usize).min(strength.len());
    strength[frame(from)..(frame(to) + 1).min(strength.len())].iter().copied().fold(0.0, f64::max)
}

// How exactly the onsets come again after one or more beats (0..1): bare clicks 0.95 and up, composed music and loops
// 0.6 to 0.9, people playing less. length: seconds from beat to beat.
fn repeats(strength: &[f64], length: f64) -> f64 {
    let mean = strength.iter().sum::<f64>() / strength.len() as f64;
    let at = |i: usize| strength.get(i).map_or(0.0, |s| s - mean);
    let smooth: Vec<f64> = (0..strength.len()).map(|i| 0.5 * at(i) + 0.25 * (at(i + 1) + if i > 0 { at(i - 1) } else { 0.0 })).collect();
    let mut best = 0.0f64;
    for beats in [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0] {
        let lag = (length * beats * f64::from(RATE) / HOP as f64) as usize;
        for lag in lag.saturating_sub(2).max(1)..lag + 4 {
            if (lag as f64) < 0.7 * smooth.len() as f64 {
                let (early, late) = (&smooth[..smooth.len() - lag], &smooth[lag..]);
                let power = |part: &[f64]| part.iter().map(|v| v * v).sum::<f64>();
                best = best.max(early.iter().zip(late).map(|(a, b)| a * b).sum::<f64>() / (power(early) * power(late)).sqrt().max(1e-12));
            }
        }
    }
    best
}

// How much of what differs between the beats comes from their place in a bar of `count` beats (0..1), by the onsets.
fn told_by_place(times: &[f64], strength: &[f64], count: usize) -> f64 {
    const PARTS: usize = 8; // a beat is described by its biggest onset in each eighth
    if times.len() < 16 {
        return 0.0; // too few to say
    }
    let part = beat_length(times) / PARTS as f64;
    let beats: Vec<[f64; PARTS]> = times[1..times.len() - 1].iter().map(|t| std::array::from_fn(|k| loudest_onset(strength, t + (k as f64 - 0.5) * part, t + (k as f64 + 0.5) * part))).collect();
    let spread = |step: usize| -> f64 {
        let around_the_mean = |k: usize| {
            let group: Vec<&[f64; PARTS]> = beats.iter().skip(k).step_by(step).collect();
            (0..PARTS).map(|p| { let mean = group.iter().map(|b| b[p]).sum::<f64>() / group.len() as f64; group.iter().map(|b| (b[p] - mean).powi(2)).sum::<f64>() }).sum::<f64>()
        };
        (0..step).map(around_the_mean).sum::<f64>() / (beats.len() - step) as f64
    };
    1.0 - spread(count) / spread(1).max(1e-12)
}

// Which beats begin a bar, and how many beats a bar has: one of `counts`, the same all the way. down: how much the sound
// is like the first beat of a bar, every 20 ms. steady: no beat is missing, else the count may slip where one is.
fn count_bars(times: &[f64], down: &[f32], counts: &[usize], steady: bool) -> (usize, Vec<f64>) {
    let mut best = (f64::INFINITY, 4, Vec::new());
    for &count in counts {
        // The cheapest way through: at each beat the place in the bar moves on by one, or slips, which is dear.
        let slip = if steady { f64::INFINITY } else { 8.0 };
        let mut cost = vec![0.0f64; count]; // for each place in the bar
        let mut came_from: Vec<Vec<usize>> = Vec::new();
        for (n, time) in times.iter().enumerate() {
            let likely = f64::from(down[((time * 50.0).round() as usize).min(down.len() - 1)].clamp(-5.0, 5.0));
            let cheapest = (0..count).min_by(|a, b| cost[*a].total_cmp(&cost[*b])).expect("a bar has beats");
            let before: Vec<usize> = (0..count).map(|place| { let last = (place + count - 1) % count; if n > 0 && cost[cheapest] + slip < cost[last] { cheapest } else { last } }).collect();
            cost = (0..count)
                .map(|place| {
                    let way = if before[place] == (place + count - 1) % count { 0.0 } else { slip };
                    cost[before[place]] + way + if place == 0 { (-likely).exp().ln_1p() } else { likely.exp().ln_1p() }
                })
                .collect();
            came_from.push(before);
        }
        let mut place = (0..count).min_by(|a, b| cost[*a].total_cmp(&cost[*b])).expect("a bar has beats");
        // Most music has 4 beats in a bar: another count must fit clearly better.
        let score = cost[place] / times.len().max(1) as f64 + match count { 2 => 0.15, 3 => 0.05, _ => 0.0 };
        if score < best.0 {
            let mut firsts = Vec::new();
            for (time, before) in times.iter().zip(&came_from).rev() {
                if place == 0 {
                    firsts.push(*time);
                }
                place = before[place];
            }
            firsts.reverse();
            best = (score, count, firsts);
        }
    }
    (best.1, best.2)
}

/// Find the beat. beats_per_bar: 0 to hear it (needs the beats model, else 4), or 4 for most music, 3 for a waltz.
/// Use the times to cut video on the beat, and the downbeats (the first beat of every bar) for the big cuts.
pub fn beats(input: &str, beats_per_bar: u32) -> Result<Beats> {
    let data = samples(input)?;
    let pulse = pulse_beats(&data, if beats_per_bar == 0 { 4 } else { beats_per_bar });
    if !is_model_installed("beats") {
        return pulse;
    }
    let HeardBeats { beats: heard, down, sure } = heard_beats(input)?;
    if heard.is_empty() {
        return pulse; // not music the model knows, such as a click track: a steady pulse in the loudness is a beat too
    }
    let strength = onset_strength(&data);
    // The model knows music, and finds the beat of recordings best. But in clicks and simple composed music, where the
    // loudness repeats exactly, it often hears half or twice the tempo, and is less sure of itself than in a song: there the
    // loudness decides. (Measured on 80 recordings and 250 composed songs: recordings of which it was that unsure repeat
    // under 0.55. Half the tempo is its usual mistake, so there it has to be surer.)
    let steady_pulse = pulse.as_ref().ok().filter(|pulse| pulse.bpm > 0.0 && pulse.tempo.is_empty());
    let exact = steady_pulse.filter(|pulse| {
        let repeats = repeats(&strength, 60.0 / pulse.bpm);
        let half = pulse.bpm * beat_length(&heard) / 60.0 > 1.03 && pulse.bpm <= 170.0 && repeats >= 0.7 && pulse.confidence >= 0.3;
        repeats >= 0.93 || repeats >= 0.6 && pulse.confidence >= 0.26 && sure < if half { 0.98 } else { 0.967 }
    });
    let mut steady = steady_grid(&heard, &strength);
    // The model can also lose its way: beats that come and go while the loudness keeps a steady pulse.
    let steps: Vec<f64> = heard.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let mean = steps.iter().sum::<f64>() / steps.len() as f64;
    let uneven = (steps.iter().map(|step| (step - mean).powi(2)).sum::<f64>() / steps.len() as f64).sqrt() / mean;
    if let Some(pulse) = exact.or(steady_pulse.filter(|pulse| uneven > 0.4 && pulse.confidence >= 0.2)) {
        steady = Some((pulse.beats.clone(), 60.0 / pulse.bpm));
    }
    let (times, length) = steady.clone().unwrap_or_else(|| (heard.clone(), beat_length(&heard)));
    // How many beats a bar has: what the loudness rules out, the model need not think about.
    let counts = if beats_per_bar > 0 {
        vec![beats_per_bar as usize]
    } else {
        let [two, three, four] = [2, 3, 4].map(|count| told_by_place(&times, &strength, count));
        if three >= two.max(four) + 0.1 {
            vec![3]
        } else {
            let mut counts = vec![4];
            if two > four - 0.05 {
                counts.push(2);
            }
            if two.max(four) < three + 0.1 {
                counts.push(3);
            }
            counts
        }
    };
    let (count, downbeats) = count_bars(&times, &down, &counts, steady.is_some());
    if exact.is_some() {
        return pulse_beats(&data, count as u32); // the low end tells best where such a bar begins
    }
    // The tempo every 4 seconds (from 8 seconds of beats): does it change?
    let mut tempo: Vec<[f64; 2]> = Vec::new();
    let mut middle = times[0] + 4.0;
    while steady.is_none() && middle + 4.0 <= times[times.len() - 1] {
        let near: Vec<f64> = times.iter().copied().filter(|t| (t - middle).abs() <= 4.0).collect();
        if near.len() >= 4 {
            tempo.push([round(middle), round_to(60.0 / beat_length(&near), 1)]);
        }
        middle += 4.0;
    }
    let (slowest, fastest) = tempo.iter().fold((f64::INFINITY, 0.0f64), |(low, high), t| (low.min(t[1]), high.max(t[1])));
    if tempo.len() < 3 || fastest / slowest <= 1.06 {
        tempo.clear();
    }
    Ok(Beats {
        bpm: round_to(60.0 / length, 1),
        count: times.len(),
        beats: times.into_iter().map(round).collect(),
        bars: downbeats.len(),
        downbeats: downbeats.into_iter().map(round).collect(),
        confidence: round(sure),
        tempo,
        note: None,
    })
}

// The beat from how the loudness repeats.
fn pulse_beats(data: &[f32], beats_per_bar: u32) -> Result<Beats> {
    if data.len() < RATE as usize * 3 {
        bail!("The sound is too short to find a beat (needs 3+ seconds).");
    }
    let per_bar = beats_per_bar.max(1) as usize;
    let frames_per_second = f64::from(RATE) / HOP as f64;
    let strength = onset_strength(data);
    let none = |confidence: f64, note: &str| Beats { bpm: 0.0, beats: vec![], count: 0, downbeats: vec![], bars: 0, confidence: round(confidence), tempo: vec![], note: Some(note.to_string()) };
    let loudest = data.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    if loudest < 0.003 || strength.iter().all(|s| *s < 1e-3) {
        return Ok(none(0.0, "No beat: the sound is silent."));
    }
    if strength.iter().skip(1).all(|s| *s < 0.45) {
        return Ok(none(0.0, "No beat: the sound never gets louder, like a hum.")); // a drum or a click is over 1
    }
    let (period, offset) = fine_period(&strength, beat_period(&strength, frames_per_second));
    let confidence = pulse_strength(&strength, period);
    if confidence < BEAT_CONFIDENCE {
        return Ok(none(confidence, "No steady beat found (speech, ambience or music without a pulse)."));
    }
    // The tempo every 4 seconds (from 8 seconds of onsets): does it change?
    let window = (8.0 * frames_per_second) as usize;
    let step = (4.0 * frames_per_second) as usize;
    let mut local: Vec<(f64, f64)> = Vec::new(); // (middle frame, beat length)
    let mut start = 0;
    while start + window <= strength.len() {
        local.push(((start + window / 2) as f64, local_period(&strength[start..start + window], period)));
        start += step;
    }
    let lengths: Vec<f64> = local.iter().map(|(_, p)| *p).collect();
    let (shortest, longest) = (lengths.iter().copied().fold(f64::INFINITY, f64::min), lengths.iter().copied().fold(0.0, f64::max));
    let changing = local.len() >= 3 && longest / shortest > 1.06;
    // The grid may start a beat late (the very first hit has nothing before it to compare with): step back while a beat fits.
    let mut first = offset;
    while first - period > -2.0 {
        first -= period;
    }
    let mut frames = Vec::new();
    if changing {
        // The beat length at a frame: the nearest window's.
        let at = |f: f64| local.iter().min_by(|a, b| (a.0 - f).abs().total_cmp(&(b.0 - f).abs())).map_or(period, |(_, p)| *p);
        let start = strength.iter().position(|s| *s > 0.3 * strength.iter().copied().fold(0.0, f64::max)).unwrap_or(0) as f64;
        frames = track_beats(&strength, start, &at);
    } else {
        let mut f = first.max(0.0);
        while f < strength.len() as f64 {
            frames.push(f);
            f += period;
        }
    }
    // Each strength value describes the sound at the end of its measurement window.
    let time = |f: f64| round((f * HOP as f64 + WINDOW as f64) / f64::from(RATE));
    // Downbeats: of the beats_per_bar ways to group the beats into bars, the one whose first beats have the most low end
    // (the kick and bass land on beat 1), helped by how big the hit is (chords change and cymbals crash on beat 1).
    let low = low_pass(data, 150.0, RATE);
    let low_energy = |f: f64| {
        let start = js_round(f * HOP as f64 + WINDOW as f64 / 2.0) as usize;
        let stop = low.len().min(start + js_round(0.06 * f64::from(RATE)) as usize);
        (start..stop).map(|i| f64::from(low[i]) * f64::from(low[i])).sum::<f64>()
    };
    let hit_size = |f: f64| [-2.0, -1.0, 0.0, 1.0, 2.0].iter().map(|d| strength_at(&strength, js_round(f) + d)).fold(f64::NEG_INFINITY, f64::max);
    let phase_average = |measure: &dyn Fn(f64) -> f64| -> Vec<f64> {
        (0..per_bar)
            .map(|k| {
                let values: Vec<f64> = frames.iter().enumerate().filter(|(n, _)| n % per_bar == k).map(|(_, f)| measure(*f)).collect();
                values.iter().sum::<f64>() / values.len().max(1) as f64
            })
            .collect()
    };
    let lows = phase_average(&low_energy);
    let hits = phase_average(&hit_size);
    let share = |values: &[f64], k: usize| values[k] / values.iter().sum::<f64>().max(1e-12);
    // Most music starts on beat 1, so the first beat with sound gets a small bonus. It only decides near-ties,
    // e.g. rock with the kick on beats 1 and 3, or a kick on every beat.
    let loudest_hit = frames.iter().map(|f| hit_size(*f)).fold(f64::NEG_INFINITY, f64::max);
    let first_sounding = frames.iter().position(|f| hit_size(*f) > 0.3 * loudest_hit).unwrap_or(0) % per_bar;
    let scores: Vec<f64> = (0..per_bar).map(|k| share(&lows, k) + 0.5 * share(&hits, k) + if k == first_sounding { 0.05 } else { 0.0 }).collect();
    let phase = index_of_max(&scores);
    let downbeats: Vec<f64> = frames.iter().enumerate().filter(|(n, _)| n % per_bar == phase).map(|(_, f)| time(*f)).collect();
    let bpm = |p: f64| round_to(frames_per_second * 60.0 / p, 1);
    // A changing tempo is reported by its middle value (and the tempo list); a steady one by the grid's.
    let main = if changing {
        let mut sorted = lengths.clone();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 2]
    } else {
        period
    };
    Ok(Beats {
        bpm: bpm(main),
        beats: frames.iter().map(|f| time(*f)).collect(),
        count: frames.len(),
        bars: downbeats.len(),
        downbeats,
        confidence: round(confidence),
        tempo: if changing { local.iter().map(|(f, p)| [round(f / frames_per_second), bpm(*p)]).collect() } else { vec![] },
        note: None,
    })
}

// Keep only the low sound (below `hz`): two simple smoothing passes.
pub fn low_pass(data: &[f32], hz: f64, rate: u32) -> Vec<f32> {
    let a = (-2.0 * std::f64::consts::PI * hz / f64::from(rate)).exp();
    let mut one = 0.0;
    let mut two = 0.0;
    data.iter()
        .map(|&v| {
            one = a * one + (1.0 - a) * f64::from(v);
            two = a * two + (1.0 - a) * one;
            two as f32
        })
        .collect()
}

// ---------- Tonal balance and energy ----------

/// How much bass, middle and treble a sound has: each octave band in dB compared with the whole sound.
/// Answers { bands, strongest } and, with a reference, { reference, difference }
/// (how far each band is from it: positive = this sound has more there).
pub fn bands(input: &str, reference: Option<&str>) -> Result<Answer> {
    let named = |values: &[f64]| -> IndexMap<String, f64> { sound::BAND_CENTERS.iter().zip(values).map(|(c, v)| (sound::band_name(*c), *v)).collect() };
    let mono = sound::mono_of(&require_file(input)?)?;
    // Silence has no balance (every band would read 0 dB and "31 Hz" the strongest).
    if mono.iter().all(|v| v.abs() < 1e-4) {
        return answer(json!({ "bands": null, "strongest": null, "verdict": "silent" }));
    }
    let levels = sound::band_levels(&mono, sound::RATE)?;
    let strongest = sound::band_name(sound::BAND_CENTERS[index_of_max(&levels)]);
    let Some(reference) = reference.filter(|r| !r.is_empty()) else {
        return answer(json!({ "bands": named(&levels), "strongest": strongest }));
    };
    let target = sound::band_levels(&sound::mono_of(&require_file(reference)?)?, sound::RATE)?;
    let difference: Vec<f64> = levels.iter().zip(&target).map(|(v, t)| round_to(v - t, 1)).collect();
    answer(json!({ "bands": named(&levels), "strongest": strongest, "reference": named(&target), "difference": named(&difference) }))
}

/// A moment the sound gets much louder.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Jump {
    pub time: f64,
    pub rise: f64,
}

/// Loudness over time (dB) every `every` seconds, for the whole sound (`full`) and the low end (`low`), plus the biggest jumps.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Energy {
    pub every: f64,
    pub full: Vec<f64>,
    pub low: Vec<f64>,
    pub jumps: Vec<Jump>,
}

/// The loudness over time (dB), for the whole sound and for the low end (below 150 Hz: kick and bass),
/// plus the biggest jumps: the moments the sound gets much louder (drops), to check that they land on cuts.
pub fn energy(input: &str, every: f64) -> Result<Energy> {
    let data = samples(input)?;
    let low = low_pass(&data, 150.0, RATE);
    let size = js_round(every * f64::from(RATE)).max(1.0) as usize;
    let db = |values: &[f32]| {
        let sum: f64 = values.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        round_to(10.0 * (sum / values.len() as f64 + 1e-10).log10(), 1)
    };
    // The last piece may be shorter: a sound in the very last moment counts too.
    let full: Vec<f64> = data.chunks(size).map(db).collect();
    let bass: Vec<f64> = low.chunks(size).map(db).collect();
    // A jump: the half second after is much louder than the half second before.
    let reach = js_round(0.5 / every).max(1.0) as usize;
    let average = |from: usize, to: usize| {
        let to = to.min(full.len());
        full[from.min(to)..to].iter().sum::<f64>() / (to as f64 - from as f64).max(1.0)
    };
    let rises: Vec<f64> = (0..full.len()).map(|i| if i < reach || i + reach > full.len() { 0.0 } else { average(i, i + reach) - average(i - reach, i) }).collect();
    let mut jumps: Vec<(usize, Jump)> = rises.iter().enumerate().map(|(i, rise)| (i, Jump { time: round(i as f64 * every), rise: round_to(*rise, 1) })).collect();
    jumps.retain(|(i, jump)| {
        let neighbours = &rises[i.saturating_sub(reach)..(i + reach + 1).min(rises.len())];
        jump.rise >= 6.0 && rises[*i] == neighbours.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    });
    jumps.sort_by(|a, b| b.1.rise.total_cmp(&a.1.rise));
    jumps.truncate(10);
    jumps.sort_by(|a, b| a.1.time.total_cmp(&b.1.time));
    Ok(Energy { every, full, low: bass, jumps: jumps.into_iter().map(|(_, j)| j).collect() })
}

// ---------- Words ----------

/// A word and when it is said. Transcripts from `listen speakers` also say who said it (captions color by speaker).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub word: String,
    pub start: f64,
    pub end: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// A words.json file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    pub language: String,
    pub text: String,
    pub words: Vec<Word>,
    pub segments: Vec<Segment>,
}

/// The sound of a file as mono numbers, read a part at a time, so an hour of it never has to sit in memory whole. Of
/// several sound tracks it is the one ffmpeg takes by itself (see `heard_track`).
/// Time 0 is where the file starts: a sound track that begins later than the picture has silence before it, and so do
/// holes in the track. Times found in these numbers are times in the file.
pub struct MonoReader {
    child: std::process::Child,
    stdout: std::process::ChildStdout,
    messages: Messages,
    bytes: Vec<u8>,
}

impl MonoReader {
    /// From `from` to `to` seconds, `rate` numbers a second.
    pub fn open(input: &str, rate: u32, from: f64, to: Option<f64>) -> Result<MonoReader> {
        require_file(input)?;
        let mut args = strings!["-hide_banner", "-loglevel", "error"];
        if from != 0.0 {
            args.extend(strings!["-ss", from]);
        }
        args.extend(strings!["-i", input]);
        if let Some(to) = to {
            args.extend(strings!["-t", (to - from).max(0.01)]);
        }
        args.extend(strings!["-vn", "-af", FROM_THE_START, "-ac", "1", "-ar", rate, "-f", "f32le", "-"]);
        let (messages, stderr) = Messages::new()?;
        let mut command = std::process::Command::new(FFMPEG.as_str());
        command.args(&args).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped()).stderr(stderr);
        let mut child = spawn_safely(&mut command).map_err(|error| not_installed("ffmpeg", error))?;
        let stdout = child.stdout.take().expect("stdout is piped");
        Ok(MonoReader { child, stdout, messages, bytes: Vec::new() })
    }

    /// Add up to `count` more numbers to `samples`. Answers how many came: fewer only at the end of the sound.
    pub fn read(&mut self, samples: &mut Vec<f32>, count: usize) -> Result<usize> {
        let mut left = count;
        while left > 0 {
            self.bytes.resize(left.min(1 << 18) * 4, 0);
            let mut filled = 0;
            while filled < self.bytes.len() {
                match self.stdout.read(&mut self.bytes[filled..]) {
                    Ok(0) => break,
                    Ok(n) => filled += n,
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(error) => return Err(error.into()),
                }
            }
            samples.extend(self.bytes[..filled].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
            left -= filled / 4;
            if filled < self.bytes.len() {
                if !self.child.wait()?.success() {
                    bail!("ffmpeg failed: {}", self.messages.read().trim());
                }
                break;
            }
        }
        Ok(count - left)
    }
}

impl Drop for MonoReader {
    fn drop(&mut self) {
        // Stopped early, or already ended: either way ffmpeg is gone after this.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// The ffmpeg filter that puts a sound track on the file's own clock: silence until it begins, and in its holes.
const FROM_THE_START: &str = "aresample=async=1:first_pts=0";

/// Mono sound as numbers at `rate` per second (AI models want 16000 or 48000), from `from` to `to` seconds. Works on video files too.
pub fn mono_samples(input: &str, rate: u32, from: f64, to: Option<f64>) -> Result<Vec<f32>> {
    let mut reader = MonoReader::open(input, rate, from, to)?;
    let mut samples = Vec::new();
    while reader.read(&mut samples, 1 << 20)? == 1 << 20 {}
    Ok(samples)
}

/// Whisper sizes (each is an AI model to install) and their model names.
/// Bigger is more accurate but slower. All understand about 100 languages.
pub const WHISPER_MODELS: &[(&str, &str)] = &[("tiny", "whisper-tiny"), ("base", "whisper"), ("small", "whisper-small"), ("turbo", "whisper-turbo")];

// A speech model's word times are a little off, most of all around pauses, so the words are lined up with the sound
// itself (16 kHz). The real pauses are found, and each is given to the gap between two words it fits best: the word
// before it ends where the pause starts, and the word after it starts where the pause ends. Words that run together
// stay where the model heard them.

// How loud the voice's part of the sound (150 to 5000 Hz) is, in dB, every 10 ms.
fn voice_level(audio: &[f32]) -> Vec<f32> {
    let keep = |hz: f64| (-2.0 * std::f64::consts::PI * hz / 16000.0).exp();
    let (rumble, hiss) = (keep(150.0), keep(5000.0));
    let (mut low, mut soft) = (0.0f64, 0.0f64);
    let power: Vec<f64> = audio
        .chunks(160)
        .map(|part| {
            let mut sum = 0.0;
            for &v in part {
                low = rumble * low + (1.0 - rumble) * f64::from(v);
                soft = hiss * soft + (1.0 - hiss) * (f64::from(v) - low);
                sum += soft * soft;
            }
            sum / 160.0
        })
        .collect();
    // Smoothed over its neighbours, so one quiet period of a deep voice is no pause.
    let at = |i: usize| power.get(i).copied().unwrap_or(0.0);
    (0..power.len()).map(|i| (10.0 * (0.25 * at(i.wrapping_sub(1)) + 0.5 * at(i) + 0.25 * at(i + 1) + 1e-9).log10()) as f32).collect()
}

/// Pauses in speech (16 kHz numbers): [start, end] of every stretch of 0.1 s or more where the voice stops, also over
/// noise or music. Quiet and loud are taken from the 6 seconds around each moment.
pub fn speech_pauses(audio: &[f32]) -> Vec<[f64; 2]> {
    const STEP: usize = 50; // the levels around are looked at twice a second
    let level = voice_level(audio);
    let steps = level.len();
    let mut around = Vec::new();
    let limits: Vec<f32> = (0..steps.div_ceil(STEP) + 1)
        .map(|k| {
            let middle = (k * STEP).min(steps);
            around.clear();
            around.extend_from_slice(&level[middle.saturating_sub(300)..(middle + 300).min(steps)]);
            if around.is_empty() {
                return f32::NEG_INFINITY;
            }
            let (tenth, ninetieth) = (around.len() / 10, around.len() * 9 / 10);
            let loudest = around.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut loud = *around.select_nth_unstable_by(ninetieth, f32::total_cmp).1;
            if loud < -54.0 {
                loud = loud.max(loudest - 15.0); // one short word in a long silence: it is less than a tenth of it
            }
            let quiet = around.select_nth_unstable_by(tenth, f32::total_cmp).1.max(loud - 40.0);
            quiet + 0.3 * (loud - quiet)
        })
        .collect();
    let silent = |i: usize| {
        let (k, part) = (i / STEP, (i % STEP) as f32 / STEP as f32);
        level[i] < limits[k] * (1.0 - part) + limits[k + 1] * part
    };
    let mut pauses = Vec::new();
    let mut from: Option<usize> = None;
    for i in 0..=steps {
        match (from, i < steps && silent(i)) {
            (None, true) => from = Some(i),
            (Some(start), false) => {
                if i - start >= 10 || start == 0 || i == steps {
                    pauses.push([start as f64 / 100.0, i as f64 / 100.0]);
                }
                from = None;
            }
            _ => {}
        }
    }
    pauses
}

// Line words up with the pauses in their sound. Each word belongs to one of the parts where somebody speaks and stays
// between its first and its last sound; a word outside them all was never said.
fn align_words(words: &[Word], audio: &[f32], parts: &[[usize; 2]]) -> Vec<Word> {
    const NEAR: f64 = 0.5; // a word this far from a pause can still belong to it
    let n = words.len();
    if n == 0 {
        return Vec::new();
    }
    let pauses = speech_pauses(audio);
    // Which pause goes into which gap (gap k is before word k, gap n after the last): the pairs, in order, that are worth
    // the most together. A pause is worth its length (up to half a second), less how far it is from the word after it.
    struct Pair {
        worth: f64, // of this pair and the ones before it
        gap: usize,
        pause: usize,
        before: usize, // the pair before it
    }
    let mut pairs = vec![Pair { worth: 0.0, gap: 0, pause: 0, before: 0 }]; // the first stands for "none yet"
    let mut best = vec![0; n + 2]; // best[k]: the best pair so far whose gap is before k
    let mut first = 0;
    for (p, &[start, end]) in pauses.iter().enumerate() {
        while first < n && words[first].start < start - NEAR {
            first += 1;
        }
        let mut found = Vec::new();
        for k in first..=n {
            let far = if k == n {
                if start < words[n - 1].start + 0.05 {
                    break;
                }
                0.0
            } else {
                let at = words[k].start;
                if at > end + NEAR {
                    break;
                }
                2.0 * (start + 0.05 - at).max(0.0) + (at - end).max(0.0)
            };
            let before = best[k];
            let worth = pairs[before].worth + (end - start).min(0.5) - far;
            if worth > pairs[before].worth {
                found.push(Pair { worth, gap: k, pause: p, before });
            }
        }
        for pair in found {
            let at = pairs.len();
            for slot in &mut best[pair.gap + 1..] {
                if pairs[*slot].worth >= pair.worth {
                    break; // later gaps have a better one already
                }
                *slot = at;
            }
            pairs.push(pair);
        }
    }
    let mut pause_before: Vec<Option<[f64; 2]>> = vec![None; n + 1];
    let mut at = best[n + 1];
    while at > 0 {
        pause_before[pairs[at].gap] = Some(pauses[pairs[at].pause]);
        at = pairs[at].before;
    }
    // A pause moves the words on both sides of it; without one, a word that ends just before the next runs up to it (the
    // speech model can end a drawn-out "um" as soon as it starts).
    let mut aligned = words.to_vec();
    for k in 0..n {
        if let Some([_, end]) = pause_before[k] {
            aligned[k].start = end;
        }
        let next = words.get(k + 1).map(|w| w.start);
        aligned[k].end = match (pause_before[k + 1], next) {
            (Some([start, _]), _) => start,
            (None, Some(next)) if next - words[k].end < 0.5 => next,
            _ => words[k].end,
        };
    }
    let voiced = |[from, to]: [usize; 2]| {
        let (mut from, mut to) = (from as f64 / 16000.0, to as f64 / 16000.0);
        for &[start, end] in &pauses {
            if start <= from && end > from && end < to {
                from = end;
            }
            if end >= to && start < to && start > from {
                to = start;
            }
        }
        [(from * 100.0).ceil() / 100.0, (to * 100.0).floor() / 100.0]
    };
    let mut said: Vec<(usize, Vec<Word>)> = Vec::new(); // the words of each part
    let mut at = 0;
    for (word, heard) in aligned.into_iter().zip(words) {
        // (By where the model heard it: a pause can move a word far.)
        let middle = ((heard.start + heard.end) * 8000.0) as usize;
        while at + 1 < parts.len() && middle >= parts[at + 1][0] {
            at += 1;
        }
        if !parts.get(at).is_some_and(|[from, to]| (*from..=*to).contains(&middle)) {
            continue;
        }
        match said.last_mut().filter(|(part, _)| *part == at) {
            Some((_, words)) => words.push(word),
            None => said.push((at, vec![word])),
        }
    }
    said.into_iter().flat_map(|(part, words)| in_order(words, voiced(parts[part]))).collect()
}

// Words whose times only go forward, between `from` and `to` seconds: each starts after the one before it and ends by the
// start of the next.
fn in_order(mut words: Vec<Word>, [from, to]: [f64; 2]) -> Vec<Word> {
    const NEAR: f64 = 0.25; // the voice begins with the first word and ends with the last, when they are this near
    let least = ((to - from) / words.len().max(1) as f64).min(0.03); // seconds a word takes at least
    if let Some(first) = words.first_mut().filter(|word| word.start < from + NEAR) {
        first.start = from;
    }
    if let Some(last) = words.last_mut().filter(|word| word.end > to - NEAR) {
        last.end = to;
    }
    let mut before = from - least;
    for word in &mut words {
        word.start = word.start.max(before + least);
        before = word.start;
    }
    let mut after = to;
    for word in words.iter_mut().rev() {
        word.start = word.start.min(after - least).max(from);
        // A spoken word lasts at most 2 s (a longer one is the model stretching it over a pause or music).
        word.end = word.end.max(word.start + least).min(word.start + 2.0).min(after);
        after = word.start;
        (word.start, word.end) = (round(word.start), round(word.end));
    }
    words
}

// True if the text ends a sentence (. ? or !).
fn ends_sentence(text: &str) -> bool {
    text.ends_with(['.', '?', '!', '。', '？', '！', '।'])
}

// Chinese and Japanese characters: as wide as two letters.
fn is_wide(letter: char) -> bool {
    matches!(letter, '\u{3000}'..='\u{30FF}' | '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}' | '\u{FF00}'..='\u{FFEF}')
}

// Letters of languages that write no spaces between words: Chinese, Japanese, Thai, Lao and Burmese.
fn is_spaceless(letter: char) -> bool {
    is_wide(letter) || matches!(letter, '\u{0E00}'..='\u{0EFF}' | '\u{1000}'..='\u{109F}')
}

/// Words as text: a space between them, but none inside Chinese, Japanese, Thai, Lao and Burmese.
pub fn joined(words: &[Word]) -> String {
    let mut text = String::new();
    for word in words {
        if !text.is_empty() && !(text.ends_with(is_spaceless) && word.word.starts_with(is_spaceless)) {
            text.push(' ');
        }
        text += &word.word;
    }
    text
}

/// Group words into sentences (a transcript's segments): a new one after . ? ! or a pause longer than 0.8 s.
pub fn sentences(words: &[Word]) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut first = 0;
    for (n, word) in words.iter().enumerate() {
        let next = words.get(n + 1);
        if next.is_none_or(|next| ends_sentence(&word.word) || next.start - word.end > 0.8 || n + 1 - first >= 30) {
            segments.push(Segment { start: words[first].start, end: word.end, text: joined(&words[first..=n]) });
            first = n + 1;
        }
    }
    segments
}

// ---------- Subtitle files ----------

// "srt", "vtt" or "txt" from a file name, or "" for other files.
fn subtitle_format(file: &str) -> &'static str {
    match file.rsplit('.').next().unwrap_or("").to_lowercase().as_str() {
        "srt" => "srt",
        "vtt" => "vtt",
        "txt" => "txt",
        _ => "",
    }
}

/// One subtitle: on screen from `start` to `end`, one or two lines.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Cue {
    pub start: f64,
    pub end: f64,
    pub lines: Vec<String>,
}

// How long a text is on screen, in letters (an emoji and a Chinese character count 2).
fn text_length(text: &str) -> usize {
    text.chars().map(|letter| if is_wide(letter) { 2 } else { letter.len_utf16() }).sum()
}

/// Subtitles the way broadcasters make them: up to two lines of `max_chars`, at most 7 s each, broken at sentence
/// ends, long pauses and commas rather than mid-phrase; a cue of one or two words (or under 0.8 s) joins its
/// neighbour; each stays on screen at least 1 s (into the silence after it, never over the next one), and two
/// lines are balanced. length: of the file in seconds (infinity when not known); no cue stays on screen after it.
pub fn subtitle_cues(words: &[Word], max_chars: usize, length: f64) -> Vec<Cue> {
    let max_chars = max_chars.max(8);
    let limit = max_chars * 2;
    let pause = |a: &Word, b: &Word| b.start - a.end;
    let soft_end = |w: &Word| w.word.ends_with([',', ';', ':', '—', '–', '、', '，']);
    // 1. Groups: a new one after a sentence end or a pause over 0.6 s; a full one breaks at its best point.
    let mut groups: Vec<Vec<Word>> = Vec::new();
    let mut current: Vec<Word> = Vec::new();
    for word in words {
        if let Some(previous) = current.last() {
            let ends = ends_sentence(&previous.word) || pause(previous, word) > 0.6;
            let mut grown = current.clone();
            grown.push(word.clone());
            let too_long = text_length(&joined(&grown)) > limit || word.end - current[0].start > 7.0;
            if ends {
                groups.push(std::mem::take(&mut current));
            } else if too_long {
                // The best break in the second half: after a comma, or at the longest pause; else here.
                let half = current.len() / 2;
                let best = (half.max(1)..current.len())
                    .map(|k| (k, if soft_end(&current[k - 1]) { 1.0 } else { 0.0 } + pause(&current[k - 1], &current[k]).max(0.0)))
                    .filter(|(_, score)| *score >= 0.25)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(k, _)| k);
                match best {
                    Some(k) => {
                        let tail = current.split_off(k);
                        groups.push(std::mem::replace(&mut current, tail));
                    }
                    None => groups.push(std::mem::take(&mut current)),
                }
            }
        }
        current.push(word.clone());
    }
    if !current.is_empty() {
        groups.push(current);
    }
    // 2. A cue of one or two words, or shorter than 0.8 s, joins a neighbour it fits with.
    let fits = |a: &[Word], b: &[Word]| {
        let both: Vec<Word> = a.iter().chain(b).cloned().collect();
        text_length(&joined(&both)) <= limit && both[both.len() - 1].end - both[0].start <= 7.0 && pause(&a[a.len() - 1], &b[0]) < 1.0
    };
    let mut k = 0;
    while k < groups.len() {
        let short = groups[k].len() < 3 || groups[k][groups[k].len() - 1].end - groups[k][0].start < 0.8;
        if short && groups.len() > 1 {
            if k > 0 && fits(&groups[k - 1], &groups[k]) {
                let group = groups.remove(k);
                groups[k - 1].extend(group);
                continue;
            }
            if k + 1 < groups.len() && fits(&groups[k], &groups[k + 1]) {
                let next = groups.remove(k + 1);
                groups[k].extend(next);
                continue;
            }
        }
        k += 1;
    }
    // 3. Times and lines.
    groups
        .iter()
        .enumerate()
        .map(|(n, group)| {
            let start = group[0].start;
            let last = group[group.len() - 1].end;
            let next = groups.get(n + 1).map_or(f64::INFINITY, |g| g[0].start - 0.04);
            let end = round((last + 0.3).max(start + 1.0).min(next).max(last)).min(length.max(last));
            let text = joined(group);
            let lines = if text_length(&text) <= max_chars || group.len() < 2 {
                vec![text]
            } else {
                // Two lines as even as can be (a little nudge toward breaking after a comma).
                let k = (1..group.len())
                    .min_by(|&a, &b| {
                        let cost = |k: usize| {
                            let (top, bottom) = (text_length(&joined(&group[..k])), text_length(&joined(&group[k..])));
                            top.max(bottom) as f64 - if soft_end(&group[k - 1]) { 4.0 } else { 0.0 }
                        };
                        cost(a).total_cmp(&cost(b))
                    })
                    .unwrap_or(1);
                vec![joined(&group[..k]), joined(&group[k..])]
            };
            Cue { start, end, lines }
        })
        .collect()
}

/// Subtitle file text: format "srt" (numbered), "vtt" (WebVTT) or "txt" (the words, a cue per line).
pub fn subtitle_text(words: &[Word], format: &str, max_chars: usize, length: f64) -> String {
    let srt = format == "srt";
    let stamp = |seconds: f64| {
        let ms = js_round(seconds * 1000.0) as i64;
        let time = format!("{:02}:{:02}:{:02}", ms / 3600000, (ms / 60000) % 60, (ms / 1000) % 60);
        format!("{time}{}{:03}", if srt { "," } else { "." }, ms % 1000)
    };
    let cues = subtitle_cues(words, max_chars, length);
    if format == "txt" {
        return cues.iter().map(|c| c.lines.join(" ")).collect::<Vec<_>>().join("\n") + "\n";
    }
    let text: Vec<String> = cues
        .iter()
        .enumerate()
        .map(|(n, cue)| {
            let number = if srt { format!("{}\n", n + 1) } else { String::new() };
            format!("{number}{} --> {}\n{}\n", stamp(cue.start), stamp(cue.end), cue.lines.join("\n"))
        })
        .collect();
    format!("{}{}", if format == "vtt" { "WEBVTT\n\n" } else { "" }, text.join("\n"))
}

/// The words of a transcript JSON (none when it has no "words"). file: its name, for errors.
pub fn transcript_words(transcript: &Value, file: &str) -> Result<Vec<Word>> {
    match transcript.get("words") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(words) => serde_json::from_value(words.clone()).map_err(|error| anyhow!("{file}: {error}")),
    }
}

/// Turn a transcript (words.json from transcribe or speakers, or voice speak --words) into a .srt or .vtt file,
/// for players and platforms that show subtitles themselves (YouTube, Vimeo, video players, the web). Answers { lines, format }.
pub fn subtitles(transcript: &str, output: &str, max_chars: usize) -> Result<Answer> {
    let format = subtitle_format(output);
    if format.is_empty() {
        bail!("The output must be a .srt, .vtt or .txt file.");
    }
    if !(10..=80).contains(&max_chars) {
        bail!("--max-chars is 10 to 80 (42 is the usual line length).");
    }
    let json = read_json(transcript)?;
    let words = transcript_words(&json, transcript)?;
    if words.is_empty() {
        bail!("{transcript} has no words. Make one with: {CLI} listen transcribe <sound> words.json");
    }
    let length = json["duration"].as_f64().unwrap_or(f64::INFINITY);
    std::fs::write(output, subtitle_text(&words, format, max_chars, length))?;
    answer(json!({ "lines": subtitle_cues(&words, max_chars, length).len(), "format": format }))
}

/// A transcript as words.json: language, duration (seconds of the file it was made from), text, words and segments.
pub fn transcript_json(transcript: &Transcript, duration: f64) -> Value {
    json!({
        "language": transcript.language, "duration": round_to(duration, 3), "text": transcript.text,
        "words": transcript.words, "segments": transcript.segments,
    })
}

/// What `transcribe` made. note: said when no speech was found, or when stretches were left out as not speech.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Transcribed {
    pub language: String,
    pub words: usize,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Speech to text with the time of every word. output: words.json, a .srt/.vtt subtitle file or plain .txt.
/// model: "" or "auto" for the best one here (the speech model for its 25 languages, else Whisper base), "speech", or a
/// Whisper size: tiny, base, small or turbo (bigger = better but slower). language: a code or name ("fr", "french"), or
/// "" to find it. Music, tones and noise give no words. Speech that no model could write down is named in the note.
pub fn transcribe(input: &str, output: &str, model: &str, language: &str) -> Result<Transcribed> {
    let Heard { transcript, unwritten, wordless } = words_of(input, model, language)?;
    // A .srt or .vtt output is a subtitle file, .txt is the plain text; anything else gets the full transcript as JSON,
    // with the length of what was heard (`duration`), so a transcript of another (or an uncut) version is noticed.
    let format = subtitle_format(output);
    let contents = if format == "txt" {
        transcript.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join("\n") + "\n"
    } else if format.is_empty() {
        json_pretty(&transcript_json(&transcript, length_of(input)?))
    } else {
        subtitle_text(&transcript.words, format, 42, length_of(input)?)
    };
    std::fs::write(output, contents)?;
    let preview = if transcript.text.chars().count() > 200 { format!("{}...", transcript.text.chars().take(200).collect::<String>()) } else { transcript.text.clone() };
    let list = |stretches: &[[f64; 2]]| stretches.iter().map(|[from, to]| format!("{}-{} s", round_to(*from, 1), round_to(*to, 1))).collect::<Vec<_>>().join(", ");
    let mut notes = Vec::new();
    if !unwritten.is_empty() {
        notes.push(format!("Somebody speaks in {}, but no words could be made out: listen there yourself, or try --model turbo.", list(&unwritten)));
    }
    if transcript.words.is_empty() && unwritten.is_empty() {
        notes.push("No speech was found (music, tones, noise or silence).".to_string());
    } else if !wordless.is_empty() {
        // (Only the model that hears voices can say that it was no speech.)
        let checked = is_model_installed("speaker-turns");
        notes.push(if checked { format!("No speech in {} (music or noise there was left out).", list(&wordless)) } else { format!("No words in {} (music or noise, or speech that was missed).", list(&wordless)) });
    }
    let note = (!notes.is_empty()).then(|| notes.join(" "));
    Ok(Transcribed { language: transcript.language, words: transcript.words.len(), text: preview, note })
}

/// How long a file is, in seconds: what it says, or (a live recording or a piped file does not say) when its picture or
/// the track that is heard ends, whichever is later, counted from the file's own start.
pub fn length_of(input: &str) -> Result<f64> {
    let data = probe(input)?;
    if data.duration() > 0.0 || has_extension(input, crate::areas::video::PICTURE_TYPES) {
        return Ok(data.duration());
    }
    let held = held(input, &data)?;
    let sound = heard_track(input)?.and_then(|track| held.ends.get(&track.index).copied()).map_or(0.0, |end| end - held.start);
    Ok(held.picture.max(sound))
}

// When the sound of a file ends, in seconds, by listening to it.
fn sound_end(input: &str) -> Result<f64> {
    let (mut reader, mut part, mut count) = (MonoReader::open(input, 8000, 0.0, None)?, Vec::new(), 0);
    loop {
        let more = reader.read(&mut part, 1 << 20)?;
        count += more;
        part.clear();
        if more < 1 << 20 {
            return Ok(count as f64 / 8000.0);
        }
    }
}

/// The model `transcribe` hears with when it is asked for this one, and which version of its word times: part of the key
/// wherever words are kept in a cache.
pub fn hearing_model(model: &str) -> String {
    let model = match model {
        "" | "auto" if is_model_installed("speech") => "speech",
        "" | "auto" => "base",
        model => model,
    };
    format!("{model} 4.1")
}

// What the speech models hear in a sound.
struct Heard {
    transcript: Transcript,
    unwritten: Vec<[f64; 2]>, // where somebody speaks without a word written down: [start, end] in seconds
    wordless: Vec<[f64; 2]>,  // 10 seconds or more of sound that is no speech
}

// The words in a sound, by the best model for it (see `transcribe`). It is heard in sections of up to 10 minutes, each
// cut where it is quietest, so a long recording never sits in memory whole.
fn words_of(input: &str, model: &str, language: &str) -> Result<Heard> {
    const SECTION: usize = 600 * 16000;
    const SEARCH: usize = 60 * 16000; // the cut is in the last half of this
    let best = matches!(model, "" | "auto");
    if model == "speech" || (best && !is_model_installed("whisper")) {
        require_model("speech")?; // Whisper comes with it
    }
    let speech = model == "speech" || (best && is_model_installed("speech"));
    let size = if best || speech { "base" } else { model };
    let given = if language.is_empty() { None } else { Some(whisper_language_code(language)?) };
    let (mut spoken, mut sure) = (given.clone().unwrap_or_default(), if given.is_some() { 1.0 } else { -1.0 });
    let mut reader = MonoReader::open(input, 16000, 0.0, None)?;
    let (mut sound, mut from) = (Vec::new(), 0); // the section, and its first sample
    let mut words: Vec<Word> = Vec::new();
    let (mut again, mut wordless) = (Vec::new(), Vec::new()); // stretches of speech without words, with their sound
    loop {
        let wanted = SECTION - sound.len();
        let more = reader.read(&mut sound, wanted)? == wanted;
        let end = if more { SECTION - SEARCH + quietest_cut(&sound[SECTION - SEARCH..]) } else { sound.len() };
        let part = &sound[..end];
        // The models hear only the parts where somebody speaks: in silence, music and clicks they lose a word or make some up.
        let voices = where_somebody_speaks(part)?;
        let parts = with_air(voices.as_deref().unwrap_or(&[[0, end]]), end);
        // Whisper says which language it is (Parakeet does not). A language nobody is sure of is mostly no speech at
        // all: there the speech model stays quiet and Whisper invents, and the next section is asked again.
        if sure < 0.3 && !parts.is_empty() {
            let (language, how_sure) = whisper(size)?.detect_language(&parts.iter().flat_map(|[from, to]| &part[*from..*to]).copied().collect::<Vec<f32>>())?;
            if how_sure > sure {
                (spoken, sure) = (language, how_sure);
            }
        }
        let known = SPEECH_LANGUAGES.contains(&spoken.as_str());
        if model == "speech" && !known && sure >= 0.3 {
            bail!("The speech model does not know {}: it would write nonsense. Leave --model out (Whisper hears it then), or take the best Whisper: --model turbo", language_name(&spoken).unwrap_or(&spoken));
        }
        let heard = if parts.is_empty() {
            Vec::new()
        } else if speech && (known || sure < 0.3) {
            // Whisper takes as much memory as the speech model, and its work is done.
            forget_model("whisper:base", "whisper");
            speech_model()?.words(part, &parts, voices.as_deref(), &spoken)?
        } else {
            whisper(size)?.words(&only(part, &parts), &spoken)?
        };
        let heard = align_words(&heard, part, &parts);
        let start = from as f64 / 16000.0;
        for (first, last) in wordless_stretches(&heard, part) {
            let stretch = [start + first as f64 / 16000.0, start + last as f64 / 16000.0];
            match voices.as_deref().map(|voices| seconds_in(voices, [first, last])) {
                Some(seconds) if seconds >= 1.0 => {
                    let there: Vec<[usize; 2]> = parts.iter().filter(|[from, to]| *to > first && *from < last).map(|[from, to]| [from.max(&first) - first, *to.min(&last) - first]).collect();
                    again.push((stretch, seconds, only(&part[first..last], &there), there));
                }
                _ if last - first >= 10 * 16000 => wordless.push(stretch),
                _ => {}
            }
        }
        words.extend(heard.into_iter().map(|word| Word { start: round(word.start + start), end: round(word.end + start), ..word }));
        if !more {
            break;
        }
        sound.drain(..end);
        from += end;
    }
    // Now and then a model writes nothing for seconds of clear speech. Whisper hears those once more by themselves.
    if speech && !again.is_empty() {
        forget_model("speech", "speech");
    }
    let mut unwritten = Vec::new();
    for ([start, end], seconds, sound, parts) in again {
        let heard = align_words(&whisper(size)?.words(&sound, &spoken)?, &sound, &parts);
        if heard.is_empty() && seconds >= 2.0 {
            unwritten.push([start, end]);
        }
        words.extend(heard.into_iter().map(|word| Word { start: round(word.start + start), end: round(word.end + start), ..word }));
    }
    words.sort_by(|a, b| a.start.total_cmp(&b.start));
    Ok(Heard { transcript: Transcript { language: spoken, text: joined(&words), segments: sentences(&words), words }, unwritten, wordless })
}

// Stretches of 2 seconds or more with sound but without words: (first, last) sample of a sound at 16 kHz.
fn wordless_stretches(words: &[Word], audio: &[f32]) -> Vec<(usize, usize)> {
    let sample = |seconds: f64| ((seconds * 16000.0).round() as usize).min(audio.len());
    let edges: Vec<usize> = std::iter::once(0).chain(words.iter().flat_map(|w| [sample(w.start), sample(w.end)])).chain(std::iter::once(audio.len())).collect();
    edges.chunks(2).map(|gap| (gap[0], gap[1])).filter(|(first, last)| *last >= first + 32000 && loudest(&audio[*first..*last]) >= SILENT).collect()
}

// Where somebody speaks or sings in a sound (16 kHz): [first, last] samples. None without the model that hears that.
fn where_somebody_speaks(audio: &[f32]) -> Result<Option<Vec<[usize; 2]>>> {
    const EDGE: usize = 8_000; // samples at a window's ends that the neighbouring window hears better
    if !is_model_installed("speaker-turns") {
        return Ok(None);
    }
    let model = onnx_model("speaker-turns", "onnx/model.onnx")?;
    let mut chances: Vec<f32> = Vec::new(); // that somebody speaks, every 10 ms
    let mut from = 0;
    loop {
        let to = (from + VOICE_WINDOW).min(audio.len());
        let heard: Vec<f32> = turn_scores(&model, &audio[from..to])?
            .iter()
            .map(|scores| {
                let most = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = scores.iter().map(|score| (score - most).exp()).sum();
                1.0 - (scores[0] - most).exp() / sum
            })
            .collect();
        chances.truncate((from + EDGE) / 160);
        chances.extend((chances.len()..to.div_ceil(160)).map(|f| heard[voice_moment(f - from / 160, heard.len())]));
        if to == audio.len() {
            break;
        }
        from += VOICE_WINDOW - 2 * EDGE;
    }
    // A stretch that may be a voice (0.3), and surely is one somewhere (0.5).
    let mut found = Vec::new();
    let mut at = 0;
    for run in chances.chunk_by(|a, b| (*a >= 0.3) == (*b >= 0.3)) {
        if run.iter().any(|chance| *chance >= 0.5) {
            found.push([at * 160, ((at + run.len()) * 160).min(audio.len())]);
        }
        at += run.len();
    }
    Ok(Some(found))
}

// Those stretches with a little air around them; the ones that then touch are one.
fn with_air(voices: &[[usize; 2]], length: usize) -> Vec<[usize; 2]> {
    const AIR: usize = 6400; // 0.4 s
    let mut parts: Vec<[usize; 2]> = Vec::new();
    for [from, to] in voices {
        let (from, to) = (from.saturating_sub(AIR), (to + AIR).min(length));
        match parts.last_mut() {
            Some(last) if from <= last[1] => last[1] = to,
            _ => parts.push([from, to]),
        }
    }
    parts
}

// A sound with silence outside these parts.
fn only(audio: &[f32], parts: &[[usize; 2]]) -> Vec<f32> {
    let mut sound = vec![0.0; audio.len()];
    for [from, to] in parts {
        sound[*from..*to].copy_from_slice(&audio[*from..*to]);
    }
    sound
}

// How many seconds somebody speaks between two samples.
fn seconds_in(voices: &[[usize; 2]], [first, last]: [usize; 2]) -> f64 {
    voices.iter().map(|[from, to]| (*to.min(&last)).saturating_sub(*from.max(&first))).sum::<usize>() as f64 / 16000.0
}

// ---------- The speech model (NVIDIA Parakeet) ----------
// Parakeet TDT hears 25 European languages far better than the small Whispers, and does not make up words in music or
// silence. Its encoder turns up to 20 seconds of sound into one row of numbers every 80 ms; its decoder then walks
// along the rows and writes a piece of a word (or nothing), and how far to go on, so it knows when each is said.

/// The languages the speech model hears. Whisper hears the others.
const SPEECH_LANGUAGES: &[&str] = &[
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
];

struct SpeechModel {
    encoder: Arc<Mutex<Session>>,
    decoder: Arc<Mutex<Session>>,
    vocabulary: Vec<String>, // the pieces of words, "▁" for the space before one; the last means "nothing here"
    filters: Vec<Vec<f32>>,
    window: Vec<f64>,
}

fn speech_model() -> Result<Arc<SpeechModel>> {
    let folder = require_model("speech")?;
    load_model("speech", || {
        let pieces = std::fs::read_to_string(folder.join("vocab.txt"))?;
        // A 25 ms Hann window in the middle of 512 samples.
        let mut window = vec![0.0; 512];
        for i in 0..400 {
            window[56 + i] = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / 399.0).cos();
        }
        Ok(SpeechModel {
            encoder: onnx_model("speech", "encoder-model.int8.onnx")?,
            decoder: onnx_model("speech", "decoder_joint-model.int8.onnx")?,
            vocabulary: pieces.lines().map(|line| line.rsplit_once(' ').map_or(line, |(piece, _)| piece).to_string()).collect(),
            filters: mel_filter_bank(257, 128, 0.0, 8000.0, 16000.0, true),
            window,
        })
    })
}

impl SpeechModel {
    const FRAME: f64 = 0.08; // seconds for each row of the encoder

    // The log-mel picture of a sound as NVIDIA's NeMo makes it: treble lifted, silence around it, and every filter
    // brought to the same middle and spread. Answers how many frames (10 ms each) and filters × frames numbers.
    fn features(&self, audio: &[f32]) -> (usize, Vec<f32>) {
        const AROUND: usize = 2; // frames of silence at both ends
        let mut sound = vec![0f32; AROUND * 160];
        sound.extend(audio.iter().enumerate().map(|(i, &v)| if i == 0 { v } else { v - 0.97 * audio[i - 1] }));
        sound.resize(sound.len() + AROUND * 160, 0.0);
        let (_, mel) = mel_spectrogram(&sound, &self.window, 160, &self.filters, |power| power);
        let (frames, filters) = (audio.len() / 160, self.filters.len());
        let mut numbers = vec![0f32; filters * frames];
        for (m, row) in numbers.chunks_mut(frames).enumerate() {
            for (f, value) in row.iter_mut().enumerate() {
                *value = (f64::from(mel[(f + AROUND) * filters + m]) + 2f64.powi(-24)).ln() as f32;
            }
            let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / frames as f64;
            let spread = (row.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / (frames as f64 - 1.0).max(1.0)).sqrt() + 1e-5;
            row.iter_mut().for_each(|v| *v = ((f64::from(*v) - mean) / spread) as f32);
        }
        (frames, numbers)
    }

    // What is said in up to 20 seconds of sound: pieces of words, each with its start and end in seconds and how sure
    // the model is of it (0..1). strange: the pieces it may not write.
    fn pieces(&self, audio: &[f32], strange: &[bool]) -> Result<Vec<(usize, f64, f64, f64)>> {
        let (frames, numbers) = self.features(audio);
        let inputs = vec![("audio_signal".into(), tensor(&[1, self.filters.len(), frames], numbers)?.into()), ("length".into(), tensor(&[1], vec![frames as i64])?.into())];
        let encoded = run_model(&self.encoder, inputs, &["outputs"])?.remove(0);
        let (shape, rows) = output_numbers(&encoded)?; // [1, size, rows]
        let (size, count) = (shape[1], shape[2]);
        let nothing = self.vocabulary.len() - 1;
        let mut decoder = lock(&self.decoder);
        let mut memory = [tensor(&[2, 1, 640], vec![0f32; 1280])?, tensor(&[2, 1, 640], vec![0f32; 1280])?];
        let (mut last, mut at, mut here) = (nothing, 0, 0);
        let mut pieces = Vec::new();
        while at < count {
            let row: Vec<f32> = (0..size).map(|k| rows[k * count + at]).collect();
            let inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = vec![
                ("encoder_outputs".into(), tensor(&[1, size, 1], row)?.into()),
                ("targets".into(), tensor(&[1, 1], vec![last as i32])?.into()),
                ("target_length".into(), tensor(&[1], vec![1i32])?.into()),
                ("input_states_1".into(), (&memory[0]).into()),
                ("input_states_2".into(), (&memory[1]).into()),
            ];
            let mut outputs = decoder.run(inputs).map_err(|e| anyhow!("{e}"))?;
            let (piece, forward, sure) = {
                let (_, scores) = output_numbers(&outputs["outputs"])?;
                let best = |scores: &[f32]| (0..scores.len()).fold(0, |best, n| if scores[n] > scores[best] { n } else { best });
                let mut piece = (0..=nothing).filter(|n| !strange[*n]).fold(nothing, |best, n| if scores[n] > scores[best] { n } else { best });
                // A quick "a", "the" or "are" sounds like "uh": where a word has a chance of one in ten, it is the word.
                // ("uh" is what gets cut, and a word cut is worse than an "uh" left in.)
                if self.vocabulary[piece] == "▁uh" {
                    let is_word = |n: &usize| !strange[*n] && self.vocabulary[*n].starts_with('▁') && !["▁uh", "▁um", "▁ah", "▁er", "▁em", "▁oh", "▁u"].contains(&self.vocabulary[*n].to_lowercase().as_str());
                    let word = (0..nothing).filter(is_word).max_by(|a, b| scores[*a].total_cmp(&scores[*b])).unwrap_or(piece);
                    if f64::from(scores[word] - scores[piece]).exp() >= 0.12 {
                        piece = word;
                    }
                }
                let sure = if piece == nothing { 0.0 } else { 1.0 / scores[..=nothing].iter().map(|v| f64::from(v - scores[piece]).exp()).sum::<f64>() };
                (piece, best(&scores[nothing + 1..]), sure) // forward: how many rows to go on, 0 to 4
            };
            if piece == nothing {
                at += forward.max(1);
                here = 0;
                continue;
            }
            pieces.push((piece, at as f64 * Self::FRAME, (at + forward.max(1)) as f64 * Self::FRAME, sure));
            last = piece;
            memory = ["output_states_1", "output_states_2"].map(|name| outputs.remove(name).expect("the decoder gives its memory"));
            // Several pieces can be said in one row, but not without end.
            here += 1;
            if forward > 0 || here >= 10 {
                at += forward.max(1);
                here = 0;
            }
        }
        Ok(pieces)
    }

    // The words in these parts of a sound, heard up to 20 seconds at a time, cut where it is quietest. voices: where
    // somebody speaks, when that is known. A language is written in its own letters: "stop" is no "стап".
    fn words(&self, audio: &[f32], parts: &[[usize; 2]], voices: Option<&[[usize; 2]]>, language: &str) -> Result<Vec<Word>> {
        let (cyrillic, greek) = (["bg", "ru", "uk"].contains(&language), language == "el");
        let foreign = |letter: char| matches!(letter, '\u{400}'..='\u{52F}') && !cyrillic || matches!(letter, '\u{370}'..='\u{3FF}') && !greek;
        let strange: Vec<bool> = self.vocabulary.iter().map(|piece| piece.contains(foreign)).collect();
        let mut words = Vec::new();
        for part in parts {
            words.extend(self.words_between(audio, *part, 20 * 16000, voices, &strange)?.into_iter().map(|(word, _)| word));
        }
        Ok(words)
    }

    // The words between two samples of a sound, heard at most `longest` samples at a time, and how sure each is. Now and
    // then the model writes nothing for seconds of clear speech, and hears it when it gets that stretch by itself: so
    // every stretch where somebody speaks but no words came out is heard again, in parts of half the length, down to 5 s.
    fn words_between(&self, audio: &[f32], [start, end]: [usize; 2], longest: usize, voices: Option<&[[usize; 2]]>, strange: &[bool]) -> Result<Vec<(Word, f64)>> {
        const SURE: f64 = 0.6; // of short sounds, and of what is heard the second time: speech is about 0.9 on average, words made up from noise under 0.6
        let seconds = |sample: usize| sample as f64 / 16000.0;
        let mut found = Vec::new();
        let mut from = start;
        while from < end {
            let to = if end - from <= longest { end } else { from + quietest_cut(&audio[from..from + longest * 19 / 20]) };
            let part = &audio[from..to];
            if loudest(part) < SILENT {
                from = to;
                continue;
            }
            // The model needs a second. Of a short sound on its own it can miss the word, or hear one in a laugh or a trumpet:
            // with other silence before it, it hears the word too, and what it is never sure of is none.
            let short = part.len() <= 5 * 16000 && voices.is_some_and(|voices| seconds_in(voices, [from, to]) >= 0.2);
            let (mut pieces, mut surest) = (Vec::new(), 0.0);
            for before in [0, 8000, 16000] {
                let mut sound = vec![0.0; before];
                sound.extend_from_slice(part);
                sound.resize(sound.len().max(16000), 0.0);
                let mut heard = self.pieces(&sound, strange)?;
                let early = before as f64 / 16000.0;
                heard.iter_mut().for_each(|(_, begin, stop, _)| (*begin, *stop) = ((*begin - early).max(0.0), (*stop - early).max(0.0)));
                let sure = heard.iter().map(|(.., sure)| sure).sum::<f64>() / heard.len().max(1) as f64;
                if sure > surest || !short {
                    (pieces, surest) = (heard, sure);
                }
                if surest >= SURE || !short {
                    break;
                }
            }
            if short && surest < SURE {
                pieces.clear();
            }
            let mut words: Vec<(Word, f64)> = Vec::new();
            for (piece, begin, stop, sure) in pieces {
                let text = &self.vocabulary[piece];
                if text.starts_with('<') {
                    continue; // not a word: <unk>, <|...|>
                }
                let (begin, stop) = ((seconds(from) + begin - 0.03).max(seconds(from)).min(seconds(to)), (seconds(from) + stop).min(seconds(to)));
                match words.last_mut().filter(|_| !text.starts_with('▁')) {
                    Some((word, least)) => {
                        word.word += text;
                        word.end = stop;
                        *least = least.min(sure);
                    }
                    None => words.push((Word { word: text.replace('▁', ""), start: begin, end: stop, speaker: None }, sure)),
                }
            }
            words.retain(|(word, _)| !word.word.is_empty());
            if longest > 5 * 16000 {
                let own: Vec<Word> = words.iter().map(|(word, _)| Word { start: word.start - seconds(from), end: word.end - seconds(from), ..word.clone() }).collect();
                for (first, last) in wordless_stretches(&own, part) {
                    let (first, last) = (from + first, from + last);
                    if voices.is_some_and(|voices| seconds_in(voices, [first, last]) < 1.0) {
                        continue; // music, noise or a breath
                    }
                    let again = self.words_between(audio, [first, last], longest / 2, voices, strange)?;
                    if again.iter().map(|(_, sure)| sure).sum::<f64>() >= SURE * again.len() as f64 {
                        words.extend(again);
                    }
                }
                words.sort_by(|a, b| a.0.start.total_cmp(&b.0.start));
            }
            found.extend(words);
            from = to;
        }
        Ok(found)
    }
}

// Sound quieter than this (-54 dB) is taken for silence.
const SILENT: f64 = 0.002;

// The level of the loudest 10 ms (16 kHz).
fn loudest(audio: &[f32]) -> f64 {
    audio.chunks(160).map(|part| (part.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / part.len() as f64).sqrt()).fold(0.0, f64::max)
}

// Where to cut a sound (16 kHz) in its second half: the middle of its quietest 0.2 seconds.
fn quietest_cut(audio: &[f32]) -> usize {
    let power: Vec<f64> = audio.chunks(160).map(|part| part.iter().map(|v| f64::from(*v).powi(2)).sum()).collect();
    let around = |i: usize| power[i..i + 20].iter().sum::<f64>();
    let best = (power.len() / 2..power.len() - 20).min_by(|a, b| around(*a).total_cmp(&around(*b))).unwrap_or(power.len() / 2);
    (best + 10) * 160
}

// ---------- Whisper inside joEdit ----------
// Whisper hears 30 seconds at a time as a log-mel picture of the sound (the encoder), then writes the text one token
// at a time (the decoder, greedy: always the most likely token). Word times come from where the decoder "looks" in
// the sound while writing each token (its cross-attention), lined up with dynamic time warping.
// This follows Transformers.js (which the TypeScript joEdit used) step by step, so the words match it.

// Whisper's languages: code and name.
const WHISPER_LANGUAGES: &[(&str, &str)] = &[
    ("en", "english"), ("zh", "chinese"), ("de", "german"), ("es", "spanish"), ("ru", "russian"), ("ko", "korean"),
    ("fr", "french"), ("ja", "japanese"), ("pt", "portuguese"), ("tr", "turkish"), ("pl", "polish"), ("ca", "catalan"),
    ("nl", "dutch"), ("ar", "arabic"), ("sv", "swedish"), ("it", "italian"), ("id", "indonesian"), ("hi", "hindi"),
    ("fi", "finnish"), ("vi", "vietnamese"), ("he", "hebrew"), ("uk", "ukrainian"), ("el", "greek"), ("ms", "malay"),
    ("cs", "czech"), ("ro", "romanian"), ("da", "danish"), ("hu", "hungarian"), ("ta", "tamil"), ("no", "norwegian"),
    ("th", "thai"), ("ur", "urdu"), ("hr", "croatian"), ("bg", "bulgarian"), ("lt", "lithuanian"), ("la", "latin"),
    ("mi", "maori"), ("ml", "malayalam"), ("cy", "welsh"), ("sk", "slovak"), ("te", "telugu"), ("fa", "persian"),
    ("lv", "latvian"), ("bn", "bengali"), ("sr", "serbian"), ("az", "azerbaijani"), ("sl", "slovenian"), ("kn", "kannada"),
    ("et", "estonian"), ("mk", "macedonian"), ("br", "breton"), ("eu", "basque"), ("is", "icelandic"), ("hy", "armenian"),
    ("ne", "nepali"), ("mn", "mongolian"), ("bs", "bosnian"), ("kk", "kazakh"), ("sq", "albanian"), ("sw", "swahili"),
    ("gl", "galician"), ("mr", "marathi"), ("pa", "punjabi"), ("si", "sinhala"), ("km", "khmer"), ("sn", "shona"),
    ("yo", "yoruba"), ("so", "somali"), ("af", "afrikaans"), ("oc", "occitan"), ("ka", "georgian"), ("be", "belarusian"),
    ("tg", "tajik"), ("sd", "sindhi"), ("gu", "gujarati"), ("am", "amharic"), ("yi", "yiddish"), ("lo", "lao"),
    ("uz", "uzbek"), ("fo", "faroese"), ("ht", "haitian creole"), ("ps", "pashto"), ("tk", "turkmen"), ("nn", "nynorsk"),
    ("mt", "maltese"), ("sa", "sanskrit"), ("lb", "luxembourgish"), ("my", "myanmar"), ("bo", "tibetan"), ("tl", "tagalog"),
    ("mg", "malagasy"), ("as", "assamese"), ("tt", "tatar"), ("haw", "hawaiian"), ("ln", "lingala"), ("ha", "hausa"),
    ("ba", "bashkir"), ("jw", "javanese"), ("su", "sundanese"),
];

// Other names people use for some languages.
const LANGUAGE_ALIASES: &[(&str, &str)] = &[
    ("burmese", "my"), ("valencian", "ca"), ("flemish", "nl"), ("haitian", "ht"), ("letzeburgesch", "lb"), ("pushto", "ps"),
    ("panjabi", "pa"), ("moldavian", "ro"), ("moldovan", "ro"), ("sinhalese", "si"), ("castilian", "es"),
];

// A language name or code ("french", "fr", "<|fr|>") as Whisper's code ("fr").
/// The code of a language ("nl") from its code or its English name.
pub fn whisper_language_code(language: &str) -> Result<String> {
    let mut language = language.to_lowercase();
    let by_name = WHISPER_LANGUAGES.iter().map(|(code, name)| (*name, *code)).chain(LANGUAGE_ALIASES.iter().copied()).find(|(name, _)| *name == language);
    if let Some((_, code)) = by_name {
        return Ok(code.to_string());
    }
    // Perhaps the special token itself.
    if let Some(found) = regex::Regex::new(r"^<\|([a-z]{2})\|>$").expect("pattern").captures(&language) {
        language = found[1].to_string();
    }
    if WHISPER_LANGUAGES.iter().any(|(code, _)| *code == language) {
        return Ok(language);
    }
    let known: Vec<&str> = WHISPER_LANGUAGES.iter().map(|(code, name)| if language.chars().count() == 2 { *code } else { *name }).collect();
    bail!("Language \"{language}\" is not supported. Must be one of: {}", serde_json::to_string(&known)?)
}

// The language name of a code ("en" -> "english").
fn language_name(code: &str) -> Option<&'static str> {
    WHISPER_LANGUAGES.iter().find(|(c, _)| *c == code).map(|(_, name)| *name)
}

/// Lock a model to run it (a panic elsewhere does not make it unusable).
pub fn lock(session: &Mutex<Session>) -> std::sync::MutexGuard<'_, Session> {
    session.lock().unwrap_or_else(|error| error.into_inner())
}

/// A tensor for ONNX Runtime from a shape and numbers.
pub fn tensor<T: ort::value::PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static>(shape: &[usize], data: Vec<T>) -> Result<DynValue> {
    let shape: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
    Ok(Tensor::from_array((shape, data)).map_err(|e| anyhow!("{e}"))?.into_dyn())
}

// The numbers of a model's output, and its shape.
fn output_numbers(value: &DynValue) -> Result<(Vec<usize>, &[f32])> {
    let (shape, data) = value.try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
    Ok((shape.iter().map(|&d| d.max(0) as usize).collect(), data))
}

// Run a model with named inputs and give back the outputs asked for (by name).
fn run_model(session: &Mutex<Session>, inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)>, wanted: &[&str]) -> Result<Vec<DynValue>> {
    let mut session = lock(session);
    let mut outputs = session.run(inputs).map_err(|e| anyhow!("{e}"))?;
    wanted.iter().map(|name| outputs.remove(*name).with_context(|| format!("The model has no \"{name}\" output."))).collect()
}

// A numbers setting from a model's JSON files.
fn setting(json: &Value, key: &str) -> Option<f64> {
    json.get(key).and_then(Value::as_f64)
}

fn token_list(json: &Value, key: &str) -> Vec<i64> {
    json.get(key).and_then(Value::as_array).map(|list| list.iter().filter_map(Value::as_i64).collect()).unwrap_or_default()
}

/// Mel filters (Transformers.js mel_filter_bank): one row per filter, over the FFT's frequency bins.
/// The mel scale is librosa's ("slaney"). even: a wide filter weighs as much as a narrow one (Whisper and CLAP).
fn mel_filter_bank(bins: usize, filters: usize, min_hz: f64, max_hz: f64, rate: f64, even: bool) -> Vec<Vec<f32>> {
    let hz_to_mel = |hz: f64| if hz >= 1000.0 { 15.0 + (hz / 1000.0).ln() * (27.0 / 6.4f64.ln()) } else { 3.0 * hz / 200.0 };
    let mel_to_hz = |mel: f64| if mel >= 15.0 { 1000.0 * ((6.4f64.ln() / 27.0) * (mel - 15.0)).exp() } else { 200.0 * mel / 3.0 };
    let linspace = |start: f64, end: f64, count: usize| -> Vec<f64> {
        let step = (end - start) / (count - 1) as f64;
        (0..count).map(|i| start + step * i as f64).collect()
    };
    let filter_hz: Vec<f64> = linspace(hz_to_mel(min_hz), hz_to_mel(max_hz), filters + 2).into_iter().map(mel_to_hz).collect();
    let fft_hz = linspace(0.0, (rate / 2.0).floor(), bins);
    (0..filters)
        .map(|i| {
            let enorm = if even { 2.0 / (filter_hz[i + 2] - filter_hz[i]) } else { 1.0 };
            fft_hz
                .iter()
                .map(|hz| {
                    let down = -(filter_hz[i] - hz) / (filter_hz[i + 1] - filter_hz[i]);
                    let up = (filter_hz[i + 2] - hz) / (filter_hz[i + 2] - filter_hz[i + 1]);
                    (down.min(up).max(0.0) * enorm) as f32
                })
                .collect()
        })
        .collect()
}

/// A periodic Hann window.
fn hann_window(length: usize) -> Vec<f64> {
    (0..length).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / length as f64).cos()).collect()
}

/// Spectrogram through mel filters (Transformers.js `spectrogram`): frames centred on every `hop` samples (the sound
/// mirrored at both ends). strength: what to add up, from each frequency's power (the power itself, or its root).
/// Answers how many frames and frames × filters numbers.
fn mel_spectrogram(waveform: &[f32], window: &[f64], hop: usize, filters: &[Vec<f32>], strength: fn(f32) -> f32) -> (usize, Vec<f32>) {
    let size = window.len();
    let pad = size / 2;
    // Mirror the sound at both ends so the first and last frames are centred on real sound.
    let last = waveform.len().saturating_sub(1).max(1);
    let reflect = |i: usize| (((i + last) % (2 * last)) as i64 - last as i64).unsigned_abs() as usize;
    let mut padded = vec![0f32; waveform.len() + 2 * pad];
    padded[pad..pad + waveform.len()].copy_from_slice(waveform);
    for i in 1..=pad {
        padded[pad - i] = waveform.get(reflect(i)).copied().unwrap_or(0.0);
        padded[waveform.len() - 1 + pad + i] = waveform.get(reflect(last.saturating_sub(i))).copied().unwrap_or(0.0);
    }
    let frames = (padded.len().saturating_sub(size)) / hop + 1;
    let bins = size / 2 + 1;
    let fft = rustfft::FftPlanner::<f64>::new().plan_fft_forward(size);
    // Each filter only covers a few bins: only those are added up (the same sums, far fewer steps).
    let ranges: Vec<(usize, usize)> = filters
        .iter()
        .map(|filter| {
            let first = filter.iter().position(|w| *w != 0.0).unwrap_or(0);
            let last = filter.iter().rposition(|w| *w != 0.0).map_or(0, |l| l + 1);
            (first, last.max(first))
        })
        .collect();
    // A few seconds at a time on every processor core.
    const TOGETHER: usize = 256;
    let mut mel = vec![0f32; frames * filters.len()];
    mel.par_chunks_mut(TOGETHER * filters.len()).enumerate().for_each(|(n, part)| {
        let mut buffer = vec![rustfft::num_complex::Complex::new(0.0, 0.0); size];
        let mut scratch = vec![rustfft::num_complex::Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        let mut power = vec![0f32; bins];
        for (k, row) in part.chunks_mut(filters.len()).enumerate() {
            let from = (n * TOGETHER + k) * hop;
            for ((slot, sample), weight) in buffer.iter_mut().zip(&padded[from..from + size]).zip(window) {
                *slot = rustfft::num_complex::Complex::new(f64::from(*sample) * weight, 0.0);
            }
            fft.process_with_scratch(&mut buffer, &mut scratch);
            for (value, bin) in power.iter_mut().zip(&buffer) {
                *value = strength(bin.norm_sqr() as f32);
            }
            for ((value, filter), &(first, last)) in row.iter_mut().zip(filters).zip(&ranges) {
                let sum: f64 = filter[first..last].iter().zip(&power[first..last]).map(|(w, p)| f64::from(*w) * f64::from(*p)).sum();
                *value = (sum as f32).max(1e-10);
            }
        }
    });
    (frames, mel)
}

// Transformers.js tests punctuation with a global regex, which remembers where its last match ended: right after a
// match, the next test always fails. Kept so the words and their times come out exactly the same.
struct Punctuation {
    pattern: regex::Regex,
    matched_last: bool,
}

impl Punctuation {
    fn new() -> Punctuation {
        let pattern = regex::Regex::new(r"^[\p{P}\x21-\x2F\x3A-\x40\x5B-\x60\x7B-\x7E]+$").expect("pattern");
        Punctuation { pattern, matched_last: false }
    }

    fn test(&mut self, text: &str) -> bool {
        let hit = !self.matched_last && self.pattern.is_match(text);
        self.matched_last = hit;
        hit
    }
}

// Spaces Transformers.js takes out when turning tokens back into text ("Hello ." -> "Hello.").
fn clean_up_tokenization(text: &str) -> String {
    text.replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" ,", ",")
        .replace(" ' ", "'")
        .replace(" n't", "n't")
        .replace(" 'm", "'m")
        .replace(" 's", "'s")
        .replace(" 've", "'ve")
        .replace(" 're", "'re")
}

// A start and end time of one token (the end is None only for the very last one).
type TokenTime = (f64, Option<f64>);

// What Whisper wrote for one 30 s piece of sound: its tokens, their times, and [length, overlap before, overlap after] in seconds.
struct HeardPiece {
    tokens: Vec<i64>,
    times: Vec<f64>,
    stride: [f64; 3],
}

// A word (or piece of one) Whisper heard, and when.
struct HeardWord {
    text: String,
    start: f64,
    end: Option<f64>,
}

// A loaded Whisper model and its settings.
struct Whisper {
    encoder: Arc<Mutex<Session>>,
    decoder: Arc<Mutex<Session>>,
    tokenizer: Tokenizer,
    special: HashSet<i64>,    // the special tokens (<|endoftext|>, <|en|>, <|transcribe|> ...)
    mels: usize,              // mel filters (80, or 128 for turbo)
    hop: usize,               // samples between frames (160 = 10 ms)
    samples: usize,           // samples in 30 seconds
    filters: Vec<Vec<f32>>,   // the mel filters
    window: Vec<f64>,         // the FFT window
    positions: usize,         // encoder positions (1500: one per 20 ms)
    median_width: usize,      // smoothing of the attention before lining up times
    start_token: i64,         // <|startoftranscript|>
    end_token: i64,           // <|endoftext|>
    no_timestamps: i64,       // <|notimestamps|> (the timestamp tokens come right after it)
    no_speech: Option<i64>,   // <|nospeech|>: how likely it is that nobody speaks (read at the first position)
    suppress: Vec<i64>,       // tokens never written
    begin_suppress: Vec<i64>, // tokens never written first
    alignment_heads: Vec<(usize, usize)>, // [layer, head] of the attention that follows the sound best
    languages: Vec<(String, i64)>,        // "<|en|>" -> token, in the model's order
    transcribe_token: i64,
    multilingual: bool,
    max_length: usize, // most tokens in one pass
}

/// Whether `transcribe` can run here with this size of the model; the error names what to install.
pub fn require_whisper(size: &str) -> Result<()> {
    if let Some((_, name)) = WHISPER_MODELS.iter().find(|(s, _)| *s == size) {
        require_model(name)?;
    }
    require_add_on("onnxruntime").map(|_| ())
}

// Load a Whisper size once per run.
fn whisper(size: &str) -> Result<Arc<Whisper>> {
    let Some((_, name)) = WHISPER_MODELS.iter().find(|(s, _)| *s == size) else {
        bail!("Unknown model \"{size}\". Models: {}", WHISPER_MODELS.iter().map(|(s, _)| *s).collect::<Vec<_>>().join(", "));
    };
    let folder = require_model(name)?;
    load_model(&format!("whisper:{size}"), || {
        let read = |file: &str| read_json(&path_string(folder.join(file)));
        let (config, generation, preprocessor) = (read("config.json")?, read("generation_config.json")?, read("preprocessor_config.json")?);
        // The generation settings win over the model's own (like Transformers.js).
        let both = |key: &str| generation.get(key).filter(|v| !v.is_null()).or_else(|| config.get(key)).cloned().unwrap_or(Value::Null);
        let number = |json: &Value, key: &str, fallback: f64| setting(json, key).unwrap_or(fallback);
        let tokenizer = Tokenizer::from_file(folder.join("tokenizer.json")).map_err(|e| anyhow!("Could not read the Whisper tokenizer: {e}"))?;
        let special: HashSet<i64> = tokenizer.get_added_tokens_decoder().into_iter().filter(|(_, t)| t.special).map(|(id, _)| i64::from(id)).collect();
        let no_timestamps = tokenizer.token_to_id("<|notimestamps|>").map(i64::from).unwrap_or(number(&generation, "no_timestamps_token_id", 50363.0) as i64);
        let n_fft = number(&preprocessor, "n_fft", 400.0) as usize;
        let mels = number(&preprocessor, "feature_size", 80.0) as usize;
        let rate = number(&preprocessor, "sampling_rate", 16000.0);
        let heads = both("alignment_heads");
        let alignment_heads = heads.as_array().map(|list| list.iter().filter_map(|p| Some((p.get(0)?.as_u64()? as usize, p.get(1)?.as_u64()? as usize))).collect()).unwrap_or_default();
        let languages = generation.get("lang_to_id").and_then(Value::as_object).map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_i64()?))).collect()).unwrap_or_default();
        // The encoder stays exact (good word times, except turbo, which is huge); the decoder is compressed (fast, same words).
        let encoder_file = if size == "turbo" { "onnx/encoder_model_q4.onnx" } else { "onnx/encoder_model.onnx" };
        Ok(Whisper {
            encoder: onnx_model(name, encoder_file)?,
            decoder: onnx_model(name, "onnx/decoder_model_merged_q4.onnx")?,
            special,
            mels,
            hop: number(&preprocessor, "hop_length", 160.0) as usize,
            samples: number(&preprocessor, "n_samples", 480000.0) as usize,
            filters: mel_filter_bank(n_fft / 2 + 1, mels, 0.0, 8000.0, rate, true),
            window: hann_window(n_fft),
            positions: number(&config, "max_source_positions", 1500.0) as usize,
            median_width: number(&config, "median_filter_width", 7.0) as usize,
            start_token: both("decoder_start_token_id").as_i64().unwrap_or(50258),
            end_token: both("eos_token_id").as_i64().unwrap_or(50257),
            no_timestamps,
            no_speech: tokenizer.token_to_id("<|nospeech|>").or_else(|| tokenizer.token_to_id("<|nocaptions|>")).map(i64::from),
            suppress: token_list(&generation, "suppress_tokens"),
            begin_suppress: token_list(&generation, "begin_suppress_tokens"),
            alignment_heads,
            languages,
            transcribe_token: generation.pointer("/task_to_id/transcribe").and_then(Value::as_i64).unwrap_or(50359),
            multilingual: both("is_multilingual").as_bool().unwrap_or(true),
            max_length: both("max_length").as_u64().unwrap_or(448) as usize,
            tokenizer,
        })
    })
}

impl Whisper {
    // The first timestamp token (<|0.00|>); each next one is 0.02 s later.
    fn timestamp_begin(&self) -> i64 {
        self.no_timestamps + 1
    }

    // Tokens as text, the way Transformers.js decodes them (special tokens kept, spaces before punctuation removed).
    fn decode(&self, ids: &[i64]) -> String {
        if ids.is_empty() {
            return String::new();
        }
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        clean_up_tokenization(&self.tokenizer.decode(&ids, false).unwrap_or_default())
    }

    // Like decode, but timestamp tokens become "<|1.24|>".
    fn decode_with_timestamps(&self, ids: &[i64]) -> String {
        let mut text = String::new();
        let mut group = Vec::new();
        for &id in ids {
            if id >= self.timestamp_begin() {
                text += &self.decode(&group);
                group.clear();
                text += &format!("<|{}|>", to_fixed((id - self.timestamp_begin()) as f64 * 0.02, 2));
            } else {
                group.push(id);
            }
        }
        text + &self.decode(&group)
    }

    /// The log-mel picture of 30 s of sound from frame `seek` (silence after its end): mels × 3000 numbers, one frame
    /// every 10 ms. log10, at most 8 (80 dB) below the loudest moment, scaled to about -1..1.
    fn window(&self, audio: &[f32], seek: usize) -> Vec<f32> {
        let mut sound = audio[(seek * self.hop).min(audio.len())..((seek * self.hop) + self.samples).min(audio.len())].to_vec();
        sound.resize(self.samples, 0.0);
        let (_, mel) = mel_spectrogram(&sound, &self.window, self.hop, &self.filters, |power| power);
        let frames = 2 * self.positions;
        let mut numbers = vec![0f32; self.mels * frames];
        for (f, row) in mel.chunks(self.mels).take(frames).enumerate() {
            for (m, value) in row.iter().enumerate() {
                numbers[m * frames + f] = value.log10();
            }
        }
        let threshold = numbers.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
        numbers.iter_mut().for_each(|v| *v = (v.max(threshold) + 4.0) / 4.0);
        numbers
    }

    // The encoder's picture of the sound (mels × frames features).
    fn encode(&self, features: &[f32]) -> Result<DynValue> {
        let frames = features.len() / self.mels;
        let input = tensor(&[1, self.mels, frames], features.to_vec())?;
        Ok(run_model(&self.encoder, vec![("input_features".into(), input.into())], &["last_hidden_state"])?.remove(0))
    }

    // The decoder's memory before the first token: every past_key_values input, empty.
    fn empty_past(&self, decoder: &Session) -> Result<Vec<(String, DynValue)>> {
        let mut past = Vec::new();
        for input in decoder.inputs() {
            if !input.name().starts_with("past_key_values.") {
                continue;
            }
            let ValueType::Tensor { shape, .. } = input.dtype() else { continue };
            // [batch, heads, length, size]: one sound, no tokens yet.
            let dims: Vec<usize> = shape.iter().enumerate().map(|(n, &d)| if d >= 0 { d as usize } else if n == 0 { 1 } else { 0 }).collect();
            past.push((input.name().to_string(), tensor::<f32>(&dims, Vec::new())?));
        }
        Ok(past)
    }

    // Run the decoder once: logits of the last position, the logits of the first position (<|startoftranscript|>,
    // where Whisper says which language it hears and how likely it is that nobody speaks), the cross-attention of
    // every layer, and the new memory.
    #[allow(clippy::type_complexity)]
    fn decoder_step(
        &self,
        ids: &[i64],
        encoded: &DynValue,
        past: Vec<(String, DynValue)>,
        first: bool,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<(usize, Vec<usize>, Vec<f32>)>, Vec<(String, DynValue)>)> {
        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = vec![
            ("input_ids".into(), tensor(&[1, ids.len()], ids.to_vec())?.into()),
            ("encoder_hidden_states".into(), encoded.into()),
            ("use_cache_branch".into(), tensor(&[1], vec![!first])?.into()),
        ];
        for (name, value) in &past {
            inputs.push((name.as_str().into(), value.into()));
        }
        let layers: HashSet<usize> = self.alignment_heads.iter().map(|(layer, _)| *layer).collect();
        let mut session = lock(&self.decoder);
        let outputs = session.run(inputs).map_err(|e| anyhow!("{e}"))?;
        let (shape, logits) = output_numbers(&outputs["logits"])?;
        let vocabulary = shape[2];
        let last_logits = logits[logits.len() - vocabulary..].to_vec();
        let start_logits = logits[..vocabulary].to_vec();
        let mut attentions = Vec::new();
        for layer in layers {
            let (shape, data) = output_numbers(&outputs[format!("cross_attentions.{layer}")])?;
            attentions.push((layer, shape, data.to_vec()));
        }
        // The memory for the next step. The sound's part (encoder) is made once, by the first step, and kept.
        let mut old = past;
        let mut next = Vec::new();
        for (name, value) in outputs {
            let Some(rest) = name.strip_prefix("present") else { continue };
            let past_name = format!("past_key_values{rest}");
            match old.iter().position(|(n, _)| *n == past_name) {
                Some(at) if !first && name.contains("encoder") => next.push(old.swap_remove(at)),
                _ => next.push((past_name, value)),
            }
        }
        Ok((last_logits, start_logits, attentions, next))
    }

    // How likely (0..1) it is that nobody speaks, from the logits of the first position.
    fn no_speech_probability(&self, start_logits: &[f32]) -> f64 {
        let Some(token) = self.no_speech else { return 0.0 };
        let max = start_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = start_logits.iter().map(|&s| (f64::from(s) - f64::from(max)).exp()).sum();
        (f64::from(start_logits[token as usize]) - f64::from(max)).exp() / sum
    }

    /// Which language is spoken (e.g. "en", "fr"), and how sure that is (0..1). Whisper guesses from 30 seconds; a song or
    /// noise at the start would give a wrong guess for the whole file, so up to 5 windows spread over the sound are
    /// heard, the middle first, until one is clear. Each guess counts as much as it sounds like speech.
    fn detect_language(&self, audio: &[f32]) -> Result<(String, f64)> {
        let segment = 2 * self.positions;
        let windows = audio.len().div_ceil(self.hop * segment).max(1);
        let mut picks: Vec<usize> = [2, 1, 3, 0, 4].iter().map(|k| k * (windows - 1) / 4).collect();
        let mut seen = HashSet::new();
        picks.retain(|pick| seen.insert(*pick));
        let mut votes: Vec<f64> = vec![0.0; self.languages.len()];
        let mut sure: f64 = 0.0;
        for pick in picks {
            let from = pick * segment * self.hop;
            if loudest(&audio[from.min(audio.len())..(from + self.samples).min(audio.len())]) < SILENT {
                continue;
            }
            let encoded = self.encode(&self.window(audio, pick * segment))?;
            let past = self.empty_past(&lock(&self.decoder))?;
            let (logits, start, _, _) = self.decoder_step(&[self.start_token], &encoded, past, true)?;
            let speech = 1.0 - self.no_speech_probability(&start);
            // The languages' chances (softmax over the language tokens only), weighted by how much it is speech.
            let max = self.languages.iter().map(|(_, id)| logits[*id as usize]).fold(f32::NEG_INFINITY, f32::max);
            let chances: Vec<f64> = self.languages.iter().map(|(_, id)| (f64::from(logits[*id as usize]) - f64::from(max)).exp()).collect();
            let total: f64 = chances.iter().sum();
            for (vote, chance) in votes.iter_mut().zip(&chances) {
                *vote += speech.powi(2) * chance / total + 1e-9 * chance / total;
            }
            sure = sure.max(speech / total);
            if speech / total > 0.8 {
                break;
            }
        }
        let best = index_of_max(&votes);
        let code = self.languages.get(best).map_or("en".to_string(), |(token, _)| token.trim_start_matches("<|").trim_end_matches("|>").to_string());
        Ok((code, sure))
    }

    // The rules for the next token (Transformers.js logits processors): some tokens are never written, timestamps
    // come in pairs, and a timestamp is written when all timestamps together are likelier than any word.
    fn next_token(&self, ids: &[i64], scores: &mut [f32], begin: usize) -> i64 {
        let timestamp_begin = self.timestamp_begin() as usize;
        for &token in &self.suppress {
            scores[token as usize] = f32::NEG_INFINITY;
        }
        if ids.len() == begin {
            for &token in &self.begin_suppress {
                scores[token as usize] = f32::NEG_INFINITY;
            }
        }
        // Timestamps.
        scores[self.no_timestamps as usize] = f32::NEG_INFINITY;
        if ids.len() == begin {
            scores[..timestamp_begin].fill(f32::NEG_INFINITY); // the first token is a timestamp
        } else {
            let written = &ids[begin..];
            let is_timestamp = |token: i64| token >= timestamp_begin as i64;
            let last_was_timestamp = written.last().is_some_and(|t| is_timestamp(*t));
            let penultimate_was_timestamp = written.len() < 2 || is_timestamp(written[written.len() - 2]);
            if last_was_timestamp {
                if penultimate_was_timestamp {
                    scores[timestamp_begin..].fill(f32::NEG_INFINITY); // has to be text
                } else {
                    scores[..self.end_token as usize].fill(f32::NEG_INFINITY); // cannot be text
                }
            }
            // log softmax, as 32-bit numbers like Transformers.js.
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_sum = scores.iter().map(|&s| (f64::from(s) - f64::from(max)).exp()).sum::<f64>().ln();
            let log_probs: Vec<f32> = scores.iter().map(|&s| (f64::from(s) - f64::from(max) - log_sum) as f32).collect();
            let timestamp_log_prob = log_probs[timestamp_begin..].iter().map(|&p| f64::from((f64::from(p).exp()) as f32)).sum::<f64>().ln();
            let max_text = log_probs[..timestamp_begin].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if timestamp_log_prob > f64::from(max_text) {
                scores[..timestamp_begin].fill(f32::NEG_INFINITY);
            }
        }
        if ids.len() == begin {
            for &token in &self.begin_suppress {
                scores[token as usize] = f32::NEG_INFINITY;
            }
        }
        // Greedy: the most likely token (the first one on a tie).
        let mut best = 0;
        for (n, score) in scores.iter().enumerate() {
            if *score > scores[best] {
                best = n;
            }
        }
        best as i64
    }

    // One pass of the decoder over 30 s of features: the tokens (starting with `init`), and the cross-attention
    // rows of the alignment heads (for each head, one row per decoder input position, one number per sound frame).
    // Also how sure Whisper was: the chance that nobody speaks (at the first position) and the average log
    // probability of the tokens it wrote (low = guessing).
    #[allow(clippy::type_complexity)]
    fn generate(&self, features: &[f32], init: &[i64]) -> Result<(Vec<i64>, Vec<Vec<Vec<f32>>>, f64, f64)> {
        let encoded = self.encode(features)?;
        let mut past = self.empty_past(&lock(&self.decoder))?;
        let mut ids = init.to_vec();
        let mut heads: Vec<Vec<Vec<f32>>> = vec![Vec::new(); self.alignment_heads.len()];
        let mut first = true;
        let (mut no_speech, mut log_sum) = (0.0, 0.0);
        loop {
            let input = if first { ids.clone() } else { vec![ids[ids.len() - 1]] };
            let (mut logits, start, attentions, next_past) = self.decoder_step(&input, &encoded, std::mem::take(&mut past), first)?;
            if first {
                no_speech = self.no_speech_probability(&start);
            }
            for (h, (layer, head)) in self.alignment_heads.iter().enumerate() {
                let Some((_, shape, data)) = attentions.iter().find(|(l, _, _)| l == layer) else { continue };
                // [batch, heads, positions, frames]
                let (rows, frames) = (shape[2], shape[3]);
                for r in 0..rows {
                    let at = (head * rows + r) * frames;
                    heads[h].push(data[at..at + frames].to_vec());
                }
            }
            past = next_past;
            first = false;
            let token = self.next_token(&ids, &mut logits, init.len());
            // The token's log probability among the allowed ones.
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_total = logits.iter().map(|&s| (f64::from(s) - f64::from(max)).exp()).sum::<f64>().ln();
            log_sum += f64::from(logits[token as usize]) - f64::from(max) - log_total;
            ids.push(token);
            if ids.len() >= self.max_length || token == self.end_token {
                break;
            }
        }
        let written = (ids.len() - init.len()).max(1) as f64;
        Ok((ids, heads, no_speech, log_sum / written))
    }

    // The time of every token (seconds; 0 for the `init` tokens), from where the alignment heads look in the sound:
    // normalized, smoothed, averaged, then lined up with dynamic time warping (Transformers.js _extract_token_timestamps).
    fn token_timestamps(&self, heads: &[Vec<Vec<f32>>], frames: usize, init: usize, length: usize) -> Vec<f32> {
        let mut smoothed: Vec<Vec<Vec<f32>>> = Vec::new();
        for rows in heads {
            let count = rows.len() as f64;
            let columns = rows.first().map(|r| r.len().min(frames)).unwrap_or(0);
            let mean: Vec<f32> = (0..columns).map(|c| (rows.iter().map(|r| f64::from(r[c])).sum::<f64>() / count) as f32).collect();
            let std: Vec<f32> = (0..columns).map(|c| (rows.iter().map(|r| (f64::from(r[c]) - f64::from(mean[c])).powi(2)).sum::<f64>() / count).sqrt() as f32).collect();
            smoothed.push(
                rows.iter()
                    .map(|row| {
                        let normal: Vec<f32> = (0..columns).map(|c| ((f64::from(row[c]) - f64::from(mean[c])) / f64::from(std[c])) as f32).collect();
                        median_filter(&normal, self.median_width)
                    })
                    .collect(),
            );
        }
        // Skip the init tokens, and average the heads.
        let rows = if smoothed.is_empty() { 0 } else { heads[0].len() };
        let matrix: Vec<Vec<f32>> = (init..rows)
            .map(|r| {
                let columns = smoothed[0][r].len();
                (0..columns).map(|c| -((smoothed.iter().map(|h| f64::from(h[r][c])).sum::<f64>() / smoothed.len() as f64) as f32)).collect()
            })
            .collect();
        let mut times = vec![0f32; length];
        if matrix.is_empty() || matrix[0].is_empty() {
            return times;
        }
        let (text, time) = dynamic_time_warping(&matrix);
        // A token starts where the path first reaches its row.
        let mut jumps: Vec<f64> = Vec::new();
        for i in 0..text.len() {
            if i == 0 || text[i] != text[i - 1] {
                jumps.push(time[i] as f64 * 0.02);
            }
        }
        let mut padded = vec![0.0; init];
        padded.extend(&jumps);
        if let Some(last) = jumps.last() {
            padded.push(*last);
        }
        for (slot, value) in times.iter_mut().zip(padded) {
            *slot = value as f32;
        }
        times
    }

    /// Speech to words with times, the way openai-whisper reads long sound: 30 s from `seek`, keep every finished
    /// segment, go on from where the last one ended (so nothing is heard twice and no sentence is lost between
    /// windows), until the end. A window where Whisper is sure nobody speaks and unsure of what it wrote (music,
    /// tones, noise: where it invents "you" or "Thank you."), or where it repeats itself, gives no words.
    fn words(&self, audio: &[f32], language: &str) -> Result<Vec<Word>> {
        let mut init = vec![self.start_token];
        if self.multilingual {
            let token = format!("<|{}|>", whisper_language_code(language)?);
            let Some((_, id)) = self.languages.iter().find(|(name, _)| *name == token) else { bail!("This Whisper model does not know {token}.") };
            init.extend([*id, self.transcribe_token]);
        }
        let timestamp_begin = self.timestamp_begin();
        let segment = 2 * self.positions; // 3000 frames = 30 s
        let audio_frames = audio.len().div_ceil(self.hop);
        let mut words: Vec<HeardWord> = Vec::new();
        let mut seek = 0;
        while seek < audio_frames {
            let end = (seek + segment).min(audio_frames);
            // Silence (under -54 dBFS everywhere): nothing to hear, and Whisper invents words in silence.
            let sound = &audio[seek * self.hop..(end * self.hop).min(audio.len())];
            let Some(first) = sound.chunks(self.hop).position(|part| loudest(part) >= SILENT) else {
                seek = end;
                continue;
            };
            // Silence first: start hearing just before the sound, so more of it fits.
            if first > 100 {
                seek += first - 20;
                continue;
            }
            let (sequence, heads, no_speech, avg_logprob) = self.generate(&self.window(audio, seek), &init)?;
            let mut generated = sequence[init.len()..].to_vec();
            // A token's time is where Whisper looks while it chooses it: with the token before it as its input.
            let token_times: Vec<f64> = self.token_timestamps(&heads, (end - seek) / 2, init.len() - 1, sequence.len())[init.len() - 1..].iter().map(|t| f64::from(*t)).collect();
            if generated.last() == Some(&self.end_token) {
                generated.pop();
            }
            // Where to go on from: after the last pair of timestamps (a finished segment), or the end of this part.
            let is_timestamp: Vec<bool> = generated.iter().map(|t| *t >= timestamp_begin).collect();
            let n = generated.len();
            let single_timestamp_ending = n >= 2 && is_timestamp[n - 1] && !is_timestamp[n - 2];
            let boundaries: Vec<usize> = (0..n.saturating_sub(1)).filter(|&i| is_timestamp[i] && is_timestamp[i + 1]).map(|i| i + 1).collect();
            let mut keep = n;
            let mut advance = end - seek;
            if let Some(&last) = boundaries.last()
                && !single_timestamp_ending
            {
                // Ends mid-segment: go on from the last finished segment, and drop the unfinished one.
                let position = (generated[last - 1] - timestamp_begin) as usize;
                advance = position * 2;
                keep = last;
            }
            if advance == 0 {
                advance = end - seek;
            }
            let text: Vec<i64> = generated[..keep].iter().copied().filter(|t| *t < self.end_token).collect();
            // openai-whisper's rules: no speech when it is likely silent and the words are a guess; a text that
            // repeats itself over and over is a loop, not speech.
            // (A little stricter than openai-whisper's 0.6: music under a promo said "Thank you." at 0.55 and -1.17;
            // real speech, even noisy or quiet, scored under 0.1 and above -0.8.) Whisper's favourite inventions
            // ("Thank you.", "you") count as no speech whenever it was not sure there was speech.
            let said = self.decode(&text).trim().to_lowercase();
            let invented = no_speech > 0.3 && HALLUCINATIONS.contains(&said.trim_end_matches(['.', '!', '?', '。', '！', '？']));
            let hallucinated = (no_speech > 0.4 && avg_logprob < -1.0) || (no_speech > 0.85 && avg_logprob < -0.5) || looping(&text) || invented || !said.chars().any(char::is_alphanumeric);
            if !hallucinated && keep > 0 {
                let piece = HeardPiece { tokens: generated[..keep].to_vec(), times: token_times[..keep].iter().map(|t| round(*t)).collect(), stride: [(end - seek) as f64 / 100.0, 0.0, 0.0] };
                let offset = seek as f64 * self.hop as f64 / 16000.0;
                for mut word in self.decode_asr(&[piece], 30.0 / self.positions as f64, language) {
                    word.start = round(word.start + offset);
                    word.end = word.end.map(|e| round(e + offset));
                    // Never back in time (a word heard twice at a window's edge is kept once).
                    let last_end = words.last().map_or(0.0, |w| w.end.unwrap_or(w.start));
                    if word.start >= last_end - 0.1 || !word.text.starts_with(char::is_whitespace) {
                        words.push(word);
                    }
                }
            }
            seek += advance;
        }
        // A piece without a space in front continues the word before it ("word" + "-level", "aujourd" + "'hui"). Where
        // nobody writes spaces, a "word" is a short run of characters: up to a comma, a pause, or (Japanese) the next
        // character after hiragana, where a phrase mostly starts.
        let longest = match language {
            "zh" => 4,
            "ja" => 8,
            "th" | "lo" | "my" => 12,
            _ => usize::MAX,
        };
        let is_hiragana = |letter: char| matches!(letter, '\u{3041}'..='\u{309F}');
        let continues = |last: &Word, text: &str, start: f64| {
            longest == usize::MAX
                || !text.chars().any(char::is_alphanumeric)
                || !(last.word.ends_with(['。', '、', '！', '？', '，', '.', ',', '!', '?'])
                    || start - last.end > 0.2
                    || last.word.chars().count() + text.chars().count() > longest
                    || (last.word.ends_with(is_hiragana) && !text.starts_with(is_hiragana)))
        };
        let mut whole: Vec<Word> = Vec::new();
        for piece in words.iter().filter(|piece| !piece.text.trim().is_empty()) {
            let (text, end) = (piece.text.trim(), piece.end.unwrap_or(piece.start));
            match whole.last_mut().filter(|last| !piece.text.starts_with(char::is_whitespace) && continues(last, text, piece.start)) {
                Some(last) => {
                    last.word += text;
                    last.end = end;
                }
                None => whole.push(Word { word: text.to_string(), start: piece.start, end, speaker: None }),
            }
        }
        Ok(whole)
    }

    // Transformers.js WhisperTokenizer._decode_asr for word timestamps: walk the tokens of every piece, cut text at
    // timestamp pairs, join overlapping pieces where they agree, and group tokens into words with times.
    fn decode_asr(&self, pieces: &[HeardPiece], time_precision: f64, language: &str) -> Vec<HeardWord> {
        let mut punctuation = Punctuation::new();
        let timestamp_begin = self.timestamp_begin();
        let timestamp_end = timestamp_begin + 1500; // 30.00 s
        let mut last_language = language_name(language);
        let mut words = Vec::new();
        let mut chunk_start: Option<f64> = None;
        let mut time_offset = 0.0;
        let mut previous_tokens: Vec<Vec<i64>> = Vec::new();
        let mut previous_times: Vec<Vec<TokenTime>> = Vec::new();
        let mut skip = false;
        for piece in pieces {
            let [length, stride_left, stride_right] = piece.stride;
            let tokens = &piece.tokens;
            // Timestamps inside the overlaps are not cut on: they are resolved by the next piece.
            let mut last_timestamp: Option<i64> = None;
            let mut first_timestamp = timestamp_begin as f64;
            time_offset -= stride_left;
            let right_stride_start = length - stride_right;
            if stride_left != 0.0 {
                first_timestamp = stride_left / time_precision + timestamp_begin as f64;
            }
            if stride_right != 0.0 {
                for &token in tokens.iter().rev() {
                    if token >= timestamp_begin {
                        if last_timestamp.is_some() && (token - timestamp_begin) as f64 * time_precision < right_stride_start {
                            break;
                        }
                        last_timestamp = Some(token);
                    }
                }
            }
            let mut current_tokens: Vec<i64> = Vec::new();
            let mut current_times: Vec<TokenTime> = Vec::new();
            for (i, &token) in tokens.iter().enumerate() {
                if self.special.contains(&token) {
                    // A language token says which language follows; other special tokens are skipped.
                    let text: Vec<char> = self.decode(&[token]).chars().collect();
                    let code: String = text.get(2..text.len().saturating_sub(2)).unwrap_or_default().iter().collect();
                    if let Some(language) = language_name(&code) {
                        last_language = Some(language);
                    }
                } else if token >= timestamp_begin && token <= timestamp_end {
                    let time = round((token - timestamp_begin) as f64 * time_precision + time_offset);
                    if last_timestamp.is_some_and(|last| token >= last) {
                        // In the overlap at the end: skip it (and the one after it, as timestamps come in pairs).
                        skip = true;
                    } else if skip || (!previous_tokens.is_empty() && (token as f64) < first_timestamp) {
                        skip = false;
                    } else if chunk_start.is_none() {
                        chunk_start = Some(time);
                    } else if Some(time) == chunk_start {
                        // A doubled timestamp (Whisper sometimes writes one): it stays a start.
                    } else {
                        // The end of a segment: join what was heard and make words.
                        previous_tokens.push(std::mem::take(&mut current_tokens));
                        previous_times.push(std::mem::take(&mut current_times));
                        let (resolved, resolved_times) = longest_common_sequence(&previous_tokens, &previous_times);
                        for mut word in self.word_times(&resolved, &resolved_times, last_language, &mut punctuation) {
                            // A word does not end after its segment (unless that would end it before it starts).
                            if let Some(end) = word.end
                                && end > time
                                && time >= word.start
                            {
                                word.end = Some(time);
                            }
                            words.push(word);
                        }
                        previous_tokens.clear();
                        previous_times.clear();
                        chunk_start = None;
                    }
                } else {
                    // A text token, with its start and end.
                    current_tokens.push(token);
                    let start = round(piece.times[i] + time_offset);
                    let end = piece.times.get(i + 1).map(|next| {
                        let end = round(next + time_offset);
                        // Punctuation gets no duration, so long pauses do not stretch it.
                        if punctuation.test(&self.decode(&[token])) { round((start + time_precision).min(end)) } else { end }
                    });
                    current_times.push((start, end));
                }
            }
            time_offset += length - stride_right;
            if !current_tokens.is_empty() {
                previous_tokens.push(current_tokens);
                previous_times.push(current_times);
            } else if previous_tokens.iter().all(Vec::is_empty) {
                chunk_start = None;
                previous_tokens.clear();
                previous_times.clear();
            }
        }
        if !previous_tokens.is_empty() {
            let (resolved, resolved_times) = longest_common_sequence(&previous_tokens, &previous_times);
            words.extend(self.word_times(&resolved, &resolved_times, last_language, &mut punctuation));
        }
        words
    }

    // Tokens grouped into words, each with the start of its first token and the end of its last.
    fn word_times(&self, tokens: &[i64], times: &[TokenTime], language: Option<&str>, punctuation: &mut Punctuation) -> Vec<HeardWord> {
        let (words, indices) = self.combine_tokens_into_words(tokens, language.unwrap_or("english"), punctuation);
        words
            .into_iter()
            .zip(indices)
            .map(|(text, indices)| HeardWord { text, start: times[indices[0]].0, end: times[indices[indices.len() - 1]].1 })
            .collect()
    }

    // Words and the positions of their tokens: split at spaces (or, for languages without spaces, at whole characters),
    // then punctuation joins its neighbouring word.
    fn combine_tokens_into_words(&self, tokens: &[i64], language: &str, punctuation: &mut Punctuation) -> (Vec<String>, Vec<Vec<usize>>) {
        let (words, indices) = if ["chinese", "japanese", "thai", "lao", "myanmar"].contains(&language) {
            self.split_tokens_on_unicode(tokens)
        } else {
            self.split_tokens_on_spaces(tokens, punctuation)
        };
        merge_punctuations(words, indices)
    }

    // Pieces of text that are whole characters (a token can hold half of one).
    fn split_tokens_on_unicode(&self, tokens: &[i64]) -> (Vec<String>, Vec<Vec<usize>>) {
        let full: Vec<char> = self.decode_with_timestamps(tokens).chars().collect();
        let mut words = Vec::new();
        let mut indices = Vec::new();
        let mut current: Vec<i64> = Vec::new();
        let mut current_indices = Vec::new();
        let mut offset = 0;
        for (index, &token) in tokens.iter().enumerate() {
            current.push(token);
            current_indices.push(index);
            let decoded = self.decode_with_timestamps(&current);
            let chars: Vec<char> = decoded.chars().collect();
            let broken = chars.iter().position(|c| *c == '\u{FFFD}');
            if broken.is_none_or(|at| full.get(offset + at) == Some(&'\u{FFFD}')) {
                offset += chars.len();
                words.push(decoded);
                indices.push(std::mem::take(&mut current_indices));
                current.clear();
            }
        }
        (words, indices)
    }

    // Words: a new one at a space, a special token or punctuation.
    fn split_tokens_on_spaces(&self, tokens: &[i64], punctuation: &mut Punctuation) -> (Vec<String>, Vec<Vec<usize>>) {
        let (pieces, piece_indices) = self.split_tokens_on_unicode(tokens);
        let mut words: Vec<String> = Vec::new();
        let mut indices: Vec<Vec<usize>> = Vec::new();
        for (piece, positions) in pieces.into_iter().zip(piece_indices) {
            let special = tokens[positions[0]] >= self.end_token;
            let with_space = piece.starts_with(' ');
            let is_punctuation = punctuation.test(piece.trim());
            if special || with_space || is_punctuation || words.is_empty() {
                words.push(piece);
                indices.push(positions);
            } else {
                let last = words.len() - 1;
                words[last] += &piece;
                indices[last].extend(positions);
            }
        }
        (words, indices)
    }
}

// What Whisper writes for music, noise and silence (it was trained on subtitles that end that way).
const HALLUCINATIONS: &[&str] = &[
    "you", "thank you", "thanks for watching", "thank you for watching", "i'm sorry", "bye", "so", "okay", "uh", "um", "hmm",
    // The same in other languages: the subtitle credits and sign-offs its training videos ended with.
    "ご視聴ありがとうございました", "チャンネル登録よろしくお願いします", "字幕由amara.org社区提供", "продолжение следует",
    "sous-titres réalisés para la communauté d'amara.org", "untertitel der amara.org-community", "untertitel im auftrag des zdf, 2017",
    "gracias por ver el video", "obrigado por assistir", "grazie per la visione",
];

// True when Whisper is stuck in a loop: a short run of tokens (up to 8: "you", "2 tbps.") said 4 times or more in
// a row, covering half the text. (openai-whisper checks the gzip ratio; that also catches a speaker who really
// says the same sentence again, so this looks only for short loops, which people do not make.)
fn looping(tokens: &[i64]) -> bool {
    for period in 1..=8 {
        let mut best = 0;
        for start in 0..tokens.len().saturating_sub(period) {
            let mut repeats = 1;
            while start + (repeats + 1) * period <= tokens.len() && tokens[start + repeats * period..start + (repeats + 1) * period] == tokens[start..start + period] {
                repeats += 1;
            }
            best = best.max(repeats);
        }
        if best >= 4 && best * period * 2 >= tokens.len() {
            return true;
        }
    }
    false
}

// Punctuation joins its word: opening marks the word after, closing marks the word before
// (Transformers.js mergePunctuations, including its quirk of matching any part of the list).
fn merge_punctuations(mut words: Vec<String>, mut indices: Vec<Vec<usize>>) -> (Vec<String>, Vec<Vec<usize>>) {
    let prepended = "\"'“¡¿([{-";
    let appended = "\"'.。,，!！?？:：”)]}、";
    if words.len() >= 2 {
        let mut i = words.len() as i64 - 2;
        let mut j = words.len() - 1;
        while i >= 0 {
            let n = i as usize;
            if words[n].starts_with(' ') && prepended.contains(words[n].trim()) {
                words[j] = format!("{}{}", words[n], words[j]);
                let before = std::mem::take(&mut indices[n]);
                indices[j] = [before, std::mem::take(&mut indices[j])].concat();
                words[n] = String::new();
            } else {
                j = n;
            }
            i -= 1;
        }
    }
    let mut i = 0;
    let mut j = 1;
    while j < words.len() {
        if !words[i].ends_with(' ') && appended.contains(words[j].as_str()) {
            let after = std::mem::take(&mut words[j]);
            words[i] += &after;
            let after = std::mem::take(&mut indices[j]);
            indices[i].extend(after);
        } else {
            i = j;
        }
        j += 1;
    }
    (words.into_iter().filter(|w| !w.is_empty()).collect(), indices.into_iter().filter(|x| !x.is_empty()).collect())
}

// Where overlapping pieces agree: the best-matching overlap of each next piece (same tokens, times in order) is
// found, and the text is joined in its middle (Transformers.js findLongestCommonSequence).
fn longest_common_sequence(sequences: &[Vec<i64>], times: &[Vec<TokenTime>]) -> (Vec<i64>, Vec<TokenTime>) {
    const TOLERANCE: f64 = 0.1; // DTW times of the same word differ a little between pieces
    let mut left = sequences[0].clone();
    let mut left_times = times[0].clone();
    let mut total = Vec::new();
    let mut total_times = Vec::new();
    for (right, right_times) in sequences.iter().zip(times).skip(1) {
        let (left_length, right_length) = (left.len(), right.len());
        let mut max = 0.0;
        let mut best = (left_length, left_length, 0, 0);
        for j in 1..left_length + right_length {
            let left_start = left_length.saturating_sub(j);
            let left_stop = left_length.min(left_length + right_length - j);
            let right_start = j.saturating_sub(left_length);
            let right_stop = right_length.min(j);
            let matches = (0..left_stop - left_start)
                .filter(|&k| left[left_start + k] == right[right_start + k] && left_times[left_start + k].0 - TOLERANCE <= right_times[right_start + k].0)
                .count();
            // A small bonus favours long perfect matches.
            let matching = matches as f64 / j as f64 + j as f64 / 10000.0;
            if matches > 1 && matching > max {
                max = matching;
                best = (left_start, left_stop, right_start, right_stop);
            }
        }
        let (left_start, left_stop, right_start, right_stop) = best;
        let left_middle = (left_stop + left_start) / 2;
        let mut right_middle = (right_stop + right_start) / 2;
        // No overlap found: skip the right tokens before the left's last one, so times do not jump back.
        if max == 0.0 && left_length > 0 {
            let last_left = left_times[left_length - 1].0;
            right_middle = right_times.iter().position(|t| t.0 >= last_left).unwrap_or(right.len());
        }
        total.extend_from_slice(&left[..left_middle]);
        total_times.extend_from_slice(&left_times[..left_middle]);
        left = right[right_middle..].to_vec();
        left_times = right_times[right_middle..].to_vec();
    }
    total.extend(left);
    total_times.extend(left_times);
    (total, total_times)
}

// Each number replaced by the middle of its neighbourhood (mirrored at the ends), like Transformers.js medianFilter.
fn median_filter(data: &[f32], width: usize) -> Vec<f32> {
    let half = (width / 2) as i64;
    let length = data.len() as i64;
    let mut buffer = Vec::with_capacity(width);
    (0..length)
        .map(|i| {
            buffer.clear();
            for j in -half..=half {
                let mut index = i + j;
                if index < 0 {
                    index = index.abs();
                } else if index >= length {
                    index = 2 * (length - 1) - index;
                }
                buffer.push(data.get(index.max(0) as usize).copied().unwrap_or(f32::NAN));
            }
            // Numeric order with NaN last (like sorting a Float32Array).
            buffer.sort_by(|a, b| a.partial_cmp(b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan())));
            buffer[half as usize]
        })
        .collect()
}

// The cheapest path through a cost matrix from the top left to the bottom right, as [row, column] pairs
// (Transformers.js dynamic_time_warping).
fn dynamic_time_warping(matrix: &[Vec<f32>]) -> (Vec<usize>, Vec<usize>) {
    let (rows, columns) = (matrix.len(), matrix[0].len());
    let mut cost = vec![vec![f64::INFINITY; columns + 1]; rows + 1];
    let mut trace = vec![vec![-1i8; columns + 1]; rows + 1];
    cost[0][0] = 0.0;
    for j in 1..=columns {
        for i in 1..=rows {
            let (c0, c1, c2) = (cost[i - 1][j - 1], cost[i - 1][j], cost[i][j - 1]);
            let (c, t) = if c0 < c1 && c0 < c2 {
                (c0, 0)
            } else if c1 < c0 && c1 < c2 {
                (c1, 1)
            } else {
                (c2, 2)
            };
            cost[i][j] = f64::from(matrix[i - 1][j - 1]) + c;
            trace[i][j] = t;
        }
    }
    for cell in trace[0].iter_mut() {
        *cell = 2;
    }
    for row in trace.iter_mut() {
        row[0] = 1;
    }
    let (mut i, mut j) = (rows, columns);
    let mut text = Vec::new();
    let mut time = Vec::new();
    while i > 0 || j > 0 {
        text.push(i.wrapping_sub(1));
        time.push(j.wrapping_sub(1));
        match trace[i][j] {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => i -= 1,
            _ => j -= 1,
        }
    }
    text.reverse();
    time.reverse();
    (text, time)
}

// ---------- Search sounds by meaning (CLAP) ----------
// Sounds and descriptions become vectors; a sound and a description that mean the same thing point the same way.

/// A stretch of sound and its CLAP vector.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundVector {
    pub start: f64,
    pub end: f64,
    pub vector: Vec<f32>,
}

// The CLAP model: sound and text halves, its tokenizer and its mel settings.
struct SoundModel {
    sounds: Arc<Mutex<Session>>,
    words: Arc<Mutex<Session>>,
    tokenizer: Tokenizer,
    filters: Vec<Vec<f32>>,
    window: Vec<f64>,
    hop: usize,
    max_samples: usize, // 10 s: longer sound is cut, shorter is repeated
    padding: String,
}

fn sound_model() -> Result<Arc<SoundModel>> {
    let folder = require_model("sounds")?;
    load_model("sounds", || {
        let config = read_json(&path_string(folder.join("preprocessor_config.json")))?;
        let number = |key: &str, fallback: f64| setting(&config, key).unwrap_or(fallback);
        let fft = number("fft_window_size", 1024.0) as usize;
        Ok(SoundModel {
            sounds: onnx_model("sounds", "onnx/audio_model.onnx")?,
            words: onnx_model("sounds", "onnx/text_model_quantized.onnx")?,
            tokenizer: Tokenizer::from_file(folder.join("tokenizer.json")).map_err(|e| anyhow!("Could not read the sounds tokenizer: {e}"))?,
            filters: mel_filter_bank(number("nb_frequency_bins", 513.0) as usize, number("feature_size", 64.0) as usize, number("frequency_min", 50.0), number("frequency_max", 14000.0), number("sampling_rate", 48000.0), true),
            window: hann_window(fft),
            hop: number("hop_length", 480.0) as usize,
            max_samples: number("nb_max_samples", 480000.0) as usize,
            padding: config.get("padding").and_then(Value::as_str).unwrap_or("repeatpad").to_string(),
        })
    })
}

impl SoundModel {
    // The CLAP mel picture of a sound (Transformers.js ClapFeatureExtractor): frames × filters numbers in dB.
    fn features(&self, audio: &[f32]) -> (usize, Vec<f32>) {
        let mut waveform;
        if audio.len() > self.max_samples {
            // Longer than 10 s: the middle 10 s of it.
            let start = (audio.len() - self.max_samples) / 2;
            waveform = audio[start..start + self.max_samples].to_vec();
        } else {
            waveform = vec![0f32; self.max_samples];
            waveform[..audio.len()].copy_from_slice(audio);
            // Shorter: repeated (whole copies, then silence).
            if !audio.is_empty() && self.padding == "repeatpad" {
                let mut at = audio.len();
                while at < self.max_samples - audio.len() {
                    waveform[at..at + audio.len()].copy_from_slice(audio);
                    at += audio.len();
                }
            } else if !audio.is_empty() && self.padding == "repeat" {
                let mut at = audio.len();
                while at < self.max_samples {
                    let count = audio.len().min(self.max_samples - at);
                    waveform[at..at + count].copy_from_slice(&audio[..count]);
                    at += audio.len();
                }
            }
        }
        // Power in dB, frame by frame.
        let (frames, mel) = mel_spectrogram(&waveform, &self.window, self.hop, &self.filters, |power| power);
        (frames, mel.into_iter().map(|power| 10.0 * power.log10()).collect())
    }

    fn sound_vector(&self, audio: &[f32]) -> Result<Vec<f32>> {
        let (frames, numbers) = self.features(audio);
        let input = tensor(&[1, 1, frames, self.filters.len()], numbers)?;
        let output = run_model(&self.sounds, vec![("input_features".into(), input.into())], &["audio_embeds"])?.remove(0);
        Ok(unit(output_numbers(&output)?.1))
    }

    fn words_vector(&self, text: &str) -> Result<Vec<f32>> {
        let encoding = self.tokenizer.encode(text, true).map_err(|e| anyhow!("{e}"))?;
        let mut ids: Vec<i64> = encoding.get_ids().iter().map(|&id| i64::from(id)).collect();
        ids.truncate(512); // the longest text the model reads
        let input = tensor(&[1, ids.len()], ids)?;
        let output = run_model(&self.words, vec![("input_ids".into(), input.into())], &["text_embeds"])?.remove(0);
        Ok(unit(output_numbers(&output)?.1))
    }
}

/// A vector of length 1 (pointing the same way), so comparing two is just multiplying.
pub fn unit(vector: &[f32]) -> Vec<f32> {
    let length = vector.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
    let length = if length == 0.0 { 1.0 } else { length };
    vector.iter().map(|&v| (f64::from(v) / length) as f32).collect()
}

// How alike two unit vectors are (1 = the same, 0 = unrelated).
fn similarity(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum()
}

/// CLAP vectors for every `window` seconds of a sound, stepping by half a window. Near-silent windows get no vector:
/// silence looks like anything to CLAP.
pub fn sound_vectors(input: &str, window: f64) -> Result<Vec<SoundVector>> {
    let model = sound_model()?;
    let step = ((window * 24000.0) as usize).max(1);
    let mut reader = MonoReader::open(input, 48000, 0.0, None)?;
    let (mut audio, mut from) = (Vec::new(), 0); // one window of sound, and its first sample
    reader.read(&mut audio, step * 2)?;
    let (mut heard, mut loudest) = (Vec::new(), 0.0f64);
    while !audio.is_empty() {
        let loudness = (audio.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / audio.len() as f64).sqrt();
        loudest = loudest.max(loudness);
        if loudness > 0.0 && loudness >= loudest * 0.03 {
            let vector = model.sound_vector(&audio)?;
            heard.push((loudness, SoundVector { start: round(from as f64 / 48000.0), end: round((from + audio.len()) as f64 / 48000.0), vector }));
        }
        // The last window ends exactly at the end.
        let more = if audio.len() == step * 2 { reader.read(&mut audio, step)? } else { 0 };
        if more == 0 {
            break;
        }
        audio.drain(..more);
        from += more;
    }
    // 30 dB quieter than the loudest part is near silence.
    Ok(heard.into_iter().filter(|(loudness, _)| *loudness >= loudest * 0.03).map(|(_, vector)| vector).collect())
}

/// The CLAP vector of a description ("dog barking").
pub fn sound_words_vector(text: &str) -> Result<Vec<f32>> {
    sound_model()?.words_vector(text)
}

/// Find the moments that sound like a description. Short sound labels work best: "speech", "dog barking",
/// "applause", "explosion", "laughter", "music", "bell". Scores: about 0.3 or more is a clear match, under 0.1 is not there.
/// Answers { query, searched, matches }.
pub fn find(input: &str, query: &str, top: usize, window: f64) -> Result<Answer> {
    if query.trim().is_empty() {
        bail!("Describe the sound with --query, e.g. --query \"dog barking\".");
    }
    let pieces = sound_vectors(input, window)?;
    let words = sound_words_vector(query)?;
    let scores: Vec<f64> = pieces.iter().map(|p| similarity(&p.vector, &words)).collect();
    // Best first; a match grows over the neighbouring windows that also match well. Overlapping matches are skipped.
    let mut matches: Vec<(f64, f64, f64)> = Vec::new();
    let taken = |matches: &[(f64, f64, f64)], n: usize| matches.iter().any(|m| pieces[n].start < m.1 && pieces[n].end > m.0);
    let mut order: Vec<usize> = (0..pieces.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    for n in order {
        if matches.len() == top {
            break;
        }
        if taken(&matches, n) {
            continue;
        }
        // (a neighbour only counts when it touches in time, since silent windows were skipped, and is not in another match)
        let grows = |from: usize, to: usize| {
            to < pieces.len() && pieces[to].start < pieces[from].end && pieces[to].end > pieces[from].start && scores[to] >= scores[n] * 0.85 && !taken(&matches, to)
        };
        let (mut first, mut last) = (n, n);
        while first > 0 && grows(first, first - 1) {
            first -= 1;
        }
        while grows(last, last + 1) {
            last += 1;
        }
        matches.push((pieces[first].start, pieces[last].end, round_to(scores[n], 3)));
    }
    let matches: Vec<Value> = matches.iter().map(|(start, end, score)| json!({ "start": start, "end": end, "score": score })).collect();
    answer(json!({ "query": query, "searched": pieces.len(), "matches": matches }))
}

/// Everyday sounds that sound_tags names.
pub const SOUND_LABELS: &[&str] = &[
    "speech", "music", "singing", "laughter", "applause", "crowd", "dog barking", "birds", "car engine", "siren",
    "wind", "rain", "water", "explosion", "gunshot", "footsteps", "door knock", "bell", "phone ringing", "typing",
];

/// A sound label and the moments ([start, end] seconds) it is heard.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SoundTag {
    pub label: String,
    pub moments: Vec<[f64; 2]>,
}

/// What can be heard when: the best-fitting SOUND_LABELS name for every few seconds, joined into moments.
pub fn sound_tags(input: &str, window: f64) -> Result<Vec<SoundTag>> {
    let pieces = sound_vectors(input, window)?;
    // The labels' vectors are the same every time: made once per run (look index tags many files).
    let labels = load_model("sounds:labels", || SOUND_LABELS.iter().map(|l| sound_words_vector(l)).collect::<Result<Vec<_>>>())?;
    let mut tags: IndexMap<&str, Vec<[f64; 2]>> = IndexMap::new();
    for piece in &pieces {
        let scores: Vec<f64> = labels.iter().map(|l| similarity(l, &piece.vector)).collect();
        let best = index_of_max(&scores);
        if scores[best] < 0.2 {
            continue; // nothing on the list fits
        }
        let moments = tags.entry(SOUND_LABELS[best]).or_default();
        match moments.last_mut() {
            Some(last) if piece.start <= last[1] => last[1] = piece.end,
            _ => moments.push([piece.start, piece.end]),
        }
    }
    Ok(tags.into_iter().map(|(label, moments)| SoundTag { label: label.to_string(), moments }).collect())
}

// ---------- Hear: everything about one sound ----------

// What hear names each stretch of sound after, and the kind each belongs to.
const HEAR_LABELS: &[(&str, &str)] = &[
    ("speech", "speech"), ("a person talking", "speech"), ("music", "music"), ("singing", "music"), ("a song with drums and instruments", "music"),
    ("noise", "noise"), ("a beep or a tone", "noise"), ("hum", "noise"), ("laughter", "noise"), ("applause", "noise"), ("crowd", "noise"),
    ("dog barking", "noise"), ("birds", "noise"), ("car engine", "noise"), ("siren", "noise"), ("wind", "noise"), ("rain", "noise"),
    ("water", "noise"), ("explosion", "noise"), ("footsteps", "noise"), ("door knock", "noise"), ("bell", "noise"), ("phone ringing", "noise"),
    ("typing", "noise"),
];

// One stretch hear describes: its kind (speech, music, silence, noise, or "sound" without the sounds model) and what
// it sounds like most ("" when not known).
struct Stretch {
    start: f64,
    end: f64,
    kind: &'static str,
    label: &'static str,
}

// What can be heard in every `window` seconds: silence where the silences cover most of it, otherwise speech, music
// or noise from the CLAP sounds model ("sound" without it; silence where the sound track has ended).
fn hear_windows(input: &str, duration: f64, window: f64, quiet: &[Silence], clap: bool) -> Result<Vec<Stretch>> {
    let model = if clap { Some(sound_model()?) } else { None };
    let labels = match &model {
        Some(model) => HEAR_LABELS.iter().map(|(label, _)| model.words_vector(label)).collect::<Result<Vec<_>>>()?,
        None => Vec::new(),
    };
    let mut reader = MonoReader::open(input, 48000, 0.0, None)?;
    let (mut samples, mut read) = (Vec::new(), 0); // one window of sound, and how many samples were read
    let mut heard = Vec::new();
    let mut start = 0.0;
    loop {
        // A last piece under half a window joins the one before.
        let end = if duration - (start + window) < window / 2.0 { duration } else { start + window };
        let silent: f64 = quiet.iter().map(|s| (s.end.min(end) - s.start.max(start)).max(0.0)).sum();
        let mut piece = Stretch { start: round(start), end: round(end), kind: "sound", label: "" };
        if model.is_some() {
            samples.clear();
            read += reader.read(&mut samples, ((end * 48000.0) as usize).saturating_sub(read))?;
        }
        if silent >= (end - start) * 0.8 {
            piece.kind = "silence";
        } else if let Some(model) = &model {
            if samples.is_empty() {
                piece.kind = "silence"; // the sound track has ended
            } else {
                // CLAP hears at most 10 s: a longer piece is heard in equal parts, their scores added.
                let mut scores = vec![0.0; labels.len()];
                for part in samples.chunks(samples.len().div_ceil(samples.len().div_ceil(model.max_samples))) {
                    let vector = model.sound_vector(part)?;
                    scores.iter_mut().zip(&labels).for_each(|(score, label)| *score += similarity(label, &vector));
                }
                (piece.label, piece.kind) = HEAR_LABELS[index_of_max(&scores)];
            }
        }
        heard.push(piece);
        if end >= duration {
            break;
        }
        start += window;
    }
    Ok(heard)
}

/// Everything joEdit can hear in one sound (or a video's sound), in one answer, so an agent knows what is said and
/// played when without listening: the words with their times (when the whisper model is installed and there is
/// speech), loudness, silences, beats and tempo, and which stretches are speech, music, silence or noise (the sounds
/// model). A waveform picture and the words file go into one folder (look::run_folder). window: seconds per stretch
/// named (at least 0.5; None = 2 s, longer for sounds over 20 minutes). Answers { file, folder, duration, wave,
/// loudness, silences, beats, every, sounds, shares, transcript?, notUsed? }.
pub fn hear(input: &str, output: Option<&str>, window: Option<f64>) -> Result<Answer> {
    // A file that cannot be read says why (before `joedit setup`: run it); only one without a sound track has no sound.
    let data = probe(&require_file(input)?)?;
    let Some(track) = data.audio() else {
        bail!("{input} has no sound. For its picture, use: {CLI} look watch");
    };
    let duration = length_of(input)?;
    // Where the sound track ends: a video's can stop before its picture, and the rest is silence.
    let shorter = track.duration.is_some_and(|length| length < duration - 0.5);
    let heard_end = if shorter { sound_end(input)?.min(duration) } else { duration };
    let folder = crate::areas::look::run_folder("listen", input, output)?;
    let wave_file = file_in(&folder, "wave.png");
    let window = window.unwrap_or((duration / 600.0).max(2.0));
    let clap = is_model_installed("sounds");
    // The picture and the loudness are made while the sounds model names the stretches.
    let (drawn, level, stretches) = std::thread::scope(|all| {
        let drawn = all.spawn(|| wave(input, &wave_file, 1200, 240));
        let level = all.spawn(|| loudness(input));
        let stretches = silences(input, -35.0, heard_end.clamp(0.01, 0.5)).and_then(|quiet| Ok((hear_windows(input, heard_end, window, &quiet.silences, clap)?, quiet.silences)));
        (drawn.join().expect("wave"), level.join().expect("loudness"), stretches)
    });
    drawn?;
    forget_model("sounds", "sounds"); // the memory is for the next models
    let (level, (mut heard, quiet)) = (level?, stretches?);
    let mut out = json!({ "file": input, "folder": folder, "duration": round(duration), "wave": wave_file, "loudness": level, "silences": quiet });
    // The words. A close or breathy voice is easily "music" or "water" to the sounds model, and speech-to-text stays
    // quiet on music and noise, so what it hears decides what is speech. Only a long sound without speech is spared.
    // They are written while the beat is looked for.
    let words_file = file_in(&folder, "words.json");
    let mut transcript = Value::Null;
    let mut writing = None;
    if !is_model_installed("whisper") {
        // The speech model needs it too: it finds the language.
    } else if level.lufs < -40.0 {
        transcript = json!({ "skipped": format!("too quiet for speech ({} LUFS)", level.lufs) });
    } else if clap && duration > 600.0 && !heard.iter().any(|p| p.kind == "speech" || p.label == "singing") {
        transcript = json!({ "skipped": format!("no speech or singing heard (sounds model). If there is some: {CLI} listen transcribe") });
    } else {
        let (input, words_file) = (input.to_string(), words_file.clone());
        writing = Some(std::thread::spawn(move || transcribe(&input, &words_file, "", "")));
    }
    // The beat: every beat time only while the list stays short. The beat tracker carries the pulse on through
    // silence: beats there are left out.
    // The beat model takes a while on a long sound, so it is asked when a fifth or more is music; else a pulse in the
    // loudness is found without it.
    let musical: f64 = heard.iter().filter(|piece| piece.kind == "music").map(|piece| piece.end - piece.start).sum();
    let music = !clap || musical >= 0.2 * duration;
    let beat = if music { beats(input, 0) } else { pulse_beats(&samples(input)?, 4) };
    out["beats"] = match beat {
        Err(error) => json!({ "note": error.to_string() }),
        Ok(mut beat) => {
            let heard = |time: &f64| !quiet.iter().any(|s| *time >= s.start && *time < s.end);
            beat.beats.retain(heard);
            beat.downbeats.retain(heard);
            (beat.count, beat.bars) = (beat.beats.len(), beat.downbeats.len());
            let mut found = json!(beat);
            if beat.count > 120 {
                let fields = found.as_object_mut().expect("beats are an object");
                fields.shift_remove("beats");
                fields.shift_remove("downbeats");
                fields.insert("first".into(), json!(beat.beats[..8]));
                fields.insert("more".into(), json!(format!("{} beats: {CLI} listen beats gives every time", beat.count)));
            }
            found
        }
    };
    // Speech, music, silence and noise, stretch by stretch.
    let mut missing = Vec::new();
    if !clap {
        missing.push("sounds");
    }
    if !is_model_installed("beats") {
        missing.push("beats");
    }
    if !is_model_installed("speech") {
        missing.push("speech"); // brings whisper along
    }
    if let Some(writing) = writing {
        let said = writing.join().map_err(|_| anyhow!("Speech to text stopped."))??;
        let file = read_json(&words_file)?;
        let words: Vec<(f64, f64)> = file["words"].as_array().into_iter().flatten().filter_map(|w| Some((w["start"].as_f64()?, w["end"].as_f64()?))).collect();
        // A word that lasts longer than a second was stretched over the noise or silence before it.
        let words: Vec<(f64, f64)> = words.into_iter().filter(|(start, end)| end - start <= 1.0).collect();
        if words.len() > 1 {
            for piece in heard.iter_mut().filter(|p| clap && p.kind != "speech" && !["singing", "a song with drums and instruments"].contains(&p.label)) {
                let spoken: f64 = words.iter().map(|(start, end)| (end.min(piece.end) - start.max(piece.start)).max(0.0)).sum();
                if spoken >= (piece.end - piece.start) * 0.25 {
                    (piece.kind, piece.label) = ("speech", "speech");
                }
            }
        }
        if said.words > 0 {
            let segments: Vec<Value> = file["segments"].as_array().into_iter().flatten().take(400).cloned().collect();
            transcript = json!({ "language": said.language, "words": said.words, "segments": segments, "file": words_file });
            if let Some(note) = said.note {
                transcript["note"] = json!(note);
            }
            if said.words == 1 {
                transcript["note"] = json!("Only one word: over music or noise it may be the speech model hearing things.");
            }
        } else {
            transcript = json!({ "skipped": "nobody speaks (speech model)" });
        }
    }
    if heard_end < duration {
        heard.push(Stretch { start: round(heard_end), end: round(duration), kind: "silence", label: "" });
    }
    // Neighbours of the same kind join; the label is what most of it sounds like. Seconds of each kind are counted
    // (without the sounds model only silence and sound).
    let kinds: &[&str] = if clap { &["speech", "music", "silence", "noise"] } else { &["silence", "sound"] };
    let mut seconds = vec![0.0; kinds.len()];
    let mut runs = Vec::new();
    for run in heard.chunk_by(|a, b| a.kind == b.kind) {
        let (first, last) = (&run[0], &run[run.len() - 1]);
        let mut counts: IndexMap<&str, f64> = IndexMap::new();
        for piece in run.iter().filter(|p| !p.label.is_empty()) {
            *counts.entry(piece.label).or_default() += piece.end - piece.start;
        }
        let mut entry = json!({ "start": first.start, "end": last.end, "kind": first.kind });
        if let Some((label, _)) = counts.iter().fold(None, |best: Option<(&&str, &f64)>, c| if best.is_none_or(|b| c.1 > b.1) { Some(c) } else { best }) {
            entry["sounds"] = json!(label);
        }
        runs.push(entry);
        if let Some(k) = kinds.iter().position(|kind| *kind == first.kind) {
            seconds[k] += last.end - first.start;
        }
    }
    out["every"] = json!(round(window));
    out["sounds"] = json!(runs);
    let shares: Map<String, Value> = kinds.iter().zip(&seconds).map(|(kind, s)| (kind.to_string(), json!(if duration > 0.0 { round_to(s / duration, 2) } else { 0.0 }))).collect();
    out["shares"] = json!(shares);
    if !transcript.is_null() {
        out["transcript"] = transcript;
    }
    if !missing.is_empty() {
        out["notUsed"] = json!(format!("AI models not installed (their parts are left out): {}. Add with: {CLI} install <name>", missing.join(", ")));
    }
    answer(out)
}

// ---------- Who speaks when ----------
// Two small models: pyannote's segmentation hears 10 seconds at a time and says which of up to three voices speaks at
// every moment, also when two talk at once; WeSpeaker's makes a voice print of each of those voices. Voice prints that
// are alike are one person all through the recording.

// The voices in 10 seconds of sound.
struct VoiceWindow {
    start: f64,                  // seconds
    speaks: Vec<[bool; 3]>,      // every 16.9 ms: does each of the voices speak?
    prints: [Option<Print>; 3],  // of the voices heard long enough alone
}

struct Print {
    vector: Vec<f32>, // length 1
    seconds: f64,     // of speech alone it was made from
}

struct VoiceModels {
    turns: Arc<Mutex<Session>>,
    prints: Arc<Mutex<Session>>,
    filters: Vec<Vec<f32>>,
}

const VOICE_WINDOW: usize = 160_000; // samples the segmentation model hears: 10 s
const VOICE_STEP: usize = 80_000; // from one window to the next: 5 s, so everything is heard twice

fn voice_models() -> Result<Arc<VoiceModels>> {
    load_model("speakers", || {
        // Kaldi's mel filters: 80 triangles, as wide as each other on the mel scale, from 20 to 8000 Hz.
        let mel = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
        let (low, step) = (mel(20.0), (mel(8000.0) - mel(20.0)) / 81.0);
        let filter = |k: usize| {
            let left = low + k as f64 * step;
            (0..257).map(|bin| if bin == 256 { 0.0 } else { ((mel(bin as f64 * 16000.0 / 512.0) - left) / step).min((left + 2.0 * step - mel(bin as f64 * 16000.0 / 512.0)) / step).max(0.0) as f32 }).collect()
        };
        Ok(VoiceModels { turns: onnx_model("speaker-turns", "onnx/model.onnx")?, prints: onnx_model("speakers", "onnx/model.onnx")?, filters: (0..80).map(filter).collect() })
    })
}

impl VoiceModels {
    // Every voice in the 10 seconds from sample `from`.
    fn window(&self, audio: &[f32], from: usize) -> Result<VoiceWindow> {
        let mut sound = audio[from..(from + VOICE_WINDOW).min(audio.len())].to_vec();
        sound.resize(VOICE_WINDOW, 0.0);
        let speaks = voices_in(&self.turns, &sound)?;
        let features = self.features(&sound);
        let mut prints = [None, None, None];
        for (voice, print) in prints.iter_mut().enumerate() {
            // Only where this voice speaks alone.
            let alone: Vec<&[f32]> = features.chunks(80).enumerate().filter(|(f, _)| speaks[voice_moment(*f, speaks.len())] == std::array::from_fn(|k| k == voice)).map(|(_, row)| row).collect();
            if alone.len() >= 40 {
                *print = Some(Print { vector: self.print(&alone)?, seconds: alone.len() as f64 / 100.0 });
            }
        }
        Ok(VoiceWindow { start: from as f64 / 16000.0, speaks, prints })
    }

    // Log-mel numbers the way Kaldi makes them (80 every 10 ms, from 25 ms of sound), which the voice prints were made with.
    fn features(&self, sound: &[f32]) -> Vec<f32> {
        let fft = rustfft::FftPlanner::<f64>::new().plan_fft_forward(512);
        let hamming: Vec<f64> = (0..400).map(|i| 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / 399.0).cos()).collect();
        let frames = (sound.len() - 400) / 160 + 1;
        let mut numbers = vec![0f32; frames * 80];
        numbers.par_chunks_mut(80).enumerate().for_each(|(f, row)| {
            let part: Vec<f64> = sound[f * 160..f * 160 + 400].iter().map(|v| f64::from(*v) * 32768.0).collect();
            let mean = part.iter().sum::<f64>() / 400.0;
            let mut buffer = vec![rustfft::num_complex::Complex::new(0.0, 0.0); 512];
            for i in 0..400usize {
                let before = part[i.saturating_sub(1)] - mean;
                buffer[i].re = (part[i] - mean - 0.97 * before) * hamming[i];
            }
            fft.process(&mut buffer);
            for (value, filter) in row.iter_mut().zip(&self.filters) {
                let sum: f64 = filter.iter().zip(&buffer).filter(|(w, _)| **w > 0.0).map(|(w, bin)| f64::from(*w) * bin.norm_sqr()).sum();
                *value = sum.max(f64::from(f32::EPSILON)).ln() as f32;
            }
        });
        numbers
    }

    // The voice print of some frames of features (their average taken out).
    fn print(&self, frames: &[&[f32]]) -> Result<Vec<f32>> {
        let mean: Vec<f32> = (0..80).map(|k| (frames.iter().map(|row| f64::from(row[k])).sum::<f64>() / frames.len() as f64) as f32).collect();
        let numbers = frames.iter().flat_map(|row| row.iter().zip(&mean).map(|(v, m)| v - m)).collect();
        let input = tensor(&[1, frames.len(), 80], numbers)?;
        let output = run_model(&self.prints, vec![("input_features".into(), input.into())], &["last_hidden_state"])?.remove(0);
        Ok(unit(output_numbers(&output)?.1))
    }
}

/// True when two people speak at once for a fifth or more of [start, end] seconds of a sound (16 kHz). False without the
/// model that hears that.
pub fn is_talked_over(audio: &[f32], [start, end]: [f64; 2]) -> Result<bool> {
    if !is_model_installed("speaker-turns") {
        return Ok(false);
    }
    // The 10 seconds around it.
    let from = (((start + end) * 8000.0) as usize).min(audio.len()).saturating_sub(VOICE_WINDOW / 2);
    let turns = voices_in(&*onnx_model("speaker-turns", "onnx/model.onnx")?, &audio[from..(from + VOICE_WINDOW).min(audio.len())])?;
    let moment = |seconds: f64| voice_moment(((seconds * 100.0) as usize).saturating_sub(from / 160), turns.len());
    let there = &turns[moment(start)..=moment(end)];
    Ok(there.iter().filter(|voices| voices.iter().filter(|speaks| **speaks).count() > 1).count() * 5 >= there.len())
}

// Which of up to three voices speaks at every moment (16.9 ms) of 10 seconds of sound; a shorter sound gets silence after it.
fn voices_in(turns: &Mutex<Session>, sound: &[f32]) -> Result<Vec<[bool; 3]>> {
    // Each moment is one of seven: nobody, one of the three voices, or two of them together.
    const WHO: [[bool; 3]; 7] = [[false; 3], [true, false, false], [false, true, false], [false, false, true], [true, true, false], [true, false, true], [false, true, true]];
    Ok(turn_scores(turns, sound)?.iter().map(|scores| WHO[(0..7).fold(0, |best, k| if scores[k] > scores[best] { k } else { best })]).collect())
}

// The segmentation model's seven scores for every moment (16.9 ms) of 10 seconds of sound.
fn turn_scores(turns: &Mutex<Session>, sound: &[f32]) -> Result<Vec<Vec<f32>>> {
    let mut sound = sound.to_vec();
    sound.resize(VOICE_WINDOW, 0.0);
    let heard = run_model(turns, vec![("input_values".into(), tensor(&[1, 1, VOICE_WINDOW], sound)?.into())], &["logits"])?.remove(0);
    let (shape, scores) = output_numbers(&heard)?;
    Ok(scores.chunks(shape[2]).map(<[f32]>::to_vec).collect())
}

// The segmentation model's moment (16.9 ms each, the first in the middle of its first 62 ms) at 10 ms frame `f`.
fn voice_moment(f: usize, moments: usize) -> usize {
    ((f * 160).saturating_sub(495 - 135) / 270).min(moments - 1)
}

// Who speaks at every 10 ms: how many windows hear each person there, [frame][person]. count: how many people there are.
#[allow(clippy::needless_range_loop)] // the likeness table is indexed by group on both sides
fn who_speaks(audio: &[f32], count: Option<usize>) -> Result<Vec<Vec<f32>>> {
    const ALIKE: f64 = 0.4; // voice prints of one person are about 0.5 to 0.9 alike, of two people under 0.3
    const REAL: f64 = 2.0; // seconds somebody speaks to count as a person, not a cough or a voice heard wrongly
    let models = voice_models()?;
    let mut windows = Vec::new();
    let mut from = 0;
    loop {
        windows.push(models.window(audio, from)?);
        if from + VOICE_WINDOW >= audio.len() {
            break;
        }
        from += VOICE_STEP;
    }
    let heard_times = if windows.len() == 1 { 1.0 } else { 2.0 }; // how many windows hear every moment
    let voices: Vec<(usize, usize, &Print)> = windows.iter().enumerate().flat_map(|(w, window)| window.prints.iter().enumerate().filter_map(move |(v, print)| Some((w, v, print.as_ref()?)))).collect();
    if voices.is_empty() {
        return Ok(vec![vec![0.0]; audio.len() / 160 + 1]); // no voice was clear: all one person
    }
    // Join the voices that are alike, the most alike first (the average of their voice prints' likeness). Two voices of
    // one window are two people. Prints of under a second are too unsure to join on.
    let mut groups: Vec<Vec<usize>> = (0..voices.len()).filter(|&n| voices[n].2.seconds >= 1.0).map(|n| vec![n]).collect();
    if groups.is_empty() {
        groups = (0..voices.len()).map(|n| vec![n]).collect();
    }
    let alike = |a: usize, b: usize| if voices[a].0 == voices[b].0 { -1.0 } else { similarity(&voices[a].2.vector, &voices[b].2.vector) };
    let mut likeness: Vec<Vec<f64>> = groups.iter().map(|a| groups.iter().map(|b| alike(a[0], b[0])).collect()).collect();
    let seconds = |group: &[usize]| group.iter().map(|&n| voices[n].2.seconds).sum::<f64>() / heard_times;
    while groups.len() > 1 {
        let people = groups.iter().filter(|group| seconds(group) >= REAL).count();
        let (mut best_a, mut best_b, mut best) = (0, 1, f64::NEG_INFINITY);
        for a in 0..groups.len() {
            for b in a + 1..groups.len() {
                // With the right number of people left, only the small groups still join.
                let kept = count.is_some_and(|count| people <= count) && seconds(&groups[a]).min(seconds(&groups[b])) >= REAL;
                if likeness[a][b] > best && !kept {
                    (best_a, best_b, best) = (a, b, likeness[a][b]);
                }
            }
        }
        if best < ALIKE && count.is_none_or(|count| people <= count) {
            break;
        }
        let (size_a, size_b) = (groups[best_a].len() as f64, groups[best_b].len() as f64);
        for other in 0..groups.len() {
            let joined = (likeness[best_a][other] * size_a + likeness[best_b][other] * size_b) / (size_a + size_b);
            likeness[best_a][other] = joined;
            likeness[other][best_a] = joined;
        }
        likeness.remove(best_b);
        for row in &mut likeness {
            row.remove(best_b);
        }
        let joined = groups.remove(best_b);
        groups[best_a].extend(joined);
    }
    // The people: the groups that speak long enough, or as many as asked for, those who speak most.
    groups.sort_by(|a, b| seconds(b).total_cmp(&seconds(a)));
    let people = count.unwrap_or_else(|| groups.iter().filter(|group| seconds(group) >= REAL).count()).max(1);
    groups.truncate(people);
    let centres: Vec<Vec<f32>> = groups
        .iter()
        .map(|group| {
            let mut sum = vec![0f32; voices[group[0]].2.vector.len()];
            for &n in group {
                sum.iter_mut().zip(&voices[n].2.vector).for_each(|(s, v)| *s += v * voices[n].2.seconds as f32);
            }
            unit(&sum)
        })
        .collect();
    // Every voice of every window is the person it is most like; two voices of one window are different people.
    let mut speaks = vec![vec![0f32; centres.len()]; audio.len() / 160 + 1];
    for (w, window) in windows.iter().enumerate() {
        let mut fits: Vec<(f64, usize, usize)> = voices.iter().filter(|(at, ..)| *at == w).flat_map(|(_, v, print)| centres.iter().enumerate().map(move |(p, centre)| (similarity(&print.vector, centre), *v, p))).collect();
        fits.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut names: [Option<usize>; 3] = [None; 3];
        for (_, voice, person) in &fits {
            if names[*voice].is_none() && !names.contains(&Some(*person)) {
                names[*voice] = Some(*person);
            }
        }
        for (_, voice, person) in &fits {
            names[*voice].get_or_insert(*person); // more voices than people
        }
        let first = (window.start * 100.0) as usize;
        for f in 0..VOICE_WINDOW / 160 {
            let Some(here) = speaks.get_mut(first + f) else { break };
            for (voice, person) in names.iter().enumerate() {
                if let Some(person) = person
                    && window.speaks[voice_moment(f, window.speaks.len())][voice]
                {
                    here[*person] += 1.0;
                }
            }
        }
    }
    Ok(speaks)
}

// Who says each word: whoever speaks most during it, but the speaker changes only when that is clear, more easily after
// a sentence or a pause.
fn speakers_of(words: &[Word], speaks: &[Vec<f32>]) -> Vec<usize> {
    const CHANGE: f64 = 3.0;
    let people = speaks[0].len();
    let mut cost = vec![0.0; people]; // of the best way to have each person say this word
    let mut came_from: Vec<Vec<usize>> = Vec::new();
    for (n, word) in words.iter().enumerate() {
        let time = |from: f64, to: f64| {
            let (from, to) = (((from * 100.0).max(0.0) as usize).min(speaks.len()), ((to * 100.0).max(0.0) as usize).min(speaks.len()));
            (0..people).map(|p| speaks[from..to.max(from)].iter().map(|row| f64::from(row[p])).sum::<f64>()).collect::<Vec<f64>>()
        };
        let mut heard = time(word.start, word.end.max(word.start + 0.05));
        if heard.iter().all(|t| *t == 0.0) {
            heard = time(word.start - 0.5, word.end + 0.5); // nobody just then: whoever speaks around it
        }
        let total = heard.iter().sum::<f64>().max(1e-9);
        let best = (0..people).fold(0, |best, p| if cost[p] < cost[best] { p } else { best });
        let easier = n > 0 && (ends_sentence(&words[n - 1].word) || word.start - words[n - 1].end > 0.5);
        let change = cost[best] + if easier { 0.3 * CHANGE } else { CHANGE };
        came_from.push((0..people).map(|p| if cost[p] <= change { p } else { best }).collect());
        cost = (0..people).map(|p| cost[p].min(change) - (heard[p] / total + 0.05).ln()).collect();
    }
    let mut person = (0..people).fold(0, |best, p| if cost[p] < cost[best] { p } else { best });
    let mut who = vec![0; words.len()];
    for n in (0..words.len()).rev() {
        who[n] = person;
        person = came_from[n][person];
    }
    who
}

/// Options for `speakers`.
#[derive(Debug, Clone, Default)]
pub struct SpeakersOptions {
    pub transcript: Option<String>,
    pub count: Option<usize>,
    pub model: Option<String>,
}

/// Who speaks when: writes a words.json whose words and segments carry a speaker (S1, S2 ... in order of first
/// appearance). count: how many people there are, when that is known. The transcript (from transcribe; made here if not
/// given) keeps every field its words have. Answers a summary.
pub fn speakers(input: &str, output: &str, options: &SpeakersOptions) -> Result<Answer> {
    require_model("speakers")?;
    let (mut transcript, file) = match &options.transcript {
        Some(file) => (read_json(file)?, file.as_str()),
        None => {
            let heard = words_of(input, options.model.as_deref().unwrap_or(""), "")?.transcript;
            // Their memory is for the voices.
            forget_model("speech", "speech");
            forget_model("whisper:base", "whisper");
            (transcript_json(&heard, length_of(input)?), output)
        }
    };
    let words = transcript_words(&transcript, file)?;
    if words.is_empty() {
        bail!("No speech was found.");
    }
    let audio = mono_samples(input, 16000, 0.0, None)?;
    // Named in the order they first speak.
    let mut names: Vec<usize> = Vec::new();
    let who: Vec<usize> = speakers_of(&words, &who_speaks(&audio, options.count.filter(|count| *count > 0))?)
        .into_iter()
        .map(|person| names.iter().position(|known| *known == person).unwrap_or_else(|| {
            names.push(person);
            names.len() - 1
        }))
        .collect();
    let name = |person: usize| format!("S{}", person + 1);
    // The transcript's own sentences, cut where the speaker changes.
    let sentences: Vec<Segment> = match transcript.get("segments") {
        Some(Value::Array(list)) if !list.is_empty() => serde_json::from_value(Value::Array(list.clone())).map_err(|error| anyhow!("{file}: {error}"))?,
        _ => sentences(&words),
    };
    let sentence = |n: usize| sentences.partition_point(|s| s.start <= words[n].start + 0.01);
    let numbers: Vec<usize> = (0..words.len()).collect();
    let segments: Vec<Value> = numbers
        .chunk_by(|&a, &b| who[a] == who[b] && sentence(a) == sentence(b))
        .map(|part| {
            let said = &words[part[0]..=part[part.len() - 1]];
            json!({ "start": said[0].start, "end": said[said.len() - 1].end, "speaker": name(who[part[0]]), "text": joined(said) })
        })
        .collect();
    // Every word keeps all its other fields, such as a confidence or an id.
    let mut given = transcript["words"].as_array().cloned().unwrap_or_default();
    for (word, person) in given.iter_mut().zip(&who) {
        word["speaker"] = json!(name(*person));
    }
    let count = segments.len();
    if let Value::Object(fields) = &mut transcript {
        fields.insert("words".into(), Value::Array(given));
        fields.insert("segments".into(), Value::Array(segments));
    }
    std::fs::write(output, json_pretty(&transcript))?;
    let summary: Vec<Value> = (0..names.len())
        .map(|person| {
            let seconds: f64 = words.iter().zip(&who).filter(|(_, w)| **w == person).map(|(word, _)| word.end - word.start).sum();
            let turns = (0..who.len()).filter(|&n| who[n] == person && (n == 0 || who[n - 1] != person)).count();
            json!({ "name": name(person), "seconds": round_to(seconds, 1), "turns": turns })
        })
        .collect();
    answer(json!({ "speakers": summary, "segments": count }))
}

// ---------- Commands ----------

pub fn commands() -> Commands {
    Commands::from([
        (
            "hear",
            Command::new(
                "hear <sound|video> [--output folder] [--window 2]  (everything about one sound: words with times, loudness, silences, beats and bpm, and which stretches are speech, music, silence or noise)",
                |a| {
                    let window = a.number("window")?;
                    if window.is_some_and(|w| w < 0.5) {
                        bail!("--window is seconds, at least 0.5.");
                    }
                    hear(a.arg(0), a.flag("output"), window)
                },
            ),
        ),
        (
            "wave",
            Command::new("wave <sound> <output.png> [--width 1200] [--height 240]", |a| {
                let (input, output) = in_out(a)?;
                wave(&input, &output, optional_number_flag(a, "width", 1200.0)? as u32, optional_number_flag(a, "height", 240.0)? as u32)?;
                answer(())
            }),
        ),
        (
            "spectrum",
            Command::new("spectrum <sound> <output.png>", |a| {
                let (input, output) = in_out(a)?;
                spectrum(&input, &output)?;
                answer(())
            }),
        ),
        ("loudness", Command::new("loudness <sound>", |a| answer(loudness(&require_file(a.arg(0))?)?))),
        (
            "silences",
            Command::new("silences <sound> [--db -35] [--min 0.5]", |a| {
                answer(silences(&require_file(a.arg(0))?, optional_number_flag(a, "db", -35.0)?, optional_number_flag(a, "min", 0.5)?)?)
            }),
        ),
        (
            "beats",
            Command::new("beats <sound> [--beats-per-bar N]  (beat times, downbeats and bars; how many beats a bar has is heard with: install beats)", |a| {
                let per_bar = a.number("beats-per-bar")?;
                if per_bar.is_some_and(|n| n.fract() != 0.0 || !(1.0..=16.0).contains(&n)) {
                    bail!("--beats-per-bar is a whole number from 1 to 16 (4 for most music, 3 for a waltz).");
                }
                answer(beats(&require_file(a.arg(0))?, per_bar.unwrap_or(0.0) as u32)?)
            }),
        ),
        (
            "bands",
            Command::new("bands <sound> [--reference ref.wav]  (bass/middle/treble balance per octave, in dB; with a reference: the difference)", |a| {
                bands(&require_file(a.arg(0))?, a.flag("reference"))
            }),
        ),
        (
            "energy",
            Command::new("energy <sound> [--every 0.1]  (loudness over time, full and low end, and the biggest jumps; long sounds: at most 1200 values)", |a| {
                let input = require_file(a.arg(0))?;
                let every = optional_number_flag(a, "every", 0.1)?;
                if !(0.02..=10.0).contains(&every) {
                    bail!("--every is seconds between measurements, from 0.02 to 10.");
                }
                // A long sound at 0.1 s would print tens of thousands of numbers: at most 1200 per list.
                let duration = sound::info(&input)?.duration;
                let wider = if duration / 1200.0 > every { round_to(duration / 1200.0 + 0.005, 2) } else { every };
                let mut result = answer(energy(&input, wider)?)?;
                if wider > every {
                    result.insert("note".into(), json!(format!("Measured every {wider} s (not {every}) so the lists stay short; trim the sound first for detail.")));
                }
                Ok(result)
            }),
        ),
        (
            "transcribe",
            Command::new(
                format!(
                    "transcribe <sound> <output.json|.srt|.vtt> [--model auto|speech|{}] [--language en]  (language is found automatically if not given; .srt/.vtt = a subtitle file)",
                    WHISPER_MODELS.iter().map(|(size, _)| *size).collect::<Vec<_>>().join("|")
                ),
                |a| {
                    let (input, output) = in_out(a)?;
                    answer(transcribe(&input, &output, a.flag("model").unwrap_or(""), a.flag("language").unwrap_or(""))?)
                },
            ),
        ),
        (
            "subtitles",
            Command::new("subtitles <words.json> <output.srt|.vtt> [--max-chars 42]  (a subtitle file from a transcript, for players and platforms)", |a| {
                let (input, output) = in_out(a)?;
                subtitles(&input, &output, optional_number_flag(a, "max-chars", 42.0)? as usize)
            }),
        ),
        (
            "find",
            Command::new(
                r#"find <sound|video> --query "dog barking" (short labels work best) [--top 5] [--window 4]  (search sounds by meaning; needs: install sounds)"#,
                |a| find(&require_file(a.arg(0))?, a.flag("query").unwrap_or(""), optional_number_flag(a, "top", 5.0)? as usize, optional_number_flag(a, "window", 4.0)?),
            ),
        ),
        (
            "speakers",
            Command::new("speakers <sound> <output.json> [--transcript words.json] [--speakers N] [--model auto]  (who speaks when; needs: install speakers)", |a| {
                let (input, output) = in_out(a)?;
                let options = SpeakersOptions { transcript: a.flag_string("transcript"), count: a.number("speakers")?.map(|n| n as usize), model: a.flag_string("model") };
                speakers(&input, &output, &options)
            }),
        ),
    ])
}
