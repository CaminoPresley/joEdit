//! Sound editing: trim, volume, fades, speed, pitch, normalize, mix, effects, sound design and sound effects.
//! Simple edits run joEdit's FFmpeg 8 (the ffmpeg add-on). Mixing, rooms, voice styles and loudness are done here, a
//! block of sound at a time, so an hour takes no more memory than a minute. Sound design scripts are agent-written
//! JavaScript run in QuickJS, playing Web Audio (the `web-audio-api` crate, OfflineAudioContext).

use crate::core::shared::*;
use rquickjs::function::Rest;
use rustfft::{FftPlanner, num_complex::Complex};
use rquickjs::{Ctx, Exception, Function, Module, Object, Promise, TypedArray};
use biquad::{Biquad, Coefficients, DirectForm2Transposed, ToHertz, Type as FilterKind};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{Read, Write};
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, Once};
use web_audio_api::context::{BaseAudioContext, ConcreteBaseAudioContext, OfflineAudioContext};
use web_audio_api::node::{
    AnalyserNode, AudioBufferSourceNode, AudioDestinationNode, AudioNode, AudioScheduledSourceNode, BiquadFilterNode, BiquadFilterType,
    ChannelCountMode, ChannelInterpretation, ChannelMergerNode, ChannelSplitterNode, ConstantSourceNode, ConvolverNode, DelayNode, DistanceModelType,
    DynamicsCompressorNode, GainNode, IIRFilterNode, OscillatorNode, OscillatorType, OverSampleType, PannerNode, PanningModelType, StereoPannerNode, WaveShaperNode,
};
use web_audio_api::{AudioBuffer, AudioListener, AudioParam, AutomationRate, PeriodicWaveOptions};

// ---------- Sound as numbers ----------
// Web Audio works on channels of numbers between -1 and 1. joEdit always uses stereo at 48000 per second.

/// Samples per second joEdit works at.
pub const RATE: u32 = 48000;

/// Sound as numbers: one Vec per channel ([left, right]), each sample between -1 and 1.
pub type Channels = Vec<Vec<f32>>;

/// FFmpeg filters that make any sound stereo the way a browser plays it: mono at full level in both channels (FFmpeg's
/// own `-ac 2` puts it 3 dB lower in each), stereo as it is, more channels mixed down by FFmpeg as usual.
pub const STEREO: &str = "aformat=channel_layouts=mono|stereo,pan=stereo|FL=FL+FC|FR=FR+FC";

/// Decode any sound (or a video's sound) into [left, right] (a mono sound in both at full level), from `from` to `to` seconds (None = the end).
pub fn decode(input: &str, from: f64, to: Option<f64>) -> Result<Channels> {
    let length = info(input)?.duration; // a clear message when the file has no sound (a picture, a silent video)
    // Room for the whole sound up front (growing a long one would briefly need twice the memory).
    let expected = ((to.unwrap_or(length).min(length) - from).max(0.0) * f64::from(RATE)) as usize + RATE as usize;
    let (mut left, mut right) = (Vec::with_capacity(expected), Vec::with_capacity(expected));
    let mut reader = SoundReader::open(input, from, to)?;
    let mut block = Vec::new();
    while reader.read(&mut block)? {
        for frame in block.chunks_exact(2) {
            left.push(frame[0]);
            right.push(frame[1]);
        }
    }
    Ok(vec![left, right])
}

// ---------- Sound as a stream ----------
// Long sounds are read, worked on and written a block at a time. A block holds the samples of every channel in turn:
// left, right, left, right ...

/// Frames (one sample of every channel) in a block: 0.4 seconds.
const BLOCK: usize = 19200;

/// A sound read block by block: a file through FFmpeg, or joEdit's own unpacked samples (32-bit floats) from a temporary file.
struct SoundReader {
    source: Box<dyn Read>,
    ffmpeg: Option<(std::process::Child, Messages)>,
    input: String,
    channels: usize,
}

impl SoundReader {
    /// The first sound track of a file as stereo (see STEREO), from `from` to `to` seconds (None = the end).
    fn open(input: &str, from: f64, to: Option<f64>) -> Result<SoundReader> {
        SoundReader::start(input, from, to, 2, &["-af", STEREO])
    }

    /// The first sound track of a file with the channels it has.
    fn open_as_is(input: &str, channels: usize) -> Result<SoundReader> {
        SoundReader::start(input, 0.0, None, channels, &["-ac", &channels.to_string()])
    }

    fn start(input: &str, from: f64, to: Option<f64>, channels: usize, layout: &[&str]) -> Result<SoundReader> {
        require_file(input)?;
        let mut args = strings!["-hide_banner", "-loglevel", "error"];
        if from != 0.0 {
            args.extend(strings!["-ss", from]);
        }
        args.extend(strings!["-i", input]);
        if let Some(to) = to {
            args.extend(strings!["-t", (to - from).max(0.01)]);
        }
        args.extend(strings!["-map", "0:a:0", "-vn"]);
        args.extend(layout.iter().map(|part| part.to_string()));
        args.extend(strings!["-ar", RATE, "-f", "f32le", "-"]);
        // Started with spawn_safely and messages in a file, so no other program can hold this pipe open.
        let (messages, stderr) = Messages::new()?;
        let mut command = std::process::Command::new(FFMPEG.as_str());
        command.args(&args).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped()).stderr(stderr);
        let mut child = spawn_safely(&mut command)?;
        let stdout = child.stdout.take().context("ffmpeg has no output.")?;
        Ok(SoundReader { source: Box::new(stdout), ffmpeg: Some((child, messages)), input: input.to_string(), channels })
    }

    /// Unpacked stereo samples that joEdit wrote (see `write_samples`).
    fn samples(file: &str) -> Result<SoundReader> {
        Ok(SoundReader { source: Box::new(fs::File::open(file)?), ffmpeg: None, input: file.to_string(), channels: 2 })
    }

    /// The next block (whole, but for the last one). False: the sound has ended.
    fn read(&mut self, block: &mut Vec<f32>) -> Result<bool> {
        block.resize(BLOCK * self.channels, 0.0);
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(block);
        let mut filled = 0;
        while filled < bytes.len() {
            match self.source.read(&mut bytes[filled..]) {
                Ok(0) => break,
                Ok(count) => filled += count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error.into()),
            }
        }
        block.truncate(filled / 4 / self.channels * self.channels);
        if block.len() < BLOCK * self.channels
            && let Some((mut child, messages)) = self.ffmpeg.take()
            && !child.wait()?.success()
        {
            info(&self.input)?; // a clear message when the file has no sound
            bail!("ffmpeg failed: {}", messages.read().trim());
        }
        Ok(!block.is_empty())
    }
}

impl Drop for SoundReader {
    fn drop(&mut self) {
        // Not read to its end: FFmpeg is not needed any more.
        if let Some((child, _)) = &mut self.ffmpeg {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

// Samples as the bytes of 32-bit floats.
fn write_samples(file: &mut impl Write, samples: &[f32]) -> std::io::Result<()> {
    file.write_all(bytemuck::cast_slice(samples))
}

/// What goes into the output beside the new sound.
#[derive(Clone, Copy, Default)]
struct Beside<'a> {
    from: Option<(&'a str, &'a Probe)>, // the file it was made from: its picture (or cover) and its tags are kept
    shortest: bool,                     // end with the shorter of picture and sound
}

/// A sound file (or a video's new sound) written block by block, through FFmpeg.
struct SoundWriter {
    child: std::process::Child,
    stdin: Option<std::process::ChildStdin>,
    messages: Messages,
}

impl SoundWriter {
    fn create(output: &str, channels: usize, beside: Beside) -> Result<SoundWriter> {
        let mut args = strings!["-f", "f32le", "-ar", RATE, "-ac", channels, "-i", "-"];
        let mut deep = false;
        if let Some((input, probed)) = beside.from {
            deep = is_deep(probed);
            args.extend(strings!["-i", input, "-map_metadata", "1"]);
            args.extend(picture_beside(probed, 1, output, true));
            args.extend(strings!["-map", "0:a"]);
        }
        args.extend(sound_codec(output, RATE, deep));
        if beside.shortest {
            args.push("-shortest".into());
        }
        args.push(output.to_string());
        let mut all = strings!["-hide_banner", "-loglevel", "error", "-y"];
        all.extend(bt709(&args));
        let (messages, stderr) = Messages::new()?;
        let mut command = std::process::Command::new(FFMPEG.as_str());
        command.args(reading_alpha(&all)).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::null()).stderr(stderr);
        let mut child = spawn_safely(&mut command)?;
        let stdin = child.stdin.take();
        Ok(SoundWriter { child, stdin, messages })
    }

    fn write(&mut self, block: &[f32]) -> Result<()> {
        // FFmpeg closes the pipe when it stops early: an error (told by `finish`), or a picture that ended before (-shortest).
        if self.stdin.as_mut().is_some_and(|stdin| write_samples(stdin, block).is_err()) {
            self.stdin = None;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        self.stdin = None;
        if !self.child.wait()?.success() {
            bail!("ffmpeg failed: {}", self.messages.read().trim());
        }
        Ok(())
    }
}

/// Write channels as a 32-bit float WAV file (no clipping before the final loudness step). rate: usually RATE.
/// Written a little at a time, so a long sound is not copied into memory again.
pub fn write_wav(output: &str, channels: &[Vec<f32>], rate: u32) -> Result<()> {
    let refs: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
    write_wav_slices(output, &refs, rate, false)
}

/// write_wav as 16-bit whole numbers (half the size; samples past -1..1 are clipped).
pub fn write_wav_16(output: &str, channels: &[Vec<f32>], rate: u32) -> Result<()> {
    let refs: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
    write_wav_slices(output, &refs, rate, true)
}

// write_wav for borrowed channels (a rendered Web Audio buffer), with hound. sixteen: 16-bit whole numbers, not 32-bit floats.
fn write_wav_slices(output: &str, channels: &[&[f32]], rate: u32, sixteen: bool) -> Result<()> {
    // hound panics on no channels or a 0 Hz rate, and keeps a frame's bytes in 16 bits and a second's in 32:
    // refuse what it cannot write before the file is made.
    let frame_bytes = channels.len() * 4;
    let fits = frame_bytes > 0 && frame_bytes <= usize::from(u16::MAX) && rate > 0 && (frame_bytes as u64) * u64::from(rate) <= u64::from(u32::MAX);
    if !fits {
        bail!("A WAV file needs 1 to 16383 channels and a sample rate above 0 Hz, not {} channels at {rate} Hz.", channels.len());
    }
    let (bits_per_sample, sample_format) = if sixteen { (16, hound::SampleFormat::Int) } else { (32, hound::SampleFormat::Float) };
    let mut wav = hound::WavWriter::create(output, hound::WavSpec { channels: channels.len() as u16, sample_rate: rate, bits_per_sample, sample_format })?;
    // Channels interleaved: left, right, left, right ...
    for i in 0..channels.first().map_or(0, |c| c.len()) {
        for channel in channels {
            let sample = channel.get(i).copied().unwrap_or(0.0);
            if sixteen {
                wav.write_sample((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
            } else {
                wav.write_sample(sample)?;
            }
        }
    }
    wav.finalize()?;
    // hound marks one float channel "front left" (FFmpeg then mixes it 3 dB down and will not encode it as AAC):
    // mark it mono (front centre) in the channel mask, bytes 40-43 of its header.
    if channels.len() == 1 && !sixteen {
        use std::io::Seek;
        let mut file = fs::OpenOptions::new().write(true).open(output)?;
        file.seek(std::io::SeekFrom::Start(40))?;
        file.write_all(&4u32.to_le_bytes())?;
    }
    Ok(())
}

/// Save channels (at RATE) in any sound format (by the output's extension).
pub fn save_sound(channels: &[Vec<f32>], output: &str) -> Result<()> {
    let refs: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
    save_slices(&refs, output)
}

// save_sound for borrowed channels.
fn save_slices(channels: &[&[f32]], output: &str) -> Result<()> {
    let mut writer = SoundWriter::create(output, channels.len(), Beside::default())?;
    let mut block = Vec::with_capacity(BLOCK * channels.len());
    let frames = channels.first().map_or(0, |c| c.len());
    for start in (0..frames).step_by(BLOCK) {
        block.clear();
        for i in start..(start + BLOCK).min(frames) {
            block.extend(channels.iter().map(|channel| channel[i]));
        }
        writer.write(&block)?;
    }
    writer.finish()
}

/// Build a Web Audio graph with `build(ctx)` and render `seconds` of it (stereo, RATE), faster than real time.
pub fn render_audio(seconds: f64, build: impl FnOnce(&OfflineAudioContext) -> Result<()>) -> Result<Channels> {
    let rendered = render_buffer(seconds, build)?;
    Ok((0..2).map(|c| rendered.get_channel_data(c).to_vec()).collect())
}

/// Channels as a Web Audio buffer (stereo; a mono sound is used for both sides).
pub fn audio_buffer(ctx: &OfflineAudioContext, channels: &[Vec<f32>]) -> AudioBuffer {
    let left = channels.first().map(Vec::as_slice).unwrap_or_default();
    let right = channels.get(1).map(Vec::as_slice).unwrap_or(left);
    let mut buffer = ctx.create_buffer(2, left.len().max(1), RATE as f32);
    buffer.copy_to_channel(left, 0);
    buffer.copy_to_channel(right, 1);
    buffer
}

// Scale so the loudest sample is at `peak` (0.89 = -1 dB).
fn set_peak(channels: &mut Channels, peak: f32) -> &mut Channels {
    let loudest = channels.iter().flatten().fold(0.0f32, |most, v| most.max(v.abs()));
    if loudest > 0.0 {
        channels.iter_mut().flatten().for_each(|v| *v *= peak / loudest);
    }
    channels
}

// Quick random numbers for noise and rooms (a fresh seed every run, like Math.random).
struct Random(u64);

impl Random {
    fn new() -> Random {
        Random(random_u64() | 1)
    }

    // A number from -1 to 1 (xorshift64*).
    fn signed(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        bits as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// Noise for sound design: "white" (hiss), "pink" (rain, wind) or "brown" (rumble).
pub fn noise(ctx: &OfflineAudioContext, seconds: f64, color: &str) -> AudioBuffer {
    audio_buffer(ctx, &noise_channels(seconds, color))
}

// The noise itself, as [left, right] (design scripts get it through their own noise()).
fn noise_channels(seconds: f64, color: &str) -> Channels {
    let length = (js_round(seconds * f64::from(RATE)) as usize).max(1);
    let mut random = Random::new();
    (0..2)
        .map(|_| {
            let (mut b0, mut b1, mut b2, mut last) = (0.0, 0.0, 0.0, 0.0);
            (0..length)
                .map(|_| {
                    let white = random.signed();
                    match color {
                        "pink" => {
                            // Paul Kellet's quick pink noise filter.
                            b0 = 0.99765 * b0 + white * 0.099046;
                            b1 = 0.963 * b1 + white * 0.2965164;
                            b2 = 0.57 * b2 + white * 1.0526913;
                            ((b0 + b1 + b2 + white * 0.1848) * 0.2) as f32
                        }
                        "brown" => {
                            last = (last + 0.02 * white) / 1.02;
                            (last * 3.5) as f32
                        }
                        _ => (white * 0.5) as f32,
                    }
                })
                .collect()
        })
        .collect()
}

// ---------- Tonal balance (how much bass, middle and treble) ----------

/// Octave bands, by their middle frequency in Hz.
pub const BAND_CENTERS: [f64; 10] = [31.0, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0];

/// A band's name: 31 → "31 Hz", 2000 → "2 kHz".
pub fn band_name(hz: f64) -> String {
    if hz >= 1000.0 { format!("{} kHz", hz / 1000.0) } else { format!("{hz} Hz") }
}

/// How strong each octave band is, in dB compared with the whole sound (one number per BAND_CENTERS entry).
/// 0 dB = all of it; -20 dB = a hundredth. rate: usually RATE.
pub fn band_levels(mono: &[f32], rate: u32) -> Result<Vec<f64>> {
    let mut bands = BandMeter::new(rate);
    bands.add(mono);
    bands.levels()
}

/// The band levels of a file, both channels averaged, read a little at a time.
pub fn band_levels_of(input: &str) -> Result<Vec<f64>> {
    let mut bands = BandMeter::new(RATE);
    each_mono_block(input, |mono| bands.add(mono))?;
    bands.levels()
}

// Adds up how strong every frequency is, one block of SIZE samples after the other.
struct BandMeter {
    rate: u32,
    fft: Arc<dyn rustfft::Fft<f64>>,
    window: Vec<f64>,
    waiting: Vec<f32>, // samples that do not fill a block yet
    power: Vec<f64>,
    blocks: usize,
}

impl BandMeter {
    const SIZE: usize = 8192;

    fn new(rate: u32) -> BandMeter {
        let size = BandMeter::SIZE;
        // Soft edges (Hann window).
        let window = (0..size).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (size - 1) as f64).cos()).collect();
        BandMeter { rate, fft: FftPlanner::new().plan_fft_forward(size), window, waiting: Vec::new(), power: vec![0.0; size / 2], blocks: 0 }
    }

    fn add(&mut self, mono: &[f32]) {
        self.waiting.extend_from_slice(mono);
        let mut blocks = self.waiting.chunks_exact(BandMeter::SIZE);
        for samples in &mut blocks {
            let mut block: Vec<Complex<f64>> = samples.iter().zip(&self.window).map(|(v, w)| Complex::from(f64::from(*v) * w)).collect();
            self.fft.process(&mut block);
            self.power.iter_mut().zip(&block).for_each(|(sum, value)| *sum += value.norm_sqr());
            self.blocks += 1;
        }
        self.waiting = blocks.remainder().to_vec();
    }

    fn levels(&self) -> Result<Vec<f64>> {
        if self.blocks == 0 {
            bail!("The sound is too short to measure (needs a quarter of a second or more).");
        }
        let between = |low: f64, high: f64| -> f64 {
            self.power.iter().enumerate().filter(|(k, _)| (low..high).contains(&(*k as f64 * f64::from(self.rate) / BandMeter::SIZE as f64))).map(|(_, power)| power).sum()
        };
        let total = between(22.0, 22600.0);
        let level = |center: &f64| 10.0 * (between(center / std::f64::consts::SQRT_2, center * std::f64::consts::SQRT_2).max(1e-20) / total.max(1e-20)).log10();
        Ok(BAND_CENTERS.iter().map(|center| round_to(level(center), 1)).collect())
    }
}

// Read a sound with both channels averaged into one (at RATE), a block at a time.
fn each_mono_block(input: &str, mut use_block: impl FnMut(&[f32])) -> Result<()> {
    let mut reader = SoundReader::open(input, 0.0, None)?;
    let (mut block, mut mono) = (Vec::new(), Vec::new());
    while reader.read(&mut block)? {
        mono.clear();
        mono.extend(block.chunks_exact(2).map(|frame| (frame[0] + frame[1]) / 2.0));
        use_block(&mono);
    }
    Ok(())
}

/// Both channels of a sound averaged into one (at RATE).
pub fn mono_of(input: &str) -> Result<Vec<f32>> {
    let mut sound = Vec::new();
    each_mono_block(input, |mono| sound.extend_from_slice(mono))?;
    Ok(sound)
}

/// EQ a sound toward the tonal balance of a reference (a track that sounds the way you want):
/// one gentle filter per octave, each at most 12 dB up or down. strength: 0..1 of the way there.
/// Answers { before, reference, after, gains } (each band name → dB).
pub fn match_reference(input: &str, output: &str, reference: &str, strength: f64) -> Result<Answer> {
    let before = band_levels_of(input)?;
    let target = band_levels_of(reference)?;
    let gains: Vec<f64> = before.iter().zip(&target).map(|(level, goal)| round_to(((goal - level) * strength).clamp(-12.0, 12.0), 1)).collect();
    let filter: Vec<String> = BAND_CENTERS.iter().zip(&gains).map(|(center, gain)| format!("equalizer=f={center}:t=o:w=1:g={gain}")).collect();
    // A video keeps its picture as it is.
    edit_sound(input, output, &[], &format!("{},{}", filter.join(","), limiter(input, output)?), true, &[])?;
    let after = band_levels_of(output)?;
    let named = |values: &[f64]| BAND_CENTERS.iter().zip(values).map(|(c, v)| (band_name(*c), json!(v))).collect::<Map<String, Value>>();
    answer(json!({ "before": named(&before), "reference": named(&target), "after": named(&after), "gains": named(&gains) }))
}

// ---------- Loudness: measuring it, and holding peaks under a ceiling ----------

/// Loudness is kept per tick: 1 ms.
const TICK: usize = RATE as usize / 1000;

// The true peak is the top of the wave between the samples too: three points between every two samples, each from the
// 16 samples around it.
const TAPS: usize = 16;
const AHEAD: usize = TAPS / 2; // a sample's peak is known this many samples later

/// Finds the true peak at every sample (the loudest channel's), block by block.
struct PeakFinder {
    points: [[f32; TAPS]; 3],
    channels: Vec<Vec<f32>>, // each channel's block, after the last TAPS - 1 samples before it
    peaks: Vec<f32>,
}

impl PeakFinder {
    fn new(channels: usize) -> PeakFinder {
        // Windowed sinc (a Hamming window over 16 samples).
        let points = [0.25, 0.5, 0.75].map(|part: f64| {
            let mut taps: [f64; TAPS] = std::array::from_fn(|k| {
                let x = std::f64::consts::PI * (k as f64 - (AHEAD as f64 - 1.0) - part);
                x.sin() / x * (0.54 + 0.46 * (x / AHEAD as f64).cos())
            });
            let sum: f64 = taps.iter().sum();
            taps.iter_mut().for_each(|tap| *tap /= sum);
            taps.map(|tap| tap as f32)
        });
        PeakFinder { points, channels: vec![vec![0.0; TAPS - 1]; channels], peaks: Vec::new() }
    }

    /// The peak at every frame of a block, AHEAD frames late. `over`: only what may pass this is looked at between the
    /// samples (most of a sound is far under its peaks).
    fn find(&mut self, block: &[f32], over: f32) -> &[f32] {
        const GROUP: usize = 16;
        let count = self.channels.len();
        let frames = block.len() / count;
        self.peaks.clear();
        self.peaks.resize(frames, 0.0);
        for (c, channel) in self.channels.iter_mut().enumerate() {
            channel.extend(block.chunks_exact(count).map(|frame| frame[c]));
            for (group, peaks) in self.peaks.chunks_mut(GROUP).enumerate() {
                let near = &channel[group * GROUP..];
                let mut top = 0.0f32;
                for (peak, v) in peaks.iter_mut().zip(&near[AHEAD - 1..]) {
                    *peak = peak.max(v.abs());
                    top = top.max(v.abs());
                }
                // Between samples a wave can stand up to twice as high as at the samples beside it.
                if top.max(near[AHEAD + peaks.len() - 1].abs()) * 2.0 <= over {
                    continue;
                }
                for taps in &self.points {
                    let mut between = [0.0f32; GROUP];
                    for (k, tap) in taps.iter().enumerate() {
                        for (sum, v) in between.iter_mut().zip(&near[k..]) {
                            *sum += tap * v;
                        }
                    }
                    for (peak, v) in peaks.iter_mut().zip(between) {
                        *peak = peak.max(v.abs());
                    }
                }
            }
            channel.drain(..frames);
        }
        &self.peaks
    }
}

/// The "K" curve of ITU-R BS.1770 (a high shelf for the head, then a low cut), on two channels at once.
#[derive(Clone, Copy, Default)]
struct Weighting {
    state: [[f64; 2]; 4],
}

impl Weighting {
    // At 48000 per second.
    const SHELF: [f64; 5] = [1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585];
    const LOW_CUT: [f64; 5] = [1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621];

    // The next sample of both channels, squared.
    fn power(&mut self, v: [f32; 2]) -> [f64; 2] {
        let mut out = v.map(f64::from);
        for (n, [b0, b1, b2, a1, a2]) in [Weighting::SHELF, Weighting::LOW_CUT].into_iter().enumerate() {
            for (c, v) in out.iter_mut().enumerate() {
                let x = *v;
                let y = b0 * x + self.state[2 * n][c];
                self.state[2 * n][c] = b1 * x - a1 * y + self.state[2 * n + 1][c];
                self.state[2 * n + 1][c] = b2 * x - a2 * y;
                *v = y;
            }
        }
        out.map(|v| v * v)
    }
}

/// Listens to a sound block by block, and keeps how loud every tick is (as EBU R128 hears it) and its true peak.
struct Meter {
    filters: Vec<Weighting>, // one for every two channels
    weights: Vec<f64>,
    finder: PeakFinder,
    top: f32, // the highest peak so far
    ticks: Vec<Tick>,
    part: (usize, f64, f32), // the tick being filled: frames, power, peak
}

/// One millisecond: its power (all channels, K-weighted) and its true peak.
#[derive(Clone, Copy)]
struct Tick {
    power: f32,
    peak: f32,
}

impl Meter {
    fn new(channels: usize) -> Meter {
        // Surround: the bass channel does not count, the ones behind count 1.5 dB more.
        let weights = (0..channels).map(|c| if channels >= 6 { [1.0, 1.0, 1.0, 0.0].get(c).copied().unwrap_or(1.41) } else { 1.0 }).collect();
        Meter { filters: vec![Weighting::default(); channels.div_ceil(2)], weights, finder: PeakFinder::new(channels), top: 0.0, ticks: Vec::new(), part: (0, 0.0, 0.0) }
    }

    fn add(&mut self, block: &[f32]) {
        // (What is 12 dB under the top does not need its exact peak.)
        let peaks = self.finder.find(block, self.top / 4.0);
        let (mut count, mut power, mut peak) = self.part;
        for (frame, top) in block.chunks_exact(self.weights.len()).zip(peaks) {
            for ((pair, filter), weights) in frame.chunks(2).zip(&mut self.filters).zip(self.weights.chunks(2)) {
                let powers = filter.power([pair[0], pair.get(1).copied().unwrap_or(0.0)]);
                power += powers[0] * weights[0] + powers[1] * weights.get(1).copied().unwrap_or(0.0);
            }
            peak = peak.max(*top);
            count += 1;
            if count == TICK {
                self.ticks.push(Tick { power: (power / TICK as f64) as f32, peak });
                self.top = self.top.max(peak);
                (count, power, peak) = (0, 0.0, 0.0);
            }
        }
        self.part = (count, power, peak);
    }

    /// The sound has ended: what is left becomes the last tick.
    fn finish(mut self) -> Vec<Tick> {
        self.add(&vec![0.0; AHEAD * self.weights.len()]);
        let (count, power, peak) = self.part;
        if count > 0 {
            self.ticks.push(Tick { power: (power / count as f64) as f32, peak });
        }
        self.ticks
    }
}

impl PeakFinder {
    /// Bend a block's wave with `curve`, at 4x the rate: what the bend adds above half the rate is averaged away instead
    /// of folding back as a harsh, wrong pitch. (The sound comes out AHEAD frames later.)
    fn shape(&mut self, block: &mut [f32], curve: impl Fn(f32) -> f32) {
        let count = self.channels.len();
        for (c, channel) in self.channels.iter_mut().enumerate() {
            channel.extend(block.chunks_exact(count).map(|frame| frame[c]));
            let mut last = [0.0; 3];
            for (n, frame) in block.chunks_exact_mut(count).enumerate() {
                let near = &channel[n..n + TAPS];
                let here = curve(near[AHEAD - 1]);
                let points = self.points.each_ref().map(|taps| curve(taps.iter().zip(near).map(|(tap, v)| tap * v).sum()));
                // A triangle over the four points before and after the sample.
                frame[c] = (4.0 * here + 3.0 * (last[2] + points[0]) + 2.0 * (last[1] + points[1]) + last[0] + points[2]) / 16.0;
                last = points;
            }
            channel.drain(..block.len() / count);
        }
    }
}

// Listen to a whole sound.
fn listen_to(mut reader: SoundReader) -> Result<Vec<Tick>> {
    let mut meter = Meter::new(reader.channels);
    let mut block = Vec::new();
    while reader.read(&mut block)? {
        meter.add(&block);
    }
    Ok(meter.finish())
}

// A power as loudness (LUFS), and an amplitude as dB (never under -100).
fn lufs_of(power: f64) -> f64 {
    -0.691 + 10.0 * power.max(1e-10).log10()
}
fn db(amplitude: f64) -> f64 {
    20.0 * amplitude.max(1e-5).log10()
}

// EBU R128's integrated loudness of ticks: moments of 0.4 s, four a tick apart in every one, without the silent ones (under
// -70 LUFS) and the ones 10 LU under the rest. None: shorter than 0.4 s, or silent.
fn loudness(powers: impl Iterator<Item = f64>) -> Option<f64> {
    let mut steps: Vec<f64> = Vec::new(); // of 100 ms
    let (mut sum, mut count) = (0.0, 0);
    for power in powers {
        sum += power;
        count += 1;
        if count == 100 {
            steps.push(sum / 100.0);
            (sum, count) = (0.0, 0);
        }
    }
    let moments: Vec<f64> = steps.windows(4).map(|four| four.iter().sum::<f64>() / 4.0).collect();
    let over = |gate: f64| {
        let (sum, count) = moments.iter().filter(|power| lufs_of(**power) > gate).fold((0.0, 0), |(sum, count), power| (sum + power, count + 1));
        (count > 0).then(|| sum / f64::from(count))
    };
    over(lufs_of(over(-70.0)?) - 10.0).map(lufs_of)
}

fn loudness_of(ticks: &[Tick]) -> Option<f64> {
    loudness(ticks.iter().map(|tick| f64::from(tick.power)))
}

// How loud a sound is, also when it is too short for EBU R128 (a click): then its average.
fn level_of(ticks: &[Tick]) -> f64 {
    loudness_of(ticks).unwrap_or_else(|| lufs_of(ticks.iter().map(|tick| f64::from(tick.power)).sum::<f64>() / ticks.len().max(1) as f64))
}

fn true_peak_of(ticks: &[Tick]) -> f64 {
    db(f64::from(ticks.iter().fold(0.0f32, |most, tick| most.max(tick.peak))))
}

/// How a limiter turns a sound down around its peaks: it is down before a peak comes, in a smooth curve, and comes
/// back slowly after it. `step` by `step` (a sample, or a tick when only the loudness it leaves is asked).
struct Ducker {
    window: usize, // steps it looks ahead
    count: usize,
    needs: VecDeque<(usize, f32)>, // the lowest gains that are coming up
    gain: f32,
    back: f32, // the part of the way back that it goes in a step
    first: Smooth,
    second: Smooth,
    still: usize, // for how many steps it has had nothing to do
}

// The average of the last values.
struct Smooth {
    values: Vec<f32>,
    at: usize,
    sum: f64,
}

impl Smooth {
    fn new(size: usize) -> Smooth {
        Smooth { values: vec![1.0; size], at: 0, sum: size as f64 }
    }

    fn next(&mut self, value: f32) -> f32 {
        self.sum += f64::from(value) - f64::from(std::mem::replace(&mut self.values[self.at], value));
        self.at = (self.at + 1) % self.values.len();
        (self.sum / self.values.len() as f64) as f32
    }
}

/// How far the limiter looks ahead, and how long it takes to come back (seconds).
const LOOK_AHEAD: f64 = 0.004;
const COME_BACK: f64 = 0.05;

impl Ducker {
    fn new(steps_a_second: f64) -> Ducker {
        let half = (LOOK_AHEAD / 2.0 * steps_a_second).round() as usize;
        Ducker {
            window: 2 * half - 1,
            count: 0,
            needs: VecDeque::new(),
            gain: 1.0,
            back: (1.0 - (-1.0 / (COME_BACK * steps_a_second)).exp()) as f32,
            first: Smooth::new(half),
            second: Smooth::new(half),
            still: 2 * half,
        }
    }

    /// `need`: the gain (at most 1) that brings this step's peak under the ceiling. Answers the gain of the step
    /// `window - 1` before it.
    fn next(&mut self, need: f32) -> f32 {
        if need >= 1.0 && self.gain == 1.0 {
            self.still += 1;
            if self.still > self.window {
                self.needs.clear();
                return 1.0;
            }
        } else {
            self.still = 0;
        }
        while self.needs.back().is_some_and(|(_, last)| *last >= need) {
            self.needs.pop_back();
        }
        self.needs.push_back((self.count, need));
        if self.needs.front().is_some_and(|(at, _)| at + self.window <= self.count) {
            self.needs.pop_front();
        }
        self.count += 1;
        let lowest = self.needs.front().map_or(1.0, |(_, need)| *need);
        self.gain = lowest.min(self.gain + (lowest - self.gain) * self.back);
        if self.gain > 0.99999 {
            self.gain = 1.0;
        }
        let halfway = self.first.next(self.gain);
        self.second.next(halfway)
    }
}

/// Turns a sound up or down by `gain` and holds its true peaks under `ceiling`. What stays under it is left exactly as it is.
struct Limiter {
    gain: f32,
    ceiling: f32,
    finder: PeakFinder,
    ducker: Ducker,
    waiting: Vec<f32>, // what went in and has not come out
    early: usize,      // samples of silence still to leave out at the start
}

impl Limiter {
    // gain and ceiling in dB.
    fn new(channels: usize, gain: f64, ceiling: f64) -> Limiter {
        let ducker = Ducker::new(f64::from(RATE));
        let late = AHEAD + ducker.window - 1;
        Limiter {
            gain: 10f64.powf(gain / 20.0) as f32,
            ceiling: 10f64.powf(ceiling / 20.0) as f32,
            finder: PeakFinder::new(channels),
            ducker,
            waiting: vec![0.0; late * channels],
            early: late * channels,
        }
    }

    // The next block, in place (the first one comes out shorter, see `finish`).
    fn run(&mut self, block: &mut Vec<f32>) {
        let channels = self.finder.channels.len();
        block.iter_mut().for_each(|v| *v *= self.gain);
        self.waiting.extend_from_slice(block);
        let peaks = self.finder.find(block, self.ceiling);
        for ((frame, waited), peak) in block.chunks_exact_mut(channels).zip(self.waiting.chunks_exact(channels)).zip(peaks) {
            let gain = self.ducker.next(if *peak > self.ceiling { self.ceiling / peak } else { 1.0 });
            for (v, waited) in frame.iter_mut().zip(waited) {
                *v = waited * gain;
            }
        }
        self.waiting.drain(..block.len());
        let skip = self.early.min(block.len());
        block.drain(..skip);
        self.early -= skip;
    }

    // The end of the sound, that was still waiting.
    fn finish(mut self) -> Vec<f32> {
        let mut rest = vec![0.0; self.waiting.len()];
        self.run(&mut rest);
        rest
    }
}

// The gain (dB) that brings a sound to `lufs` with its peaks held under `ceiling` dB. The limiter takes loudness off, so
// it is tried on the ticks, which takes no time, until the loudness is right.
fn gain_for(ticks: &[Tick], lufs: f64, ceiling: f64) -> f64 {
    let without = lufs - level_of(ticks);
    let tried = |gain: f64| {
        let (amount, ceiling) = (10f64.powf(gain / 20.0) as f32, 10f64.powf(ceiling / 20.0) as f32);
        let mut ducker = Ducker::new(1000.0);
        let need = |tick: &Tick| (ceiling / (tick.peak * amount).max(1e-9)).min(1.0);
        // The gain of a tick comes out of the ducker a little later.
        let late = ducker.window - 1;
        let mut gains = ticks.iter().map(need).chain(std::iter::repeat_n(1.0, late)).map(|need| ducker.next(need)).skip(late).collect::<Vec<f32>>().into_iter();
        loudness(ticks.iter().map(|tick| f64::from(tick.power) * f64::from(gains.next().unwrap_or(1.0) * amount).powi(2)))
    };
    if true_peak_of(ticks) + without <= ceiling {
        return without;
    }
    let (mut low, mut high) = (without, without + 30.0);
    for _ in 0..14 {
        let middle = (low + high) / 2.0;
        if tried(middle).is_some_and(|loud| loud < lufs) { low = middle } else { high = middle }
    }
    (low + high) / 2.0
}

/// What `master` made: its loudness (LUFS) and true peak (dB).
struct Mastered {
    lufs: f64,
    peak: f64,
}

// Write a sound at `lufs` with true peaks under `peak` dB. ticks: the sound, measured. open: starts reading it. The
// result is measured, and made again when an encoder (MP3, AAC) pushed its peaks over.
fn master(ticks: &[Tick], open: &dyn Fn() -> Result<SoundReader>, output: &str, beside: Beside, (lufs, peak): (f64, f64)) -> Result<Mastered> {
    let exact = has_extension(output, &["wav", "flac", "aif", "aiff"]);
    // Room for what an encoder adds to the peaks.
    let mut ceiling = peak - if exact { 0.2 } else { 0.8 };
    let mut correction = 0.0;
    let mut tries = 0;
    loop {
        tries += 1;
        let mut reader = open()?;
        let channels = reader.channels;
        let mut limiter = Limiter::new(channels, gain_for(ticks, lufs + correction, ceiling), ceiling);
        let mut writer = SoundWriter::create(output, channels, beside)?;
        let mut meter = Meter::new(channels);
        let mut block = Vec::new();
        let mut put = |block: &[f32]| {
            if exact {
                meter.add(block);
            }
            writer.write(block)
        };
        while reader.read(&mut block)? {
            limiter.run(&mut block);
            put(&block)?;
        }
        put(&limiter.finish())?;
        writer.finish()?;
        let made = if exact { meter.finish() } else { listen_to(SoundReader::open_as_is(output, channels)?)? };
        let made = Mastered { lufs: level_of(&made), peak: true_peak_of(&made) };
        let off = lufs - made.lufs;
        if tries == 4 || (made.peak <= peak && off.abs() <= 0.3) {
            return Ok(made);
        }
        ceiling -= (made.peak - peak + 0.1).max(0.0);
        if off.abs() > 0.3 {
            correction += off;
        }
    }
}

// ---------- Rooms (reverb) ----------

/// A room for reverb. seconds: how long the echo lasts. dark: how fast high sounds die away (0 = bright, 1 = dark).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Room {
    pub seconds: f64,
    pub predelay: f64,
    pub dark: f64,
}

/// The rooms by name, in order.
pub const ROOMS: &[(&str, Room)] = &[
    ("room", Room { seconds: 0.7, predelay: 0.008, dark: 0.5 }),
    ("studio", Room { seconds: 0.35, predelay: 0.004, dark: 0.4 }),
    ("hall", Room { seconds: 2.4, predelay: 0.025, dark: 0.6 }),
    ("plate", Room { seconds: 1.6, predelay: 0.0, dark: 0.15 }),
    ("cathedral", Room { seconds: 5.5, predelay: 0.05, dark: 0.75 }),
];

/// A room by name (TypeScript's ROOMS[name]).
pub fn room(name: &str) -> Option<Room> {
    ROOMS.iter().find(|(n, _)| *n == name).map(|(_, r)| *r)
}

/// The room names, for messages and usage lines.
pub fn room_names() -> Vec<&'static str> {
    ROOMS.iter().map(|(n, _)| *n).collect()
}

/// A soft-clipping curve for a WaveShaper: the bigger `drive`, the more crunch (1 = barely, 30+ = heavy distortion).
pub fn drive_curve(drive: f64) -> Vec<f32> {
    (0..2048).map(|i| ((drive * (f64::from(i) / 1023.5 - 1.0)).tanh() / drive.tanh()) as f32).collect()
}

/// The echo of a room, as [left, right]: a few early reflections off its walls, then a dense tail in which high sounds
/// die away sooner than low ones, the more so the darker the room. The same every time.
fn room_echo(room: Room) -> Channels {
    let rate = f64::from(RATE);
    let start = js_round(room.predelay * rate) as usize;
    let length = start + js_round(room.seconds * rate) as usize;
    let mut random = Random(0x6A6F_4564_6974 | 1);
    let mut channels: Channels = (0..2)
        .map(|side| {
            let mut channel = vec![0.0f32; length];
            // How long each part of the sound rings (-60 dB): under 500 Hz, the middle, and over 4000 Hz.
            let fades = [1.1, 1.0, 1.0 - 0.75 * room.dark].map(|part| (-6.9 / (part * room.seconds * rate)).exp());
            let slow = [500.0, 4000.0, 120.0].map(|hz: f64| (-2.0 * std::f64::consts::PI * hz / rate).exp());
            let (mut low, mut middle, mut rumble) = (0.0, 0.0, 0.0);
            let mut levels = [1.0, 1.0, 1.0 - 0.6 * room.dark];
            let dense = (0.02 + room.seconds * 0.01) * rate; // the tail thickens over the first moments
            for (i, sample) in channel.iter_mut().skip(start).enumerate() {
                let noise = random.signed();
                low = slow[0] * low + (1.0 - slow[0]) * noise;
                middle = slow[1] * middle + (1.0 - slow[1]) * noise;
                let v = low * levels[0] + (middle - low) * levels[1] + (noise - middle) * levels[2];
                rumble = slow[2] * rumble + (1.0 - slow[2]) * v; // no mud under the voice
                *sample = ((v - rumble) * (0.3 + 0.7 * (i as f64 / dense).min(1.0))) as f32;
                levels.iter_mut().zip(fades).for_each(|(level, fade)| *level *= fade);
            }
            // The walls: a bigger room answers later. Left and right hear them at different times.
            let size = (room.seconds / 2.0).clamp(0.25, 1.6);
            for (k, ms) in [[9.7, 11.3], [17.1, 14.9], [23.9, 27.7], [33.1, 30.7], [41.9, 45.1], [55.7, 51.7]].iter().enumerate() {
                let at = start + (ms[side] * size / 1000.0 * rate) as usize;
                let sign = if (k + side) % 3 == 1 { -1.0 } else { 1.0 };
                // (each a little soft, as off a real wall)
                for (n, part) in [0.25, 0.5, 0.25].iter().enumerate() {
                    if let Some(sample) = channel.get_mut(at + n) {
                        *sample += sign * part * 1.6 * 0.8f32.powi(k as i32);
                    }
                }
            }
            channel
        })
        .collect();
    // As loud as the browsers' reverb makes it (Web Audio's ConvolverNode, "normalize"): longer rooms are louder.
    let average = (channels.iter().flatten().map(|v| f64::from(*v).powi(2)).sum::<f64>() / (2 * length) as f64).sqrt();
    let scale = (0.00125 * 44100.0 / rate / average.max(1e-9)) as f32;
    channels.iter_mut().flatten().for_each(|v| *v *= scale);
    channels
}

/// Plays a stereo sound in a room, block by block: only the echo comes out. (Convolution with FFTs: the echo is cut into
/// parts as long as a block, and every block meets every part once.)
struct Echo {
    parts: Vec<[Vec<Complex<f32>>; 2]>, // the room's spectrum, part by part: left and right
    heard: VecDeque<[Vec<Complex<f32>>; 2]>, // the last blocks' spectra, the newest first
    before: Vec<f32>,                   // the block before this one
    forward: Arc<dyn rustfft::Fft<f32>>,
    back: Arc<dyn rustfft::Fft<f32>>,
}

impl Echo {
    fn new(name: &str) -> Result<Echo> {
        let Some(room) = room(name) else { bail!("Unknown reverb \"{name}\". Rooms: {}", room_names().join(", ")) };
        let echo = room_echo(room);
        let mut planner = FftPlanner::new();
        let (forward, back) = (planner.plan_fft_forward(2 * BLOCK), planner.plan_fft_inverse(2 * BLOCK));
        let mut parts = Vec::new();
        for (left, right) in echo[0].chunks(BLOCK).zip(echo[1].chunks(BLOCK)) {
            let mut both = vec![Complex::default(); 2 * BLOCK];
            for (sum, (l, r)) in both.iter_mut().zip(left.iter().zip(right)) {
                *sum = Complex::new(*l, *r) / (2 * BLOCK) as f32; // (rustfft does not scale back)
            }
            forward.process(&mut both);
            parts.push(split_spectrum(&both));
        }
        Ok(Echo { parts, heard: VecDeque::new(), before: vec![0.0; 2 * BLOCK], forward, back })
    }

    // The echo of a whole block (left, right, left, right ...), added to `out` at `volume`.
    fn add(&mut self, block: &[f32], volume: f32, out: &mut [f32]) {
        // Walls mix the sides: a sound on the left is heard from the right a little too.
        let mut both: Vec<Complex<f32>> = self.before.chunks_exact(2).chain(block.chunks_exact(2)).map(|frame| Complex::new(0.75 * frame[0] + 0.25 * frame[1], 0.75 * frame[1] + 0.25 * frame[0])).collect();
        self.before.copy_from_slice(block);
        self.forward.process(&mut both);
        self.heard.push_front(split_spectrum(&both));
        self.heard.truncate(self.parts.len());
        let mut sums = [vec![Complex::default(); BLOCK + 1], vec![Complex::default(); BLOCK + 1]];
        for (part, heard) in self.parts.iter().zip(&self.heard) {
            for side in 0..2 {
                for (sum, (a, b)) in sums[side].iter_mut().zip(part[side].iter().zip(&heard[side])) {
                    *sum += a * b;
                }
            }
        }
        let mut both = join_spectra(&sums[0], &sums[1]);
        self.back.process(&mut both);
        for (frame, v) in out.chunks_exact_mut(2).zip(&both[BLOCK..]) {
            frame[0] += v.re * volume;
            frame[1] += v.im * volume;
        }
    }
}

// The other way: two real sounds go back together, as one complex one.
fn join_spectra(left: &[Complex<f32>], right: &[Complex<f32>]) -> Vec<Complex<f32>> {
    let half = left.len() - 1;
    let i = Complex::new(0.0, 1.0);
    let mut both = vec![Complex::default(); 2 * half];
    for k in 0..=half {
        both[k] = left[k] + i * right[k];
        if k > 0 && k < half {
            both[2 * half - k] = left[k].conj() + i * right[k].conj();
        }
    }
    both
}

// The spectra of two real sounds that were transformed as one complex sound (left + i right), up to half the rate.
fn split_spectrum(both: &[Complex<f32>]) -> [Vec<Complex<f32>>; 2] {
    let size = both.len();
    let pair = |k: usize| (both[k], both[(size - k) % size].conj());
    let left = (0..=size / 2).map(|k| { let (a, b) = pair(k); (a + b) / 2.0 }).collect();
    let right = (0..=size / 2).map(|k| { let (a, b) = pair(k); (a - b) * Complex::new(0.0, -0.5) }).collect();
    [left, right]
}

// ---------- Longer or shorter without another pitch ----------

/// Plays a sound faster or slower at its own pitch (a phase vocoder). Moments (85 ms of music, 43 ms of speech) are taken from the sound closer
/// together or further apart than they are put down again, each turned so its notes go on where the last one left them:
/// every note, with all that belongs to it, by one turn, the same in all channels. An attack (a drum, a plucked string)
/// is copied as it is, not stretched, so it stays sharp.
struct Stretcher {
    size: usize, // a moment, in frames
    hop: usize,  // how far apart they are put down: a quarter of it
    speed: f64,
    window: Vec<f32>,
    forward: Arc<dyn rustfft::Fft<f32>>,
    back: Arc<dyn rustfft::Fft<f32>>,
    input: Vec<Vec<f32>>, // each channel, from frame `start` of the sound on (it begins half a moment early, with silence)
    start: isize,
    ended: Option<usize>, // the sound's length, once it is known
    attacks: VecDeque<isize>, // where they are, in frames
    steps: Vec<f32>,      // the energy of the last steps of 5 ms (for finding attacks)
    at: f64,              // the middle of the next moment, in frames
    moments: usize,       // moments put down
    copying: bool,        // in an attack
    last: Vec<Vec<Complex<f32>>>, // the last moment as it was put down, each channel's spectrum
    out: Vec<Vec<f32>>,   // each channel's sum of moments that is not finished
}

impl Stretcher {
    const STEP: usize = RATE as usize / 200;

    // speech: its sounds change faster than notes do, and have no chords to keep apart: shorter moments suit it.
    fn new(channels: usize, speed: f64, speech: bool) -> Stretcher {
        let size = if speech { 2048 } else { 4096 };
        let hop = size / 4;
        let mut planner = FftPlanner::new();
        Stretcher {
            size,
            hop,
            speed,
            window: (0..size).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / size as f64).cos()) as f32).collect(),
            forward: planner.plan_fft_forward(size),
            back: planner.plan_fft_inverse(size),
            input: vec![vec![0.0; size / 2 + hop]; channels],
            start: -((size / 2 + hop) as isize),
            ended: None,
            attacks: VecDeque::new(),
            steps: vec![0.0; 12],
            at: 0.0,
            moments: 0,
            copying: true,
            last: vec![vec![Complex::default(); size / 2 + 1]; channels],
            out: vec![vec![0.0; size]; channels],
        }
    }

    // The next block of the sound. What is ready is added to `ready` (left, right, left, right ...).
    fn add(&mut self, block: &[f32], ready: &mut Vec<f32>) {
        let count = self.input.len();
        let old = self.input[0].len();
        for (c, channel) in self.input.iter_mut().enumerate() {
            channel.extend(block.chunks_exact(count).map(|frame| frame[c]));
        }
        // An attack: 5 ms with far more energy (mostly in the high sounds) than any 5 ms of the 50 before them.
        // (BLOCK is a whole number of steps, so steps never reach over two blocks.)
        for (k, step) in block.chunks(count * Stretcher::STEP).enumerate() {
            let energy = (count..step.len()).map(|i| (step[i] - step[i - count]).powi(2)).sum::<f32>() / Stretcher::STEP as f32;
            let before = self.steps.iter().fold(0.0f32, |most, e| most.max(*e));
            let frame = self.start + (old + k * Stretcher::STEP) as isize;
            if energy > 1e-7 && energy > 5.0 * before {
                self.attacks.push_back(frame);
            }
            self.steps.remove(0);
            self.steps.push(energy);
        }
        self.run(ready);
    }

    // The sound has ended after `frames` frames.
    fn finish(&mut self, frames: usize, ready: &mut Vec<f32>) {
        self.ended = Some(frames);
        self.input.iter_mut().for_each(|channel| channel.extend(vec![0.0; 2 * self.size]));
        self.run(ready);
    }

    // The spectra of the moment around `middle`.
    fn moment(&self, middle: isize) -> Vec<Vec<Complex<f32>>> {
        let from = (middle - self.start) as usize - self.size / 2;
        let mut spectra = Vec::new();
        for pair in self.input.chunks(2) {
            let (left, right) = (&pair[0][from..], &pair[pair.len() - 1][from..]);
            let mut both: Vec<Complex<f32>> = self.window.iter().zip(left.iter().zip(right)).map(|(w, (l, r))| Complex::new(l * w, r * w)).collect();
            self.forward.process(&mut both);
            spectra.extend(split_spectrum(&both));
        }
        spectra.truncate(self.input.len());
        spectra
    }

    // Put down every moment whose sound is here.
    fn run(&mut self, ready: &mut Vec<f32>) {
        let (size, hop) = (self.size, self.hop);
        let half = size as isize / 2;
        // (An attack is looked for a little ahead.)
        while (self.at as isize) + half + 1 < self.start + self.input[0].len() as isize {
            if self.ended.is_some_and(|frames| self.moments as f64 * hop as f64 > frames as f64 / self.speed + half as f64) {
                return;
            }
            let middle = self.at.round() as isize;
            let mut now = self.moment(middle);
            while self.attacks.front().is_some_and(|attack| *attack + Stretcher::lead(4) < middle) {
                self.attacks.pop_front();
            }
            // How far behind (or before) the even pace this is.
            let off = self.moments as f64 * hop as f64 * self.speed - self.at;
            let attack = self.attacks.front().is_some_and(|attack| *attack - Stretcher::lead(1) <= middle) && off.abs() < 3000.0;
            if !(attack && !self.copying) && self.moments > 0 {
                self.turn(&mut now, middle - hop as isize);
            }
            self.copying = attack;
            self.put_down(&now);
            self.last = now;
            for i in 0..hop {
                ready.extend(self.out.iter().map(|channel| channel[i]));
            }
            for channel in &mut self.out {
                channel.drain(..hop);
                channel.resize(size, 0.0);
            }
            self.moments += 1;
            let pace = hop as f64 * self.speed;
            self.at += if attack { hop as f64 } else { pace + (off * 0.25).clamp(-0.4 * pace, 0.4 * pace) };
            // What no later moment needs goes.
            let past = ((self.at as isize - half - hop as isize - 1 - self.start).max(0) as usize).min(self.input[0].len());
            if past > BLOCK {
                self.input.iter_mut().for_each(|channel| _ = channel.drain(..past));
                self.start += past as isize;
            }
        }
    }

    // Part of an attack's time, in quarters of 50 ms.
    const fn lead(quarters: isize) -> isize {
        quarters * RATE as isize / 80
    }

    // Turn every note of a moment so it goes on from the last one put down: by as much as that one was turned from the
    // sound one hop before this moment.
    fn turn(&self, now: &mut [Vec<Complex<f32>>], one_hop_before: isize) {
        let before = self.moment(one_hop_before);
        let bins = now[0].len();
        let power: Vec<f32> = (0..bins).map(|k| now.iter().map(|spectrum| spectrum[k].norm_sqr()).sum()).collect();
        let mut from = 0; // the first bin of this note
        let mut note = 0; // its strongest bin
        let mut turn = |note: usize, bins: std::ops::Range<usize>| {
            let sum: Complex<f32> = self.last.iter().zip(&before).map(|(last, before)| last[note] * before[note].conj()).sum();
            let size = sum.norm();
            let turned = if size > 0.0 { sum / size } else { Complex::new(1.0, 0.0) };
            now.iter_mut().for_each(|spectrum| spectrum[bins.clone()].iter_mut().for_each(|v| *v *= turned));
        };
        let is_note = |k: usize| k >= 2 && k + 2 < bins && power[k] > power[k - 1] && power[k] > power[k - 2] && power[k] >= power[k + 1] && power[k] >= power[k + 2];
        for k in (0..bins).filter(|k| is_note(*k)) {
            if note > 0 {
                // Two notes part at the quietest bin between them.
                let edge = (note..k).min_by(|a, b| power[*a].total_cmp(&power[*b])).unwrap_or(k);
                turn(note, from..edge);
                from = edge;
            }
            note = k;
        }
        turn(note, from..bins);
    }

    fn put_down(&mut self, spectra: &[Vec<Complex<f32>>]) {
        // (Four windows, squared, add up to 1.5; rustfft does not scale back.)
        let scale = 1.0 / (1.5 * self.size as f32);
        for (pair, out) in spectra.chunks(2).zip(self.out.chunks_mut(2)) {
            let mut both = join_spectra(&pair[0], pair.get(1).unwrap_or(&pair[0]));
            self.back.process(&mut both);
            for ((v, w), i) in both.iter().zip(&self.window).zip(0..) {
                out[0][i] += v.re * w * scale;
                if let Some(right) = out.get_mut(1) {
                    right[i] += v.im * w * scale;
                }
            }
        }
    }
}

// Is this speech, by its first two minutes?
fn is_speech(input: &str) -> Result<bool> {
    let mut reader = SoundReader::open(input, 0.0, Some(120.0))?;
    let (mut levels, mut block) = (Vec::new(), Vec::new());
    while reader.read(&mut block)? {
        let step = 2 * RATE as usize / 50;
        levels.extend(block.chunks_exact(step).map(|step| (step.chunks_exact(2).map(|frame| (f64::from(frame[0] + frame[1]) / 2.0).powi(2)).sum::<f64>() / (step.len() / 2) as f64).sqrt()));
    }
    Ok(share_of(&levels).is_some_and(|share| share >= SPEECH_SHARE))
}

// Play a sound at `speed` (2 = twice as fast) and its pitch `pitch` times as high.
fn stretch(input: &str, output: &str, speed: f64, pitch: f64) -> Result<()> {
    let probed = probe(&require_file(input)?)?;
    let Some(audio) = probed.audio() else { bail!("No audio in {input}.") };
    let channels = audio.channels.unwrap_or(2).max(1) as usize;
    let rate = audio.sample_rate.as_deref().map_or(f64::from(RATE), js_number);
    // Played faster, a sound is higher too: the stretcher takes the rest of the speed.
    let filter = if pitch == 1.0 { "anull".to_string() } else { format!("asetrate={},aresample={RATE}", js_round(rate * pitch)) };
    let mut reader = SoundReader::start(input, 0.0, None, channels, &["-ac", &channels.to_string(), "-af", &filter])?;
    let mut writer = SoundWriter::create(output, channels, Beside { from: Some((input, &probed)), shortest: false })?;
    let mut stretcher = Stretcher::new(channels, speed / pitch, is_speech(input)?);
    let (mut frames, mut written) = (0, 0);
    let mut skip = stretcher.size / 2 * channels; // the first moment starts before the sound
    let (mut block, mut ready) = (Vec::new(), Vec::new());
    let mut more = true;
    while more {
        more = reader.read(&mut block)?;
        if more {
            frames += block.len() / channels;
            stretcher.add(&block, &mut ready);
        } else {
            stretcher.finish(frames, &mut ready);
        }
        let early = skip.min(ready.len());
        skip -= early;
        ready.drain(..early);
        if !more {
            ready.resize((js_round(frames as f64 * pitch / speed) as usize * channels).saturating_sub(written), 0.0);
        }
        written += ready.len();
        writer.write(&ready)?;
        ready.clear();
    }
    writer.finish()
}

// ---------- Voice styles ----------

/// One filter of a voice style: [type, frequency, gain?, q?].
pub type Filter = (&'static str, f64, Option<f64>, Option<f64>);

/// A voice style: filters, optional drive, a compressor [threshold, ratio], and mono.
#[derive(Debug, Clone, Copy)]
pub struct VoiceStyle {
    pub filters: &'static [Filter],
    pub drive: Option<f64>,
    pub compress: (f64, f64),
    pub mono: bool,
}

/// The voice styles by name, in order.
pub const VOICES: &[(&str, VoiceStyle)] = &[
    (
        "podcast",
        VoiceStyle {
            filters: &[("highpass", 80.0, None, None), ("peaking", 300.0, Some(-3.0), Some(1.0)), ("peaking", 4500.0, Some(3.0), Some(0.9)), ("highshelf", 10000.0, Some(1.5), None)],
            drive: None,
            compress: (-24.0, 3.5),
            mono: false,
        },
    ),
    (
        "warm",
        VoiceStyle {
            filters: &[("highpass", 70.0, None, None), ("lowshelf", 220.0, Some(3.0), None), ("peaking", 3500.0, Some(1.5), Some(0.8)), ("highshelf", 9000.0, Some(-2.5), None)],
            drive: None,
            compress: (-20.0, 2.5),
            mono: false,
        },
    ),
    (
        "radio",
        VoiceStyle {
            filters: &[("highpass", 250.0, None, None), ("lowpass", 4500.0, None, None), ("peaking", 1800.0, Some(6.0), Some(1.0))],
            drive: Some(3.0),
            compress: (-28.0, 6.0),
            mono: false,
        },
    ),
    (
        "telephone",
        VoiceStyle {
            filters: &[("highpass", 400.0, None, None), ("lowpass", 3200.0, None, None), ("peaking", 1500.0, Some(4.0), Some(1.2))],
            drive: Some(2.0),
            compress: (-30.0, 8.0),
            mono: true,
        },
    ),
    (
        "megaphone",
        VoiceStyle {
            filters: &[("highpass", 600.0, None, None), ("lowpass", 3000.0, None, None), ("peaking", 1300.0, Some(9.0), Some(2.0))],
            drive: Some(12.0),
            compress: (-30.0, 10.0),
            mono: true,
        },
    ),
];

// How loud on average (root mean square).
fn rms(channels: &[Vec<f32>]) -> f64 {
    let (sum, count) = channels.iter().flatten().fold((0.0, 0usize), |(sum, count), v| (sum + f64::from(*v) * f64::from(*v), count + 1));
    (sum / count.max(1) as f64).sqrt()
}

/// A voice style at work on a stereo sound, block by block.
struct Styled {
    style: VoiceStyle,
    filters: Vec<[DirectForm2Transposed<f32>; 2]>, // each for left and right
    after: Vec<[DirectForm2Transposed<f32>; 2]>,   // the band limits once more: a small loudspeaker plays no fizz
    points: PeakFinder,                            // (its points between samples, to drive at 4x the rate)
    down: f32,                                     // how far the compressor is down now, in dB
}

impl Styled {
    fn new(style: VoiceStyle) -> Result<Styled> {
        let filter = |&(kind, frequency, gain, q): &Filter| -> Result<[DirectForm2Transposed<f32>; 2]> {
            let (gain, q) = (gain.unwrap_or(0.0) as f32, q.unwrap_or(0.7) as f32);
            // As in Web Audio: Q is in dB for the cuts, and shelves have a fixed slope.
            let (kind, q) = match kind {
                "highpass" => (FilterKind::HighPass, 10f32.powf(q / 20.0)),
                "lowpass" => (FilterKind::LowPass, 10f32.powf(q / 20.0)),
                "lowshelf" => (FilterKind::LowShelf(gain), std::f32::consts::FRAC_1_SQRT_2),
                "highshelf" => (FilterKind::HighShelf(gain), std::f32::consts::FRAC_1_SQRT_2),
                _ => (FilterKind::PeakingEQ(gain), q),
            };
            let coefficients = Coefficients::<f32>::from_params(kind, (RATE as f32).hz(), (frequency as f32).hz(), q).map_err(|error| anyhow!("{error:?}"))?;
            Ok([DirectForm2Transposed::<f32>::new(coefficients), DirectForm2Transposed::<f32>::new(coefficients)])
        };
        let after = style.filters.iter().filter(|(kind, ..)| style.drive.is_some() && kind.ends_with("pass"));
        Ok(Styled { style, filters: style.filters.iter().map(filter).collect::<Result<_>>()?, after: after.map(filter).collect::<Result<_>>()?, points: PeakFinder::new(2), down: 0.0 })
    }

    fn run(&mut self, block: &mut [f32]) {
        let sift = |filters: &mut [[DirectForm2Transposed<f32>; 2]], block: &mut [f32]| {
            for [left, right] in filters {
                for frame in block.chunks_exact_mut(2) {
                    frame[0] = left.run(frame[0]);
                    frame[1] = right.run(frame[1]);
                }
            }
        };
        if self.style.mono {
            for frame in block.chunks_exact_mut(2) {
                let middle = (frame[0] + frame[1]) / 2.0;
                frame.fill(middle);
            }
        }
        sift(&mut self.filters, block);
        if let Some(drive) = self.style.drive {
            // Soft clipping: the harder the drive, the more crunch.
            self.points.shape(block, |v| (drive as f32 * v).tanh() / (drive as f32).tanh());
            sift(&mut self.after, block);
        }
        // The compressor: from the threshold up gently more, and `ratio` when 30 dB over it; both sides together.
        let (threshold, ratio) = (self.style.compress.0 as f32, self.style.compress.1 as f32);
        const KNEE: f32 = 30.0;
        let (attack, release) = (1.0 - (-1.0 / (0.005 * RATE as f32)).exp(), 1.0 - (-1.0 / (0.15 * RATE as f32)).exp());
        for frame in block.chunks_exact_mut(2) {
            let over = 20.0 * frame[0].abs().max(frame[1].abs()).max(1e-6).log10() - threshold;
            let wanted = match over {
                _ if over < 0.0 => 0.0,
                _ if over < KNEE => over * over / (2.0 * KNEE),
                _ => over - KNEE / 2.0,
            } * (1.0 - 1.0 / ratio);
            self.down += (wanted - self.down) * if wanted > self.down { attack } else { release };
            let gain = 10f32.powf(-self.down / 20.0);
            frame[0] *= gain;
            frame[1] *= gain;
        }
    }
}

/// Options for `fx`. Defaults: mix 0.25, pan 0, width 1.
#[derive(Debug, Clone, Default)]
pub struct FxOptions {
    pub reverb: Option<String>,
    pub mix: Option<f64>,
    pub voice: Option<String>,
    pub pan: Option<f64>,
    pub width: Option<f64>,
}

/// Room, voice style, position and width for a sound (a video keeps its picture).
/// mix: how much room you hear (0..1). pan: -1 (left) .. 1 (right). width: 0 (mono) .. 2 (extra wide).
/// Answers { reverb, voice, pan, width }.
pub fn fx(input: &str, output: &str, options: &FxOptions) -> Result<Answer> {
    let reverb = options.reverb.clone().filter(|name| !name.is_empty());
    let voice = options.voice.clone().filter(|name| !name.is_empty());
    let (pan, width, mix) = (options.pan.unwrap_or(0.0), options.width.unwrap_or(1.0), options.mix.unwrap_or(0.25));
    if reverb.is_none() && voice.is_none() && pan == 0.0 && width == 1.0 {
        bail!("Give at least one of --reverb, --voice, --pan or --width.");
    }
    let style = match &voice {
        Some(name) => match VOICES.iter().find(|(n, _)| n == name) {
            Some((_, style)) => Some(*style),
            None => bail!("Unknown voice style \"{name}\". Styles: {}", VOICES.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ")),
        },
        None => None,
    };
    let probed = probe(input)?;
    let has_picture = probed.streams.iter().any(|s| s.codec_type == "video" && s.disposition.attached_pic == 0) && !has_extension(output, SOUND_FILES);
    // A voice style works on every recording at the same level, quiet or loud: its compressor and drive expect it.
    let lift = match style {
        Some(_) => Some(level_of(&listen_to(SoundReader::open(input, 0.0, None)?)?)).filter(|level| *level > -60.0).map_or(1.0, |level| 10f64.powf((-20.0 - level) / 20.0) as f32),
        None => 1.0,
    };
    let mut style = style.map(Styled::new).transpose()?;
    let mut echo = reverb.as_deref().map(Echo::new).transpose()?;
    // A sound file gets room for the echo to ring out; a video keeps its length.
    let frames = (probed.audio().and_then(|audio| audio.duration).unwrap_or(probed.duration()) * f64::from(RATE)) as usize;
    let mut tail = match &reverb {
        Some(name) if !has_picture => room(name).map_or(0, |r| ((r.seconds + r.predelay) * f64::from(RATE)) as usize),
        _ => 0,
    };
    let place = StereoPlace::new(pan);
    with_temp_dir(|folder| {
        let raw = file_in(folder, "sound.raw");
        let mut file = fs::File::create(&raw)?;
        let (mut before, mut meter) = (Meter::new(2), Meter::new(2));
        let mut reader = SoundReader::open(input, 0.0, None)?;
        let mut block = Vec::new();
        let (mut out, mut done) = (Vec::new(), 0);
        loop {
            let sounds = reader.read(&mut block)?;
            if !sounds && tail == 0 {
                break;
            }
            before.add(&block);
            // Whole blocks for the room; past the sound's end there is only its echo.
            let heard = block.len() / 2;
            let kept = heard + tail.min(BLOCK - heard);
            tail -= kept - heard;
            block.resize(2 * BLOCK, 0.0);
            block.iter_mut().for_each(|v| *v *= lift);
            if let Some(style) = &mut style {
                style.run(&mut block);
            }
            place.run(&mut block);
            out.clear();
            out.extend_from_slice(&block);
            if let Some(echo) = &mut echo {
                echo.add(&block, mix as f32, &mut out);
            }
            out.truncate(2 * kept);
            for frame in out.chunks_exact_mut(2) {
                // Width: the difference between left and right, turned up or down.
                let (middle, side) = ((frame[0] + frame[1]) / 2.0, (frame[0] - frame[1]) / 2.0 * width as f32);
                (frame[0], frame[1]) = (middle + side, middle - side);
            }
            // A video keeps its length, so the echo is cut at its end: a short fade there, not a hard stop.
            if has_picture && echo.is_some() {
                let fade = 0.3 * RATE as f32;
                for (k, frame) in out.chunks_exact_mut(2).enumerate() {
                    let left = (frames.saturating_sub(done + k) as f32 / fade).min(1.0);
                    frame.iter_mut().for_each(|v| *v *= left);
                }
            }
            done += kept;
            meter.add(&out);
            write_samples(&mut file, &out)?;
        }
        drop(file);
        // As loud as it was, without clipping.
        let before = level_of(&before.finish());
        master(&meter.finish(), &|| SoundReader::samples(&raw), output, Beside { from: Some((input, &probed)), shortest: has_picture }, (before, -0.5))
    })?;
    let mut result = Answer::new();
    if let Some(reverb) = reverb {
        result.insert("reverb".into(), json!(reverb));
    }
    if let Some(voice) = voice {
        result.insert("voice".into(), json!(voice));
    }
    result.insert("pan".into(), json!(pan));
    result.insert("width".into(), json!(width));
    Ok(result)
}

// ---------- Sound design ----------

/// Sound design: run an agent-written script (JavaScript, in QuickJS) that builds a Web Audio graph, and render it.
/// The script: export default ({ ctx, duration, noise }) => { const o = ctx.createOscillator(); ... o.connect(ctx.destination); o.start(0); }
/// ctx is a Web Audio OfflineAudioContext; noise(seconds, "white"|"pink"|"brown") gives a noise buffer. Answers { duration }.
pub fn design(script: &str, output: &str, duration: f64) -> Result<Answer> {
    require_file(script)?;
    if duration <= 0.0 || duration > 600.0 {
        bail!("--duration must be between 0 and 600 seconds.");
    }
    // Read the script fresh every time (so an edited script is never stale).
    let source = fs::read_to_string(script)?;
    let mut channels = render_audio(duration, |ctx| run_design_script(ctx, script, source.trim_start_matches('\u{feff}'), duration))?;
    if rms(&channels) == 0.0 {
        bail!("The script made silence. Connect your sounds to ctx.destination and start() them.");
    }
    save_sound(set_peak(&mut channels, 0.89), output)?;
    answer(json!({ "duration": duration }))
}

// The Web Audio a design script sees: JavaScript classes (ctx, nodes, params, buffers) over the
// web-audio-api nodes in Rust, which `__studio` reaches by number (see Studio below). Plus the bits of
// Node a sample-based script needs: node:fs, node:path, node:url, URL and import.meta.
const DESIGN_PRELUDE: &str = r##"
(() => {
  const studio = globalThis.__studio;
  delete globalThis.__studio;
  const RATE = studio.rate;
  const LISTENER = -2; // the number Rust knows ctx.listener's AudioParams by
  const num = (value) => (value === undefined ? 0 : Number(value));
  const invalidState = (message) => Object.assign(new Error(`InvalidStateError - ${message}`), { name: "InvalidStateError" });
  // Buffers are live, as in Node: their numbers go to Rust just before rendering, so changing a buffer's
  // channel data after giving it to a node (even after start) is what the render plays.
  const pending = new Set();

  class AudioParam {
    constructor(node, name) { this._node = node; this._name = name; }
    _call(method, a, b, c) { return studio.param(this._node, this._name, method, num(a), num(b), num(c)); }
    get value() { return this._call("value"); }
    set value(v) { this._call("set", v); }
    get defaultValue() { return this._call("defaultValue"); }
    get minValue() { return this._call("minValue"); }
    get maxValue() { return this._call("maxValue"); }
    get automationRate() { return studio.rate_of(this._node, this._name, ""); }
    set automationRate(v) { studio.rate_of(this._node, this._name, String(v)); }
    setValueAtTime(v, t) { this._call("setValueAtTime", v, t); return this; }
    linearRampToValueAtTime(v, t) { this._call("linearRampToValueAtTime", v, t); return this; }
    exponentialRampToValueAtTime(v, t) { this._call("exponentialRampToValueAtTime", v, t); return this; }
    setTargetAtTime(v, t, c) { this._call("setTargetAtTime", v, t, c); return this; }
    cancelScheduledValues(t) { this._call("cancelScheduledValues", t); return this; }
    cancelAndHoldAtTime(t) { this._call("cancelAndHoldAtTime", t); return this; }
    setValueCurveAtTime(values, t, d) { studio.curve(this._node, this._name, Float32Array.from(values), num(t), num(d)); return this; }
  }

  class AudioBuffer {
    constructor({ numberOfChannels = 1, length = 1, sampleRate = RATE } = {}) {
      this._channels = Array.from({ length: numberOfChannels }, () => new Float32Array(length));
      this.length = length;
      this.sampleRate = sampleRate;
    }
    get numberOfChannels() { return this._channels.length; }
    get duration() { return this.length / this.sampleRate; }
    getChannelData(c) { return this._channels[c]; }
    copyFromChannel(destination, c, start = 0) { destination.set(this._channels[c].subarray(start, start + destination.length)); }
    copyToChannel(source, c, start = 0) { this._channels[c].set(source.subarray(0, this.length - start), start); }
  }
  // A buffer around channels Rust made (noise, decoded samples).
  const bufferOf = (channels) => {
    const buffer = new AudioBuffer({ numberOfChannels: 0, length: 0, sampleRate: RATE });
    buffer._channels = channels;
    buffer.length = channels[0]?.length ?? 0;
    return buffer;
  };

  // The AudioParams of each kind of node.
  const PARAMS = {
    oscillator: ["frequency", "detune"], gain: ["gain"], biquad: ["frequency", "detune", "Q", "gain"],
    source: ["playbackRate", "detune"], constant: ["offset"], delay: ["delayTime"],
    compressor: ["threshold", "knee", "ratio", "attack", "release"], stereoPanner: ["pan"],
    panner: ["positionX", "positionY", "positionZ", "orientationX", "orientationY", "orientationZ"],
  };
  // True if an options object may set this key (a setter or a plain field, not a method).
  const settable = (object, key) => {
    for (let p = object; p; p = Object.getPrototypeOf(p)) {
      const d = Object.getOwnPropertyDescriptor(p, key);
      if (d) return Boolean(d.set || (d.writable && typeof d.value !== "function"));
    }
    return false;
  };
  // A plain setting kept in Rust (type, loop, fftSize ...), as a getter and setter on a class.
  const setting = (Class, key, kind = String) => Object.defineProperty(Class.prototype, key, {
    get() { const v = studio.get(this._id, key); return kind === Number ? Number(v) : kind === Boolean ? v === "true" : v; },
    set(v) { studio.set(this._id, key, String(kind === Boolean ? Boolean(v) : v)); },
    configurable: true,
  });

  class AudioNode {
    constructor(context, kind, options, count = 0, feedforward = [], feedback = []) {
      this.context = context;
      this._id = kind === "destination" ? 0 : studio.create(kind, count, feedforward, feedback);
      for (const name of PARAMS[kind] ?? []) this[name] = new AudioParam(this._id, name);
      for (const [key, value] of Object.entries(options ?? {})) {
        if (this[key] instanceof AudioParam) this[key].value = value;
        else if (key === "periodicWave") this.setPeriodicWave(value);
        else if (key === "disableNormalization") this.normalize = !value;
        else if (settable(this, key)) this[key] = value;
      }
    }
    connect(destination, output = 0, input = 0) {
      if (destination instanceof AudioParam) {
        studio.connectParam(this._id, destination._node, destination._name, num(output));
        return undefined;
      }
      studio.connect(this._id, destination._id, num(output), num(input));
      return destination;
    }
    // disconnect(), disconnect(output), disconnect(node or param), disconnect(node or param, output), disconnect(node, output, input)
    disconnect(destination, output, input) {
      const one = (n) => (n === undefined ? -1 : num(n));
      if (destination === undefined) studio.disconnect(this._id, -1, "", -1, -1);
      else if (typeof destination === "number") studio.disconnect(this._id, -1, "", num(destination), -1);
      else if (destination instanceof AudioParam) studio.disconnect(this._id, destination._node, destination._name, one(output), -1);
      else studio.disconnect(this._id, destination._id, "", one(output), one(input));
    }
    get numberOfInputs() { return Number(studio.get(this._id, "numberOfInputs")); }
    get numberOfOutputs() { return Number(studio.get(this._id, "numberOfOutputs")); }
    addEventListener() {}
    removeEventListener() {}
  }
  setting(AudioNode, "channelCount", Number);
  setting(AudioNode, "channelCountMode");
  setting(AudioNode, "channelInterpretation");

  class AudioScheduledSourceNode extends AudioNode {
    start(when = 0, offset, duration) { studio.start(this._id, num(when), offset === undefined ? -1 : num(offset), duration === undefined ? -1 : num(duration)); }
    stop(when = 0) { studio.stop(this._id, num(when)); }
  }

  class AudioDestinationNode extends AudioNode {
    constructor(context) { super(context, "destination"); }
    get maxChannelCount() { return 2; }
  }

  class OscillatorNode extends AudioScheduledSourceNode {
    constructor(context, options) { super(context, "oscillator", options); }
    setPeriodicWave(wave) { studio.wave(this._id, wave._real, wave._imag, wave._disable); }
  }
  setting(OscillatorNode, "type");

  class AudioBufferSourceNode extends AudioScheduledSourceNode {
    constructor(context, options) { super(context, "source", options); }
    get buffer() { return this._buffer ?? null; }
    set buffer(b) {
      // As in Node: a source takes one buffer for good (null does not count).
      if (b && this._buffer_set) throw invalidState("cannot assign buffer twice");
      if (b) this._buffer_set = true;
      this._buffer = b ?? null;
      pending.add(this);
    }
  }
  setting(AudioBufferSourceNode, "loop", Boolean);
  setting(AudioBufferSourceNode, "loopStart", Number);
  setting(AudioBufferSourceNode, "loopEnd", Number);

  class ConstantSourceNode extends AudioScheduledSourceNode {
    constructor(context, options) { super(context, "constant", options); }
  }

  class GainNode extends AudioNode {
    constructor(context, options) { super(context, "gain", options); }
  }

  class BiquadFilterNode extends AudioNode {
    constructor(context, options) { super(context, "biquad", options); }
  }
  setting(BiquadFilterNode, "type");

  class DelayNode extends AudioNode {
    constructor(context, options = {}) { super(context, "delay", options, options?.maxDelayTime ?? 1); }
  }

  class ConvolverNode extends AudioNode {
    constructor(context, options) { super(context, "convolver", options); }
    get buffer() { return this._buffer ?? null; }
    set buffer(b) { this._buffer = b ?? null; pending.add(this); }
  }
  setting(ConvolverNode, "normalize", Boolean);

  class WaveShaperNode extends AudioNode {
    constructor(context, options) { super(context, "shaper", options); }
    get curve() { return this._curve ?? null; }
    set curve(c) { this._curve = c ? Float32Array.from(c) : null; if (c) studio.shape(this._id, this._curve); }
  }
  setting(WaveShaperNode, "oversample");

  class DynamicsCompressorNode extends AudioNode {
    constructor(context, options) { super(context, "compressor", options); }
    get reduction() { return Number(studio.get(this._id, "reduction")); }
  }

  class StereoPannerNode extends AudioNode {
    constructor(context, options) { super(context, "stereoPanner", options); }
  }

  // 3D position of a sound, heard from ctx.listener.
  class PannerNode extends AudioNode {
    constructor(context, options) { super(context, "panner", options); }
    setPosition(x, y, z) { this.positionX.value = x; this.positionY.value = y; this.positionZ.value = z; }
    setOrientation(x, y, z) { this.orientationX.value = x; this.orientationY.value = y; this.orientationZ.value = z; }
  }
  setting(PannerNode, "panningModel");
  setting(PannerNode, "distanceModel");
  for (const key of ["refDistance", "maxDistance", "rolloffFactor", "coneInnerAngle", "coneOuterAngle", "coneOuterGain"]) setting(PannerNode, key, Number);

  class AudioListener {
    constructor() {
      for (const name of ["positionX", "positionY", "positionZ", "forwardX", "forwardY", "forwardZ", "upX", "upY", "upZ"]) this[name] = new AudioParam(LISTENER, name);
    }
    setPosition(x, y, z) { this.positionX.value = x; this.positionY.value = y; this.positionZ.value = z; }
    setOrientation(x, y, z, upX, upY, upZ) {
      this.forwardX.value = x; this.forwardY.value = y; this.forwardZ.value = z;
      this.upX.value = upX; this.upY.value = upY; this.upZ.value = upZ;
    }
  }

  // An analyser sees the sound while it plays; before rendering it sees silence.
  class AnalyserNode extends AudioNode {
    constructor(context, options) { super(context, "analyser", options); }
    get frequencyBinCount() { return Number(studio.get(this._id, "frequencyBinCount")); }
    getFloatFrequencyData(array) { array.set(studio.analyse(this._id, "floatFrequency").slice(0, array.length)); }
    getByteFrequencyData(array) { array.set(studio.analyse(this._id, "byteFrequency").slice(0, array.length)); }
    getFloatTimeDomainData(array) { array.set(studio.analyse(this._id, "floatTime").slice(0, array.length)); }
    getByteTimeDomainData(array) { array.set(studio.analyse(this._id, "byteTime").slice(0, array.length)); }
  }
  setting(AnalyserNode, "fftSize", Number);
  for (const key of ["minDecibels", "maxDecibels", "smoothingTimeConstant"]) setting(AnalyserNode, key, Number);

  class ChannelMergerNode extends AudioNode {
    constructor(context, options = {}) { super(context, "merger", options, options?.numberOfInputs ?? 6); }
  }

  class ChannelSplitterNode extends AudioNode {
    constructor(context, options = {}) { super(context, "splitter", options, options?.numberOfOutputs ?? 6); }
  }

  class IIRFilterNode extends AudioNode {
    constructor(context, options = {}) { super(context, "iir", options, 0, Array.from(options.feedforward ?? [], Number), Array.from(options.feedback ?? [], Number)); }
  }

  class PeriodicWave {
    constructor(context, { real, imag, disableNormalization = false } = {}) {
      const size = Math.max(real?.length ?? 0, imag?.length ?? 0, 2);
      this._real = Array.from(real ?? new Float32Array(size), Number);
      this._imag = Array.from(imag ?? new Float32Array(size), Number);
      this._disable = Boolean(disableNormalization);
    }
  }

  const notOffline = (what) => () => { throw new Error(`${what} is not available in sound design (it needs live sound or runs script code while rendering). Use files with ctx.decodeAudioData, buffers you fill, and AudioParam automation.`); };

  class OfflineAudioContext {
    constructor(length, sampleRate) {
      this.length = length;
      this.sampleRate = sampleRate;
      this.numberOfChannels = 2;
      this.destination = new AudioDestinationNode(this);
      this.oncomplete = null;
    }
    get currentTime() { return 0; }
    get state() { return "suspended"; }
    get listener() { return (this._listener ??= new AudioListener()); }
    createOscillator() { return new OscillatorNode(this); }
    createGain() { return new GainNode(this); }
    createBiquadFilter() { return new BiquadFilterNode(this); }
    createBufferSource() { return new AudioBufferSourceNode(this); }
    createConstantSource() { return new ConstantSourceNode(this); }
    createDelay(maxDelayTime = 1) { return new DelayNode(this, { maxDelayTime }); }
    createConvolver() { return new ConvolverNode(this); }
    createWaveShaper() { return new WaveShaperNode(this); }
    createDynamicsCompressor() { return new DynamicsCompressorNode(this); }
    createStereoPanner() { return new StereoPannerNode(this); }
    createPanner() { return new PannerNode(this); }
    createAnalyser() { return new AnalyserNode(this); }
    createChannelMerger(numberOfInputs = 6) { return new ChannelMergerNode(this, { numberOfInputs }); }
    createChannelSplitter(numberOfOutputs = 6) { return new ChannelSplitterNode(this, { numberOfOutputs }); }
    createIIRFilter(feedforward, feedback) { return new IIRFilterNode(this, { feedforward, feedback }); }
    createBuffer(numberOfChannels, length, sampleRate) { return new AudioBuffer({ numberOfChannels, length, sampleRate }); }
    createPeriodicWave(real, imag, options = {}) { return new PeriodicWave(this, { real, imag, ...options }); }
    // Any sound file's bytes (an ArrayBuffer, Buffer or typed array) → an AudioBuffer at the context's rate.
    decodeAudioData(data, success, failure) {
      try {
        const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        const buffer = bufferOf(studio.decode(bytes));
        success?.(buffer);
        return Promise.resolve(buffer);
      } catch (error) {
        failure?.(error);
        return Promise.reject(error);
      }
    }
    resume() { return Promise.resolve(); }
    suspend() { return Promise.reject(new Error("suspend is not available in sound design: joEdit renders the whole sound after your function returns.")); }
    startRendering() { return Promise.reject(new Error("joEdit renders the sound after your function returns: do not call startRendering.")); }
    addEventListener() {}
    removeEventListener() {}
  }
  for (const name of ["createScriptProcessor", "createMediaElementSource", "createMediaStreamSource", "createMediaStreamTrackSource", "createMediaStreamDestination"]) {
    OfflineAudioContext.prototype[name] = notOffline(name);
  }

  // ---------- Node built-ins: URL, node:url, node:path, node:fs ----------

  // URL as the url crate reads it (the WHATWG standard, as in Node): new URL("./kick.wav", import.meta.url).
  class URL {
    constructor(url, base) {
      [this.href, this.protocol, this.pathname] = studio.url("parse", base === undefined ? [String(url)] : [String(url), String(base)]);
    }
    toString() { return this.href; }
    toJSON() { return this.href; }
  }

  const path = {
    sep: studio.sep,
    delimiter: studio.windows ? ";" : ":",
    join: (...parts) => studio.path("join", parts.map(String)),
    resolve: (...parts) => studio.path("resolve", parts.map(String)),
    normalize: (p) => studio.path("normalize", [String(p)]),
    dirname: (p) => studio.path("dirname", [String(p)]),
    basename: (p, ext) => {
      const base = studio.path("basename", [String(p)]);
      return ext && base.endsWith(ext) && base !== ext ? base.slice(0, -ext.length) : base;
    },
    extname: (p) => studio.path("extname", [String(p)]),
    isAbsolute: (p) => studio.path("isAbsolute", [String(p)]) === "true",
    relative: (from, to) => studio.path("relative", [String(from), String(to)]),
  };

  const fileURLToPath = (url) => studio.url("fileURLToPath", [String(url)])[0];
  const pathToFileURL = (file) => new URL(studio.url("pathToFileURL", [path.resolve(String(file))])[0]);
  const toPath = (file) => (file instanceof URL ? fileURLToPath(file) : String(file));

  const fs = {
    readFileSync(file, options) {
      const name = toPath(file);
      const encoding = typeof options === "string" ? options : options?.encoding;
      if (encoding) return studio.readText(name);
      const bytes = studio.readFile(name);
      bytes.toString = () => studio.readText(name); // like a Buffer: JSON.parse(readFileSync(file)) works
      return bytes;
    },
    existsSync: (file) => studio.exists(toPath(file)),
    readdirSync: (folder) => studio.readdir(toPath(folder)),
    writeFileSync(file, data) {
      if (typeof data === "string") studio.writeText(toPath(file), data);
      else studio.writeBytes(toPath(file), data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    },
    mkdirSync: (folder) => studio.mkdir(toPath(folder)),
  };
  const promises = {
    readFile: async (file, options) => fs.readFileSync(file, options),
    writeFile: async (file, data) => fs.writeFileSync(file, data),
    readdir: async (folder) => fs.readdirSync(folder),
    mkdir: async (folder) => fs.mkdirSync(folder),
  };
  fs.promises = promises;
  // What `import ... from "node:fs"` (and "fs", "node:path" ...) gives a script.
  globalThis.__joeditNode = { "node:fs": fs, "node:fs/promises": promises, "node:path": path, "node:url": { URL, fileURLToPath, pathToFileURL } };

  // Run a script's default export, then hand the buffers to Rust.
  globalThis.__design = (make, duration, length) => {
    const ctx = new OfflineAudioContext(length, RATE);
    const noise = (seconds, color = "white") => bufferOf(studio.noise(num(seconds), String(color)));
    return Promise.resolve(make({ ctx, duration, noise })).then(() => {
      for (const node of pending) {
        if (node._buffer) studio.buffer(node._id, num(node._buffer.sampleRate), ...node._buffer._channels);
      }
    });
  };

  const log = (...items) => studio.log(items.map((item) => (typeof item === "string" ? item : JSON.stringify(item))).join(" "));
  Object.assign(globalThis, {
    AudioParam, AudioBuffer, AudioNode, AudioScheduledSourceNode, OscillatorNode, AudioBufferSourceNode, ConstantSourceNode, GainNode,
    BiquadFilterNode, DelayNode, ConvolverNode, WaveShaperNode, DynamicsCompressorNode, StereoPannerNode, PannerNode, AudioListener,
    AnalyserNode, ChannelMergerNode, ChannelSplitterNode, IIRFilterNode, PeriodicWave, URL, console: { log, info: log, warn: log, error: log },
  });
})();
"##;

// ctx.listener's AudioParams are reached by this number (it is not a node).
const LISTENER: i32 = -2;

// One Web Audio node a design script made.
enum Node {
    Destination(AudioDestinationNode),
    Oscillator(OscillatorNode),
    Gain(GainNode),
    Filter(BiquadFilterNode),
    Source(AudioBufferSourceNode),
    Constant(ConstantSourceNode),
    Delay(DelayNode),
    Convolver(ConvolverNode),
    Shaper(WaveShaperNode),
    Compressor(DynamicsCompressorNode),
    StereoPanner(StereoPannerNode),
    Panner(PannerNode),
    Analyser(AnalyserNode),
    Merger(ChannelMergerNode),
    Splitter(ChannelSplitterNode),
    Iir(IIRFilterNode),
}

impl Node {
    fn audio(&self) -> &dyn AudioNode {
        match self {
            Node::Destination(n) => n,
            Node::Oscillator(n) => n,
            Node::Gain(n) => n,
            Node::Filter(n) => n,
            Node::Source(n) => n,
            Node::Constant(n) => n,
            Node::Delay(n) => n,
            Node::Convolver(n) => n,
            Node::Shaper(n) => n,
            Node::Compressor(n) => n,
            Node::StereoPanner(n) => n,
            Node::Panner(n) => n,
            Node::Analyser(n) => n,
            Node::Merger(n) => n,
            Node::Splitter(n) => n,
            Node::Iir(n) => n,
        }
    }

    // The node's AudioParam by its JavaScript name.
    fn param(&self, name: &str) -> Option<&AudioParam> {
        Some(match (self, name) {
            (Node::Oscillator(n), "frequency") => n.frequency(),
            (Node::Oscillator(n), "detune") => n.detune(),
            (Node::Gain(n), "gain") => n.gain(),
            (Node::Filter(n), "frequency") => n.frequency(),
            (Node::Filter(n), "detune") => n.detune(),
            (Node::Filter(n), "Q") => n.q(),
            (Node::Filter(n), "gain") => n.gain(),
            (Node::Source(n), "playbackRate") => n.playback_rate(),
            (Node::Source(n), "detune") => n.detune(),
            (Node::Constant(n), "offset") => n.offset(),
            (Node::Delay(n), "delayTime") => n.delay_time(),
            (Node::Compressor(n), "threshold") => n.threshold(),
            (Node::Compressor(n), "knee") => n.knee(),
            (Node::Compressor(n), "ratio") => n.ratio(),
            (Node::Compressor(n), "attack") => n.attack(),
            (Node::Compressor(n), "release") => n.release(),
            (Node::StereoPanner(n), "pan") => n.pan(),
            (Node::Panner(n), "positionX") => n.position_x(),
            (Node::Panner(n), "positionY") => n.position_y(),
            (Node::Panner(n), "positionZ") => n.position_z(),
            (Node::Panner(n), "orientationX") => n.orientation_x(),
            (Node::Panner(n), "orientationY") => n.orientation_y(),
            (Node::Panner(n), "orientationZ") => n.orientation_z(),
            _ => return None,
        })
    }
}

// Web Audio's names for its settings.
const OSCILLATOR_TYPES: &[(&str, OscillatorType)] =
    &[("sine", OscillatorType::Sine), ("square", OscillatorType::Square), ("sawtooth", OscillatorType::Sawtooth), ("triangle", OscillatorType::Triangle), ("custom", OscillatorType::Custom)];
const FILTER_TYPES: &[(&str, BiquadFilterType)] = &[
    ("lowpass", BiquadFilterType::Lowpass),
    ("highpass", BiquadFilterType::Highpass),
    ("bandpass", BiquadFilterType::Bandpass),
    ("lowshelf", BiquadFilterType::Lowshelf),
    ("highshelf", BiquadFilterType::Highshelf),
    ("peaking", BiquadFilterType::Peaking),
    ("notch", BiquadFilterType::Notch),
    ("allpass", BiquadFilterType::Allpass),
];
const COUNT_MODES: &[(&str, ChannelCountMode)] = &[("max", ChannelCountMode::Max), ("clamped-max", ChannelCountMode::ClampedMax), ("explicit", ChannelCountMode::Explicit)];
const INTERPRETATIONS: &[(&str, ChannelInterpretation)] = &[("speakers", ChannelInterpretation::Speakers), ("discrete", ChannelInterpretation::Discrete)];
const OVERSAMPLES: &[(&str, OverSampleType)] = &[("none", OverSampleType::None), ("2x", OverSampleType::X2), ("4x", OverSampleType::X4)];
const PANNING_MODELS: &[(&str, PanningModelType)] = &[("equalpower", PanningModelType::EqualPower), ("HRTF", PanningModelType::HRTF)];
const DISTANCE_MODELS: &[(&str, DistanceModelType)] = &[("linear", DistanceModelType::Linear), ("inverse", DistanceModelType::Inverse), ("exponential", DistanceModelType::Exponential)];
const AUTOMATION_RATES: &[(&str, AutomationRate)] = &[("a-rate", AutomationRate::A), ("k-rate", AutomationRate::K)];

// A setting by its name ("lowpass" → Lowpass), and back.
fn setting<T: Copy>(table: &[(&str, T)], name: &str) -> std::result::Result<T, String> {
    table.iter().find(|(n, _)| *n == name).map(|(_, v)| *v).ok_or_else(|| format!("\"{name}\" is not one of: {}", table.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ")))
}
fn setting_name<T: PartialEq>(table: &[(&str, T)], value: T) -> String {
    table.iter().find(|(_, v)| *v == value).map(|(n, _)| n.to_string()).unwrap_or_default()
}

type Answered<T> = std::result::Result<T, String>;

// The nodes a design script made, by number (0 = ctx.destination). JavaScript reaches them through `__studio`.
struct Studio {
    base: ConcreteBaseAudioContext,
    nodes: Vec<Node>,
    listener: std::cell::OnceCell<AudioListener>, // made when a script first uses ctx.listener
}

impl Studio {
    fn node(&self, id: i32) -> Answered<&Node> {
        self.nodes.get(id as usize).ok_or_else(|| format!("There is no audio node {id}."))
    }

    fn node_mut(&mut self, id: i32) -> Answered<&mut Node> {
        self.nodes.get_mut(id as usize).ok_or_else(|| format!("There is no audio node {id}."))
    }

    fn param(&self, id: i32, name: &str) -> Answered<&AudioParam> {
        if id == LISTENER {
            let listener = self.listener.get_or_init(|| self.base.listener());
            return Ok(match name {
                "positionX" => listener.position_x(),
                "positionY" => listener.position_y(),
                "positionZ" => listener.position_z(),
                "forwardX" => listener.forward_x(),
                "forwardY" => listener.forward_y(),
                "forwardZ" => listener.forward_z(),
                "upX" => listener.up_x(),
                "upY" => listener.up_y(),
                "upZ" => listener.up_z(),
                _ => return Err(format!("The listener has no AudioParam \"{name}\".")),
            });
        }
        self.node(id)?.param(name).ok_or_else(|| format!("This node has no AudioParam \"{name}\"."))
    }

    fn create(&mut self, kind: &str, count: f64, feedforward: Vec<f64>, feedback: Vec<f64>) -> Answered<i32> {
        let base = &self.base;
        let node = match kind {
            "oscillator" => Node::Oscillator(base.create_oscillator()),
            "gain" => Node::Gain(base.create_gain()),
            "biquad" => Node::Filter(base.create_biquad_filter()),
            "source" => Node::Source(base.create_buffer_source()),
            "constant" => Node::Constant(base.create_constant_source()),
            "delay" => Node::Delay(base.create_delay(count)),
            "convolver" => Node::Convolver(base.create_convolver()),
            "shaper" => Node::Shaper(base.create_wave_shaper()),
            "compressor" => Node::Compressor(base.create_dynamics_compressor()),
            "stereoPanner" => Node::StereoPanner(base.create_stereo_panner()),
            "panner" => Node::Panner(base.create_panner()),
            "analyser" => Node::Analyser(base.create_analyser()),
            "merger" => Node::Merger(base.create_channel_merger(count as usize)),
            "splitter" => Node::Splitter(base.create_channel_splitter(count as usize)),
            "iir" => Node::Iir(base.create_iir_filter(feedforward, feedback)),
            _ => return Err(format!("Unknown kind of audio node \"{kind}\".")),
        };
        self.nodes.push(node);
        Ok(self.nodes.len() as i32 - 1)
    }

    // Read or change an AudioParam: its value, or one of its automation methods.
    fn param_call(&self, id: i32, name: &str, method: &str, a: f64, b: f64, c: f64) -> Answered<f64> {
        let param = self.param(id, name)?;
        match method {
            "value" => return Ok(f64::from(param.value())),
            "defaultValue" => return Ok(f64::from(param.default_value())),
            "minValue" => return Ok(f64::from(param.min_value())),
            "maxValue" => return Ok(f64::from(param.max_value())),
            "set" => _ = param.set_value(a as f32),
            "setValueAtTime" => _ = param.set_value_at_time(a as f32, b),
            "linearRampToValueAtTime" => _ = param.linear_ramp_to_value_at_time(a as f32, b),
            "exponentialRampToValueAtTime" => _ = param.exponential_ramp_to_value_at_time(a as f32, b),
            "setTargetAtTime" => _ = param.set_target_at_time(a as f32, b, c),
            "cancelScheduledValues" => _ = param.cancel_scheduled_values(a),
            "cancelAndHoldAtTime" => _ = param.cancel_and_hold_at_time(a),
            _ => return Err(format!("AudioParam has no {method}.")),
        }
        Ok(0.0)
    }

    // An AudioParam's automationRate ("a-rate" or "k-rate"); `value` changes it unless empty.
    fn automation_rate(&self, id: i32, name: &str, value: &str) -> Answered<String> {
        let param = self.param(id, name)?;
        if !value.is_empty() {
            param.set_automation_rate(setting(AUTOMATION_RATES, value)?);
        }
        Ok(setting_name(AUTOMATION_RATES, param.automation_rate()))
    }

    // A node's plain setting (type, loop, channelCount ...) as text.
    fn get(&self, id: i32, key: &str) -> Answered<String> {
        let node = self.node(id)?;
        let audio = node.audio();
        Ok(match (node, key) {
            (Node::Oscillator(n), "type") => setting_name(OSCILLATOR_TYPES, n.type_()),
            (Node::Filter(n), "type") => setting_name(FILTER_TYPES, n.type_()),
            (Node::Source(n), "loop") => n.loop_().to_string(),
            (Node::Source(n), "loopStart") => n.loop_start().to_string(),
            (Node::Source(n), "loopEnd") => n.loop_end().to_string(),
            (Node::Convolver(n), "normalize") => n.normalize().to_string(),
            (Node::Shaper(n), "oversample") => setting_name(OVERSAMPLES, n.oversample()),
            (Node::Compressor(n), "reduction") => n.reduction().to_string(),
            (Node::Panner(n), "panningModel") => setting_name(PANNING_MODELS, n.panning_model()),
            (Node::Panner(n), "distanceModel") => setting_name(DISTANCE_MODELS, n.distance_model()),
            (Node::Panner(n), "refDistance") => n.ref_distance().to_string(),
            (Node::Panner(n), "maxDistance") => n.max_distance().to_string(),
            (Node::Panner(n), "rolloffFactor") => n.rolloff_factor().to_string(),
            (Node::Panner(n), "coneInnerAngle") => n.cone_inner_angle().to_string(),
            (Node::Panner(n), "coneOuterAngle") => n.cone_outer_angle().to_string(),
            (Node::Panner(n), "coneOuterGain") => n.cone_outer_gain().to_string(),
            (Node::Analyser(n), "fftSize") => n.fft_size().to_string(),
            (Node::Analyser(n), "frequencyBinCount") => n.frequency_bin_count().to_string(),
            (Node::Analyser(n), "minDecibels") => n.min_decibels().to_string(),
            (Node::Analyser(n), "maxDecibels") => n.max_decibels().to_string(),
            (Node::Analyser(n), "smoothingTimeConstant") => n.smoothing_time_constant().to_string(),
            (_, "channelCount") => audio.channel_count().to_string(),
            (_, "channelCountMode") => setting_name(COUNT_MODES, audio.channel_count_mode()),
            (_, "channelInterpretation") => setting_name(INTERPRETATIONS, audio.channel_interpretation()),
            (_, "numberOfInputs") => audio.number_of_inputs().to_string(),
            (_, "numberOfOutputs") => audio.number_of_outputs().to_string(),
            _ => return Err(format!("This node has no setting \"{key}\".")),
        })
    }

    fn set(&mut self, id: i32, key: &str, value: &str) -> Answered<()> {
        let number = js_number(value);
        match (self.node_mut(id)?, key) {
            (Node::Oscillator(n), "type") => n.set_type(setting(OSCILLATOR_TYPES, value)?),
            (Node::Filter(n), "type") => n.set_type(setting(FILTER_TYPES, value)?),
            (Node::Source(n), "loop") => n.set_loop(value == "true"),
            (Node::Source(n), "loopStart") => n.set_loop_start(number),
            (Node::Source(n), "loopEnd") => n.set_loop_end(number),
            (Node::Convolver(n), "normalize") => n.set_normalize(value == "true"),
            (Node::Shaper(n), "oversample") => n.set_oversample(setting(OVERSAMPLES, value)?),
            (Node::Panner(n), "panningModel") => n.set_panning_model(setting(PANNING_MODELS, value)?),
            (Node::Panner(n), "distanceModel") => n.set_distance_model(setting(DISTANCE_MODELS, value)?),
            (Node::Panner(n), "refDistance") => n.set_ref_distance(number),
            (Node::Panner(n), "maxDistance") => n.set_max_distance(number),
            (Node::Panner(n), "rolloffFactor") => n.set_rolloff_factor(number),
            (Node::Panner(n), "coneInnerAngle") => n.set_cone_inner_angle(number),
            (Node::Panner(n), "coneOuterAngle") => n.set_cone_outer_angle(number),
            (Node::Panner(n), "coneOuterGain") => n.set_cone_outer_gain(number),
            (Node::Analyser(n), "fftSize") => n.set_fft_size(number as usize),
            (Node::Analyser(n), "minDecibels") => n.set_min_decibels(number),
            (Node::Analyser(n), "maxDecibels") => n.set_max_decibels(number),
            (Node::Analyser(n), "smoothingTimeConstant") => n.set_smoothing_time_constant(number),
            (n, "channelCount") => n.audio().set_channel_count(number as usize),
            (n, "channelCountMode") => n.audio().set_channel_count_mode(setting(COUNT_MODES, value)?),
            (n, "channelInterpretation") => n.audio().set_channel_interpretation(setting(INTERPRETATIONS, value)?),
            _ => return Err(format!("This node has no setting \"{key}\".")),
        }
        Ok(())
    }

    // What an analyser sees now: "floatFrequency", "byteFrequency", "floatTime" or "byteTime".
    fn analyse(&mut self, id: i32, kind: &str) -> Answered<Vec<f64>> {
        let Node::Analyser(n) = self.node_mut(id)? else { return Err("Only analysers analyse.".into()) };
        let (bins, size) = (n.frequency_bin_count(), n.fft_size());
        Ok(match kind {
            "floatFrequency" => {
                let mut data = vec![0.0f32; bins];
                n.get_float_frequency_data(&mut data);
                data.into_iter().map(f64::from).collect()
            }
            "byteFrequency" => {
                let mut data = vec![0u8; bins];
                n.get_byte_frequency_data(&mut data);
                data.into_iter().map(f64::from).collect()
            }
            "floatTime" => {
                let mut data = vec![0.0f32; size];
                n.get_float_time_domain_data(&mut data);
                data.into_iter().map(f64::from).collect()
            }
            _ => {
                let mut data = vec![0u8; size];
                n.get_byte_time_domain_data(&mut data);
                data.into_iter().map(f64::from).collect()
            }
        })
    }

    // start(when, offset, duration) of a source; a negative offset or duration means "not given".
    fn start(&mut self, id: i32, when: f64, offset: f64, duration: f64) -> Answered<()> {
        match self.node_mut(id)? {
            Node::Source(n) if duration >= 0.0 => n.start_at_with_offset_and_duration(when, offset.max(0.0), duration),
            Node::Source(n) if offset >= 0.0 => n.start_at_with_offset(when, offset),
            Node::Source(n) => n.start_at(when),
            Node::Oscillator(n) => n.start_at(when),
            Node::Constant(n) => n.start_at(when),
            _ => return Err("Only sources (oscillators, buffer sources, constant sources) can start.".into()),
        }
        Ok(())
    }

    fn stop(&mut self, id: i32, when: f64) -> Answered<()> {
        match self.node_mut(id)? {
            Node::Source(n) => n.stop_at(when),
            Node::Oscillator(n) => n.stop_at(when),
            Node::Constant(n) => n.stop_at(when),
            _ => return Err("Only sources (oscillators, buffer sources, constant sources) can stop.".into()),
        }
        Ok(())
    }

    fn connect(&self, from: i32, to: i32, output: usize, input: usize) -> Answered<()> {
        self.node(from)?.audio().connect_from_output_to_input(self.node(to)?.audio(), output, input);
        Ok(())
    }

    fn connect_param(&self, from: i32, to: i32, name: &str, output: usize) -> Answered<()> {
        self.node(from)?.audio().connect_from_output_to_input(self.param(to, name)?, output, 0);
        Ok(())
    }

    // Like Node's disconnect: everything (to < 0, output < 0), one output (to < 0), everything to one node or
    // AudioParam (name), or only from one output of this node, or only that output to one input.
    fn disconnect(&self, from: i32, to: i32, name: &str, output: i32, input: i32) -> Answered<()> {
        let node = self.node(from)?.audio();
        if to == -1 {
            match output {
                ..0 => node.disconnect(),
                _ => node.disconnect_output(output as usize),
            }
            return Ok(());
        }
        let target: &dyn AudioNode = if name.is_empty() { self.node(to)?.audio() } else { self.param(to, name)? };
        match (output, input) {
            (..0, _) => node.disconnect_dest(target),
            (_, ..0) => node.disconnect_dest_from_output(target, output as usize),
            _ => node.disconnect_dest_from_output_to_input(target, output as usize, input as usize),
        }
        Ok(())
    }

    fn set_buffer(&mut self, id: i32, rate: f64, channels: Vec<Vec<f32>>) -> Answered<()> {
        let buffer = AudioBuffer::from(channels, rate as f32);
        match self.node_mut(id)? {
            Node::Source(n) => n.set_buffer(buffer),
            Node::Convolver(n) => n.set_buffer(buffer),
            _ => return Err("Only buffer sources and convolvers take a buffer.".into()),
        }
        Ok(())
    }

    fn set_wave(&mut self, id: i32, real: Vec<f64>, imag: Vec<f64>, disable_normalization: bool) -> Answered<()> {
        let to_f32 = |values: Vec<f64>| values.into_iter().map(|v| v as f32).collect();
        let wave = self.base.create_periodic_wave(PeriodicWaveOptions { real: Some(to_f32(real)), imag: Some(to_f32(imag)), disable_normalization });
        match self.node_mut(id)? {
            Node::Oscillator(n) => n.set_periodic_wave(wave),
            _ => return Err("Only oscillators take a periodic wave.".into()),
        }
        Ok(())
    }
}

thread_local! {
    // True while `guard` runs: a panic there is a script mistake, reported as a script error instead.
    static GUARDED: Cell<bool> = const { Cell::new(false) };
}

// Run Rust work for JavaScript: an error, or a panic (web-audio-api's way to say "InvalidStateError ..."),
// becomes a JavaScript exception the script can see.
fn guard<'js, T>(js: &Ctx<'js>, work: impl FnOnce() -> Answered<T>) -> rquickjs::Result<T> {
    // Once per program: the usual panic report, except for guarded work.
    static QUIET: Once = Once::new();
    QUIET.call_once(|| {
        let report = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !GUARDED.get() {
                report(info);
            }
        }));
    });
    GUARDED.set(true);
    let result = std::panic::catch_unwind(AssertUnwindSafe(work));
    GUARDED.set(false);
    match result {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(message)) => Err(Exception::throw_message(js, &message)),
        Err(panic) => {
            let message = panic.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| panic.downcast_ref::<String>().cloned()).unwrap_or_else(|| "Web Audio failed.".into());
            Err(Exception::throw_message(js, &message))
        }
    }
}

// A Float32Array's numbers, and a Uint8Array's bytes.
// SAFETY (both): the slice is copied at once, before any JavaScript runs again.
fn floats_of(array: &TypedArray<'_, f32>) -> Vec<f32> {
    unsafe { array.as_slice().to_vec() }
}
fn bytes_of(array: &TypedArray<'_, u8>) -> Vec<u8> {
    unsafe { array.as_slice().to_vec() }
}

// A file error the way Node words it: "ENOENT: no such file or directory, open 'kick.wav'".
pub(crate) fn file_error(error: std::io::Error, action: &str, path: &str) -> String {
    match error.kind() {
        std::io::ErrorKind::NotFound => format!("ENOENT: no such file or directory, {action} '{path}'"),
        _ => format!("{error}, {action} '{path}'"),
    }
}

// A path tidied without touching the disk: "a/./b/../c" → "a/c" (Node's path.normalize).
pub(crate) fn tidy_path(path: &Path) -> std::path::PathBuf {
    use std::path::Component;
    let mut tidy = std::path::PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir if matches!(tidy.components().next_back(), Some(Component::Normal(_))) => _ = tidy.pop(),
            other => tidy.push(other),
        }
    }
    if tidy.as_os_str().is_empty() { std::path::PathBuf::from(".") } else { tidy }
}

// node:path's functions, done with Rust's paths (so Windows drive letters and backslashes work).
pub(crate) fn node_path(action: &str, parts: &[String]) -> std::result::Result<String, String> {
    let first = Path::new(parts.first().map(String::as_str).unwrap_or(""));
    Ok(match action {
        // join: every part added (an absolute part does not start over); resolve: like cd into each part.
        "join" => path_string(tidy_path(Path::new(&parts.iter().filter(|p| !p.is_empty()).cloned().collect::<Vec<_>>().join(std::path::MAIN_SEPARATOR_STR)))),
        "resolve" => {
            let mut path = std::env::current_dir().map_err(|e| e.to_string())?;
            parts.iter().for_each(|part| path.push(part));
            path_string(tidy_path(&path))
        }
        "normalize" => path_string(tidy_path(first)),
        "dirname" => first.parent().map(|p| if p.as_os_str().is_empty() { ".".into() } else { path_string(p) }).unwrap_or_else(|| path_string(first)),
        "basename" => first.file_name().map(path_string).unwrap_or_default(),
        "extname" => first.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default(),
        "isAbsolute" => first.is_absolute().to_string(),
        "relative" => {
            let absolute = |p: &str| std::path::absolute(p).map(|p| tidy_path(&p)).map_err(|e| e.to_string());
            let (from, to) = (absolute(parts.first().map_or(".", String::as_str))?, absolute(parts.get(1).map_or(".", String::as_str))?);
            let shared = from.components().zip(to.components()).take_while(|(a, b)| a == b).count();
            let mut relative = std::path::PathBuf::new();
            from.components().skip(shared).for_each(|_| relative.push(".."));
            to.components().skip(shared).for_each(|part| relative.push(part));
            path_string(relative)
        }
        _ => return Err(format!("node:path has no {action}.")),
    })
}

// node:url and URL for scripts, with the url crate (the WHATWG URL standard, as in Node): "parse" [url, base?] →
// [href, protocol, pathname], "pathToFileURL" [path] → [href], "fileURLToPath" [url] → [path].
pub(crate) fn node_url(action: &str, parts: &[String]) -> Answered<Vec<String>> {
    let first = parts.first().map_or("", String::as_str);
    Ok(match action {
        "parse" => {
            let base = parts.get(1).map(|base| url::Url::parse(base).map_err(|_| format!("Invalid base URL: {base}"))).transpose()?;
            let url = url::Url::options().base_url(base.as_ref()).parse(first).map_err(|_| format!("Invalid URL: {first}"))?;
            vec![url.to_string(), format!("{}:", url.scheme()), url.path().to_string()]
        }
        "pathToFileURL" => vec![file_url(first)?],
        "fileURLToPath" => vec![path_string(url_file(first)?)],
        _ => return Err(format!("node:url has no {action}.")),
    })
}

/// A file's path as a file: URL, with the url crate: /a b/c#1.js → file:///a%20b/c%231.js, C:\x.js → file:///C:/x.js,
/// \\server\share\x.js → file://server/share/x.js (import.meta.url, pathToFileURL, the pages Chrome opens).
pub fn file_url(path: impl AsRef<Path>) -> Answered<String> {
    let path = std::path::absolute(path).map_err(|e| e.to_string())?;
    url::Url::from_file_path(&path).map(String::from).map_err(|()| format!("{} cannot be written as a file: URL.", path.display()))
}

/// A file: URL's path, with the url crate: the ?query and #fragment come off before the %-escapes are decoded
/// (file:///a%23b.js → /a#b.js; Windows: file:///C:/x.js → C:\x.js, file://server/share/x.js → \\server\share\x.js).
pub fn url_file(url: &str) -> Answered<std::path::PathBuf> {
    let file = url::Url::parse(url).ok().filter(|parsed| parsed.scheme() == "file");
    file.and_then(|file| file.to_file_path().ok()).ok_or_else(|| format!("The URL must be of scheme file and name a file on this computer: {url}"))
}

// Decode a sound file's bytes at RATE, keeping its channels (ctx.decodeAudioData).
fn decode_bytes(bytes: &[u8]) -> Result<Channels> {
    with_temp_dir(|folder| {
        let sample = file_in(folder, "sample");
        fs::write(&sample, bytes)?;
        let count = info(&sample).map_err(|_| anyhow!("Unable to decode audio data: not a sound file joEdit can read."))?.channels.max(1) as usize;
        let raw = run_bytes("ffmpeg", &strings!["-hide_banner", "-loglevel", "error", "-i", sample, "-vn", "-ac", count, "-ar", RATE, "-f", "f32le", "-"])?;
        let samples: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        Ok((0..count).map(|c| samples.iter().skip(c).step_by(count).copied().collect()).collect())
    })
}

// `__studio`: the functions the prelude's classes call.
fn studio_object<'js>(js: &Ctx<'js>, studio: &Rc<RefCell<Studio>>) -> rquickjs::Result<Object<'js>> {
    let object = Object::new(js.clone())?;
    object.set("rate", RATE)?;
    object.set("windows", cfg!(windows))?;
    object.set("sep", std::path::MAIN_SEPARATOR_STR)?;
    let s = studio.clone();
    object.set(
        "create",
        Function::new(js.clone(), move |js: Ctx<'_>, kind: String, count: f64, feedforward: Vec<f64>, feedback: Vec<f64>| {
            guard(&js, || s.borrow_mut().create(&kind, count, feedforward, feedback))
        })?,
    )?;
    let s = studio.clone();
    object.set(
        "param",
        Function::new(js.clone(), move |js: Ctx<'_>, id: i32, name: String, method: String, a: f64, b: f64, c: f64| {
            guard(&js, || s.borrow().param_call(id, &name, &method, a, b, c))
        })?,
    )?;
    let s = studio.clone();
    object.set("rate_of", Function::new(js.clone(), move |js: Ctx<'_>, id: i32, name: String, value: String| guard(&js, || s.borrow().automation_rate(id, &name, &value)))?)?;
    let s = studio.clone();
    object.set(
        "curve",
        Function::new(js.clone(), move |js: Ctx<'_>, id: i32, name: String, values: TypedArray<'_, f32>, start: f64, duration: f64| {
            let values = floats_of(&values);
            guard(&js, || {
                s.borrow().param(id, &name)?.set_value_curve_at_time(&values, start, duration);
                Ok(())
            })
        })?,
    )?;
    let s = studio.clone();
    object.set("get", Function::new(js.clone(), move |js: Ctx<'_>, id: i32, key: String| guard(&js, || s.borrow().get(id, &key)))?)?;
    let s = studio.clone();
    object.set("set", Function::new(js.clone(), move |js: Ctx<'_>, id: i32, key: String, value: String| guard(&js, || s.borrow_mut().set(id, &key, &value)))?)?;
    let s = studio.clone();
    object.set("analyse", Function::new(js.clone(), move |js: Ctx<'_>, id: i32, kind: String| guard(&js, || s.borrow_mut().analyse(id, &kind)))?)?;
    let s = studio.clone();
    object.set(
        "start",
        Function::new(js.clone(), move |js: Ctx<'_>, id: i32, when: f64, offset: f64, duration: f64| guard(&js, || s.borrow_mut().start(id, when, offset, duration)))?,
    )?;
    let s = studio.clone();
    object.set("stop", Function::new(js.clone(), move |js: Ctx<'_>, id: i32, when: f64| guard(&js, || s.borrow_mut().stop(id, when)))?)?;
    let s = studio.clone();
    object.set(
        "connect",
        Function::new(js.clone(), move |js: Ctx<'_>, from: i32, to: i32, output: f64, input: f64| {
            guard(&js, || s.borrow().connect(from, to, output as usize, input as usize))
        })?,
    )?;
    let s = studio.clone();
    object.set(
        "connectParam",
        Function::new(js.clone(), move |js: Ctx<'_>, from: i32, to: i32, name: String, output: f64| guard(&js, || s.borrow().connect_param(from, to, &name, output as usize)))?,
    )?;
    let s = studio.clone();
    object.set(
        "disconnect",
        Function::new(js.clone(), move |js: Ctx<'_>, from: i32, to: i32, name: String, output: i32, input: i32| guard(&js, || s.borrow().disconnect(from, to, &name, output, input)))?,
    )?;
    let s = studio.clone();
    object.set(
        "buffer",
        Function::new(js.clone(), move |js: Ctx<'_>, id: i32, rate: f64, channels: Rest<TypedArray<'_, f32>>| {
            let channels = channels.0.iter().map(floats_of).collect();
            guard(&js, || s.borrow_mut().set_buffer(id, rate, channels))
        })?,
    )?;
    let s = studio.clone();
    object.set(
        "shape",
        Function::new(js.clone(), move |js: Ctx<'_>, id: i32, curve: TypedArray<'_, f32>| {
            let curve = floats_of(&curve);
            guard(&js, || match s.borrow_mut().node_mut(id)? {
                Node::Shaper(n) => {
                    n.set_curve(curve);
                    Ok(())
                }
                _ => Err("Only wave shapers take a curve.".into()),
            })
        })?,
    )?;
    let s = studio.clone();
    object.set(
        "wave",
        Function::new(js.clone(), move |js: Ctx<'_>, id: i32, real: Vec<f64>, imag: Vec<f64>, disable: bool| guard(&js, || s.borrow_mut().set_wave(id, real, imag, disable)))?,
    )?;
    // Channels made in Rust, as Float32Arrays.
    let floats = |js: &Ctx<'js>, channels: Channels| channels.into_iter().map(|channel| TypedArray::new(js.clone(), channel)).collect::<rquickjs::Result<Vec<_>>>();
    object.set("noise", Function::new(js.clone(), move |js: Ctx<'js>, seconds: f64, color: String| floats(&js, noise_channels(seconds, &color)))?)?;
    object.set(
        "decode",
        Function::new(js.clone(), move |js: Ctx<'js>, bytes: TypedArray<'js, u8>| {
            let bytes = bytes_of(&bytes);
            let channels = guard(&js, || decode_bytes(&bytes).map_err(|error| error.to_string()))?;
            floats(&js, channels)
        })?,
    )?;
    // node:fs and node:path.
    object.set(
        "readFile",
        Function::new(js.clone(), move |js: Ctx<'js>, path: String| {
            let bytes = guard(&js, || fs::read(&path).map_err(|e| file_error(e, "open", &path)))?;
            TypedArray::<u8>::new(js.clone(), bytes)
        })?,
    )?;
    object.set("readText", Function::new(js.clone(), |js: Ctx<'_>, path: String| guard(&js, || fs::read_to_string(&path).map_err(|e| file_error(e, "open", &path))))?)?;
    object.set("exists", Function::new(js.clone(), |path: String| Path::new(&path).exists())?)?;
    object.set(
        "readdir",
        Function::new(js.clone(), |js: Ctx<'_>, path: String| {
            guard(&js, || {
                let entries = fs::read_dir(&path).map_err(|e| file_error(e, "scandir", &path))?;
                let mut names: Vec<String> = entries.filter_map(|entry| entry.ok()).map(|entry| entry.file_name().to_string_lossy().into_owned()).collect();
                names.sort();
                Ok(names)
            })
        })?,
    )?;
    object.set("writeText", Function::new(js.clone(), |js: Ctx<'_>, path: String, text: String| guard(&js, || fs::write(&path, text).map_err(|e| file_error(e, "open", &path))))?)?;
    object.set(
        "writeBytes",
        Function::new(js.clone(), |js: Ctx<'_>, path: String, bytes: TypedArray<'_, u8>| {
            let bytes = bytes_of(&bytes);
            guard(&js, || fs::write(&path, bytes).map_err(|e| file_error(e, "open", &path)))
        })?,
    )?;
    object.set("mkdir", Function::new(js.clone(), |js: Ctx<'_>, path: String| guard(&js, || fs::create_dir_all(&path).map_err(|e| file_error(e, "mkdir", &path))))?)?;
    object.set("path", Function::new(js.clone(), |js: Ctx<'_>, action: String, parts: Vec<String>| guard(&js, || node_path(&action, &parts)))?)?;
    object.set("url", Function::new(js.clone(), |js: Ctx<'_>, action: String, parts: Vec<String>| guard(&js, || node_url(&action, &parts)))?)?;
    // console.log goes to stderr (stdout is joEdit's JSON answer).
    object.set("log", Function::new(js.clone(), |text: String| eprintln!("{text}"))?)?;
    Ok(object)
}

// A JavaScript error as a readable message (with where it happened in the script).
fn script_error(js: &Ctx<'_>, error: rquickjs::Error) -> Error {
    if !matches!(error, rquickjs::Error::Exception) {
        return anyhow!("{error}");
    }
    let caught = js.catch();
    match caught.as_exception() {
        Some(exception) => {
            let message = exception.message().unwrap_or_default();
            // Only the script's own lines (not those of joEdit's Web Audio classes).
            let stack = exception.stack().unwrap_or_default();
            let stack: Vec<&str> = stack.lines().filter(|line| !line.contains("eval_script")).collect();
            anyhow!("{}", format!("{message}\n{}", stack.join("\n")).trim())
        }
        None => anyhow!("The script threw {}", caught.as_string().and_then(|s| s.to_string().ok()).unwrap_or_else(|| format!("{caught:?}"))),
    }
}

// import.meta.url, .filename and .dirname of a script file, as in Node.
pub(crate) fn set_import_meta(module: &Module<'_>, path: &str) -> rquickjs::Result<()> {
    let meta = module.meta()?;
    meta.set("url", file_url(path).map_err(|_| rquickjs::Error::new_loading(path))?)?;
    meta.set("filename", path)?;
    meta.set("dirname", Path::new(path).parent().map(path_string).unwrap_or_default())?;
    Ok(())
}

// Lets a design script import its own helper files, as it could in Node: import { kick } from "./drums.js",
// and the built-ins node:fs, node:fs/promises, node:path and node:url (also without "node:").
struct ScriptFiles;

const NODE_BUILTINS: &[&str] = &["fs", "fs/promises", "path", "url"];

impl rquickjs::loader::Resolver for ScriptFiles {
    fn resolve<'js>(&mut self, _js: &Ctx<'js>, base: &str, name: &str, _attributes: Option<rquickjs::loader::ImportAttributes<'js>>) -> rquickjs::Result<String> {
        let builtin = name.strip_prefix("node:").unwrap_or(name);
        if NODE_BUILTINS.contains(&builtin) {
            return Ok(format!("node:{builtin}"));
        }
        if !name.starts_with('.') && !Path::new(name).is_absolute() {
            return Err(rquickjs::Error::new_resolving(base, name)); // no packages here, only files
        }
        // Relative to the importing file.
        let path = Path::new(base).parent().unwrap_or(Path::new("")).join(name);
        Ok(path_string(tidy_path(&path)))
    }
}

impl rquickjs::loader::Loader for ScriptFiles {
    fn load<'js>(&mut self, js: &Ctx<'js>, path: &str, _attributes: Option<rquickjs::loader::ImportAttributes<'js>>) -> rquickjs::Result<Module<'js>> {
        if path.starts_with("node:") {
            // A module that hands out the prelude's object: export default fs; export const { readFileSync, ... } = fs;
            let names: Vec<String> = js.eval(format!("Object.keys(globalThis.__joeditNode[{path:?}])"))?;
            let mut source = format!("const m = globalThis.__joeditNode[{path:?}];\nexport default m;\n");
            if !names.is_empty() {
                source.push_str(&format!("export const {{ {} }} = m;\n", names.join(", ")));
            }
            return Module::declare(js.clone(), path, source);
        }
        let source = fs::read_to_string(path).map_err(|_| rquickjs::Error::new_loading(path))?;
        let module = Module::declare(js.clone(), path, source.trim_start_matches('\u{feff}'))?;
        set_import_meta(&module, path)?;
        Ok(module)
    }
}

// Run a design script's default export with { ctx, duration, noise } in QuickJS, building the graph on `ctx`.
fn run_design_script(ctx: &OfflineAudioContext, script: &str, source: &str, duration: f64) -> Result<()> {
    let runtime = rquickjs::Runtime::new()?;
    runtime.set_loader(ScriptFiles, ScriptFiles);
    // A script that never ends (an endless loop) is stopped after a time budget instead of hanging forever.
    let started = std::time::Instant::now();
    let seconds = design_seconds();
    let budget = std::time::Duration::from_secs_f64(seconds);
    runtime.set_interrupt_handler(Some(Box::new(move || started.elapsed() > budget)));
    let context = rquickjs::Context::full(&runtime)?;
    let studio = Rc::new(RefCell::new(Studio { base: ctx.base().clone(), nodes: vec![Node::Destination(ctx.destination())], listener: Default::default() }));
    let name = path_string(tidy_path(&std::path::absolute(script)?));
    let result = context.with(|js| -> Result<()> {
        let fail = |error| script_error(&js, error);
        js.globals().set("__studio", studio_object(&js, &studio).map_err(fail)?).map_err(fail)?;
        js.eval::<(), _>(DESIGN_PRELUDE).map_err(fail)?;
        let module = Module::declare(js.clone(), name.as_str(), source).map_err(fail)?;
        set_import_meta(&module, &name).map_err(fail)?;
        let (module, loaded) = module.eval().map_err(fail)?;
        loaded.finish::<()>().map_err(fail)?;
        let make: rquickjs::Value = module.get("default").map_err(fail)?;
        if !make.is_function() {
            bail!("The script must export a function: export default ({{ ctx, duration, noise }}) => {{ ... connect to ctx.destination ... }}");
        }
        let run: Function = js.globals().get("__design").map_err(fail)?;
        let length = ((duration * f64::from(RATE)).ceil()).max(1.0);
        let done: Promise = run.call((make, duration, length)).map_err(fail)?;
        done.finish::<()>().map_err(fail)
    });
    if result.is_err() && started.elapsed() > budget {
        bail!("The design script ran for more than {seconds} seconds and was stopped (an endless loop?).");
    }
    result
}

// How long a design script may run (building its sounds; rendering them comes after): 120 s, or JOEDIT_DESIGN_SECONDS.
fn design_seconds() -> f64 {
    std::env::var("JOEDIT_DESIGN_SECONDS").ok().map(|s| js_number(&s)).filter(|s| *s > 0.0).unwrap_or(120.0)
}

// ---------- The mixer ----------

/// Where a stereo sound is, from -1 (left) to 1 (right): the far side moves over to the near one (Web Audio's StereoPanner).
#[derive(Clone, Copy)]
struct StereoPlace {
    pan: f32,
    stays: f32, // how much of the far side stays where it is
    moves: f32, // and how much is heard on the near side
}

impl StereoPlace {
    fn new(pan: f64) -> StereoPlace {
        let far = (1.0 - pan.abs().min(1.0)) * std::f64::consts::FRAC_PI_2;
        StereoPlace { pan: pan as f32, stays: far.sin() as f32, moves: far.cos() as f32 }
    }

    fn run(&self, block: &mut [f32]) {
        if self.pan == 0.0 {
            return;
        }
        let (near, far) = if self.pan < 0.0 { (0, 1) } else { (1, 0) };
        for frame in block.chunks_exact_mut(2) {
            frame[near] += frame[far] * self.moves;
            frame[far] *= self.stays;
        }
    }
}

/// One sound placed on a timeline (JSON: { "file", "at", "from", "to", "volume", "fadeIn", "fadeOut", "loop", "pan", "reverb", "role" }).
/// A negative `at` starts the clip that far into its file (it is heard from the start of the mix).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Clip {
    pub file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at: Option<f64>, // when it starts (seconds)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from: Option<f64>, // start time in the file
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to: Option<f64>, // end time in the file
    #[serde(skip_serializing_if = "Option::is_none")]
    pub volume: Option<f64>, // 1 = as it is
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fade_in: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fade_out: Option<f64>,
    #[serde(rename = "loop", skip_serializing_if = "Option::is_none")]
    pub repeat: Option<bool>, // repeat until the mix ends
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pan: Option<f64>, // -1 (left) .. 1 (right)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reverb: Option<String>, // a room from ROOMS
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>, // "voice" (default) | "music" | "ambience" (both turn down while a voice speaks) | "effect"
}

/// Options for `mix_clips`: the mix's length (default: until the last sound ends) and exactly how many dB music ducks
/// (default: at least 12, and as far as it takes for the voice to be clear, see UNDER_VOICE).
#[derive(Debug, Clone, Default)]
pub struct MixOptions {
    pub length: Option<f64>,
    pub duck: Option<f64>,
}

/// What a mix made: its length and when people speak ([start, end] seconds).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Mixed {
    pub length: f64,
    pub speech: Vec<[f64; 2]>,
}

/// Frames in a bin (50 ms): how finely a clip is listened to.
const BIN: usize = RATE as usize / 20;

/// What the mixer heard in (its part of) a file.
struct Heard {
    frames: usize,
    levels: Vec<f64>,            // how loud every 50 ms is, both sides together
    band: Vec<f64>,              // the power of every 50 ms where speech is (300 to 4000 Hz)
    steps: Vec<f64>,             // how loud every 20 ms is
    ticks: Vec<Tick>,
    sound: Kept,
}

/// A decoded sound: a short one in memory, a long one in a file of unpacked samples (see SoundReader::samples).
#[derive(Clone)]
enum Kept {
    Memory(Arc<Vec<f32>>),
    File(String),
}

// Sounds up to this long (seconds) are kept in memory, as long as they fit in KEEP_ALL samples together (50 MB).
const KEEP: usize = 20;
const KEEP_ALL: usize = 12_500_000;

// Decode a clip's part of its file, from `from` to `to` seconds, and listen to it. voice: its loudness is asked too
// (`ticks`). raw: the file for a sound that is too long for memory.
fn hear(file: &str, from: f64, to: Option<f64>, voice: bool, raw: String, room: &std::sync::atomic::AtomicUsize) -> Result<Heard> {
    use std::sync::atomic::Ordering::SeqCst;
    let mut reader = SoundReader::open(file, from, to)?;
    let mut heard = Heard { frames: 0, levels: Vec::new(), band: Vec::new(), steps: Vec::new(), ticks: Vec::new(), sound: Kept::File(raw.clone()) };
    let mut long: Option<fs::File> = None;
    let mut meter = Meter::new(2);
    let mut kept = Vec::new();
    // Two gentle low cuts at 300 Hz and at 4000 Hz: what is between them is where speech is.
    let slow = [300.0, 4000.0].map(|hz: f64| (-2.0 * std::f64::consts::PI * hz / f64::from(RATE)).exp());
    let mut state = [[0.0f64; 2]; 2];
    let mut block = Vec::new();
    while reader.read(&mut block)? {
        heard.frames += block.len() / 2;
        if voice {
            meter.add(&block);
        }
        let mono: Vec<f64> = block.chunks_exact(2).map(|frame| f64::from(frame[0] + frame[1]) / 2.0).collect();
        let average = |part: &[f64]| part.iter().map(|v| v * v).sum::<f64>() / part.len() as f64;
        heard.levels.extend(mono.chunks(BIN).map(|bin| average(bin).sqrt()));
        heard.steps.extend(mono.chunks_exact(RATE as usize / 50).map(|step| average(step).sqrt()));
        heard.band.extend(mono.chunks(BIN).map(|bin| {
            let sum: f64 = bin
                .iter()
                .map(|v| {
                    for ([one, two], a) in state.iter_mut().zip(slow) {
                        *one = a * *one + (1.0 - a) * v;
                        *two = a * *two + (1.0 - a) * *one;
                    }
                    (state[1][1] - state[0][1]).powi(2)
                })
                .sum();
            sum / bin.len() as f64
        }));
        match &mut long {
            Some(long) => write_samples(long, &block)?,
            None => kept.extend_from_slice(&block),
        }
        if kept.len() > KEEP * RATE as usize * 2 {
            write_samples(long.insert(fs::File::create(&raw)?), &std::mem::take(&mut kept))?;
        }
    }
    if voice {
        heard.ticks = meter.finish();
    }
    if long.is_none() {
        if room.fetch_update(SeqCst, SeqCst, |left| left.checked_sub(kept.len())).is_ok() {
            kept.shrink_to_fit();
            heard.sound = Kept::Memory(Arc::new(kept));
        } else {
            write_samples(&mut fs::File::create(&raw)?, &kept)?;
        }
    }
    Ok(heard)
}

// One voice on the timeline, for finding when people speak.
struct Voice<'a> {
    heard: &'a Heard,
    at: f64,
    repeat: bool, // it plays again and again, to the end
}

// When people speak, from each voice's loudness every 50 ms: [start, end] in seconds.
// Each voice is judged against its own level (a quiet lavalier at -40 LUFS ducks the music as well as a loud one):
// speech is a moment within 20 dB of that voice's loud parts (its 95th percentile) and well above its room tone.
// Pauses shorter than 1.2 s count as speech, so the music does not pump up and down between sentences.
fn speech_times(voices: &[Voice], length: f64) -> Vec<[f64; 2]> {
    const STEP: f64 = 0.05;
    let bins = (length / STEP).ceil() as usize + 1;
    let mut speaking = vec![false; bins];
    for voice in voices {
        let levels = &voice.heard.levels;
        let mut sounding: Vec<f64> = levels.iter().copied().filter(|l| *l > 1e-5).collect();
        if sounding.is_empty() {
            continue;
        }
        sounding.sort_by(f64::total_cmp);
        let at = |part: f64| sounding[((sounding.len() - 1) as f64 * part) as usize];
        let (loud, room) = (at(0.95), at(0.1));
        // 20 dB under the loud parts, at least 6 dB over the room tone, never under -60 dBFS.
        let threshold = (loud * 0.1).max(room * 2.0).min(loud * 0.5).max(0.001);
        let first = (voice.at / STEP).round() as i64;
        for (bin, speaking) in speaking.iter_mut().enumerate().skip(first.max(0) as usize) {
            let sample = (bin as i64 - first) as usize * BIN;
            let level = levels.get(if voice.repeat { sample % voice.heard.frames } else { sample } / BIN);
            *speaking |= level.is_some_and(|level| *level >= threshold);
        }
    }
    let mut times: Vec<[f64; 2]> = Vec::new();
    for (bin, on) in speaking.iter().enumerate() {
        if !on {
            continue;
        }
        let start = bin as f64 * STEP;
        match times.last_mut() {
            Some(last) if start - last[1] < 1.2 => last[1] = start + STEP,
            _ => times.push([start, start + STEP]),
        }
    }
    times.retain(|[start, end]| end - start >= 0.1);
    times
}

// How far music and ambience together stay under a voice, in dB: its syllables over their average, where speech is
// (300 to 4000 Hz). At 18 every sentence of the real mixes measured passes `look review`, which calls a voice buried
// at about 8.
const UNDER_VOICE: f64 = 18.0;
const MUSIC_DUCK: f64 = 12.0; // music always goes down this much, so a voice is heard to take over
const MOST_DUCK: f64 = 30.0;

/// Speech has many short quiet moments between syllables and words; music, wind and traffic flow on. Of every
/// second, the share of 20 ms moments under half the second's average level: speech is about 0.3 to 0.5, music
/// and steady noise 0 to 0.15 (see SPEECH_SHARE). None: nothing to hear.
pub fn quiet_share(samples: &[f32], rate: u32) -> Option<f64> {
    let step = rate as usize / 50;
    share_of(&samples.chunks_exact(step).map(|c| (c.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / step as f64).sqrt()).collect::<Vec<f64>>())
}

// quiet_share, from the level of every 20 ms.
fn share_of(levels: &[f64]) -> Option<f64> {
    let shares: Vec<f64> = levels
        .windows(50)
        .step_by(25)
        .filter_map(|second| {
            let mean = second.iter().sum::<f64>() / 50.0;
            (mean >= 0.003).then(|| second.iter().filter(|l| **l < 0.5 * mean).count() as f64 / 50.0)
        })
        .collect();
    (!shares.is_empty()).then(|| shares.iter().sum::<f64>() / shares.len() as f64)
}

/// A sound with at least this quiet_share is speech.
pub const SPEECH_SHARE: f64 = 0.2;

// How much a voice is turned up before it is mixed with music or ambience: a quiet recording (under -23 LUFS) is
// brought to -20 LUFS, the level of joEdit's own voices, without its peaks passing -1 dB. Else 1.
fn voice_gain(ticks: &[Tick]) -> f64 {
    match loudness_of(ticks) {
        Some(lufs) if lufs < -23.0 => 10f64.powf((-20.0 - lufs).min(-1.0 - true_peak_of(ticks)) / 20.0).max(1.0),
        _ => 1.0,
    }
}

// A clip's settings must make sense (a timeline is written by hand; the CLI's flags are checked the same way).
fn check_clip(clip: &Clip) -> Result<()> {
    let name = &clip.file;
    if clip.from.is_some_and(|f| f < 0.0) {
        bail!("{name}: \"from\" must be 0 or more.");
    }
    if let (Some(from), Some(to)) = (clip.from, clip.to)
        && to <= from
    {
        bail!("{name}: \"to\" ({to}) must be after \"from\" ({from}).");
    }
    if clip.to.is_some_and(|t| t <= 0.0) {
        bail!("{name}: \"to\" must be more than 0.");
    }
    if clip.volume.is_some_and(|v| !(0.0..=10.0).contains(&v)) {
        bail!("{name}: \"volume\" is 0 (silent) to 10 (1 = as it is).");
    }
    if clip.pan.is_some_and(|p| !(-1.0..=1.0).contains(&p)) {
        bail!("{name}: \"pan\" is -1 (left) to 1 (right).");
    }
    if clip.fade_in.is_some_and(|f| f < 0.0) || clip.fade_out.is_some_and(|f| f < 0.0) {
        bail!("{name}: \"fadeIn\" and \"fadeOut\" are seconds, 0 or more.");
    }
    if let Some(role) = &clip.role
        && !["voice", "music", "ambience", "effect"].contains(&role.as_str())
    {
        bail!("{name}: \"role\" is \"voice\", \"music\", \"ambience\" or \"effect\" (lowercase), not \"{role}\".");
    }
    if let Some(reverb) = &clip.reverb
        && room(reverb).is_none()
    {
        bail!("{name}: unknown reverb \"{reverb}\". Rooms: {}", room_names().join(", "));
    }
    Ok(())
}

/// Mix sounds on a timeline. Music and ambience dip smoothly a moment before people speak and come back
/// after (look-ahead ducking): music by `duck` dB, or by default as far as each stretch of speech needs to be clear;
/// ambience only as far as it needs. By default a quiet voice recording is turned up first (see voice_gain).
/// length: the mix's length (default: until the last sound, or its echo, ends).
/// Only the part of each file that is heard is read, a block at a time, so an hour's mix takes no more memory than a minute's.
pub fn mix_clips(clips: &[Clip], output: &str, options: &MixOptions) -> Result<Mixed> {
    with_temp_dir(|folder| {
        let raw = file_in(folder, "mix.raw");
        let (mut finder, mut top) = (PeakFinder::new(2), 0.0f32);
        let mixed = mix_to(clips, folder, &raw, options, &mut |block| top = finder.find(block, top).iter().fold(top, |most, peak| most.max(*peak)))?;
        // Many loud sounds together can go over the top: bring the whole mix down just enough.
        let gain = (0.97 / top.max(1e-6)).min(1.0);
        let mut reader = SoundReader::samples(&raw)?;
        let mut writer = SoundWriter::create(output, 2, Beside::default())?;
        let mut block = Vec::new();
        while reader.read(&mut block)? {
            block.iter_mut().for_each(|v| *v *= gain);
            writer.write(&block)?;
        }
        writer.finish()?;
        Ok(mixed)
    })
}

/// `mix_clips`, and the mix brought to `lufs` with true peaks under `peak` dB (as `normalize_to` does, without writing
/// and reading it in between). Silence stays silent.
pub fn mix_and_master(clips: &[Clip], output: &str, options: &MixOptions, lufs: f64, peak: f64) -> Result<Mixed> {
    with_temp_dir(|folder| {
        let raw = file_in(folder, "mix.raw");
        let mut meter = Meter::new(2);
        let mixed = mix_to(clips, folder, &raw, options, &mut |block| meter.add(block))?;
        let ticks = meter.finish();
        let lufs = if loudness_of(&ticks).is_some_and(|before| before > -60.0) { lufs } else { level_of(&ticks) };
        master(&ticks, &|| SoundReader::samples(&raw), output, Beside::default(), (lufs, peak))?;
        Ok(mixed)
    })
}

/// A clip while it plays.
struct Player<'a> {
    clip: &'a Clip,
    start: usize, // frames of the mix
    end: usize,
    sound: Kept,
    reader: Option<SoundReader>,
    ready: Vec<f32>, // the block that was read last from a file
    played: usize,   // samples already played: of the sound in memory (this time round), or of `ready`
}

impl Player<'_> {
    // The next samples of the sound, from its start again when it repeats (silence when it is over).
    fn next(&mut self, out: &mut [f32]) -> Result<()> {
        let mut filled = 0;
        loop {
            let from: &[f32] = if let Kept::Memory(samples) = &self.sound { samples } else { &self.ready };
            let count = (from.len() - self.played).min(out.len() - filled);
            out[filled..filled + count].copy_from_slice(&from[self.played..self.played + count]);
            self.played += count;
            filled += count;
            if filled == out.len() {
                return Ok(());
            }
            // More of the file, or the sound from its start again.
            if let Kept::File(raw) = &self.sound {
                let reader = match &mut self.reader {
                    Some(reader) => reader,
                    none => none.insert(SoundReader::samples(raw)?),
                };
                self.played = 0;
                if reader.read(&mut self.ready)? {
                    continue;
                }
                self.reader = None;
            }
            if !self.clip.repeat.unwrap_or(false) {
                out[filled..].fill(0.0);
                return Ok(());
            }
            self.played = 0;
        }
    }
}

// Mix clips into a file of unpacked samples (see SoundReader::samples). folder: for its temporary files. listen: gets every block of the mix.
fn mix_to(clips: &[Clip], folder: &Path, raw: &str, options: &MixOptions, listen: &mut dyn FnMut(&[f32])) -> Result<Mixed> {
    if clips.is_empty() {
        bail!("Nothing to mix.");
    }
    if options.duck.is_some_and(|d| !(0.0..=60.0).contains(&d)) {
        bail!("--duck is 0 to 60 dB.");
    }
    if options.length.is_some_and(|l| l <= 0.0) {
        bail!("--length must be more than 0.");
    }
    // A negative `at` starts that far into the file.
    let mut clips: Vec<Clip> = clips
        .iter()
        .map(|clip| match clip.at.filter(|at| *at < 0.0) {
            Some(at) => Clip { at: Some(0.0), from: Some(clip.from.unwrap_or(0.0) - at), ..clip.clone() },
            None => clip.clone(),
        })
        .collect();
    for clip in &mut clips {
        check_clip(clip)?;
        // A clip that plays once needs no more than the mix's length after it starts.
        if let Some(length) = options.length.filter(|_| !clip.repeat.unwrap_or(false)) {
            let heard = clip.from.unwrap_or(0.0) + (length - clip.at.unwrap_or(0.0)).max(0.01);
            clip.to = Some(clip.to.map_or(heard, |to| to.min(heard)));
        }
    }
    let is = |clip: &Clip, role: &str| clip.role.as_deref() == Some(role);
    let beds = clips.iter().any(|clip| (is(clip, "music") || is(clip, "ambience")) && clip.volume != Some(0.0));
    // Listen to every sound (once, however many clips play it), a few at a time.
    type Part = (String, u64, Option<u64>, bool);
    let part = |clip: &Clip| -> Part { (clip.file.clone(), clip.from.unwrap_or(0.0).to_bits(), clip.to.map(f64::to_bits), beds && options.duck.is_none() && clip.role.as_deref().unwrap_or("voice") == "voice") };
    let mut parts: Vec<Part> = Vec::new();
    for clip in &clips {
        if !parts.contains(&part(clip)) {
            parts.push(part(clip));
        }
    }
    let (next, room) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(KEEP_ALL));
    let listened: std::sync::Mutex<HashMap<Part, Result<Arc<Heard>>>> = std::sync::Mutex::new(HashMap::new());
    std::thread::scope(|scope| {
        for _ in 0..parts.len().min(4) {
            scope.spawn(|| {
                loop {
                    let n = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let Some(part) = parts.get(n) else { break };
                    let raw = file_in(folder, &format!("sound-{n}.raw"));
                    let heard = hear(&part.0, f64::from_bits(part.1), part.2.map(f64::from_bits), part.3, raw, &room).map(Arc::new);
                    listened.lock().unwrap_or_else(|e| e.into_inner()).insert(part.clone(), heard);
                }
            });
        }
    });
    let mut listened = listened.into_inner().unwrap_or_else(|e| e.into_inner());
    let mut ears: HashMap<Part, Arc<Heard>> = HashMap::new();
    for part in parts {
        let heard = listened.remove(&part).context("A sound was not heard.")??;
        ears.insert(part, heard);
    }
    let heard: Vec<Arc<Heard>> = clips.iter().map(|clip| ears[&part(clip)].clone()).collect();

    let rate = f64::from(RATE);
    let length = options.length.unwrap_or_else(|| {
        let ends = clips.iter().zip(&heard).map(|(clip, heard)| {
            let echo = clip.reverb.as_deref().and_then(self::room).map_or(0.0, |room| room.seconds + room.predelay);
            clip.at.unwrap_or(0.0) + heard.frames as f64 / rate + echo
        });
        ends.fold(0.0, f64::max)
    });
    let voices: Vec<Voice> = clips
        .iter()
        .enumerate()
        .filter(|(_, clip)| clip.role.as_deref().unwrap_or("voice") == "voice" && clip.volume != Some(0.0))
        .map(|(n, clip)| Voice { heard: &heard[n], at: clip.at.unwrap_or(0.0), repeat: clip.repeat.unwrap_or(false) })
        .collect();
    let speech = speech_times(&voices, length);
    // The voices that speak: said to, or heard to (a track without a role can be anything).
    let speaks: Vec<bool> = clips
        .iter()
        .zip(&heard)
        .map(|(clip, heard)| beds && (is(clip, "voice") || clip.role.is_none() && share_of(&heard.steps).is_some_and(|share| share >= SPEECH_SHARE)))
        .collect();
    if options.duck.is_none() {
        for n in (0..clips.len()).filter(|n| speaks[*n]) {
            clips[n].volume = Some(clips[n].volume.unwrap_or(1.0) * voice_gain(&heard[n].ticks));
        }
    }
    let spoken: Vec<Voice> = (0..clips.len())
        .filter(|n| speaks[*n] && clips[*n].volume != Some(0.0))
        .map(|n| Voice { heard: &heard[n], at: clips[n].at.unwrap_or(0.0), repeat: clips[n].repeat.unwrap_or(false) })
        .collect();
    let spoken = speech_times(&spoken, length);
    // The power of some clips together at a moment, where speech is.
    let power = |time: f64, which: &dyn Fn(usize) -> bool| -> f64 {
        (0..clips.len())
            .filter(|n| which(*n))
            .map(|n| {
                let sample = (time - clips[n].at.unwrap_or(0.0)) * rate;
                if sample < 0.0 {
                    return 0.0;
                }
                let sample = if clips[n].repeat.unwrap_or(false) { sample as usize % heard[n].frames.max(1) } else { sample as usize };
                heard[n].band.get(sample / BIN).unwrap_or(&0.0) * clips[n].volume.unwrap_or(1.0).powi(2)
            })
            .sum()
    };
    // How many dB a kind of bed must go down for the people speaking from start to end to be clear over all of them.
    let needs = |role: &str, start: f64, end: f64| -> f64 {
        let moments: Vec<f64> = (0..((end - start) * 20.0).ceil() as usize).map(|k| start + k as f64 / 20.0 + 0.025).collect();
        let mut voice: Vec<f64> = moments.iter().map(|t| power(*t, &|n| speaks[n])).collect();
        let bed = |role: &str| moments.iter().map(|t| power(*t, &|n| is(&clips[n], role))).sum::<f64>() / moments.len().max(1) as f64;
        voice.sort_by(f64::total_cmp);
        let syllables = voice.get(voice.len() * 85 / 100).copied().unwrap_or(0.0);
        let beds = [bed("music"), bed("ambience")].iter().filter(|bed| **bed > 1e-9).count().max(1) as f64;
        if syllables <= 0.0 {
            return 0.0;
        }
        (UNDER_VOICE + 10.0 * (bed(role).max(1e-12) * beds / syllables).log10()).clamp(0.0, MOST_DUCK)
    };
    // When each kind of bed goes down, and to how much of itself.
    let down = |dip: f64| 10f64.powf(-dip / 20.0);
    let music_dips: Vec<(f64, f64, f64)> = speech
        .iter()
        .map(|&[start, end]| {
            let needed = spoken.iter().filter(|s| s[0] < end && s[1] > start).map(|s| needs("music", s[0], s[1])).fold(MUSIC_DUCK, f64::max);
            (start, end, down(options.duck.unwrap_or(needed)))
        })
        .collect();
    let ambience_dips: Vec<(f64, f64, f64)> = spoken.iter().map(|&[start, end]| (start, end, down(needs("ambience", start, end)))).collect();

    // Everything with role "music" goes through one bus that the speech turns down, all ambience through another.
    let dips = [Vec::new(), music_dips, ambience_dips];
    let bus_of = |clip: &Clip| if is(clip, "music") { 1 } else if is(clip, "ambience") { 2 } else { 0 };
    let frames = ((length * rate).ceil() as usize).max(1);
    let mut players: Vec<Player> = Vec::new();
    for (clip, heard) in clips.iter().zip(&heard) {
        let start = js_round(clip.at.unwrap_or(0.0) * rate) as usize;
        let end = if clip.repeat.unwrap_or(false) { frames } else { frames.min(start + heard.frames) };
        if heard.frames > 0 && start < end && clip.volume != Some(0.0) {
            players.push(Player { clip, start, end, sound: heard.sound.clone(), reader: None, ready: Vec::new(), played: 0 });
        }
    }
    drop((heard, ears));
    // The clips in the same room, on the same bus, share its echo.
    let mut echoes: Vec<(&str, usize, Echo, Vec<f32>)> = Vec::new();
    for player in &players {
        if let Some(name) = player.clip.reverb.as_deref()
            && !echoes.iter().any(|(room, bus, ..)| *room == name && *bus == bus_of(player.clip))
        {
            echoes.push((name, bus_of(player.clip), Echo::new(name)?, vec![0.0; 2 * BLOCK]));
        }
    }
    let mut file = fs::File::create(raw)?;
    let mut buses = vec![vec![0.0f32; 2 * BLOCK]; 3];
    let mut sound = vec![0.0f32; 2 * BLOCK];
    for now in (0..frames).step_by(BLOCK) {
        buses.iter_mut().for_each(|bus| bus.fill(0.0));
        echoes.iter_mut().for_each(|(.., sent)| sent.fill(0.0));
        for player in players.iter_mut().filter(|player| player.start < now + BLOCK && player.end > now) {
            let (first, last) = (player.start.saturating_sub(now), (player.end - now).min(BLOCK));
            let part = &mut sound[..2 * (last - first)];
            player.next(part)?;
            // Volume, with fades in and out.
            let clip = player.clip;
            let volume = clip.volume.unwrap_or(1.0);
            let fade = |part: Option<f64>| part.filter(|seconds| *seconds > 0.0).map_or(0.0, |seconds| 1.0 / (seconds * rate));
            let (fade_in, fade_out) = (fade(clip.fade_in), fade(clip.fade_out));
            if fade_in == 0.0 && fade_out == 0.0 && volume != 1.0 {
                part.iter_mut().for_each(|v| *v *= volume as f32);
            }
            for (k, frame) in part.chunks_exact_mut(2).enumerate().filter(|_| fade_in > 0.0 || fade_out > 0.0) {
                let at = now + first + k;
                let mut gain = volume;
                if fade_in > 0.0 {
                    gain *= ((at - player.start) as f64 * fade_in).min(1.0);
                }
                if fade_out > 0.0 {
                    gain *= ((player.end - at) as f64 * fade_out).min(1.0);
                }
                frame[0] *= gain as f32;
                frame[1] *= gain as f32;
            }
            StereoPlace::new(clip.pan.unwrap_or(0.0)).run(part);
            let bus = bus_of(clip);
            let add = |to: &mut [f32]| to[2 * first..].iter_mut().zip(part.iter()).for_each(|(sum, v)| *sum += v);
            add(&mut buses[bus]);
            if let Some((.., sent)) = echoes.iter_mut().find(|(room, on, ..)| Some(*room) == clip.reverb.as_deref() && *on == bus) {
                add(sent);
            }
            if player.end <= now + BLOCK {
                (player.sound, player.reader, player.ready) = (Kept::Memory(Arc::default()), None, Vec::new()); // it has played
            }
        }
        for (_, bus, echo, sent) in &mut echoes {
            echo.add(sent, 0.3, &mut buses[*bus]);
        }
        let (mix, beds) = buses.split_at_mut(1);
        for (bed, dips) in beds.iter().zip(&dips[1..]) {
            let time = |k: usize| (now + k) as f64 / rate;
            let near: Vec<_> = dips.iter().filter(|(start, end, _)| start - 0.35 < time(BLOCK) && end + 0.75 > time(0)).collect();
            if near.is_empty() {
                mix[0].iter_mut().zip(bed).for_each(|(sum, v)| *sum += v);
                continue;
            }
            for (k, (sum, frame)) in mix[0].chunks_exact_mut(2).zip(bed.chunks_exact(2)).enumerate() {
                let gain = near.iter().map(|dip| dip_gain(dip, time(k))).fold(1.0, f64::min) as f32;
                sum[0] += frame[0] * gain;
                sum[1] += frame[1] * gain;
            }
        }
        let mix = &mix[0][..2 * BLOCK.min(frames - now)];
        listen(mix);
        write_samples(&mut file, mix)?;
    }
    Ok(Mixed { length: round(length), speech: speech.iter().map(|[s, e]| [round(*s), round(*e)]).collect() })
}

// How loud a bed is at a time, by one dip (from start to end, down to `low`): it is down 0.05 s before the words
// start, and back 0.75 s after they end.
fn dip_gain((start, end, low): &(f64, f64, f64), time: f64) -> f64 {
    let up = ((start - 0.05 - time) / 0.3).max((time - end - 0.15) / 0.6).clamp(0.0, 1.0);
    low + (1.0 - low) * up
}

// Render a Web Audio graph into one buffer.
fn render_buffer(seconds: f64, build: impl FnOnce(&OfflineAudioContext) -> Result<()>) -> Result<AudioBuffer> {
    let length = ((seconds * f64::from(RATE)).ceil() as usize).max(1);
    let mut ctx = OfflineAudioContext::new(2, length, RATE as f32);
    build(&ctx)?;
    Ok(ctx.start_rendering_sync())
}

// ---------- Simple edits ----------

/// Duration, sample rate, channels and codec of the first audio stream.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SoundInfo {
    pub duration: f64,    // seconds
    pub sample_rate: u32, // e.g. 44100
    pub channels: u32,    // 1 = mono, 2 = stereo
    pub codec: String,    // e.g. "mp3"
}

/// Duration, sample rate, channels and codec of the first audio stream (fails if there is no sound).
pub fn info(input: &str) -> Result<SoundInfo> {
    let data = probe(input)?;
    let Some(audio) = data.audio() else { bail!("No audio in {input}.") };
    Ok(SoundInfo {
        duration: data.duration(),
        sample_rate: audio.sample_rate.as_deref().map(js_number).unwrap_or(0.0) as u32,
        channels: audio.channels.unwrap_or(0),
        codec: audio.codec_name.clone(),
    })
}

/// Sound file extensions.
pub const SOUND_FILES: &[&str] = &["wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "aif", "aiff", "wma"];

// Run a sound edit: `filter` on the first sound track. A video keeps its picture: copied as it is (no slow
// re-encode, no quality loss) when the output's container takes it, encoded when it does not (.webm needs VP9),
// left out for a sound output. copy: false when the edit changes the timing (trim), so the picture is cut exactly too.
fn edit_sound(input: &str, output: &str, before_input: &[String], filter: &str, copy: bool, extra: &[String]) -> Result<()> {
    let data = probe(&require_file(input)?)?;
    let Some(audio) = data.audio() else { bail!("No audio in {input}.") };
    let mut args: Vec<String> = before_input.to_vec();
    args.extend(strings!["-i", input]);
    args.extend(extra.iter().cloned());
    args.extend(picture_beside(&data, 0, output, copy));
    args.extend(strings!["-map", "0:a:0"]);
    if !filter.is_empty() {
        args.extend(strings!["-filter:a", filter]);
    }
    args.extend(sound_codec(output, audio.sample_rate.as_deref().map_or(RATE, |rate| js_number(rate) as u32), is_deep(&data)));
    args.push(output.to_string());
    ffmpeg(&args)
}

// The picture of a file (ffmpeg's input number `input`) beside its new sound: a video's picture (see picture_args), the
// cover of a song where the output can hold one, nothing for a plain sound.
fn picture_beside(probed: &Probe, input: usize, output: &str, copy: bool) -> Vec<String> {
    let Some(picture) = probed.streams.iter().find(|s| s.codec_type == "video") else { return Vec::new() };
    let mut args = strings!["-map", format!("{input}:{}", picture.index)];
    if picture.disposition.attached_pic != 0 && has_extension(output, &["mp3", "m4a", "flac"]) {
        args.extend(strings!["-c:v", "copy", "-disposition:v:0", "attached_pic"]);
    } else if picture.disposition.attached_pic == 0 && !has_extension(output, SOUND_FILES) {
        args.extend(picture_args(picture, output, copy));
    } else {
        return Vec::new();
    }
    args
}

// How a video's picture goes into the output of a sound edit: copied when the container takes it as it is
// (and copy is allowed), else encoded so every player plays it (8-bit 4:2:0, even size).
fn picture_args(picture: &Stream, output: &str, copy: bool) -> Vec<String> {
    let codec = picture.codec_name.as_str();
    let pix = picture.pix_fmt.as_deref().unwrap_or("");
    let fits = if has_extension(output, &["mkv"]) {
        true
    } else if has_extension(output, &["webm"]) {
        ["vp8", "vp9", "av1"].contains(&codec)
    } else {
        has_extension(output, &["mp4", "m4v", "mov"]) && ["h264", "hevc", "av1"].contains(&codec) && !pix.contains("10") && !pix.starts_with("yuv444")
    };
    if copy && fits {
        strings!["-c:v", "copy"]
    } else {
        let mut args = strings!["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p"];
        args.extend(video_encoder(output, false, false));
        args
    }
}

// True for a sound with more than 16 bits in a sample (a 24-bit studio recording): a .wav made from it keeps them.
fn is_deep(probed: &Probe) -> bool {
    probed.audio().and_then(|audio| audio.bits).is_some_and(|bits| bits > 16)
}

/// joEdit's AAC settings, at 192 kbit/s. FFmpeg's "fast" search measured closer to the original than its default
/// ("twoloop") on music and speech, in half the time; Apple's own encoder is better still, and as quick. rate: samples a
/// second (Apple's takes 192 kbit/s from 44100 up).
pub fn aac(rate: u32) -> Vec<String> {
    if cfg!(target_os = "macos") && rate >= 44100 {
        strings!["-c:a", "aac_at", "-aac_at_mode", "cvbr", "-aac_at_quality", "1", "-b:a", "192k"]
    } else {
        strings!["-c:a", "aac", "-aac_coder", "fast", "-b:a", "192k"]
    }
}

// The sound encoder for an output, by its extension (ffmpeg's own choice for the rest). MP3 is LAME's best
// variable rate (about 250 kbit/s): ffmpeg's default, a constant 128, is clearly worse and takes longer. Level 5 measured
// as good as LAME's own choice, in three quarters of its time (7 is clearly worse).
// deep: the .wav keeps 24 bits.
fn sound_codec(output: &str, rate: u32, deep: bool) -> Vec<String> {
    match extension(output).as_str() {
        "webm" => strings!["-c:a", "libopus", "-b:a", "160k"],
        "opus" => strings!["-b:a", "160k"],
        "mp4" | "m4v" | "mov" | "m4a" | "aac" => aac(rate),
        "mp3" => strings!["-c:a", "libmp3lame", "-q:a", "0", "-compression_level", "5"],
        "ogg" => strings!["-c:a", "libvorbis", "-q:a", "6"],
        "wma" => strings!["-b:a", "192k"],
        "wav" => strings!["-c:a", if deep { "pcm_s24le" } else { "pcm_s16le" }],
        _ => Vec::new(),
    }
}

/// Keep only the part between start and end (in seconds). ffmpeg jumps straight to the start (fast on long files).
pub fn trim(input: &str, output: &str, start: f64, end: f64) -> Result<()> {
    if start < 0.0 {
        bail!("--start must be 0 or more.");
    }
    if end <= start {
        bail!("--end must be bigger than --start.");
    }
    let length = info(input)?.duration;
    if start >= length {
        bail!("--start {start} is after the end of the sound ({}s).", round(length));
    }
    edit_sound(input, output, &strings!["-ss", start], "", false, &strings!["-t", end.min(length) - start])
}

/// Change the loudness: 2 = twice as loud, 0.5 = half as loud. Louder sound never clips: a limiter holds the
/// peaks just under the top instead of cutting them flat.
pub fn volume(input: &str, output: &str, factor: f64) -> Result<()> {
    if !(0.0..=100.0).contains(&factor) {
        bail!("--factor must be 0 to 100.");
    }
    let filter = if factor > 1.0 { format!("volume={factor},{}", limiter(input, output)?) } else { format!("volume={factor}") };
    edit_sound(input, output, &[], &filter, true, &[])
}

// An FFmpeg filter that holds true peaks under -0.5 dB, or -1.2 dB when the output is an encoded sound, whose peaks
// come back a little higher. It works on 4x the samples, so it sees the wave between them too.
fn limiter(input: &str, output: &str) -> Result<String> {
    let rate = probe(&require_file(input)?)?.audio().and_then(|audio| audio.sample_rate.as_deref().map(js_number)).unwrap_or(f64::from(RATE));
    let limit = if has_extension(output, &["wav", "flac", "aif", "aiff"]) { 0.944 } else { 0.871 };
    Ok(format!("aresample={},alimiter=limit={limit}:level=false:latency=1,aresample={rate}", rate * 4.0))
}

/// The loudest sample of a sound in dB (0 = the top, where it clips).
pub fn peak_db(input: &str) -> Result<f64> {
    let log = analyze(input, "audio", "volumedetect")?;
    Ok(regex::Regex::new(r"max_volume: (-?[\d.]+|-inf) dB")?.captures(&log).map_or(-100.0, |found| if &found[1] == "-inf" { -100.0 } else { js_number(&found[1]) }))
}

/// Fade in at the start and/or fade out at the end (in seconds).
pub fn fade(input: &str, output: &str, fade_in: f64, fade_out: f64) -> Result<()> {
    if fade_in == 0.0 && fade_out == 0.0 {
        bail!("Give --in, --out, or both.");
    }
    if fade_in < 0.0 || fade_out < 0.0 {
        bail!("--in and --out are seconds, 0 or more.");
    }
    let mut filters = Vec::new();
    if fade_in != 0.0 {
        filters.push(format!("afade=t=in:st=0:d={fade_in}"));
    }
    if fade_out != 0.0 {
        let start = (info(input)?.duration - fade_out).max(0.0);
        filters.push(format!("afade=t=out:st={start}:d={fade_out}"));
    }
    edit_sound(input, output, &[], &filters.join(","), true, &[])
}

/// Faster or slower, keeping the pitch. 2 = twice as fast, 0.5 = half speed.
pub fn speed(input: &str, output: &str, factor: f64) -> Result<()> {
    if !(0.5..=100.0).contains(&factor) {
        bail!("--factor must be between 0.5 and 100.");
    }
    stretch(input, output, factor, 1.0)
}

/// Higher or lower by semitones, keeping the length. 12 semitones = one octave up, -12 = one octave down.
pub fn pitch(input: &str, output: &str, semitones: f64) -> Result<()> {
    if !(-12.0..=12.0).contains(&semitones) {
        bail!("--semitones must be between -12 and 12.");
    }
    let ratio = 2f64.powf(semitones / 12.0);
    stretch(input, output, 1.0, ratio)
}

/// Play backwards.
pub fn reverse(input: &str, output: &str) -> Result<()> {
    edit_sound(input, output, &[], "areverse", true, &[])
}

/// Make the loudness even and standard for online video: -14 LUFS, peaks below -1.5 dB (see `normalize_to`).
pub fn normalize(input: &str, output: &str) -> Result<Answer> {
    normalize_to(input, output, -14.0, -1.5)
}

/// Make the loudness `lufs` (-14 online video, -16 podcasts, -23 broadcast) with true peaks below `peak` dB.
/// The sound is measured, turned up or down by the difference, and a true-peak limiter holds the peaks under `peak`,
/// also after AAC/MP3 encoding. A sound with a few loud bangs is limited, never left quieter than asked. The result is
/// measured: Answers { lufs (the input's loudness), before, after, peak (after, dBTP), reached } and a warning when it
/// ends up more than 1 LU from the target. Silence (quieter than -60 LUFS) is left as it is. A video keeps its picture as it is.
pub fn normalize_to(input: &str, output: &str, lufs: f64, peak: f64) -> Result<Answer> {
    if !(-40.0..=-5.0).contains(&lufs) {
        bail!("--lufs is -40 to -5 (-14 online video, -16 podcasts, -23 broadcast).");
    }
    if !(-9.0..=0.0).contains(&peak) {
        bail!("--peak is -9 to 0 dB (true peak).");
    }
    let probed = probe(input)?;
    let Some(audio) = probed.audio() else { bail!("No audio in {input}.") };
    let channels = audio.channels.unwrap_or(2).max(1) as usize;
    let open = || SoundReader::open_as_is(input, channels);
    let ticks = listen_to(open()?)?;
    let before = round_to(loudness_of(&ticks).unwrap_or(-70.0), 1);
    if before <= -60.0 {
        edit_sound(input, output, &[], "aresample=48000", true, &[])?;
        return answer(json!({ "lufs": before, "before": before, "after": before, "peak": round_to(true_peak_of(&ticks), 1), "reached": false, "warning": "The sound is silent (or too short to measure), so it was left as it is." }));
    }
    let made = master(&ticks, &open, output, Beside { from: Some((input, &probed)), shortest: false }, (lufs, peak))?;
    let after = round_to(made.lufs, 1);
    let reached = (after - lufs).abs() <= 1.0;
    let mut result = json!({ "lufs": before, "before": before, "after": after, "peak": round_to(made.peak, 1), "reached": reached });
    if !reached {
        result["warning"] = json!(format!("It ended at {after} LUFS, not {lufs}: the sound is very peaky. Try sound fx --voice podcast (a compressor) first."));
    }
    answer(result)
}

/// Repeat the sound `times` times in a row.
pub fn repeat(input: &str, output: &str, times: f64) -> Result<()> {
    if times < 1.0 || times.fract() != 0.0 {
        bail!("--times must be a whole number, 1 or more.");
    }
    ffmpeg(&strings!["-stream_loop", times - 1.0, "-i", input, output])
}

/// Make a steady sound (waves, wind, a room) last `seconds` by repeating it. Each repeat melts into the next, so no seam is heard.
pub fn lengthen(input: &str, output: &str, seconds: f64) -> Result<()> {
    let length = info(input)?.duration;
    let melt = (length / 4.0).min(2.0);
    let copies = ((seconds - melt) / (length - melt)).ceil().max(1.0) as usize;
    let labels: String = (0..copies).map(|n| format!("[copy{n}]")).collect();
    let mut graph = format!("[0:a]asplit={copies}{labels}");
    let mut last = "copy0".to_string();
    for n in 1..copies {
        graph += &format!(";[{last}][copy{n}]acrossfade=d={melt}:c1=qsin:c2=qsin[joined{n}]");
        last = format!("joined{n}");
    }
    graph += &format!(";[{last}]atrim=0:{seconds},afade=t=out:st={}:d=0.05[out]", (seconds - 0.05).max(0.0)); // (a cut would click)
    ffmpeg(&strings!["-i", input, "-filter_complex", graph, "-map", "[out]", "-ar", RATE, output])
}

/// Play sounds one after another.
pub fn concat(inputs: &[String], output: &str) -> Result<()> {
    if inputs.len() < 2 {
        bail!("Give at least 2 inputs.");
    }
    for input in inputs {
        info(&require_file(input)?)?;
    }
    // Give every input the same sample rate (48000, like the rest of joEdit) and channels so they can be joined.
    let mut parts: Vec<String> = (0..inputs.len()).map(|n| format!("[{n}:a]aresample={RATE},{STEREO}[a{n}]")).collect();
    let labels: String = (0..inputs.len()).map(|n| format!("[a{n}]")).collect();
    parts.push(format!("{labels}concat=n={}:v=0:a=1[out]", inputs.len()));
    let mut args: Vec<String> = inputs.iter().flat_map(|file| strings!["-i", file]).collect();
    args.extend(strings!["-filter_complex", parts.join(";"), "-map", "[out]", output]);
    ffmpeg(&args)
}

/// Play sounds at the same time (e.g. voice over music). Lasts as long as the longest input.
pub fn mix(inputs: &[String], output: &str) -> Result<Mixed> {
    if inputs.len() < 2 {
        bail!("Give at least 2 inputs.");
    }
    let clips: Vec<Clip> = inputs.iter().map(|file| Clip { file: file.clone(), role: Some("effect".into()), ..Clip::default() }).collect();
    mix_clips(&clips, output, &MixOptions::default())
}

/// A simple beep/tone. frequency in Hz (440 = note A), duration in seconds.
pub fn tone(output: &str, frequency: f64, duration: f64) -> Result<()> {
    if duration <= 0.0 {
        bail!("--duration must be more than 0.");
    }
    // Above half the sample rate a tone folds back to a wrong, lower pitch.
    if !(1.0..=f64::from(RATE) / 2.0).contains(&frequency) {
        bail!("--frequency is 1 to {} Hz (people hear about 20 to 20000).", RATE / 2);
    }
    ffmpeg(&strings!["-f", "lavfi", "-i", format!("sine=frequency={frequency}:sample_rate={RATE}:duration={duration}"), output])
}

// ---------- Sound effects (made from scratch, no downloads) ----------

/// The sound effects joEdit makes from scratch (each has a good default duration).
pub const SFX_TYPES: &[&str] = &["whoosh", "swoosh", "hit", "boom", "riser", "pop", "click", "typewriter", "ding", "glitch"];

// An effect's ffmpeg graph of sound generators and filters that ends in [out], for a duration.
type SfxGraph = fn(f64) -> String;

// Each effect: its default duration and its graph (d is the duration).
fn sfx_effect(kind: &str) -> Option<(f64, SfxGraph)> {
    Some(match kind {
        "whoosh" => (1.0, |d| format!("anoisesrc=d={d}:c=pink:a=0.7,bandpass=f=900:width_type=q:w=0.8,volume='sin(PI*t/{d})^2':eval=frame,aecho=0.6:0.5:40:0.3[out]")),
        "swoosh" => (0.45, |d| format!("anoisesrc=d={d}:c=white:a=0.6,highpass=f=2000,bandpass=f=4000:width_type=q:w=1,volume='sin(PI*t/{d})^3':eval=frame[out]")),
        "hit" => (0.6, |d| {
            format!(
                "aevalsrc='0.9*sin(2*PI*(55+140*exp(-t*25))*t)*exp(-t*7)':d={d}[a];\
                 anoisesrc=d=0.15:c=brown:a=0.8,lowpass=f=3000,afade=t=out:d=0.15[b];\
                 [a][b]amix=inputs=2:normalize=0:duration=longest[out]"
            )
        }),
        "boom" => (2.0, |d| {
            format!(
                "aevalsrc='0.9*sin(2*PI*(35+50*exp(-t*6))*t)*exp(-t*2)':d={d}[a];\
                 anoisesrc=d={d}:c=brown:a=0.5,lowpass=f=400,volume='exp(-t*3)':eval=frame[b];\
                 [a][b]amix=inputs=2:normalize=0,aecho=0.8:0.7:60|120:0.4|0.25[out]"
            )
        }),
        "riser" => (3.0, |d| {
            format!(
                "aevalsrc='0.5*sin(2*PI*(150*t+{}*t*t))*(t/{d})':d={d}[a];\
                 anoisesrc=d={d}:c=white:a=0.3,highpass=f=1500,volume='(t/{d})^2':eval=frame[b];\
                 [a][b]amix=inputs=2:normalize=0[out]",
                round_to(400.0 / d, 3)
            )
        }),
        "pop" => (0.15, |d| format!("aevalsrc='0.8*sin(2*PI*(350+900*exp(-t*45))*t)*exp(-t*30)':d={d}[out]")),
        "click" => (0.05, |d| format!("aevalsrc='(random(0)*2-1)*exp(-t*250)':d={d},highpass=f=1500[out]")),
        // A key strike every 0.11 s: a noise tick plus a low thump.
        "typewriter" => (1.5, |d| format!("aevalsrc='(random(0)*2-1)*exp(-mod(t,0.11)*220)*0.7+0.4*sin(2*PI*180*t)*exp(-mod(t,0.11)*60)':d={d},highpass=f=300[out]")),
        // A bell: a note and two overtones that fade at different speeds.
        "ding" => (1.5, |d| format!("aevalsrc='0.5*sin(2*PI*1318*t)*exp(-t*2.5)+0.25*sin(2*PI*2637*t)*exp(-t*4)+0.15*sin(2*PI*3955*t)*exp(-t*7)':d={d}[out]")),
        // Square-wave bursts that jump between pitches, then crushed to a low bit depth.
        "glitch" => (0.6, |d| {
            format!("aevalsrc='0.3*sgn(sin(2*PI*(110+440*floor(mod(t*23,4)))*t))*lt(mod(t,0.075),0.04)*(1-0.7*t/{d})':d={d},acrusher=bits=6:mix=0.6,lowpass=f=6000[out]")
        }),
        _ => return None,
    })
}

/// Make a sound effect (duration None = the type's own). Answers { type, duration }.
pub fn sfx(output: &str, kind: &str, duration: Option<f64>) -> Result<Answer> {
    let Some((default, graph)) = sfx_effect(kind) else { bail!("Unknown sound effect \"{kind}\". Types: {}", SFX_TYPES.join(", ")) };
    let length = duration.unwrap_or(default);
    if length <= 0.0 {
        bail!("--duration must be more than 0.");
    }
    with_temp_dir(|folder| {
        let raw = file_in(folder, "raw.wav");
        ffmpeg(&strings!["-filter_complex", graph(length), "-map", "[out]", "-ar", "44100", "-ac", "2", "-t", length, raw])?;
        // Make every effect equally loud: its loudest moment lands at -3 dB.
        ffmpeg(&strings!["-i", raw, "-filter:a", format!("volume={}dB", round(-3.0 - peak_db(&raw)?)), output])
    })?;
    answer(json!({ "type": kind, "duration": length }))
}

// ---------- Sounds from a description (AI models on the audio engine) ----------

/// What to make. duration: seconds (default 3). seed: the same seed and prompt give the same sound again.
/// model: "sfx" (the best match, about half a minute), "stable-audio" (a few seconds, up to 2 minutes long, licence with
/// conditions) or "auto" (the first of them that is installed and can make it this long).
#[derive(Debug, Clone, Default)]
pub struct GenerateSound {
    pub prompt: String,
    pub duration: Option<f64>,
    pub seed: Option<f64>,
    pub model: Option<String>,
}

// The models that make sounds, the one "auto" prefers first: (name, the engine's name for it, the longest sound in seconds).
const SOUND_MODELS: &[(&str, &str, f64)] = &[("sfx", "moss_soundeffect", 30.0), ("stable-audio", "stable_audio", 120.0)];

/// Can `generate` run here: { installed, engine, install, secondsPerItem (the last sound made on this computer) }.
pub fn can_generate() -> Value {
    let found = SOUND_MODELS.iter().find(|(name, ..)| require_audio_model(name).is_ok()).map(|(name, ..)| *name);
    json!({
        "installed": found.is_some(),
        "engine": found.unwrap_or("sfx"),
        "install": format!("{CLI} install sfx"),
        "secondsPerItem": found.map(|name| seconds_last_time(&format!("sound {name}"))),
    })
}

/// The longest sound `generate` makes here in one go, in seconds (`lengthen` makes a longer one of it).
pub fn longest_generated() -> f64 {
    SOUND_MODELS.iter().filter(|(name, ..)| is_model_installed(name)).map(|(.., longest)| *longest).fold(SOUND_MODELS[0].2, f64::max)
}

/// Make a sound effect or an ambience from a description. Its loudest moment is at -3 dB, like `sfx`.
/// Answers { model, prompt, duration, seed, hit, match?, seconds }. hit: when the loudest moment starts, so an
/// effect lands on a cut at `cut - hit`. match: how well it fits the description (-1 to 1, needs the sounds model).
pub fn generate(output: &str, options: &GenerateSound) -> Result<Answer> {
    let prompt = options.prompt.trim();
    if prompt.is_empty() {
        bail!("Describe the sound with --prompt, e.g. --prompt \"dough slapped on a steel table, close, heavy\".");
    }
    let wanted = options.model.as_deref().unwrap_or("auto");
    let duration = options.duration.unwrap_or(3.0);
    let model = match wanted {
        "auto" => {
            let installed = || SOUND_MODELS.iter().filter(|(name, ..)| is_model_installed(name));
            installed().find(|(.., longest)| duration <= *longest).or_else(|| installed().next()).or(SOUND_MODELS.first())
        }
        name => SOUND_MODELS.iter().find(|(n, ..)| *n == name),
    };
    let Some(&(model, family, longest)) = model else { bail!("Unknown model \"{wanted}\". Models: auto, sfx, stable-audio.") };
    if !(0.2..=longest).contains(&duration) {
        bail!("--duration is 0.2 to {longest} seconds with the {model} model. For a longer ambience, repeat one: {CLI} sound loop, or \"loop\" in a sound timeline or movie.");
    }
    let seed = options.seed.map_or_else(|| (random_u64() % 1_000_000) as f64, f64::floor);
    if seed < 0.0 {
        bail!("--seed is 0 or more.");
    }
    let started = std::time::Instant::now();
    with_temp_dir(|folder| {
        let raw = file_in(folder, "raw.wav");
        // At least a second: the models know few shorter sounds.
        let length = duration.max(1.0);
        let mut args = strings!["--text", prompt, "--seed", seed, "--out", raw];
        // MOSS in 25 steps, not its own 100: a quarter of the time, and it matches the words as well.
        args.extend(if model == "sfx" { strings!["--request-option", format!("duration_sec={length}"), "--request-option", "num_steps=25"] } else { strings!["--duration-seconds", length] });
        let note = run_audio_engine(model, family, "gen", &args)?;
        // A sound shorter than the model made is the part with its hit, wherever the model put it.
        let start = if duration < length { (hit_time(&mono_of(&raw)?) - 0.02).clamp(0.0, length - duration) } else { 0.0 };
        // A cut in the middle of a sound would click: the last moment fades out.
        let fade = (duration * 0.1).min(0.05);
        let cut = file_in(folder, "cut.wav");
        ffmpeg(&strings!["-ss", start, "-t", duration, "-i", raw, "-af", format!("{}afade=t=out:st={}:d={fade}", if start > 0.0 { "afade=t=in:d=0.005," } else { "" }, duration - fade), "-ar", RATE, cut])?;
        // Levelled by what is kept, not by what was cut off.
        let gain = -3.0 - peak_db(&cut)?;
        if gain > 60.0 {
            bail!("The model made silence. Try another --seed, or describe what makes the sound, on what, and how close.");
        }
        ffmpeg(&strings!["-i", cut, "-af", format!("volume={gain}dB"), output])?;
        let seconds = started.elapsed().as_secs_f64();
        remember_seconds(&format!("sound {model}"), seconds);
        let mut made = answer(json!({ "model": model, "prompt": prompt, "duration": round(duration), "seed": seed, "hit": round(hit_time(&mono_of(output)?)), "seconds": round_to(seconds, 1) }))?;
        if is_model_installed("sounds") {
            made.insert("match".into(), crate::areas::listen::find(output, prompt, 1, 4.0)?["matches"][0]["score"].clone());
        }
        if let Some(note) = note {
            made.insert("note".into(), json!(note));
        }
        Ok(made)
    })
}

// When the loudest moment of a sound (mono, 48000 per second) starts: from the loudest 10 ms, back to where it rose.
fn hit_time(audio: &[f32]) -> f64 {
    let step = RATE as usize / 100;
    let levels: Vec<f32> = audio.chunks(step).map(|c| c.iter().fold(0.0f32, |most, v| most.max(v.abs()))).collect();
    let loudest = levels.iter().copied().fold(0.0f32, f32::max);
    let mut at = levels.iter().position(|level| *level == loudest).unwrap_or(0);
    while at > 0 && levels[at - 1] > loudest * 0.25 {
        at -= 1;
    }
    at as f64 / 100.0
}

// ---------- Mixing helpers ----------

/// Mix music under a voice and turn the music down whenever the voice speaks ("ducking").
/// The music starts dipping just before each sentence and stays down through short pauses.
/// amount: exactly how many dB the music goes down (6 = a little, 20 = a lot); None: as far as the voice needs, at least 12.
pub fn duck(music: &str, voice: &str, output: &str, amount: Option<f64>) -> Result<Mixed> {
    let clips = [Clip { file: music.into(), role: Some("music".into()), ..Clip::default() }, Clip { file: voice.into(), role: Some("voice".into()), ..Clip::default() }];
    mix_clips(&clips, output, &MixOptions { duck: amount, length: None })
}

/// Mix a timeline from a JSON file: [{ "file": "music.mp3", "role": "music", "loop": true }, { "file": "voice.wav", "at": 1.5 }, ...]
/// Paths are relative to the JSON file.
pub fn timeline(json: &str, output: &str, options: &MixOptions) -> Result<Mixed> {
    let clips = read_json(json)?;
    if !clips.is_array() {
        bail!("The timeline must be a JSON list of clips: [{{ \"file\": \"a.wav\", \"at\": 0 }}, ...]");
    }
    let clips: Vec<Clip> = serde_json::from_value(clips).map_err(|error| anyhow!("{json}: {error}"))?;
    let folder = std::path::absolute(json)?.parent().map(Path::to_path_buf).unwrap_or_default();
    let clips: Vec<Clip> = clips.into_iter().map(|clip| Clip { file: path_string(folder.join(&clip.file)), ..clip }).collect();
    mix_clips(&clips, output, options)
}

/// Reduce steady background noise (hiss, hum, fan). amount: 1 (gentle) to 40 (strong), in dB.
/// A video input keeps its picture. Answers { noiseFloor }.
pub fn denoise(input: &str, output: &str, amount: f64) -> Result<Answer> {
    if !(1.0..=40.0).contains(&amount) {
        bail!("--amount is 1 (gentle) to 40 (strong), in dB.");
    }
    // The noise is measured in the quietest half second (a pause between words, where only the noise is).
    let audio = crate::areas::listen::mono_samples(input, 16000, 0.0, None)?;
    let (start, end, level) = quietest_stretch(&audio, 0.5);
    let noise_floor = round_to((20.0 * level.max(1e-5).log10()).clamp(-80.0, -20.0), 1);
    let hum = hum_frequency(&audio[(start * 16000.0) as usize..((end * 16000.0) as usize).min(audio.len())]);
    // Mains hum (50 or 60 Hz and its overtones) is notched out; denoising alone barely touches it.
    let notches: String = hum.map(|f0| (1..=4).map(|k| format!(",equalizer=f={}:t=q:w=12:g=-30", f0 * f64::from(k))).collect()).unwrap_or_default();
    // afftdn's floor sits a little above the measured noise, with a fixed (not tracked) floor: then --amount works
    // all the way (20 takes a pause's hiss down about 19 dB, 40 about 30) and speech keeps its level.
    // (With the floor at the measured level and tracking on, it stopped at about 4 dB whatever the amount.)
    let floor = round_to((noise_floor + 8.0).clamp(-80.0, -20.0), 1);
    // afftdn gives the sound back 25 ms late (two of its steps, of 1/80 second each): that much is cut off its start.
    let rate = probe(&require_file(input)?)?.audio().and_then(|audio| audio.sample_rate.as_deref().map(js_number)).unwrap_or(f64::from(RATE));
    let late = rate as u32 / 80 * 2;
    let filter = format!("apad=pad_len={late},afftdn=nr={amount}:nf={floor}:tn=0{notches},atrim=start_sample={late},asetpts=PTS-STARTPTS");
    edit_sound(input, output, &[], &filter, true, &[])?;
    answer(json!({ "noiseFloor": noise_floor, "measuredAt": [round(start), round(end)], "hum": hum }))
}

/// Keep only the voice of a recording: an AI model (DPDFNet) takes away whatever else is heard, also what comes and goes
/// (rain, traffic, a keyboard, music), by up to `amount` dB. A video input keeps its picture.
pub fn denoise_voice(input: &str, output: &str, amount: f64) -> Result<Answer> {
    if !(1.0..=40.0).contains(&amount) {
        bail!("--amount is 1 (gentle) to 40 (strong), in dB.");
    }
    const HOP: usize = VoiceKeeper::HOP;
    const PART: usize = 2000; // moments one thread cleans at a time (20 s)
    let probed = probe(&require_file(input)?)?;
    let Some(audio) = probed.audio() else { bail!("No audio in {input}.") };
    let channels = audio.channels.unwrap_or(2).max(1) as usize;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(4);
    let mut keepers = (0..threads).map(|_| VoiceKeeper::load(amount)).collect::<Result<Vec<_>>>()?;
    let mut reader = SoundReader::open_as_is(input, channels)?;
    let mut writer = SoundWriter::create(output, channels, Beside { from: Some((input, &probed)), shortest: false })?;
    // Each channel, from moment `start` on, after half a moment of silence; and what the last moment left for the next.
    let mut sound = vec![vec![0.0f32; HOP]; channels];
    let mut left = vec![vec![0.0f32; HOP]; channels];
    let (mut start, mut next, mut frames, mut ended) = (0, 0, 0, false);
    let mut block = Vec::new();
    while !ended {
        let mut until = next + threads * PART;
        while !ended && sound[0].len() < (until + VoiceKeeper::LATE + 1 - start) * HOP {
            ended = !reader.read(&mut block)?;
            frames += block.len() / channels;
            for (c, channel) in sound.iter_mut().enumerate() {
                channel.extend(block.iter().skip(c).step_by(channels));
            }
        }
        if ended {
            until = frames.div_ceil(HOP) + 1;
            sound.iter_mut().for_each(|channel| channel.resize((until + VoiceKeeper::LATE + 1 - start) * HOP, 0.0));
        }
        // Every part of every channel, shared out over the threads.
        let parts: Vec<(usize, usize, usize)> = (0..channels).flat_map(|c| (next..until).step_by(PART).map(move |from| (c, from, (from + PART).min(until)))).collect();
        let mut cleaned = vec![vec![0.0f32; (until - next + 1) * HOP]; channels];
        for (channel, left) in cleaned.iter_mut().zip(&left) {
            channel[..HOP].copy_from_slice(left);
        }
        for parts in parts.chunks(threads) {
            let done = std::thread::scope(|scope| {
                let work: Vec<_> = keepers.iter_mut().zip(parts).map(|(keeper, &(c, from, to))| { let sound = &sound[c]; scope.spawn(move || keeper.clean(sound, start, from, to)) }).collect();
                work.into_iter().map(|thread| thread.join().map_err(|_| anyhow!("Cleaning the voice stopped unexpectedly."))?).collect::<Result<Vec<_>>>()
            })?;
            // Neighbours meet in half a moment, where one fades into the other.
            for (&(c, from, _), part) in parts.iter().zip(&done) {
                cleaned[c][(from - next) * HOP..].iter_mut().zip(part).for_each(|(sum, v)| *sum += v);
            }
        }
        let ready = (until - next) * HOP;
        let skip = if next == 0 { HOP } else { 0 };
        let end = if ended { frames + HOP - next * HOP } else { ready };
        let mixed: Vec<f32> = (skip..end).flat_map(|i| cleaned.iter().map(move |channel| channel[i])).collect();
        writer.write(&mixed)?;
        for (left, channel) in left.iter_mut().zip(&cleaned) {
            left.copy_from_slice(&channel[ready..]);
        }
        next = until;
        let keep_from = next.saturating_sub(VoiceKeeper::WARM_UP).max(start);
        sound.iter_mut().for_each(|channel| drop(channel.drain(..(keep_from - start) * HOP)));
        start = keep_from;
    }
    writer.finish()?;
    answer(json!({ "voice": true, "amount": amount }))
}

// The model that knows a voice from anything else. It hears moments of 20 ms, 10 ms apart, one after the other, and
// answers LATE moments later with what is voice in them.
struct VoiceKeeper {
    session: ort::session::Session,
    fresh: Vec<f32>, // the model's memory before it has heard anything
    noise: f32,      // how much of what is not voice stays
    window: Vec<f32>,
    forward: Arc<dyn rustfft::Fft<f32>>,
    back: Arc<dyn rustfft::Fft<f32>>,
}

impl VoiceKeeper {
    const HOP: usize = 480;
    const LATE: usize = 4;
    const WARM_UP: usize = 300; // moments heard before a part, so the model knows the room by then (3 s)

    fn load(amount: f64) -> Result<VoiceKeeper> {
        let path = require_model("denoise")?.join("onnx/dpdfnet8_48khz_hr.onnx");
        let environment = onnx_environment()?;
        let cpu = environment.devices().filter(|device| device.ep().is_ok_and(|ep| ep == "CPUExecutionProvider")).take(1);
        let session = ort::session::Session::builder(&environment)
            .and_then(|builder| builder.with_devices(cpu, None)?.with_intra_threads(1)?.commit_from_file(&path))
            .map_err(|e| anyhow!("Could not load {}: {e}", path.display()))?;
        // Its memory starts with the levels of a usual recording, which are written in the model file.
        let mut fresh = Vec::new();
        let size = {
            let notes = session.metadata().map_err(|e| anyhow!("{e}"))?;
            let note = |key: &str| notes.custom(key).with_context(|| format!("{} has no \"{key}\".", path.display()));
            for key in ["erb_norm_init", "spec_norm_init"] {
                fresh.extend(note(key)?.split(',').map(|v| js_number(v) as f32));
            }
            js_number(&note("state_size")?) as usize
        };
        fresh.resize(size, 0.0);
        let half_pi = std::f64::consts::FRAC_PI_2;
        let window = (0..2 * VoiceKeeper::HOP).map(|i| (half_pi * (half_pi * (i as f64 + 0.5) / VoiceKeeper::HOP as f64).sin().powi(2)).sin() as f32).collect();
        let mut planner = FftPlanner::new();
        let (forward, back) = (planner.plan_fft_forward(2 * VoiceKeeper::HOP), planner.plan_fft_inverse(2 * VoiceKeeper::HOP));
        Ok(VoiceKeeper { session, fresh, noise: 10f64.powf(-amount / 20.0) as f32, window, forward, back })
    }

    // The voice in moments `from` to `to` of a channel, whose first sample here belongs to moment `start`.
    fn clean(&mut self, sound: &[f32], start: usize, from: usize, to: usize) -> Result<Vec<f32>> {
        const SIZE: usize = 2 * VoiceKeeper::HOP;
        let bins = SIZE / 2 + 1;
        let mut state = crate::areas::listen::tensor(&[self.fresh.len()], self.fresh.clone())?;
        let mut heard = VecDeque::new(); // the last moments, until the model has answered them
        let mut voice = vec![0.0f32; (to - from + 1) * VoiceKeeper::HOP];
        for moment in from.saturating_sub(VoiceKeeper::WARM_UP).max(start)..to + VoiceKeeper::LATE {
            let samples = &sound[(moment - start) * VoiceKeeper::HOP..][..SIZE];
            let mut spectrum: Vec<Complex<f32>> = samples.iter().zip(&self.window).map(|(v, w)| Complex::from(v * w)).collect();
            self.forward.process(&mut spectrum);
            spectrum.truncate(bins);
            let numbers = crate::areas::listen::tensor(&[1, 1, bins, 2], spectrum.iter().flat_map(|v| [v.re, v.im]).collect())?;
            heard.push_back(spectrum);
            let mut answers = self.session.run(ort::inputs!["spec" => numbers, "state_in" => state]).map_err(|e| anyhow!("{e}"))?;
            state = answers.remove("state_out").context("The model has no \"state_out\" output.")?;
            if heard.len() <= VoiceKeeper::LATE {
                continue;
            }
            let Some(noisy) = heard.pop_front() else { continue };
            if moment < from + VoiceKeeper::LATE {
                continue;
            }
            let (_, found) = answers["spec_e"].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
            let mut mixed: Vec<Complex<f32>> = found.chunks_exact(2).zip(&noisy).map(|(v, noisy)| Complex::new(v[0], v[1]) * (1.0 - self.noise) + noisy * self.noise).collect();
            mixed.extend((1..bins - 1).rev().map(|k| mixed[k].conj()).collect::<Vec<_>>());
            self.back.process(&mut mixed);
            let place = &mut voice[(moment - VoiceKeeper::LATE - from) * VoiceKeeper::HOP..][..SIZE];
            for ((sum, v), w) in place.iter_mut().zip(&mixed).zip(&self.window) {
                *sum += v.re * w / SIZE as f32;
            }
        }
        Ok(voice)
    }
}

// The quietest `seconds` of 16 kHz sound (10 ms steps): its start, end and loudness (RMS).
fn quietest_stretch(audio: &[f32], seconds: f64) -> (f64, f64, f64) {
    let total = audio.len() as f64 / 16000.0;
    if total <= seconds * 2.0 {
        let rms = (audio.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / audio.len().max(1) as f64).sqrt();
        return (0.0, total, rms);
    }
    let steps: Vec<f64> = audio.chunks(160).map(|c| c.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / c.len() as f64).collect();
    let width = (seconds * 100.0) as usize;
    let mut sum: f64 = steps[..width].iter().sum();
    let (mut best, mut best_sum) = (0, f64::INFINITY);
    for k in 0..=steps.len() - width {
        if k > 0 {
            sum += steps[k + width - 1] - steps[k - 1];
        }
        // Digital silence (all zeros, e.g. a padded start) is not noise: skip it.
        if sum < best_sum && sum > 1e-12 * width as f64 {
            (best, best_sum) = (k, sum);
        }
    }
    let start = best as f64 / 100.0;
    (start, start + seconds, (best_sum.max(0.0) / width as f64).sqrt())
}

// Mains hum in a stretch of 16 kHz sound: 50 or 60 Hz when that line stands 12 dB above its neighbours.
fn hum_frequency(audio: &[f32]) -> Option<f64> {
    const SIZE: usize = 16384; // about 1 Hz per bin
    if audio.len() < 4096 {
        return None;
    }
    let mut block: Vec<Complex<f64>> =
        (0..SIZE).map(|i| Complex::from(audio.get(i).map_or(0.0, |v| f64::from(*v)) * (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / SIZE as f64).cos()))).collect();
    FftPlanner::new().plan_fft_forward(SIZE).process(&mut block);
    let power = |hz: f64| {
        let bin = (hz * SIZE as f64 / 16000.0).round() as usize;
        (bin.saturating_sub(1)..=bin + 1).map(|b| block[b].norm_sqr()).fold(0.0, f64::max)
    };
    let stands_out = |hz: f64| {
        let around = [hz - 8.0, hz - 6.0, hz + 6.0, hz + 8.0].iter().map(|f| power(*f)).sum::<f64>() / 4.0;
        power(hz) / around.max(1e-20)
    };
    let (fifty, sixty) = (stands_out(50.0), stands_out(60.0));
    let best = if sixty >= fifty { (60.0, sixty) } else { (50.0, fifty) };
    (best.1 > 10f64.powf(1.2)).then_some(best.0)
}

/// Turn bass and treble up or down, in dB (e.g. bass 4, treble -2). A video input keeps its picture.
pub fn eq(input: &str, output: &str, bass: f64, treble: f64) -> Result<()> {
    if bass == 0.0 && treble == 0.0 {
        bail!("Give --bass, --treble, or both (in dB, e.g. 4 or -3).");
    }
    if !(-24.0..=24.0).contains(&bass) || !(-24.0..=24.0).contains(&treble) {
        bail!("--bass and --treble are -24 to 24 dB.");
    }
    edit_sound(input, output, &[], &format!("bass=g={bass},treble=g={treble},{}", limiter(input, output)?), true, &[])
}

/// Change format based on the output file extension (e.g. .wav → .mp3).
pub fn convert(input: &str, output: &str) -> Result<()> {
    edit_sound(input, output, &[], "", true, &[])
}

// ---------- Commands ----------

// Inputs and output of the commands that take many inputs.
fn many_inputs(positional: &[String]) -> Result<(Vec<String>, String)> {
    if positional.len() < 3 {
        bail!("Give at least 2 inputs and 1 output.");
    }
    Ok((positional[..positional.len() - 1].to_vec(), positional[positional.len() - 1].clone()))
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
            "volume",
            Command::new("volume <input> <output> --factor N (2 = louder, 0.5 = quieter; never clips)", |a| {
                let (input, output) = in_out(a)?;
                volume(&input, &output, number_flag(a, "factor")?)?;
                answer(json!({ "peak": peak_db(&output)? }))
            }),
        ),
        (
            "fade",
            Command::new("fade <input> <output> [--in SECONDS] [--out SECONDS]", |a| {
                let (input, output) = in_out(a)?;
                fade(&input, &output, optional_number_flag(a, "in", 0.0)?, optional_number_flag(a, "out", 0.0)?)?;
                answer(())
            }),
        ),
        (
            "speed",
            Command::new("speed <input> <output> --factor 0.5..100 (pitch stays the same)", |a| {
                let (input, output) = in_out(a)?;
                speed(&input, &output, number_flag(a, "factor")?)?;
                answer(())
            }),
        ),
        (
            "pitch",
            Command::new("pitch <input> <output> --semitones -12..12 (length stays the same)", |a| {
                let (input, output) = in_out(a)?;
                pitch(&input, &output, number_flag(a, "semitones")?)?;
                answer(())
            }),
        ),
        (
            "reverse",
            Command::new("reverse <input> <output>", |a| {
                let (input, output) = in_out(a)?;
                reverse(&input, &output)?;
                answer(())
            }),
        ),
        (
            "normalize",
            Command::new("normalize <input> <output> [--lufs -14] [--peak -1.5]  (-14 online video, -16 podcasts, -23 broadcast)", |a| {
                let (input, output) = in_out(a)?;
                normalize_to(&input, &output, optional_number_flag(a, "lufs", -14.0)?, optional_number_flag(a, "peak", -1.5)?)
            }),
        ),
        (
            "match",
            Command::new("match <input> <output> --reference ref.wav [--strength 1]  (EQ toward the bass/middle/treble balance of a reference)", |a| {
                let (input, output) = in_out(a)?;
                let strength = optional_number_flag(a, "strength", 1.0)?;
                if !(0.0..=1.0).contains(&strength) {
                    bail!("--strength is from 0 (no change) to 1 (all the way to the reference).");
                }
                match_reference(&input, &output, &require_file(&string_flag(a, "reference")?)?, strength)
            }),
        ),
        (
            "loop",
            Command::new("loop <input> <output> --times N", |a| {
                let (input, output) = in_out(a)?;
                repeat(&input, &output, number_flag(a, "times")?)?;
                answer(())
            }),
        ),
        (
            "concat",
            Command::new("concat <input1> <input2> [more inputs...] <output>", |a| {
                let (inputs, output) = many_inputs(&a.positional)?;
                concat(&inputs, &output)?;
                answer(())
            }),
        ),
        (
            "mix",
            Command::new("mix <input1> <input2> [more inputs...] <output>", |a| {
                let (inputs, output) = many_inputs(&a.positional)?;
                mix(&inputs, &output)?;
                answer(())
            }),
        ),
        (
            "timeline",
            Command::new(
                r#"timeline <clips.json> <output> [--duck DB] [--length SECONDS]  (clips: [{"file","at","from","to","volume","fadeIn","fadeOut","loop","pan","reverb","role":"voice|music|ambience|effect"}]; music and ambience dip as far as a voice needs, --duck: music by exactly DB)"#,
                |a| {
                    let (input, output) = in_out(a)?;
                    answer(timeline(&input, &output, &MixOptions { duck: a.number("duck")?, length: a.number("length")? })?)
                },
            ),
        ),
        (
            "fx",
            Command::new(
                format!(
                    "fx <input> <output> [--reverb {}] [--mix 0..1] [--voice {}] [--pan -1..1] [--width 0..2]",
                    room_names().join("|"),
                    VOICES.iter().map(|(n, _)| *n).collect::<Vec<_>>().join("|")
                ),
                |a| {
                    let (input, output) = in_out(a)?;
                    let reverb = if a.flags.contains_key("reverb") { Some(string_flag(a, "reverb")?) } else { None };
                    let voice = if a.flags.contains_key("voice") { Some(string_flag(a, "voice")?) } else { None };
                    let options = FxOptions {
                        reverb,
                        voice,
                        mix: Some(optional_number_flag(a, "mix", 0.25)?),
                        pan: Some(optional_number_flag(a, "pan", 0.0)?),
                        width: Some(optional_number_flag(a, "width", 1.0)?),
                    };
                    fx(&input, &output, &options)
                },
            ),
        ),
        (
            "design",
            Command::new("design <script.js> <output> [--duration SECONDS]  (script: export default ({ ctx, duration, noise }) => { ...Web Audio nodes → ctx.destination })", |a| {
                let (input, output) = in_out(a)?;
                design(&input, &output, optional_number_flag(a, "duration", 2.0)?)
            }),
        ),
        (
            "tone",
            Command::new("tone <output> [--frequency HZ] [--duration SECONDS]", |a| {
                let output = a.arg(0);
                if output.is_empty() {
                    bail!("Missing output path.");
                }
                tone(output, optional_number_flag(a, "frequency", 440.0)?, optional_number_flag(a, "duration", 1.0)?)?;
                answer(())
            }),
        ),
        (
            "sfx",
            Command::new(format!("sfx <output.wav> --type {} [--duration SECONDS]", SFX_TYPES.join("|")), |a| {
                if a.arg(0).is_empty() {
                    bail!("Missing output path.");
                }
                sfx(a.arg(0), &string_flag(a, "type")?, a.number("duration")?)
            }),
        ),
        (
            "generate",
            Command::new(r#"generate <output.wav> --prompt "dough slapped on a steel table, close, heavy" [--duration 3] [--seed N] [--model auto|sfx|stable-audio]  (any effect or ambience, about half a minute each; needs: install sfx. stable-audio takes seconds: install stable-audio)"#, |a| {
                if a.arg(0).is_empty() {
                    bail!("Missing output path.");
                }
                let options = GenerateSound { prompt: a.flag("prompt").unwrap_or("").to_string(), duration: a.number("duration")?, seed: a.number("seed")?, model: a.flag_string("model") };
                generate(a.arg(0), &options)
            }),
        ),
        (
            "duck",
            Command::new("duck <music> <voice> <output> [--amount DB]  (music dips while the voice speaks: as far as the voice needs, 12 dB or more, or exactly --amount)", |a| {
                if a.positional.len() < 3 {
                    bail!("Give music, voice and output.");
                }
                answer(duck(a.arg(0), a.arg(1), a.arg(2), a.number("amount")?)?)
            }),
        ),
        (
            "denoise",
            Command::new("denoise <input> <output> [--amount 1..40] [--voice]", |a| {
                let (input, output) = in_out(a)?;
                let amount = optional_number_flag(a, "amount", 20.0)?;
                if a.is_true("voice") { denoise_voice(&input, &output, amount) } else { denoise(&input, &output, amount) }
            }),
        ),
        (
            "eq",
            Command::new("eq <input> <output> [--bass DB] [--treble DB]", |a| {
                let (input, output) = in_out(a)?;
                eq(&input, &output, optional_number_flag(a, "bass", 0.0)?, optional_number_flag(a, "treble", 0.0)?)?;
                answer(())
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
    ])
}
