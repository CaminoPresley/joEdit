//! The sound area: edits, mixing and effects, sound design scripts (Web Audio in QuickJS),
//! sound effects made from scratch. Run with: cargo test --test sound

mod common;

use common::*;
use joedit::areas::sound;
use joedit::core::shared::{AI_MODELS, FFMPEG, FFPROBE, LICENCE_CONDITIONS, aac, aac_kbps, check_licence, probe};
use std::fs;
use std::process::Command;
use std::sync::LazyLock;

// Files that several tests start from, made once (tests run at the same time, in any order).

// A 2 second 440 Hz tone, made by `sound tone`.
static TONE: LazyLock<String> = LazyLock::new(|| {
    ok(&["sound", "tone", &file("tone.wav"), "--frequency", "440", "--duration", "2"]);
    file("tone.wav")
});

// sound.mp3 at half volume.
static QUIET: LazyLock<String> = LazyLock::new(|| {
    setup();
    ok(&["sound", "volume", &file("sound.mp3"), &file("quiet.mp3"), "--factor", "0.5"]);
    file("quiet.mp3")
});

// sound.mp3 with 2 second fades in and out.
static FADED: LazyLock<String> = LazyLock::new(|| {
    setup();
    ok(&["sound", "fade", &file("sound.mp3"), &file("fade.mp3"), "--in", "2", "--out", "2"]);
    file("fade.mp3")
});

// Music: a 6 s low tone. Voice: a 2 s high tone from 2 s to 4 s.
static DUCK_FILES: LazyLock<(String, String)> = LazyLock::new(|| {
    ok(&["sound", "tone", &file("duck-music.wav"), "--frequency", "220", "--duration", "6"]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=1000:duration=2", "-af", "adelay=2000|2000,apad=whole_dur=6", &file("duck-voice.wav")]);
    (file("duck-music.wav"), file("duck-voice.wav"))
});

// A 440 Hz tone with white noise (hiss) over it.
static HISS: LazyLock<String> = LazyLock::new(|| {
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=d=3:c=white:a=0.05", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-filter_complex", "[0][1]amix=inputs=2:normalize=0", &file("hiss.wav"),
    ]);
    file("hiss.wav")
});

fn duration(path: &str) -> f64 {
    sound::info(path).unwrap().duration
}

// Mean level in dB of part of a sound (from, length seconds), after a filter ("anull" = none).
fn level(path: &str, from: f64, length: f64, filter: &str) -> f64 {
    let output = Command::new(FFMPEG.as_str())
        .args(["-hide_banner", "-ss", &from.to_string(), "-t", &length.to_string(), "-i", path, "-af", &format!("{filter},volumedetect"), "-f", "null", "-"])
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&output.stderr);
    regex::Regex::new(r"mean_volume: (-?[\d.]+) dB").unwrap().captures(&log).map_or(-91.0, |found| found[1].parse().unwrap())
}

// The loudest moment in dB.
fn peak(path: &str) -> f64 {
    let output = Command::new(FFMPEG.as_str()).args(["-hide_banner", "-i", path, "-af", "volumedetect", "-f", "null", "-"]).output().unwrap();
    let log = String::from_utf8_lossy(&output.stderr);
    regex::Regex::new(r"max_volume: (-?[\d.]+) dB").unwrap().captures(&log).map(|found| found[1].parse().unwrap()).unwrap_or(f64::NAN)
}

#[test]
fn tone_creates_a_sound() {
    near(duration(&TONE), 2.0, 0.15);
}

#[test]
fn info() {
    setup();
    let result = ok_json(&["sound", "info", &file("sound.mp3")]);
    assert_eq!(result["codec"], "mp3");
    assert!(result["sampleRate"].as_f64().unwrap() > 0.0);
    assert!(result["channels"].as_f64().unwrap() >= 1.0);
    near(result["duration"].as_f64().unwrap(), 5.0, 0.1);
}

#[test]
fn info_works_on_a_videos_sound() {
    setup();
    near(duration(&file("in.mp4")), 3.0, 0.1);
}

#[test]
fn info_fails_when_there_is_no_sound() {
    setup();
    assert_eq!(cli(&["sound", "info", &file("silent.mp4")]).code, 1);
}

#[test]
fn trim() {
    setup();
    ok(&["sound", "trim", &file("sound.mp3"), &file("trim.mp3"), "--start", "1", "--end", "3"]);
    near(duration(&file("trim.mp3")), 2.0, 0.1);
}

#[test]
fn volume_makes_it_louder_and_quieter() {
    setup();
    ok(&["sound", "volume", &file("sound.mp3"), &file("loud.mp3"), "--factor", "2"]);
    let base = loudness(&file("sound.mp3"), 0.0);
    assert!(loudness(&file("loud.mp3"), 0.0) > base);
    assert!(loudness(&QUIET, 0.0) < base);
}

#[test]
fn fade_in_makes_the_start_quieter() {
    setup();
    assert!(loudness(&FADED, 0.5) < loudness(&file("sound.mp3"), 0.5) - 6.0);
    near(duration(&FADED), 5.0, 0.1);
}

#[test]
fn fade_needs_in_or_out() {
    setup();
    assert_eq!(cli(&["sound", "fade", &file("sound.mp3"), &file("x-fade.mp3")]).code, 1);
}

#[test]
fn speed_2x_halves_duration() {
    setup();
    ok(&["sound", "speed", &file("sound.mp3"), &file("fast.mp3"), "--factor", "2"]);
    near(duration(&file("fast.mp3")), 2.5, 0.1);
}

#[test]
fn pitch_keeps_duration() {
    setup();
    ok(&["sound", "pitch", &file("sound.mp3"), &file("high.mp3"), "--semitones", "5"]);
    ok(&["sound", "pitch", &file("sound.mp3"), &file("low.mp3"), "--semitones", "-12"]);
    near(duration(&file("high.mp3")), 5.0, 0.15);
    near(duration(&file("low.mp3")), 5.0, 0.15);
    assert_eq!(cli(&["sound", "pitch", &file("sound.mp3"), &file("x-pitch.mp3"), "--semitones", "20"]).code, 1);
}

#[test]
fn reverse() {
    ok(&["sound", "reverse", &FADED, &file("reverse.mp3")]);
    near(duration(&file("reverse.mp3")), 5.0, 0.1);
}

#[test]
fn normalize() {
    ok(&["sound", "normalize", &QUIET, &file("norm.wav")]);
    near(duration(&file("norm.wav")), 5.0, 0.1);
}

#[test]
fn loop_3_times() {
    ok(&["sound", "loop", &TONE, &file("loop.wav"), "--times", "3"]);
    near(duration(&file("loop.wav")), 6.0, 0.15);
}

#[test]
fn concat_different_formats() {
    setup();
    ok(&["sound", "concat", &TONE, &file("sound.mp3"), &file("concat.mp3")]);
    near(duration(&file("concat.mp3")), 7.0, 0.15);
}

#[test]
fn mix_lasts_as_long_as_the_longest_input() {
    setup();
    ok(&["sound", "mix", &TONE, &file("sound.mp3"), &file("mix.mp3")]);
    near(duration(&file("mix.mp3")), 5.0, 0.15);
}

#[test]
fn convert_to_wav() {
    setup();
    ok(&["sound", "convert", &file("sound.mp3"), &file("out.wav")]);
    assert_eq!(sound::info(&file("out.wav")).unwrap().codec, "pcm_s16le");
}

#[test]
fn sfx_makes_every_effect_type_at_an_even_level() {
    for kind in sound::SFX_TYPES {
        let path = file(&format!("sfx-{kind}.wav"));
        let result = ok_json(&["sound", "sfx", &path, "--type", kind]);
        near(duration(&path), result["duration"].as_f64().unwrap(), 0.05);
        // Every effect is leveled so its loudest moment is -3 dB.
        let loudest = peak(&path);
        assert!((loudest + 3.0).abs() < 0.6, "{kind} peaks at {loudest} dB");
    }
    ok(&["sound", "sfx", &file("long-riser.wav"), "--type", "riser", "--duration", "5"]);
    near(duration(&file("long-riser.wav")), 5.0, 0.05);
    assert_eq!(cli(&["sound", "sfx", &file("x-sfx.wav"), "--type", "kazoo"]).code, 1);
}

#[test]
fn duck_turns_the_music_down_while_the_voice_speaks() {
    let (music, voice) = &*DUCK_FILES;
    ok(&["sound", "duck", music, voice, &file("ducked.wav"), "--amount", "12"]);
    // Measure just the music (low tone) before and during the voice.
    let music_at = |from: f64| level(&file("ducked.wav"), from, 1.0, "lowpass=f=400");
    assert!(music_at(0.5) - music_at(2.7) > 6.0, "music before {} dB, under voice {} dB", music_at(0.5), music_at(2.7));
}

#[test]
fn duck_starts_dipping_before_the_voice_and_reports_when_people_speak() {
    let (music, voice) = &*DUCK_FILES;
    let result = ok_json(&["sound", "duck", music, voice, &file("ducked2.wav")]);
    let speech = result["speech"].as_array().unwrap();
    assert_eq!(speech.len(), 1);
    near(speech[0][0].as_f64().unwrap(), 2.0, 0.1);
    near(speech[0][1].as_f64().unwrap(), 4.0, 0.1);
    // Already quieter in the 0.15 s right before the voice starts.
    assert!(level(&file("ducked2.wav"), 0.5, 0.5, "anull") - level(&file("ducked2.wav"), 1.8, 0.15, "anull") > 4.0, "no look-ahead dip");
}

#[test]
fn a_mono_sound_decodes_and_joins_at_full_level_in_both_channels() {
    // Like a browser: mono in both channels as it is (FFmpeg's own -ac 2 is 3 dB quieter).
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-ac", "1", &file("mono.wav")]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("mono.wav"), "-af", "pan=stereo|c0=c0|c1=c0", &file("mono-copy.wav")]);
    let mono = sound::decode(&file("mono.wav"), 0.0, None).unwrap();
    assert_eq!(mono, sound::decode(&file("mono-copy.wav"), 0.0, None).unwrap());
    // concat joins it with a stereo sound at that level too.
    ok(&["sound", "concat", &file("mono.wav"), &file("mono-copy.wav"), &file("mono-joined.wav")]);
    near(level(&file("mono-joined.wav"), 0.2, 0.6, "anull"), level(&file("mono-joined.wav"), 1.2, 0.6, "anull"), 0.1);
    // write_wav keeps one channel mono (hound marks it front left), so it stays at full level and AAC takes it.
    sound::write_wav(&file("mono-written.wav"), &mono[..1], sound::RATE).unwrap();
    assert_eq!(sound::decode(&file("mono-written.wav"), 0.0, None).unwrap(), mono);
    ok(&["sound", "convert", &file("mono-written.wav"), &file("mono-written.m4a")]);
}

#[test]
fn write_wav_refuses_no_channels_and_a_0_hz_rate_before_making_a_file() {
    // hound would panic on both (a modulo and a division by zero).
    let run = |name: &str, channels: &[Vec<f32>], rate: u32| (sound::write_wav(&file(name), channels, rate).unwrap_err().to_string(), fs::exists(file(name)).unwrap());
    let (error, made) = run("no-channels.wav", &[], 48000);
    assert!(error.contains("1 to 16383 channels") && !made, "{error}");
    let (error, made) = run("no-rate.wav", &[vec![0.0; 10]], 0);
    assert!(error.contains("above 0 Hz") && !made, "{error}");
    assert!(sound::write_wav_16(&file("no-rate-16.wav"), &[vec![0.0; 10]], 0).is_err());
}

#[test]
fn file_urls_escape_a_hash_and_read_percent_23_back_as_one() {
    // The url crate: %23 is a '#' in the name, a real '#' starts the fragment (left out of the path).
    #[cfg(unix)]
    {
        assert_eq!(sound::file_url("/tmp/a#b c.mjs").unwrap(), "file:///tmp/a%23b%20c.mjs");
        assert_eq!(sound::url_file("file:///tmp/a%23b.mjs").unwrap(), std::path::Path::new("/tmp/a#b.mjs"));
        assert_eq!(sound::url_file("file:///tmp/a.mjs?v=1#top").unwrap(), std::path::Path::new("/tmp/a.mjs"));
    }
    #[cfg(windows)]
    {
        assert_eq!(sound::file_url(r"C:\a#b c.mjs").unwrap(), "file:///C:/a%23b%20c.mjs");
        assert_eq!(sound::file_url(r"\\?\C:\a.mjs").unwrap(), "file:///C:/a.mjs");
        assert_eq!(sound::url_file("file:///C:/a%23b.mjs").unwrap(), std::path::Path::new(r"C:\a#b.mjs"));
        // A UNC path keeps its server and share.
        assert_eq!(sound::file_url(r"\\server\share\a#b c.mjs").unwrap(), "file://server/share/a%23b%20c.mjs");
        assert_eq!(sound::url_file("file://server/share/a%23b.mjs").unwrap(), std::path::Path::new(r"\\server\share\a#b.mjs"));
    }
    assert!(sound::url_file("https://example.com/a.mjs").is_err());
}

#[test]
fn timeline_places_loops_and_pans_clips_from_json() {
    let _ = (&*DUCK_FILES, &*TONE);
    let clips = serde_json::json!([
        { "file": "duck-music.wav", "role": "music", "loop": true, "volume": 0.5 },
        { "file": "tone.wav", "at": 3, "pan": -1 },
    ]);
    fs::write(file("clips.json"), clips.to_string()).unwrap();
    let result = ok_json(&["sound", "timeline", &file("clips.json"), &file("timeline.wav"), "--length", "8"]);
    near(duration(&file("timeline.wav")), 8.0, 0.05);
    near(result["speech"][0][0].as_f64().unwrap(), 3.0, 0.1);
    // Looped music is still playing at 7 s; the tone panned left is louder on the left.
    assert!(level(&file("timeline.wav"), 6.5, 1.0, "anull") > -40.0, "loop stopped");
    let side = |pan: &str| level(&file("timeline.wav"), 3.2, 1.0, &format!("pan=mono|c0={pan},highpass=f=300"));
    assert!(side("c0") - side("c1") > 20.0, "pan did not move the tone left");
}

#[test]
fn a_looped_voice_keeps_the_ambience_down_each_time_it_speaks() {
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=1000:duration=0.5", &file("loop-voice.wav")]);
    let clips = serde_json::json!([{ "file": "duck-music.wav", "role": "ambience" }, { "file": "loop-voice.wav", "role": "voice", "loop": true }]);
    let _ = &*DUCK_FILES;
    fs::write(file("loop-clips.json"), clips.to_string()).unwrap();
    let result = ok_json(&["sound", "timeline", &file("loop-clips.json"), &file("loop-voice-mix.wav"), "--length", "4"]);
    assert_eq!(result["speech"].as_array().unwrap().len(), 1, "{result}");
    near(result["speech"][0][1].as_f64().unwrap(), 4.0, 0.1);
}

#[test]
fn fx_adds_a_room_echo_that_rings_out() {
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=600:duration=0.5", &file("blip.wav")]);
    ok(&["sound", "fx", &file("blip.wav"), &file("blip-hall.wav"), "--reverb", "hall", "--mix", "0.5"]);
    assert!(duration(&file("blip-hall.wav")) > 2.5, "no tail");
    assert!(level(&file("blip-hall.wav"), 0.7, 0.5, "anull") > -60.0, "no echo after the sound ends");
    assert_eq!(cli(&["sound", "fx", &file("blip.wav"), &file("x-fx.wav"), "--reverb", "bathroom"]).code, 1);
    assert_eq!(cli(&["sound", "fx", &file("blip.wav"), &file("x-fx.wav")]).code, 1);
}

#[test]
fn fx_telephone_voice_cuts_the_lows_video_keeps_its_picture() {
    setup();
    // A low hum and a mid tone: the telephone keeps the mid tone and loses the hum.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=120:duration=3", "-f", "lavfi", "-i", "sine=frequency=1500:duration=3",
        "-filter_complex", "[0][1]amix=inputs=2", &file("two-tones.wav"),
    ]);
    ok(&["sound", "fx", &file("two-tones.wav"), &file("phone.wav"), "--voice", "telephone"]);
    let low_share = |path: &str| level(path, 0.0, 3.0, "lowpass=f=250") - level(path, 0.0, 3.0, "highpass=f=800");
    assert!(low_share(&file("two-tones.wav")) - low_share(&file("phone.wav")) > 15.0, "lows not cut");
    ok(&["sound", "fx", &file("in.mp4"), &file("fx.mp4"), "--reverb", "room", "--width", "0"]);
    let mut streams: Vec<String> = probe(&file("fx.mp4")).unwrap().streams.into_iter().map(|s| s.codec_type).collect();
    streams.sort();
    assert_eq!(streams, ["audio", "video"]);
    near(duration(&file("fx.mp4")), 3.0, 0.15);
}

#[test]
fn design_renders_an_agent_written_web_audio_script() {
    let laser = [
        "export default ({ ctx, duration, noise }) => {",
        "  const o = ctx.createOscillator();",
        "  o.frequency.setValueAtTime(1200, 0);",
        "  o.frequency.exponentialRampToValueAtTime(100, duration);",
        "  const hiss = ctx.createBufferSource();",
        "  hiss.buffer = noise(duration, 'pink');",
        "  o.connect(ctx.destination); hiss.connect(ctx.destination);",
        "  o.start(0); hiss.start(0);",
        "};",
    ];
    fs::write(file("laser.js"), laser.join("\n")).unwrap();
    ok(&["sound", "design", &file("laser.js"), &file("laser.wav"), "--duration", "1.5"]);
    near(duration(&file("laser.wav")), 1.5, 0.05);
    assert!(level(&file("laser.wav"), 0.0, 60.0, "anull") > -30.0);
    fs::write(file("silent.js"), "export default () => {};").unwrap();
    assert!(cli(&["sound", "design", &file("silent.js"), &file("x-design.wav")]).stderr.contains("silence"));
}

#[test]
fn design_scripts_get_the_rest_of_web_audio_and_clear_errors() {
    // An LFO into a parameter, a feedback echo, a wave shaper, a filled buffer, a channel merger,
    // a periodic wave and an async default export.
    let script = r#"
export default async ({ ctx, duration }) => {
  const lfo = new OscillatorNode(ctx, { frequency: 5, type: "triangle" });
  const depth = ctx.createGain(); depth.gain.value = 30;
  const o = ctx.createOscillator(); o.type = "sawtooth"; o.frequency.value = 220;
  lfo.connect(depth).connect(o.frequency);
  const f = new BiquadFilterNode(ctx, { type: "lowpass", frequency: 900, Q: 4 });
  const echo = ctx.createDelay(1); echo.delayTime.value = 0.2;
  const feedback = ctx.createGain(); feedback.gain.value = 0.4;
  const shaper = ctx.createWaveShaper(); shaper.curve = new Float32Array([-1, 0, 1]);
  const buffer = ctx.createBuffer(1, 4800, ctx.sampleRate);
  const source = ctx.createBufferSource(); source.buffer = buffer;
  const data = buffer.getChannelData(0); for (let i = 0; i < data.length; i++) data[i] = Math.sin(i / 10);
  const merger = ctx.createChannelMerger(2);
  o.connect(f).connect(shaper).connect(ctx.destination);
  f.connect(echo).connect(feedback).connect(echo); feedback.connect(ctx.destination);
  source.connect(merger, 0, 1); merger.connect(ctx.destination);
  const wave = ctx.createPeriodicWave(new Float32Array([0, 1, 0.5]), new Float32Array([0, 0, 0]));
  const organ = ctx.createOscillator(); organ.setPeriodicWave(wave); organ.connect(ctx.destination);
  if (o.type !== "sawtooth" || f.type !== "lowpass" || f.Q.value !== 4 || merger.numberOfInputs !== 2) throw new Error("settings not kept");
  await Promise.resolve();
  o.start(0); lfo.start(0); source.start(0.1); organ.start(0.5); organ.stop(1);
};"#;
    fs::write(file("synth.js"), script).unwrap();
    let result = ok_json(&["sound", "design", &file("synth.js"), &file("synth.wav"), "--duration", "2"]);
    assert_eq!(result["duration"], 2);
    near(duration(&file("synth.wav")), 2.0, 0.05);
    // A mistake names itself and where it is in the script; Web Audio's own rules are errors too.
    fs::write(file("typo.js"), "export default ({ ctx }) => {\n  ctx.createOscilator();\n};").unwrap();
    let typo = cli(&["sound", "design", &file("typo.js"), &file("x-typo.wav")]);
    assert!(typo.stderr.contains("not a function") && typo.stderr.contains("typo.js:2"), "{}", typo.stderr);
    fs::write(file("twice.js"), "export default ({ ctx }) => { const o = ctx.createOscillator(); o.start(); o.start(); };").unwrap();
    assert!(cli(&["sound", "design", &file("twice.js"), &file("x-twice.wav")]).stderr.contains("twice"));
    // A script can import its own helper file, next to it.
    fs::write(file("drums.js"), "export const kick = (ctx) => { const o = ctx.createOscillator(); o.frequency.value = 60; o.connect(ctx.destination); o.start(0); };").unwrap();
    fs::write(file("beat.js"), "import { kick } from './drums.js';\nexport default ({ ctx }) => kick(ctx);").unwrap();
    ok(&["sound", "design", &file("beat.js"), &file("beat.wav"), "--duration", "0.5"]);
    fs::write(file("no-default.js"), "export const x = 1;").unwrap();
    assert!(cli(&["sound", "design", &file("no-default.js"), &file("x-nodefault.wav")]).stderr.contains("must export a function"));
}

// Render a design script written to the test folder; returns what joEdit printed.
fn design(name: &str, script: &str, seconds: &str) -> Run {
    fs::write(file(&format!("{name}.js")), script).unwrap();
    cli(&["sound", "design", &file(&format!("{name}.js")), &file(&format!("{name}.wav")), "--duration", seconds])
}

// Mean level of the left (c0) or right (c1) channel of a design's sound.
fn side(name: &str, channel: &str) -> f64 {
    level(&file(&format!("{name}.wav")), 0.0, 60.0, &format!("pan=mono|c0={channel}"))
}

#[test]
fn design_disconnect_removes_only_the_named_output_or_connection() {
    // Stereo noise split into left and right and merged back. Unplugging output 0 keeps the right side.
    let split = |unplug: &str| {
        format!(
            "export default ({{ ctx, noise }}) => {{
  const source = ctx.createBufferSource(); source.buffer = noise(1);
  const splitter = ctx.createChannelSplitter(2); const merger = ctx.createChannelMerger(2);
  source.connect(splitter); splitter.connect(merger, 0, 0); splitter.connect(merger, 1, 1); merger.connect(ctx.destination);
  {unplug}
  source.start(0);
}};"
        )
    };
    assert_eq!(design("unplug-output", &split("splitter.disconnect(0);"), "1").code, 0);
    assert!(side("unplug-output", "c0") < -80.0 && side("unplug-output", "c1") > -40.0, "left {} right {}", side("unplug-output", "c0"), side("unplug-output", "c1"));
    // disconnect(node, output, input): only right → right goes; left stays.
    assert_eq!(design("unplug-one", &split("splitter.disconnect(merger, 1, 1);"), "1").code, 0);
    assert!(side("unplug-one", "c0") > -40.0 && side("unplug-one", "c1") < -80.0, "left {} right {}", side("unplug-one", "c0"), side("unplug-one", "c1"));
    // Unplugging something that is not connected is an error, as in Node.
    assert_eq!(design("unplug-none", &split("splitter.disconnect(ctx.destination);"), "1").code, 1);
}

#[test]
fn design_buffers_are_live_and_a_source_takes_one_buffer() {
    // Silenced after it was given to the source and started: the render hears silence.
    let silenced = "export default ({ ctx, noise }) => {
  const b = noise(1); const source = ctx.createBufferSource(); source.buffer = b; source.connect(ctx.destination); source.start(0);
  b.getChannelData(0).fill(0); b.getChannelData(1).fill(0);
};";
    assert!(design("silenced", silenced, "1").stderr.contains("made silence"));
    // Filled after it was given and started: the render hears it.
    let filled = "export default ({ ctx }) => {
  const b = ctx.createBuffer(2, ctx.sampleRate, ctx.sampleRate); const source = ctx.createBufferSource(); source.buffer = b;
  source.connect(ctx.destination); source.start(0);
  for (let c = 0; c < 2; c++) { const d = b.getChannelData(c); for (let i = 0; i < d.length; i++) d[i] = Math.sin(i / 20); }
};";
    assert_eq!(design("filled", filled, "1").code, 0);
    assert!(level(&file("filled.wav"), 0.0, 1.0, "anull") > -20.0);
    // A second buffer for the same source is refused.
    let twice = "export default ({ ctx, noise }) => { const s = ctx.createBufferSource(); s.buffer = noise(1); s.buffer = null; s.buffer = noise(1); };";
    let run = design("buffer-twice", twice, "1");
    assert!(run.stderr.contains("InvalidStateError - cannot assign buffer twice"), "{}", run.stderr);
}

#[test]
fn design_has_3d_panning_a_listener_and_analysers() {
    let script = "export default ({ ctx, noise }) => {
  const source = ctx.createBufferSource(); source.buffer = noise(1);
  const panner = ctx.createPanner(); panner.panningModel = 'equalpower'; panner.distanceModel = 'linear'; panner.maxDistance = 100;
  panner.positionX.value = -5; panner.setPosition(-5, 0, -1);
  ctx.listener.setPosition(0, 0, 0); ctx.listener.forwardZ.value = -1;
  const hrtf = new PannerNode(ctx, { panningModel: 'HRTF', positionX: 3 });
  const analyser = ctx.createAnalyser(); analyser.fftSize = 512;
  if (analyser.frequencyBinCount !== 256 || panner.maxDistance !== 100 || hrtf.panningModel !== 'HRTF') throw new Error('settings not kept');
  const bins = new Float32Array(analyser.frequencyBinCount); analyser.getFloatFrequencyData(bins);
  const wave = new Uint8Array(analyser.fftSize); analyser.getByteTimeDomainData(wave);
  if (wave[0] !== 128) throw new Error('an analyser sees silence before rendering, got ' + wave[0]);
  source.connect(panner).connect(analyser).connect(ctx.destination);
  source.start(0);
  if (typeof ctx.createScriptProcessor !== 'function') throw new Error('missing');
};";
    let run = design("panned", script, "1");
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert!(side("panned", "c0") - side("panned", "c1") > 10.0, "left {} right {}", side("panned", "c0"), side("panned", "c1"));
    let processor = design("processor", "export default ({ ctx }) => { ctx.createScriptProcessor(256, 1, 1); };", "1");
    assert!(processor.stderr.contains("createScriptProcessor is not available"), "{}", processor.stderr);
}

#[test]
fn design_loads_samples_with_node_fs_path_url_and_decode_audio_data() {
    // A 0.5 s mono sample at 44.1 kHz next to the script, played from 0.25 s.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=0.5:sample_rate=44100", "-ac", "1", &file("kick.wav")]);
    let script = "import { readFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'url';
export default async ({ ctx }) => {
  const file = path.join(import.meta.dirname, 'kick.wav');
  if (!existsSync(file)) throw new Error('no ' + file);
  if (fileURLToPath(new URL('./kick.wav', import.meta.url)) !== file) throw new Error('URL gave ' + fileURLToPath(new URL('./kick.wav', import.meta.url)));
  if (path.basename(file, '.wav') !== 'kick' || path.extname(file) !== '.wav' || path.dirname(file) !== import.meta.dirname) throw new Error('path');
  const data = readFileSync(file);
  const sample = await ctx.decodeAudioData(data.buffer);
  if (sample.numberOfChannels !== 1 || sample.sampleRate !== ctx.sampleRate || Math.abs(sample.duration - 0.5) > 0.01) {
    throw new Error(`decoded ${sample.numberOfChannels} channels at ${sample.sampleRate}, ${sample.duration} s`);
  }
  let failed = false;
  await ctx.decodeAudioData(new Uint8Array([1, 2, 3]).buffer).catch(() => { failed = true; });
  if (!failed) throw new Error('garbage decoded');
  const source = ctx.createBufferSource(); source.buffer = sample; source.connect(ctx.destination); source.start(0.25);
};";
    let run = design("sampler", script, "1");
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert!(level(&file("sampler.wav"), 0.0, 0.2, "anull") < -80.0, "sound before the sample starts");
    assert!(level(&file("sampler.wav"), 0.3, 0.4, "anull") > -20.0, "the sample did not play");
    // A missing file is Node's error.
    let missing = design("missing", "import fs from 'fs';\nexport default () => { fs.readFileSync('no-such.wav'); };", "1");
    assert!(missing.stderr.contains("ENOENT: no such file or directory, open 'no-such.wav'"), "{}", missing.stderr);
}

#[test]
fn denoise_removes_hiss_and_keeps_the_tone() {
    ok(&["sound", "denoise", &HISS, &file("no-hiss.wav")]);
    let band = |path: &str, filter: &str| level(path, 0.0, 60.0, filter);
    assert!(band(&HISS, "highpass=f=2000") - band(&file("no-hiss.wav"), "highpass=f=2000") > 6.0, "hiss not reduced");
    assert!((band(&HISS, "bandpass=f=440:w=50") - band(&file("no-hiss.wav"), "bandpass=f=440:w=50")).abs() < 2.0, "tone changed");
}

#[test]
fn eq_boosts_bass_and_cuts_treble() {
    ok(&["sound", "eq", &HISS, &file("eq.wav"), "--bass", "8", "--treble", "-8"]);
    assert_ne!(loudness(&file("eq.wav"), 0.0), loudness(&HISS, 0.0));
    assert_eq!(cli(&["sound", "eq", &HISS, &file("x-eq.wav")]).code, 1);
}

#[test]
fn match_moves_the_tonal_balance_toward_a_reference() {
    // A dull sound (low hum) matched to a bright one (high tone with noise) gets more treble.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=f=110:d=4", "-f", "lavfi", "-i", "anoisesrc=d=4:a=0.05", "-filter_complex", "amix=inputs=2", &file("dull.wav")]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=f=3000:d=4", "-f", "lavfi", "-i", "anoisesrc=d=4:a=0.3", "-filter_complex", "amix=inputs=2", &file("bright.wav")]);
    let result = ok_json(&["sound", "match", &file("dull.wav"), &file("matched.wav"), "--reference", &file("bright.wav")]);
    let gap = |levels: &serde_json::Value| (levels["4 kHz"].as_f64().unwrap() - result["reference"]["4 kHz"].as_f64().unwrap()).abs();
    assert!(gap(&result["after"]) < gap(&result["before"]), "{result}");
    near(duration(&file("matched.wav")), 4.0, 0.15);
}

#[test]
fn errors_missing_file_and_help() {
    setup();
    assert_eq!(cli(&["sound", "volume", &file("nope.mp3"), &file("x-volume.mp3"), "--factor", "2"]).code, 1);
    assert_eq!(cli(&["sound", "mix", &file("sound.mp3"), &file("x-mix.mp3")]).code, 1);
    assert_eq!(cli(&["sound", "help"]).code, 0);
}

// ---------- v3 audit fixes ----------

// Quiet tone (-30 dBFS) with one loud low bang near 0 dBFS: the bang sets the measured loudness.
static PEAKY: LazyLock<String> = LazyLock::new(|| {
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi",
        "-i", "aevalsrc='0.06*sin(2*PI*700*t)*(0.6+0.4*sin(2*PI*3*t))+0.95*sin(2*PI*60*t)*between(t,4,4.15)':s=48000:d=10",
        &file("peaky.wav"),
    ]);
    file("peaky.wav")
});

// Integrated loudness and true peak, measured by joEdit.
fn lufs_and_peak(path: &str) -> (f64, f64) {
    let result = ok_json(&["listen", "loudness", path]);
    (result["lufs"].as_f64().unwrap(), result["peak"].as_f64().unwrap())
}

#[test]
fn normalize_reaches_the_target_even_with_a_loud_bang_and_reports_what_it_made() {
    let result = ok_json(&["sound", "normalize", &PEAKY, &file("peaky-norm.wav")]);
    let (lufs, peak) = lufs_and_peak(&file("peaky-norm.wav"));
    assert!((lufs + 14.0).abs() <= 1.0, "made {lufs} LUFS: {result}");
    assert!(peak <= -1.5, "peak {peak}");
    assert_eq!(result["reached"], true, "{result}");
    assert!((result["after"].as_f64().unwrap() - lufs).abs() < 0.2, "{result}");
    assert!(result["before"].as_f64().unwrap() < -16.0, "{result}");
}

#[test]
fn normalize_takes_a_target_and_keeps_peaks_under_it_after_aac() {
    ok(&["sound", "normalize", &PEAKY, &file("peaky-16.m4a"), "--lufs", "-16", "--peak", "-1"]);
    let (lufs, peak) = lufs_and_peak(&file("peaky-16.m4a"));
    assert!((lufs + 16.0).abs() <= 1.0, "{lufs}");
    assert!(peak <= -1.0, "peak after AAC {peak}");
    assert_eq!(cli(&["sound", "normalize", &PEAKY, &file("x.wav"), "--lufs", "-60"]).code, 1);
}

#[test]
fn volume_never_clips_and_says_the_peak() {
    let result = ok_json(&["sound", "volume", &PEAKY, &file("peaky-loud.wav"), "--factor", "10"]);
    let made = peak(&file("peaky-loud.wav"));
    assert!(made <= -0.2, "clipped: peak {made}");
    assert!((result["peak"].as_f64().unwrap() - made).abs() < 0.2, "{result}");
    // Not between the samples either, nor after AAC.
    ok(&["sound", "volume", &PEAKY, &file("peaky-loud.m4a"), "--factor", "10"]);
    for output in ["peaky-loud.wav", "peaky-loud.m4a"] {
        assert!(lufs_and_peak(&file(output)).1 <= -0.2, "{output}: {:?}", lufs_and_peak(&file(output)));
    }
}

#[test]
fn sound_edits_on_a_video_copy_the_picture_and_webm_works() {
    setup();
    let picture_md5 = |path: &str| {
        let output = Command::new(FFMPEG.as_str()).args(["-loglevel", "error", "-i", path, "-map", "0:v", "-c", "copy", "-f", "md5", "-"]).output().unwrap();
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    for (command, extra) in [("volume", vec!["--factor", "0.5"]), ("normalize", vec![]), ("fade", vec!["--in", "1"]), ("eq", vec!["--bass", "3"])] {
        let output = file(&format!("video-{command}.mp4"));
        let input = file("in.mp4");
        let mut args = vec!["sound", command, input.as_str(), output.as_str()];
        args.extend(extra);
        ok(&args);
        assert_eq!(picture_md5(&output), picture_md5(&file("in.mp4")), "{command} re-encoded the picture");
    }
    // .webm needs VP9 and Opus: they are made, not copied into a container that cannot hold H.264/AAC.
    ok(&["sound", "denoise", &file("in.mp4"), &file("video-denoise.webm")]);
    let streams = probe(&file("video-denoise.webm")).unwrap().streams;
    let codecs: Vec<&str> = streams.iter().map(|s| s.codec_name.as_str()).collect();
    assert_eq!(codecs, ["vp9", "opus"]);
}

#[test]
fn denoise_follows_the_amount_and_removes_hum() {
    // A tone with pauses, white hiss and 60 Hz hum all the way through.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='0.3*sin(2*PI*600*t)*lt(mod(t,2),1)':s=48000:d=6",
        "-f", "lavfi", "-i", "anoisesrc=d=6:c=white:a=0.01:r=48000", "-f", "lavfi", "-i", "sine=f=60:d=6:sample_rate=48000",
        "-filter_complex", "[2]volume=0.2[h];[0][1][h]amix=inputs=3:normalize=0", &file("noisy-voice.wav"),
    ]);
    let pause_hiss = |path: &str| level(path, 1.2, 0.6, "highpass=f=2000");
    let hum = |path: &str| level(path, 0.0, 6.0, "bandpass=f=60:width_type=q:w=8");
    let gentle = ok_json(&["sound", "denoise", &file("noisy-voice.wav"), &file("denoised-5.wav"), "--amount", "5"]);
    ok(&["sound", "denoise", &file("noisy-voice.wav"), &file("denoised-30.wav"), "--amount", "30"]);
    let (before, light, strong) = (pause_hiss(&file("noisy-voice.wav")), pause_hiss(&file("denoised-5.wav")), pause_hiss(&file("denoised-30.wav")));
    assert!(before - strong > 15.0 && light - strong > 8.0, "hiss {before} -> {light} (5) / {strong} (30)");
    assert_eq!(gentle["hum"], 60, "{gentle}");
    assert!(hum(&file("noisy-voice.wav")) - hum(&file("denoised-30.wav")) > 8.0, "hum not removed");
    // The tone keeps its level.
    assert!((level(&file("noisy-voice.wav"), 0.2, 0.6, "bandpass=f=600") - level(&file("denoised-30.wav"), 0.2, 0.6, "bandpass=f=600")).abs() < 2.0);
    assert_eq!(cli(&["sound", "denoise", &file("noisy-voice.wav"), &file("x.wav"), "--amount", "99"]).code, 1);
}

#[test]
fn duck_hears_a_quiet_voice_too() {
    let (music, _) = &*DUCK_FILES;
    // The voice at about -50 dBFS (a lavalier with low gain): still heard as speech, so the music still dips.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=1000:duration=2", "-af", "volume=-30dB,adelay=2000|2000,apad=whole_dur=6", &file("quiet-voice.wav")]);
    let result = ok_json(&["sound", "duck", music, &file("quiet-voice.wav"), &file("ducked-quiet.wav")]);
    let speech = result["speech"].as_array().unwrap();
    assert_eq!(speech.len(), 1, "{result}");
    near(speech[0][0].as_f64().unwrap(), 2.0, 0.1);
    let music_at = |from: f64| level(&file("ducked-quiet.wav"), from, 1.0, "lowpass=f=400");
    assert!(music_at(0.5) - music_at(2.5) > 8.0, "the music did not dip");
}

#[test]
fn timeline_checks_its_clips_and_starts_a_negative_at_inside_the_file() {
    let (music, _) = &*DUCK_FILES;
    let write = |name: &str, clips: serde_json::Value| {
        fs::write(file(name), clips.to_string()).unwrap();
        file(name)
    };
    // "at": -2 plays the music from 2 s into the file, from the start of the mix (it used to crash).
    let early = write("early.json", serde_json::json!([{ "file": music, "role": "music", "at": -2 }]));
    ok(&["sound", "timeline", &early, &file("early.wav")]);
    near(duration(&file("early.wav")), 4.0, 0.05);
    for (n, (clips, says)) in [
        (serde_json::json!([{ "file": music, "duck": true }]), "unknown field"),
        (serde_json::json!([{ "file": music, "role": "Music" }]), "lowercase"),
        (serde_json::json!([{ "file": music, "from": 3, "to": 1 }]), "must be after"),
        (serde_json::json!([{ "file": music, "pan": 5 }]), "pan"),
        (serde_json::json!([{ "file": music, "volume": -1 }]), "volume"),
    ]
    .into_iter()
    .enumerate()
    {
        let run = cli(&["sound", "timeline", &write(&format!("bad{n}.json"), clips), &file("x.wav")]);
        assert_eq!(run.code, 1);
        assert!(run.stderr.contains(says), "{}", run.stderr);
    }
}

#[test]
fn trim_and_tone_refuse_impossible_requests() {
    let short = cli(&["sound", "trim", &TONE, &file("x.wav"), "--start", "5", "--end", "6"]);
    assert!(short.code == 1 && short.stderr.contains("after the end"), "{}", short.stderr);
    assert_eq!(cli(&["sound", "trim", &TONE, &file("x.wav"), "--start", "-1", "--end", "1"]).code, 1);
    ok(&["sound", "trim", &TONE, &file("tone-part.wav"), "--start", "0.5", "--end", "1.5"]);
    near(duration(&file("tone-part.wav")), 1.0, 0.02);
    assert_eq!(cli(&["sound", "tone", &file("x.wav"), "--frequency", "30000"]).code, 1);
}

#[test]
fn design_stops_a_script_that_never_ends() {
    fs::write(file("forever.js"), "export default ({ ctx }) => { while (true) {} };\n").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_joedit"))
        .args(["sound", "design", &file("forever.js"), &file("x.wav")])
        .env("JOEDIT_HOME", lib())
        .env("JOEDIT_DESIGN_SECONDS", "2")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("endless loop"), "{}", String::from_utf8_lossy(&output.stderr));
}

// ---------- Effects from words (the sfx and stable-audio models) ----------

#[test]
fn generate_checks_its_flags_and_names_the_install() {
    let home = fake_home("generate-home");
    let run = |args: &[&str]| cli_in(&home, &home, &[&["sound", "generate", "hit.wav"], args].concat(), &[]);
    for (args, words) in [
        (&["--duration", "3"][..], "--prompt"),
        (&["--prompt", "a door slams", "--duration", "0"][..], "--duration"),
        (&["--prompt", "a door slams", "--model", "nonsense"][..], "nonsense"),
        (&["--prompt", "a door slams"][..], "joedit "), // what to install, or that there is no engine for this system
    ] {
        let result = run(args);
        assert_eq!(result.code, 1, "{args:?}");
        assert!(result.stderr.contains(words), "{args:?}: {}", result.stderr);
    }
    assert!(!home.join("hit.wav").exists());
    let can = sound::can_generate();
    assert!(can["install"].as_str().unwrap().starts_with("joedit install "), "{can}");
}

#[test]
fn a_model_with_conditions_asks_for_its_licence_first() {
    let home = fake_home("licence-home");
    let result = cli_in(&home, &home, &["install", "stable-audio"], &[]);
    assert_eq!(result.code, 1);
    assert!(result.stderr.contains("--accept-licence") && result.stderr.contains("Stability"), "{}", result.stderr);
    assert!(!home.join(".models").join("licences.json").exists());
}

#[test]
fn a_loop_of_any_length_is_heard_where_it_plays() {
    // 2.01 s is no whole number of the 50 ms steps speech is measured in: the 21st time it speaks is at 40.2 s.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=1000:duration=0.5", "-af", "apad=whole_dur=2.01", &file("odd-loop.wav")]);
    let clips = serde_json::json!([{ "file": "duck-music.wav", "role": "ambience", "loop": true }, { "file": "odd-loop.wav", "role": "voice", "loop": true }]);
    let _ = &*DUCK_FILES;
    fs::write(file("odd-loop.json"), clips.to_string()).unwrap();
    let result = ok_json(&["sound", "timeline", &file("odd-loop.json"), &file("odd-loop-mix.wav"), "--length", "42"]);
    let speech = result["speech"].as_array().unwrap();
    assert_eq!(speech.len(), 21, "{result}");
    near(speech[20][0].as_f64().unwrap(), 40.2, 0.06);
}

#[test]
#[cfg(unix)]
fn a_model_whose_licence_nobody_accepted_is_never_used() {
    // Its files are here (copied, or left by an older install), but no record says that somebody accepted.
    let home = fake_home("licence-files-home");
    fake_audio_engine(&home, "stable-audio", &file("tone.wav"), 2, 2);
    let generate = || cli_in(&home, &home, &["sound", "generate", "rain.wav", "--prompt", "rain"], &[]);
    for record in [None, Some("{\"stable-audio\": false}")] {
        if let Some(record) = record {
            fs::write(home.join(".models").join("licences.json"), record).unwrap();
        }
        let made = generate();
        assert!(made.code == 1 && made.stderr.contains("install sfx"), "{record:?}: {}{}", made.stdout, made.stderr);
    }
}

#[test]
fn generate_makes_an_effect_from_words() {
    // The sfx model takes half a minute, so only the quick one runs in tests.
    if !has_model("stable-audio") {
        return skip("stable-audio model not installed");
    }
    let result = ok_json(&["sound", "generate", &file("door.wav"), "--prompt", "a heavy wooden door slams shut", "--duration", "2", "--seed", "7", "--model", "stable-audio"]);
    near(duration(&file("door.wav")), 2.0, 0.1);
    assert_eq!(result["seed"], 7);
    assert!(result["hit"].as_f64().unwrap() < 2.0);
}

#[test]
fn a_licence_with_conditions_is_asked_once_and_remembered() {
    // With a stand-in: a test never accepts a real licence.
    let record = DIR.join("licence-record").join("licences.json");
    let ask = |accepted: bool| check_licence("stand-in", "Only for tests.", accepted, &record);
    let error = ask(false).unwrap_err().to_string();
    assert!(error.contains("Only for tests.") && error.contains("install stand-in --accept-licence"), "{error}");
    assert!(!record.exists());
    ask(true).unwrap();
    ask(false).unwrap();
    assert!(check_licence("another", "Other terms.", false, &record).is_err(), "one acceptance is not for every model");
}

#[test]
fn every_model_that_is_not_freely_licensed_has_its_conditions_written() {
    for (name, model) in AI_MODELS.iter() {
        let free = ["MIT", "Apache-2.0", "BSD", "CC0", "CC-BY-4.0"].iter().any(|licence| model.license.starts_with(licence));
        let asks = LICENCE_CONDITIONS.iter().any(|(n, _)| n == name);
        assert!(free != asks, "{name} ({}): free {free}, asks {asks}", model.license);
    }
    assert!(LICENCE_CONDITIONS.iter().all(|(name, _)| AI_MODELS.contains_key(name)));
}

#[test]
#[cfg(unix)]
fn a_short_effect_is_cut_at_its_hit_and_levelled_after_the_cut() {
    // The stand-in model makes a second of sound with a quiet hit at 0.5 s. Asked for 0.2 s, that hit is the sound.
    let home = fake_home("short-effect-home");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='0.05*sin(2*PI*800*t)*gte(t,0.5)*exp(-12*(t-0.5))':s=48000:d=1", &file("late-hit.wav")]);
    fake_audio_engine(&home, "sfx", &file("late-hit.wav"), 2, 2);
    let run = |name: &str, duration: &str| {
        let made = cli_in(&home, &home, &["sound", "generate", name, "--prompt", "a tap", "--duration", duration, "--model", "sfx"], &[]);
        assert_eq!(made.code, 0, "{}", made.stderr);
        let made: serde_json::Value = serde_json::from_str(made.stdout.trim()).unwrap();
        (made["hit"].as_f64().unwrap(), home.join(name).to_string_lossy().into_owned())
    };
    let (hit, short) = run("short.wav", "0.2");
    near(duration(&short), 0.2, 0.01);
    near(sound::peak_db(&short).unwrap(), -3.0, 0.3);
    near(hit, 0.02, 0.011);
    // A sound as long as the model made it is not cut: its hit stays where it was.
    let (hit, whole) = run("whole.wav", "1");
    near(hit, 0.5, 0.02);
    near(sound::peak_db(&whole).unwrap(), -3.0, 0.3);
    // Nothing was cut off its beginning, so it does not fade in.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=800:sample_rate=48000:duration=1", &file("late-hit.wav")]);
    let (_, steady) = run("steady.wav", "1");
    near(level(&steady, 0.0, 0.05, "anull"), level(&steady, 0.4, 0.05, "anull"), 1.0);
}

#[test]
#[cfg(unix)]
fn stopping_joedit_stops_the_engine_it_started() {
    let home = fake_home("stop-engine-home");
    fake_audio_engine(&home, "sfx", &file("tone.wav"), 2, 2);
    // It takes a moment to stop, as the real one does.
    let engine = format!("#!/bin/sh\ntrap 'sleep 0.05; exit 1' TERM\necho $$ >> '{}'\nwhile :; do sleep 0.1; done\n", home.join("engine.pid").display());
    fs::write(home.join("libs").join("audio").join("audiocpp_cli"), engine).unwrap();
    let mut joedit = std::process::Command::new(env!("CARGO_BIN_EXE_joedit")).args(["sound", "generate", "x.wav", "--prompt", "a tap"]).env("JOEDIT_HOME", &home).current_dir(&home).spawn().unwrap();
    let engine = || fs::read_to_string(home.join("engine.pid")).unwrap_or_default().trim().to_string();
    assert!(wait_until(10.0, || !engine().is_empty()), "the engine never started");
    // Answers whether there was such a program to send the signal to.
    let signal = |name: &str, pid: &str| std::process::Command::new("kill").args([name, pid]).stderr(std::process::Stdio::null()).status().unwrap().success();
    assert!(signal("-TERM", &joedit.id().to_string()));
    joedit.wait().unwrap();
    // An engine that was stopped is not one that failed: it is not started again on the processor.
    assert_eq!(engine().lines().count(), 1, "the engine was started again");
    assert!(wait_until(3.0, || !signal("-0", &engine())), "the engine runs on without joEdit");
}

// ---------- A voice stays clear ----------

// How loud one tone is in a sound between two times, in dB (0: a full-scale tone).
fn tone_level(path: &str, hz: f64, from: f64, to: f64) -> f64 {
    let sound = sound::decode(path, from, Some(to)).unwrap();
    let step = 2.0 * std::f64::consts::PI * hz / f64::from(sound::RATE);
    let part = |wave: fn(f64) -> f64| sound[0].iter().enumerate().map(|(n, v)| f64::from(*v) * wave(step * n as f64)).sum::<f64>() * 2.0 / sound[0].len() as f64;
    20.0 * part(f64::sin).hypot(part(f64::cos)).max(1e-9).log10()
}

#[test]
fn music_and_ambience_go_down_as_far_as_a_voice_needs() {
    // The voice is a 1000 Hz tone in bursts like syllables (0.15 s of every 0.25), from 1.5 to 4.5 s of the mix.
    let folder = DIR.join("clear-voice");
    fs::create_dir_all(&folder).unwrap();
    let at = |name: &str| folder.join(name).to_string_lossy().into_owned();
    let tone = |name: &str, sound: &str| run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("aevalsrc='{sound}':s=48000:d=7"), &at(name)]);
    tone("voice.wav", "0.2*sin(2*PI*1000*t)*lt(mod(t,0.25),0.15)*lt(t,3)");
    tone("quiet-voice.wav", "0.02*sin(2*PI*1000*t)*lt(mod(t,0.25),0.15)*lt(t,3)");
    tone("music.wav", "0.4*sin(2*PI*500*t)");
    tone("sea.wav", "0.4*sin(2*PI*700*t)");
    tone("far-sea.wav", "0.01*sin(2*PI*700*t)");
    let mix = |name: &str, voice: &str, music: &str, ambience: &str, duck: Option<f64>| {
        let clip = |file: &str, role: &str| sound::Clip { file: at(file), role: Some(role.into()), ..Default::default() };
        let mut clips = vec![sound::Clip { at: Some(1.5), ..clip(voice, "voice") }];
        clips.extend((!music.is_empty()).then(|| clip(music, "music")));
        clips.extend((!ambience.is_empty()).then(|| clip(ambience, "ambience")));
        sound::mix_clips(&clips, &at(name), &sound::MixOptions { length: Some(6.5), duck }).unwrap();
        at(name)
    };
    // A syllable (2.53 to 2.63 s) over a bed, and how far that bed went down from where it starts (0.2 to 1 s), in dB.
    let over = |mixed: &str, bed: f64| tone_level(mixed, 1000.0, 2.53, 2.63) - tone_level(mixed, bed, 2.0, 4.0);
    let dip = |mixed: &str, bed: f64| tone_level(mixed, bed, 0.2, 1.0) - tone_level(mixed, bed, 2.0, 4.0);
    for voice in ["voice.wav", "quiet-voice.wav"] {
        let mixed = mix("all.wav", voice, "music.wav", "sea.wav", None);
        assert!(over(&mixed, 500.0) > 17.0 && over(&mixed, 700.0) > 17.0, "{voice}: music {} dB and sea {} dB under it", over(&mixed, 500.0), over(&mixed, 700.0));
        assert!(over(&mixed, 500.0) < 26.0, "{voice}: the music went down more than it needs");
    }
    // Ambience that is far under the voice already stays as it is; music always goes down a little.
    let mixed = mix("far.wav", "voice.wav", "", "far-sea.wav", None);
    near(dip(&mixed, 700.0), 0.0, 0.3);
    // An amount that was asked for is exact.
    let mixed = mix("exact.wav", "quiet-voice.wav", "music.wav", "", Some(6.0));
    near(dip(&mixed, 500.0), 6.0, 0.3);
    near(tone_level(&mixed, 1000.0, 2.53, 2.63), 20.0 * 0.02f64.log10(), 0.3);
}

#[test]
fn lengthen_fills_a_long_clip_without_a_gap() {
    // 5 seconds of noise for a 17 second clip (as `video generate --sound` does with a model's 30 seconds).
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=a=0.3:d=5:r=48000", &file("noise5.wav")]);
    sound::lengthen(&file("noise5.wav"), &file("noise17.wav"), 17.0).unwrap();
    near(duration(&file("noise17.wav")), 17.0, 0.01);
    // As loud in every tenth of a second, seams included.
    let audio = joedit::areas::listen::mono_samples(&file("noise17.wav"), 16000, 0.0, None).unwrap();
    let loudness: Vec<f64> = audio[..16000 * 169 / 10].chunks(1600).map(|c| (c.iter().map(|v| f64::from(v * v)).sum::<f64>() / c.len() as f64).sqrt()).collect();
    let average = loudness.iter().sum::<f64>() / loudness.len() as f64;
    assert!(loudness.iter().all(|l| (l / average - 1.0).abs() < 0.25), "{loudness:?}");
    // A steady tone does not cancel itself where the repeats meet.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=f=442:r=48000:d=1", &file("hum1.wav")]);
    sound::lengthen(&file("hum1.wav"), &file("hum4.wav"), 4.0).unwrap();
    let hum = joedit::areas::listen::mono_samples(&file("hum4.wav"), 16000, 0.0, None).unwrap();
    let levels: Vec<f64> = hum[..16000 * 39 / 10].chunks(320).map(|c| 10.0 * (c.iter().map(|v| f64::from(v * v)).sum::<f64>() / c.len() as f64).log10()).collect();
    assert!(levels.iter().all(|level| (level - levels[5]).abs() < 1.0), "{levels:?}");
    // Shorter than the sound: only cut.
    sound::lengthen(&file("noise5.wav"), &file("noise3.wav"), 3.0).unwrap();
    near(duration(&file("noise3.wav")), 3.0, 0.01);
}

#[test]
fn speed_and_pitch_keep_a_chord_clean() {
    // Three notes. Played faster they stay where they are, played higher they all move; between them stays empty.
    let chord = file("stretch-chord.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc=0.2*sin(2*PI*220*t)+0.2*sin(2*PI*277*t)+0.2*sin(2*PI*330*t):s=48000:d=6", &chord]);
    let (faster, higher) = (file("stretch-faster.wav"), file("stretch-higher.wav"));
    ok(&["sound", "speed", &chord, &faster, "--factor", "1.5"]);
    ok(&["sound", "pitch", &chord, &higher, "--semitones", "12"]);
    near(duration(&faster), 4.0, 0.01);
    near(duration(&higher), 6.0, 0.01);
    for (path, times) in [(&faster, 1.0), (&higher, 2.0)] {
        let note = tone_level(path, 277.0 * times, 1.0, 3.0);
        assert!((note - tone_level(&chord, 277.0, 1.0, 3.0)).abs() < 1.0, "{path}: the note changed");
        assert!(note - tone_level(path, 250.0 * times, 1.0, 3.0) > 40.0, "{path}: something sounds between the notes");
    }
}

#[test]
fn a_songs_cover_stays_and_a_24_bit_wav_stays_24_bit() {
    setup();
    let song = file("cover-song.mp3");
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-i", &file("sound.mp3"), "-f", "lavfi", "-i", "color=red:s=64x64:d=1", "-map", "0:a", "-map", "1:v", "-frames:v", "1", "-c:v", "mjpeg",
        "-disposition:v", "attached_pic", "-metadata", "title=Song", &song,
    ]);
    for (command, output) in [("convert", "cover-song.m4a"), ("normalize", "cover-song.flac")] {
        ok(&["sound", command, &song, &file(output)]);
        let made = probe(&file(output)).unwrap();
        assert!(made.streams.iter().any(|stream| stream.disposition.attached_pic != 0), "{output} lost its cover");
    }
    let deep = file("deep.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=duration=2", "-c:a", "pcm_s24le", &deep]);
    ok(&["sound", "normalize", &deep, &file("deep-normalized.wav")]);
    assert_eq!(probe(&file("deep-normalized.wav")).unwrap().audio().unwrap().bits, Some(24));
}

#[test]
fn m4a_works_at_every_sample_rate() {
    for rate in ["8000", "22050", "44100", "96000"] {
        let input = file(&format!("rate-{rate}.wav"));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("sine=duration=1:sample_rate={rate}"), &input]);
        let output = file(&format!("rate-{rate}.m4a"));
        ok(&["sound", "volume", &input, &output, "--factor", "1.5"]);
        near(duration(&output), 1.0, 0.1);
    }
}

#[test]
fn a_timeline_lasts_until_its_echo_has_rung_out() {
    let clips = file("ringing.json");
    fs::write(&clips, serde_json::json!([{ "file": *TONE, "reverb": "hall" }]).to_string()).unwrap();
    ok(&["sound", "timeline", &clips, &file("ringing.wav")]);
    assert!(duration(&file("ringing.wav")) > 3.0, "the echo is cut off");
    ok(&["sound", "timeline", &clips, &file("ringing-short.wav"), "--length", "2"]);
    near(duration(&file("ringing-short.wav")), 2.0, 0.01);
}

#[test]
fn denoise_keeps_the_sound_where_it_was() {
    // A click at 1 s, in hiss.
    let input = file("click-in-hiss.wav");
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=d=3:c=white:a=0.005:r=48000", "-f", "lavfi", "-i", "aevalsrc=if(between(t\\,1\\,1.002)\\,0.8\\,0):s=48000:d=3",
        "-filter_complex", "[0][1]amix=inputs=2:normalize=0", &input,
    ]);
    let loudest = |path: &str| {
        let sound = sound::mono_of(path).unwrap();
        (0..sound.len()).max_by(|a, b| sound[*a].abs().total_cmp(&sound[*b].abs())).unwrap() as f64 / 48000.0
    };
    ok(&["sound", "denoise", &input, &file("click-denoised.wav")]);
    near(loudest(&file("click-denoised.wav")), 1.0, 0.004);
    near(duration(&file("click-denoised.wav")), 3.0, 0.001);
}

// A video with its sound track beginning 0.978 s after the picture (as phones and screen recorders make them).
static LATE_SOUND: LazyLock<String> = LazyLock::new(|| {
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=160x120:r=25:d=4", "-itsoffset", "0.978", "-f", "lavfi", "-i", "sine=frequency=500:duration=2:sample_rate=48000",
        "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("late-sound.mp4"),
    ]);
    file("late-sound.mp4")
});

// When a video's sound is first heard, in the picture's time.
fn heard_at(path: &str) -> f64 {
    let raw = format!("{path}.f32");
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", path, "-vn", "-af", "aresample=48000:async=1:first_pts=0", "-ac", "1", "-f", "f32le", &raw]);
    let bytes = fs::read(&raw).unwrap();
    let samples: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    samples.iter().position(|v| v.abs() > 0.01).expect("silent") as f64 / 48000.0
}

#[test]
fn a_sound_that_starts_after_the_picture_stays_where_it_is() {
    near(heard_at(&LATE_SOUND), 0.978, 0.03);
    let mut edits = vec![
        vec!["normalize"], vec!["pitch", "--semitones", "0"], vec!["pitch", "--semitones", "2"], vec!["speed", "--factor", "1.2"], vec!["denoise"], vec!["volume", "--factor", "3"],
        vec!["eq", "--bass", "2"], vec!["fx", "--width", "1.2"], vec!["fx", "--voice", "radio"], vec!["match", "--reference", &TONE],
    ];
    if has_model("denoise") {
        edits.push(vec!["denoise", "--voice", "--amount", "1"]);
    }
    for (n, edit) in edits.iter().enumerate() {
        let output = file(&format!("late-{n}.mp4"));
        ok(&[&["sound", edit[0], &LATE_SOUND, &output], &edit[1..]].concat());
        let at = heard_at(&output);
        assert!((at - 0.978).abs() < 0.03, "{edit:?} moved the sound to {at}");
    }
    // In a mix a video's sound is at the picture's time too.
    let clips = file("late-clips.json");
    fs::write(&clips, serde_json::json!([{ "file": *LATE_SOUND }]).to_string()).unwrap();
    ok(&["sound", "timeline", &clips, &file("late-mix.wav")]);
    near(heard_at(&file("late-mix.wav")), 0.978, 0.03);
}

#[test]
fn a_recording_without_a_length_keeps_its_sound() {
    // A live recording's file does not say how long it is.
    let live = file("live.mkv");
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=160x120:r=25:d=3", "-f", "lavfi", "-i", "sine=frequency=500:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-live", "1", &live,
    ]);
    assert_eq!(probe(&live).unwrap().format.duration, None);
    ok(&["sound", "fx", &live, &file("live-room.mkv"), "--reverb", "room"]);
    ok(&["sound", "fade", &live, &file("live-fade.mkv"), "--out", "1"]);
    for output in ["live-room.mkv", "live-fade.mkv"] {
        let (before, after) = (level(&live, 0.5, 1.0, "anull"), level(&file(output), 0.5, 1.0, "anull"));
        assert!((before - after).abs() < 2.0, "{output}: {before} dB became {after} dB");
        assert!(level(&file(output), 2.95, 0.04, "anull") < before - 10.0, "{output} does not fade at its end");
    }
}

// The level of every speaker of a sound, in dB.
fn speakers(path: &str) -> Vec<f64> {
    let count = probe(path).unwrap().audio().unwrap().channels.unwrap();
    (0..count).map(|c| level(path, 0.2, 1.0, &format!("pan=mono|c0=c{c}"))).collect()
}

#[test]
fn surround_sound_keeps_every_speaker_and_its_loudness() {
    // One tone, in one speaker (or two) of each layout.
    for (layout, sounding) in [("quad", "BR"), ("3.0", "FC"), ("5.0", "BL"), ("5.1(side)", "SR"), ("7.1", "SL"), ("4.0", "BC")] {
        let input = file(&format!("{layout}.wav"));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=1000:duration=2:sample_rate=48000", "-af", &format!("pan={layout}|{sounding}=0.8*c0"), &input]);
        let before = speakers(&input);
        for (command, extra) in [("normalize", vec!["--lufs", "-20"]), ("speed", vec!["--factor", "1.2"]), ("volume", vec!["--factor", "2"])] {
            let output = file(&format!("{layout}-{command}.wav"));
            ok(&[&["sound", command, &input, &output][..], &extra].concat());
            let after = speakers(&output);
            let sounds = |levels: &[f64]| levels.iter().map(|level| *level > -60.0).collect::<Vec<_>>();
            assert_eq!(sounds(&before), sounds(&after), "{layout} {command}: {before:?} became {after:?}");
        }
        let loudness = lufs_and_peak(&file(&format!("{layout}-normalize.wav"))).0;
        near(loudness, -20.0, 0.2);
    }
}

#[test]
fn speed_keeps_the_end_the_timing_and_the_peaks() {
    // A 2 ms beep that ends the sound, and one in the middle.
    let input = file("beeps.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc=0.8*sin(2*PI*1000*t)*(between(t\\,0.5\\,0.502)+gte(t\\,0.998)):s=48000:d=1", "-c:a", "pcm_s24le", &input]);
    for factor in [0.75, 1.5, 2.0] {
        let output = file("beeps-fast.wav");
        ok(&["sound", "speed", &input, &output, "--factor", &factor.to_string()]);
        let sound = sound::mono_of(&output).unwrap();
        near(sound.len() as f64 / 48000.0, 1.0 / factor, 0.0001);
        let loudest = |part: &[f32]| (0..part.len()).max_by(|a, b| part[*a].abs().total_cmp(&part[*b].abs())).map(|n| (n, part[n].abs())).unwrap();
        let end = sound.len() - 480;
        assert!(loudest(&sound[end..]).1 > 0.6, "x{factor}: the beep at the end is at {}", loudest(&sound[end..]).1);
        let (at, peak) = loudest(&sound[..end]);
        assert!(peak > 0.6, "x{factor}: the beep in the middle is at {peak}");
        near(at as f64 / 48000.0, 0.5 / factor, 0.003);
    }
    // Also when most of the sound is passed over.
    ok(&["sound", "speed", &file("sound.mp3"), &file("fastest.wav"), "--factor", "100"]);
    // A square wave near the top: turning its overtones must not make it clip.
    let square = file("square.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc=0.93*sgn(sin(2*PI*450*t)):s=48000:d=3", &square]);
    ok(&["sound", "speed", &square, &file("square-fast.wav"), "--factor", "1.5"]);
    let clipped = sound::mono_of(&file("square-fast.wav")).unwrap().iter().filter(|v| v.abs() > 0.99).count();
    assert_eq!(clipped, 0);
}

#[test]
fn speed_and_pitch_keep_the_sample_rate() {
    for rate in [8000, 22050, 44100, 96000] {
        let input = file(&format!("stretch-{rate}.wav"));
        // (at 96000 a tone no other rate can hold)
        let tone = if rate == 96000 { 30000 } else { 1000 };
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("sine=frequency={tone}:duration=2:sample_rate={rate}"), &input]);
        for (command, flag, value) in [("speed", "--factor", "1.25"), ("pitch", "--semitones", "-2"), ("pitch", "--semitones", "0"), ("speed", "--factor", "1")] {
            let output = file(&format!("stretch-{rate}-{command}{value}.wav"));
            ok(&["sound", command, &input, &output, flag, value]);
            assert_eq!(sound::info(&output).unwrap().sample_rate, rate, "{command} {value}");
            let (before, after) = (level(&input, 0.5, 0.8, "anull"), level(&output, 0.5, 0.8, "anull"));
            assert!((before - after).abs() < 1.0, "{rate} {command} {value}: {before} dB became {after} dB");
            // No change asked: nothing changes.
            if ["0", "1"].contains(&value) {
                assert_eq!(fs::read(&output).unwrap(), fs::read(&input).unwrap(), "{rate} {command} {value}");
            }
        }
    }
}

#[test]
fn a_mix_is_held_under_the_top_to_its_last_sample() {
    // Two sounds that are only loud in their last four samples.
    for name in ["last-a.wav", "last-b.wav"] {
        let mut channel = vec![0.01f32; 48000];
        channel[47996..].fill(0.7);
        sound::write_wav(&file(name), &[channel.clone(), channel], 48000).unwrap();
    }
    ok(&["sound", "mix", &file("last-a.wav"), &file("last-b.wav"), &file("last-mix.wav")]);
    let peak = sound::mono_of(&file("last-mix.wav")).unwrap().iter().fold(0.0f32, |most, v| most.max(v.abs()));
    assert!(peak <= 0.971, "{peak}");
}

#[test]
fn a_voice_style_has_no_jumps() {
    // A steady tone stays steady: every period is like the one before (500 Hz: 96 samples).
    let input = file("steady.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc=0.3*sin(2*PI*500*t):s=48000:d=4", "-c:a", "pcm_s24le", &input]);
    for style in ["radio", "telephone", "megaphone"] {
        ok(&["sound", "fx", &input, &file("steady-radio.wav"), "--voice", style]);
        let sound = sound::mono_of(&file("steady-radio.wav")).unwrap();
        let jump = (96000..sound.len() - 9600).map(|n| (sound[n] - sound[n - 96]).abs()).fold(0.0f32, f32::max);
        assert!(jump < 0.002, "{style}: {jump}");
    }
}

#[test]
fn normalize_leaves_a_sound_too_short_to_measure_as_it_is() {
    for (ms, measured) in [(399, false), (401, true)] {
        let (input, output) = (file(&format!("short-{ms}.wav")), file(&format!("short-{ms}-norm.wav")));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("aevalsrc=0.02*sin(2*PI*1000*t):s=48000:d={}", f64::from(ms) / 1000.0), &input]);
        let result = ok_json(&["sound", "normalize", &input, &output]);
        assert_eq!(result["reached"], measured, "{ms} ms: {result}");
        assert_eq!((level(&input, 0.0, 0.4, "anull") - level(&output, 0.0, 0.4, "anull")).abs() < 0.5, !measured, "{ms} ms: {result}");
    }
}

#[test]
fn a_loop_in_a_room_stops_and_rings_out() {
    let clips = file("loop-room.json");
    let short = file("loop-short.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=d=0.5:c=pink:a=0.3:r=48000", &short]);
    fs::write(&clips, serde_json::json!([{ "file": *TONE, "volume": 0.01 }, { "file": short, "loop": true, "reverb": "hall" }]).to_string()).unwrap();
    ok(&["sound", "timeline", &clips, &file("loop-room.wav")]);
    // The tone lasts 2 s: there the loop stops, and the hall (2.4 s) rings out.
    let sound = file("loop-room.wav");
    near(duration(&sound), 2.0 + 2.425, 0.02);
    let (playing, ringing, last) = (level(&sound, 1.5, 0.4, "anull"), level(&sound, 2.1, 0.2, "anull"), level(&sound, 4.35, 0.07, "anull"));
    assert!(ringing < playing - 6.0 && ringing > playing - 40.0, "playing {playing}, ringing {ringing}");
    assert!(last < playing - 45.0, "it ends abruptly: playing {playing}, last {last}");
}

// The most a folder held while joEdit ran with it as its folder for temporary files, in MB.
fn most_temporary(name: &str, args: &[&str]) -> f64 {
    let folder = file(name);
    fs::create_dir_all(&folder).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_joedit")).args(args).env("JOEDIT_HOME", lib()).env("TMPDIR", &folder).env("TEMP", &folder).env("TMP", &folder).stdout(std::process::Stdio::null()).spawn().unwrap();
    let mut most = 0;
    while child.try_wait().unwrap().is_none() {
        let files = |path: &str| fs::read_dir(path).into_iter().flatten().flatten().map(|entry| entry.path()).collect::<Vec<_>>();
        let inside: Vec<_> = files(&folder).iter().flat_map(|sub| files(&sub.to_string_lossy())).collect();
        most = most.max(inside.iter().filter_map(|path| fs::metadata(path).ok()).map(|data| data.len()).sum::<u64>());
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(child.wait().unwrap().success());
    most as f64 / 1e6
}

#[test]
fn a_mix_writes_no_more_to_the_disk_than_it_must() {
    // Three minutes of sound one after another, that can never go over the top together: 23 MB of samples a minute.
    let clips: Vec<_> = (0..3)
        .map(|n| {
            let part = file(&format!("disk-{n}.flac"));
            run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("anoisesrc=d=60:c=pink:a=0.2:r=48000:seed={n}"), "-ac", "2", &part]);
            serde_json::json!({ "file": part, "at": n * 60, "volume": 0.5 })
        })
        .collect();
    fs::write(file("disk.json"), serde_json::json!(clips).to_string()).unwrap();
    let most = most_temporary("temporary-disk", &["sound", "timeline", &file("disk.json"), &file("disk.flac")]);
    assert!(most < 80.0, "{most} MB");
}

#[test]
#[cfg(target_os = "macos")]
fn denoise_does_not_hold_the_whole_recording() {
    let input = file("long-hiss.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=d=1800:c=pink:a=0.05:r=16000", &input]);
    let output = Command::new("/usr/bin/time").env("JOEDIT_HOME", lib()).args(["-l", env!("CARGO_BIN_EXE_joedit"), "sound", "denoise", &input, &file("long-clean.wav")]).output().unwrap();
    assert!(output.status.success());
    let log = String::from_utf8_lossy(&output.stderr);
    let most: f64 = regex::Regex::new(r"(\d+)\s+maximum resident").unwrap().captures(&log).unwrap()[1].parse().unwrap();
    assert!(most / 1e6 < 60.0, "{} MB for half an hour", most / 1e6);
}

#[test]
fn joined_and_mixed_sounds_are_written_as_well_as_the_others() {
    let deep = file("deep-part.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=duration=1", "-c:a", "pcm_s24le", &deep]);
    for (command, inputs, extra) in [("loop", vec![&deep], vec!["--times", "2"]), ("concat", vec![&*TONE, &deep], vec![]), ("mix", vec![&*TONE, &deep], vec![])] {
        for kind in ["wav", "aiff"] {
            let output = file(&format!("deep-{command}.{kind}"));
            let inputs: Vec<&str> = inputs.iter().map(|input| input.as_str()).collect();
            ok(&[&["sound", command], &inputs[..], &[output.as_str()], &extra].concat());
            assert_eq!(probe(&output).unwrap().audio().unwrap().bits, Some(24), "{command} {kind}");
        }
    }
    // An MP3 is as good from every command: as big as `convert` makes it from the same sound.
    ok(&["sound", "tone", &file("codec-tone.mp3"), "--duration", "5"]);
    ok(&["sound", "tone", &file("codec-tone.wav"), "--duration", "5"]);
    ok(&["sound", "concat", &file("sound.mp3"), &TONE, &file("codec-concat.mp3")]);
    ok(&["sound", "concat", &file("sound.mp3"), &TONE, &file("codec-concat.wav")]);
    for name in ["codec-tone", "codec-concat"] {
        ok(&["sound", "convert", &file(&format!("{name}.wav")), &file(&format!("{name}-converted.mp3"))]);
        let size = |path: &str| fs::metadata(file(path)).unwrap().len() as f64;
        let (made, converted) = (size(&format!("{name}.mp3")), size(&format!("{name}-converted.mp3")));
        assert!((made / converted - 1.0).abs() < 0.15, "{name}: {made} bytes, convert makes {converted}");
    }
}

#[test]
fn volume_changes_nothing_but_the_volume_when_nothing_can_clip() {
    let input = file("volume-low.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=d=2:c=pink:a=0.1:r=44100", "-ac", "2", "-c:a", "pcm_f32le", &input]);
    ok(&["sound", "volume", &input, &file("volume-up.wav"), "--factor", "2"]);
    let numbers = |path: &str, gain: &str| {
        let raw = format!("{path}.f32");
        run_ffmpeg(&["-loglevel", "error", "-y", "-i", path, "-af", &format!("volume={gain}:precision=float"), "-f", "f32le", &raw]);
        fs::read(raw).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<f32>>()
    };
    let (wanted, made) = (numbers(&input, "2"), numbers(&file("volume-up.wav"), "1"));
    assert_eq!(wanted.len(), made.len());
    let off = wanted.iter().zip(&made).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(off < 1e-6, "{off}");
}

// The level of every 50 ms of a sound, in dB.
fn moments(path: &str) -> Vec<f64> {
    let sound = sound::mono_of(path).unwrap();
    sound.chunks(2400).map(|part| 10.0 * (part.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / part.len() as f64).max(1e-10).log10()).collect()
}

#[test]
fn denoise_voice_keeps_the_voice_and_takes_the_rest_away() {
    if !has_model("denoise") {
        let refused = cli(&["sound", "denoise", &TONE, &file("x.wav"), "--voice"]);
        assert_eq!(refused.code, 1);
        assert!(refused.stderr.contains("install denoise"), "{}", refused.stderr);
        return;
    }
    if !has_model("kokoro") {
        return;
    }
    // Speech at 4 s, and at 17 s: over the 20 s where two parts of the work meet. 30 s in all, in rain-like noise.
    ok(&["voice", "speak", &file("clean-line.wav"), "--text", "The old bridge was closed for the winter, so we walked along the river until we found another way across.", "--voice", "af_heart"]);
    let (clean, noisy, cleaned) = (file("clean-speech.wav"), file("noisy-speech.wav"), file("cleaned-speech.wav"));
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-i", &file("clean-line.wav"), "-filter_complex",
        "[0]aresample=48000,asplit[a][b];[a]adelay=4000:all=1[c];[b]adelay=17000:all=1[d];[c][d]amix=inputs=2:normalize=0,apad=whole_dur=30,atrim=end=30", "-ac", "1", "-c:a", "pcm_f32le", &clean,
    ]);
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-i", &clean, "-f", "lavfi", "-i", "anoisesrc=d=30:c=pink:a=0.05:r=48000:seed=7", "-filter_complex", "[0][1]amix=inputs=2:normalize=0", "-c:a", "pcm_f32le", &noisy,
    ]);
    ok(&["sound", "denoise", &noisy, &cleaned, "--voice", "--amount", "20"]);
    near(duration(&cleaned), 30.0, 0.001);
    let (wanted, before, after) = (moments(&clean), moments(&noisy), moments(&cleaned));
    let loud = wanted.iter().copied().fold(-100.0, f64::max);
    let speaks = |n: usize| wanted[n] > loud - 15.0;
    let average = |numbers: &[f64]| numbers.iter().sum::<f64>() / numbers.len() as f64;
    for (name, part) in [("the first line", 80..200), ("the line over the seam", 340..460), ("the seam", 396..404)] {
        // The speech is kept: as loud as it was, everywhere.
        let change: Vec<f64> = part.clone().filter(|n| speaks(*n)).map(|n| after[n] - wanted[n]).collect();
        assert!(!change.is_empty(), "nobody speaks in {name}");
        assert!(average(&change).abs() < 1.5, "{name}: {} dB on average", average(&change));
        // And without gaps.
        let worst = change.iter().copied().fold(0.0, f64::min);
        assert!(worst > -6.0, "{name}: a gap, {worst} dB");
    }
    // It is the same speech, not only as loud.
    let (a, b) = (sound::mono_of(&clean).unwrap(), sound::mono_of(&cleaned).unwrap());
    let sum = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>();
    let alike = sum(&a, &b) / (sum(&a, &a) * sum(&b, &b)).sqrt();
    assert!(alike > 0.95, "alike: {alike}");
    // The noise is gone where nobody speaks.
    let quiet: Vec<f64> = (20..70).chain(260..330).chain(520..590).map(|n| before[n] - after[n]).collect();
    assert!(average(&quiet) > 15.0, "the noise is only {} dB down", average(&quiet));
}

// ---------- Every command on odd sounds ----------

// The samples of a file's first sound track as they are: its rate, and each channel. (24 bits come back exactly.)
fn track(path: &str) -> (u32, Vec<Vec<f32>>) {
    let probed = probe(path).unwrap();
    let audio = probed.audio().unwrap_or_else(|| panic!("no sound in {path}"));
    let count = audio.channels.unwrap() as usize;
    let output = Command::new(FFMPEG.as_str()).args(["-loglevel", "error", "-i", path, "-map", "0:a:0", "-f", "f32le", "-"]).output().unwrap();
    let samples: Vec<f32> = output.stdout.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    (audio.sample_rate.as_deref().unwrap().parse().unwrap(), (0..count).map(|c| samples.iter().skip(c).step_by(count).copied().collect()).collect())
}

// How strong a frequency is in a sound: the amplitude of that tone.
fn strength(sound: &[f32], rate: u32, hz: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (n, v) in sound.iter().enumerate() {
        let turn = 2.0 * std::f64::consts::PI * hz * n as f64 / f64::from(rate);
        re += f64::from(*v) * turn.cos();
        im += f64::from(*v) * turn.sin();
    }
    2.0 * (re * re + im * im).sqrt() / sound.len().max(1) as f64
}

// The tone of each channel (Hz), other than any in the next channels.
fn tone_of(channel: usize) -> f64 {
    400.0 + 100.0 * channel as f64
}

// A sound with another tone in every channel, `frames` long.
fn tones(name: &str, rate: u32, layout: &str, count: usize, frames: usize) -> String {
    let path = file(name);
    let channels: Vec<String> = (0..count).map(|c| format!("0.1*cos(2*PI*{}*t)", tone_of(c))).collect();
    let source = format!("aevalsrc={}:s={rate}:c={layout}:n=1024,atrim=end_sample={frames}", channels.join("|"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &source, "-c:a", "pcm_s24le", &path]);
    path
}

fn picture_frames(path: &str) -> usize {
    let output = Command::new(FFPROBE.as_str()).args(["-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path]).output().unwrap();
    String::from_utf8_lossy(&output.stdout).trim().trim_end_matches(',').parse().unwrap_or(0)
}

// What a command makes of a sound: how much longer it gets, and if it stays at its rate and in its speakers (else it
// is stereo at 48000 a second).
struct Edit {
    args: &'static [&'static str],
    longer: f64,
    rate: bool,
    speakers: bool,
}

const fn edit(args: &'static [&'static str], longer: f64, rate: bool, speakers: bool) -> Edit {
    Edit { args, longer, rate, speakers }
}

// The commands that make a sound of a sound ("@": the input once more).
const EDITS: &[Edit] = &[
    edit(&["volume", "--factor", "1.5"], 1.0, true, true),
    edit(&["volume", "--factor", "0.5"], 1.0, true, true),
    edit(&["fade", "--in", "0.01", "--out", "0.01"], 1.0, true, true),
    edit(&["speed", "--factor", "2"], 0.5, true, true),
    edit(&["speed", "--factor", "0.8"], 1.25, true, true),
    edit(&["pitch", "--semitones", "0.05"], 1.0, true, true),
    edit(&["reverse"], 1.0, true, true),
    edit(&["normalize", "--lufs", "-20"], 1.0, false, true),
    edit(&["loop", "--times", "2"], 2.0, true, true),
    edit(&["eq", "--bass", "2"], 1.0, true, true),
    edit(&["denoise", "--amount", "1"], 1.0, true, true),
    edit(&["convert"], 1.0, true, true),
    edit(&["trim", "--start", "0", "--end", "9"], 1.0, true, true),
    edit(&["match", "--reference", "@"], 1.0, true, true),
    edit(&["fx", "--width", "1.1"], 1.0, false, false),
    edit(&["concat", "@"], 2.0, false, false),
    edit(&["mix", "@"], 1.0, false, false),
    edit(&["duck", "@"], 1.0, false, false),
    edit(&["denoise", "--voice"], 1.0, false, true), // (needs its model)
];

// Run an edit: joedit sound <command> <input> [the input once more] <output> [flags].
fn run_edit(edit: &Edit, input: &str, output: &str) -> Run {
    let mut args = vec!["sound", edit.args[0], input];
    args.extend(edit.args[1..].iter().filter(|_| edit.args[1..] == ["@"]).map(|_| input));
    args.push(output);
    args.extend(edit.args[1..].iter().filter(|_| edit.args[1..] != ["@"]).map(|arg| if *arg == "@" { input } else { arg }));
    cli(&args)
}

#[test]
fn every_command_keeps_the_length_the_rate_and_the_speakers() {
    // (rate, layout, channels, frames)
    let mut sounds = vec![(48000, "mono", 1, 1), (48000, "mono", 1, 48000 * 399 / 1000), (48000, "mono", 1, 48000 * 401 / 1000)];
    sounds.extend([8000, 44100, 96000, 192000].map(|rate| (rate, "mono", 1, rate as usize * 3 / 5 + 1)));
    sounds.extend([("stereo", 2), ("quad", 4), ("5.1", 6), ("6.1", 7), ("7.1", 8)].map(|(layout, count)| (48000, layout, count, 28807)));
    std::thread::scope(|scope| {
        for (n, (rate, layout, count, frames)) in sounds.into_iter().enumerate() {
            scope.spawn(move || {
                let input = tones(&format!("odd-{n}.wav"), rate, layout, count, frames);
                assert_eq!(track(&input).1[0].len(), frames);
                for (e, edit) in EDITS.iter().enumerate() {
                    let what = format!("{:?} on {frames} samples of {layout} at {rate}", edit.args);
                    let output = file(&format!("odd-{n}-{e}.wav"));
                    let only_voice = edit.args.contains(&"--voice");
                    if only_voice && !has_model("denoise") {
                        continue;
                    }
                    let run = run_edit(edit, &input, &output);
                    if frames == 1 && edit.args[0] == "match" {
                        assert!(run.stderr.contains("too short to measure"), "{what}: {}", run.stderr);
                        continue;
                    }
                    assert_eq!(run.code, 0, "{what}: {}", run.stderr);
                    assert!(!run.stdout.contains("warnings"), "{what}: {}", run.stdout);
                    let (made_rate, made) = track(&output);
                    assert_eq!(made_rate, if edit.rate { rate } else { 48000 }, "{what}: its rate");
                    assert_eq!(made.len(), if edit.speakers { count } else { 2 }, "{what}: its channels");
                    if edit.speakers {
                        assert_eq!(probe(&output).unwrap().audio().unwrap().layout, probe(&input).unwrap().audio().unwrap().layout, "{what}: its speakers");
                    }
                    let expected = frames as f64 * edit.longer * f64::from(made_rate) / f64::from(rate);
                    // (To the sample; one more or less where the rate changes, for each time the sound is there.)
                    let off = if made_rate == rate { 0.5 } else { 1.0 + edit.longer.floor() };
                    assert!((made[0].len() as f64 - expected).abs() <= off, "{what}: {} samples, not {expected}", made[0].len());
                    // Every channel plays its own tone (in stereo: both play the first one's or their own).
                    if frames > 1 && !only_voice {
                        for (c, channel) in made.iter().enumerate() {
                            let higher = if edit.args[0] == "pitch" { 2f64.powf(0.05 / 12.0) } else { 1.0 };
                            let hz = higher * tone_of(if count == 1 { 0 } else { c });
                            let heard = strength(channel, made_rate, hz);
                            // (6.1 and 7.1 are mixed down to stereo with the other speakers; there the tones are lower.)
                            assert!(heard > 0.02, "{what}: channel {c} has its tone at {heard}");
                            if edit.speakers {
                                let others = (0..count).filter(|other| *other != c).map(|other| strength(channel, made_rate, tone_of(other))).fold(0.0, f64::max);
                                assert!(others < heard / 10.0, "{what}: channel {c} has another's tone at {others}, its own at {heard}");
                            }
                        }
                    }
                }
            });
        }
    });
}

#[test]
fn every_command_keeps_every_frame_of_the_picture() {
    // 3 s of picture. The sound starts later and ends sooner, or ends after it, or the file does not say how long it is.
    let videos = [("late", "0.6", "2", "3", "mp4"), ("late-too", "0.6", "2", "3", "mkv"), ("long", "0", "3", "2", "mp4"), ("unknown", "0", "2", "3", "mkv")].map(|(name, starts, sound, picture, kind)| {
        let video = file(&format!("frames-{name}.{kind}"));
        let sound = format!("sine=frequency=500:sample_rate=48000:duration={sound}");
        let picture = format!("testsrc=s=160x120:r=25:d={picture}");
        let mut args = vec!["-loglevel", "error", "-y", "-f", "lavfi", "-i", &picture, "-itsoffset", starts, "-f", "lavfi", "-i", &sound, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"];
        args.extend(if name == "unknown" { vec!["-live", "1"] } else { vec![] });
        run_ffmpeg(&[&args[..], &[&video]].concat());
        (video, kind)
    });
    let mut edits: Vec<&Edit> = EDITS.iter().filter(|edit| !["trim", "loop", "concat", "mix", "duck"].contains(&edit.args[0]) && !edit.args.contains(&"--voice")).collect();
    let room = edit(&["fx", "--reverb", "hall"], 1.0, false, false);
    let voice = edit(&["fx", "--voice", "podcast"], 1.0, false, false);
    edits.extend([&room, &voice]);
    std::thread::scope(|scope| {
        for (v, (video, kind)) in videos.iter().enumerate() {
            let edits = &edits;
            scope.spawn(move || {
                let (frames, length, starts) = (picture_frames(video), track(video).1[0].len() as f64, heard_at(video));
                assert!(frames >= 50, "{video}: {frames}");
                for (e, edit) in edits.iter().enumerate() {
                    let output = file(&format!("frames-{v}-{e}.{kind}"));
                    let run = run_edit(edit, video, &output);
                    let what = format!("{:?} on {video}", edit.args);
                    assert_eq!(run.code, 0, "{what}: {}", run.stderr);
                    assert_eq!(picture_frames(&output), frames, "{what}: frames of its picture");
                    // (AAC works in steps of 1024 samples; a room rings on for as long as the picture does.)
                    let made = track(&output).1[0].len() as f64;
                    let longest = if edit.args[1..] == ["--reverb", "hall"] { length.max(144_000.0) } else { length * edit.longer };
                    assert!((length * edit.longer - 5120.0..longest + 5120.0).contains(&made), "{what}: {length} samples of sound became {made}");
                    let at = heard_at(&output);
                    assert!(["reverse", "fade"].contains(&edit.args[0]) || (at - starts).abs() < 0.03, "{what}: its sound moved from {starts} to {at}");
                }
            });
        }
    });
}

#[test]
fn an_m4a_plays_every_channel() {
    for (layout, count) in [("mono", 1), ("stereo", 2), ("2.1", 3), ("3.0", 3), ("quad", 4), ("4.0", 4), ("5.0", 5), ("5.1", 6), ("5.1(side)", 6), ("6.1", 7), ("7.1", 8)] {
        // (The bass speaker, the fourth or the third, plays only low tones.)
        let hz = |c: usize| if (layout.contains(".1") && c == 3) || (layout == "2.1" && c == 2) { 60.0 } else { tone_of(c) };
        let input = file(&format!("aac-{layout}.wav"));
        let channels: Vec<String> = (0..count).map(|c| format!("0.1*sin(2*PI*{}*t)", hz(c))).collect();
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("aevalsrc={}:s=48000:c={layout}:d=2", channels.join("|")), "-c:a", "pcm_s24le", &input]);
        for extra in [vec!["convert"], vec!["volume", "--factor", "1.1"]] {
            let output = file(&format!("aac-{layout}-{}.m4a", extra[0]));
            ok(&[&["sound", extra[0], &input, &output][..], &extra[1..]].concat());
            let made = track(&output).1;
            assert_eq!(made.len(), count, "{layout}: channels");
            for (c, channel) in made.iter().enumerate() {
                let heard = strength(&channel[9600..57600], 48000, hz(c));
                near(heard, if extra[0] == "volume" { 0.11 } else { 0.1 }, 0.015);
            }
        }
    }
    // A rate over 48000 stays too.
    let input = tones("aac-96.wav", 96000, "stereo", 2, 96000);
    ok(&["sound", "convert", &input, &file("aac-96.m4a")]);
    assert_eq!(track(&file("aac-96.m4a")).0, 96000);
}

// A joEdit folder whose FFmpeg is a script (its first line runs before the real one gets the arguments).
#[cfg(unix)]
fn with_ffmpeg(name: &str, script: &str) -> String {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let home = file(name);
    let programs = format!("{home}/libs/ffmpeg");
    fs::create_dir_all(&programs).unwrap();
    fs::create_dir_all(format!("{home}/packs")).unwrap();
    fs::write(format!("{home}/packs/joedit_pack.py"), "").unwrap();
    fs::write(format!("{programs}/ffmpeg"), format!("#!/usr/bin/env bash\n{script}\nexec \"{}\" \"$@\"\n", *FFMPEG)).unwrap();
    fs::set_permissions(format!("{programs}/ffmpeg"), fs::Permissions::from_mode(0o755)).unwrap();
    symlink(FFPROBE.as_str(), format!("{programs}/ffprobe")).unwrap();
    home
}

#[test]
#[cfg(unix)]
fn half_a_sound_never_replaces_a_whole_one() {
    // FFmpeg stops after 0.1 s, and says all went well: while it reads the sound, and while it writes it.
    let reads = with_ffmpeg("reads-half", &format!("case \"$*\" in *'-f f32le -') exec \"{}\" -t 0.1 \"$@\" ;; esac", *FFMPEG));
    let writes = with_ffmpeg("writes-half", &format!("case \"$*\" in *'-f f32le '*' -i - '*) exec \"{}\" -t 0.1 \"$@\" ;; esac", *FFMPEG));
    for (n, seconds) in ["0.25", "4"].iter().enumerate() {
        for (m, home) in [&reads, &writes].iter().enumerate() {
            let sound = file(&format!("risk-{n}-{m}.wav"));
            run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("sine=sample_rate=48000:duration={seconds}"), &sound]);
            let before = fs::read(&sound).unwrap();
            for edit in [vec!["volume", "--factor", "1.2"], vec!["speed", "--factor", "1.5"], vec!["fx", "--width", "1.2"], vec!["normalize"]] {
                let mut args = vec!["sound", edit[0], &sound, &sound];
                args.extend(&edit[1..]);
                let run = Command::new(env!("CARGO_BIN_EXE_joedit")).args(&args).env("JOEDIT_HOME", home).output().unwrap();
                let said = String::from_utf8_lossy(&run.stderr);
                // (0.25 s cannot be measured: normalize leaves it to FFmpeg alone.)
                if edit[0] != "normalize" || *seconds == "4" {
                    assert!(!run.status.success() && said.contains("Nothing was changed"), "{args:?} with {home}: {said}");
                }
                assert!(fs::read(&sound).unwrap().len() >= before.len(), "{args:?} with {home} left a stump");
            }
        }
    }
}

#[test]
#[cfg(unix)]
fn not_even_a_short_sound_loses_its_end() {
    // FFmpeg that stops a moment early: while it reads a sound for joEdit, and when it does the whole edit.
    let reads = |seconds: &str| with_ffmpeg(&format!("reads-{seconds}"), &format!("case \"$*\" in *'-f f32le -') exec \"{}\" -t {seconds} \"$@\" ;; esac", *FFMPEG));
    let edits = |seconds: &str| {
        let script = "case \"$*\" in *'-i -'*|*'-f f32le -') ;; *) last=\"${@: -1}\"; set -- \"${@:1:$#-1}\" -t SECONDS \"$last\" ;; esac";
        with_ffmpeg(&format!("edits-{seconds}"), &script.replace("SECONDS", seconds))
    };
    let longer: &[&[&str]] = &[&["volume", "--factor", "1.2"], &["speed", "--factor", "1.5"], &["pitch", "--semitones", "2"]];
    let whole: &[&[&str]] = &[&["convert"], &["volume", "--factor", "0.5"], &["reverse"], &["fade", "--in", "0.01"], &["loop", "--times", "2"]];
    let cases = [("0.09", reads("0.005"), longer), ("0.09", reads("0.08"), longer), ("0.09", edits("0.005"), whole), ("0.09", edits("0.08"), whole), ("1", edits("0.1"), whole), ("1", edits("0.99"), whole)];
    for (seconds, home, commands) in cases {
        for ending in ["wav", "flac", "mp3", "ogg", "m4a"] {
            let sound = file(&format!("short.{ending}"));
            run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("sine=sample_rate=48000:duration={seconds}"), &sound]);
            let before = fs::read(&sound).unwrap();
            for edit in commands {
                let args = [&["sound", edit[0], &sound, &sound][..], &edit[1..]].concat();
                let run = Command::new(env!("CARGO_BIN_EXE_joedit")).args(&args).env("JOEDIT_HOME", &home).output().unwrap();
                let said = String::from_utf8_lossy(&run.stderr);
                assert!(!run.status.success() && said.contains("Nothing was changed"), "{args:?} with {home}: {said}");
                assert!(fs::read(&sound).unwrap() == before, "{args:?} with {home} changed the file");
            }
        }
    }
}

#[test]
#[cfg(unix)]
fn a_sound_whose_file_guesses_its_length_is_never_cut_short() {
    // An MP3 with a changing bitrate that does not say so guesses its length (here half a second less), and a piped FLAC
    // says none.
    let input = file("guess.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc=0.3*sin(2*PI*(200+300*t)*t)+0.1*random(0)*lt(mod(t\\,2)\\,1):s=44100:d=6.408", &input]);
    let (mp3, flac) = (file("guess.mp3"), file("guess.flac"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &input, "-c:a", "libmp3lame", "-q:a", "2", "-write_xing", "0", &mp3]);
    let piped = Command::new(FFMPEG.as_str()).args(["-loglevel", "error", "-i", &input, "-c:a", "flac", "-f", "flac", "-"]).output().unwrap();
    fs::write(&flac, piped.stdout).unwrap();
    assert!(probe(&mp3).unwrap().duration() < 6.0 && probe(&flac).unwrap().duration() == 0.0);
    let cut = with_ffmpeg("cut-at-6", &format!("case \"$*\" in *'-f f32le -') exec \"{}\" -t 6 \"$@\" ;; *'-i -'*) ;; *) last=\"${{@: -1}}\"; set -- \"${{@:1:$#-1}}\" -t 6 \"$last\" ;; esac", *FFMPEG));
    for sound in [&mp3, &flac] {
        let before = fs::read(sound).unwrap();
        for edit in [&["volume", "--factor", "1.2"][..], &["volume", "--factor", "0.5"], &["convert"], &["reverse"]] {
            let args = [&["sound", edit[0], sound, sound][..], &edit[1..]].concat();
            let run = Command::new(env!("CARGO_BIN_EXE_joedit")).args(&args).env("JOEDIT_HOME", &cut).output().unwrap();
            assert!(!run.status.success() && fs::read(sound).unwrap() == before, "{args:?}: {}", String::from_utf8_lossy(&run.stderr));
            ok(&[&["sound", edit[0], sound, &file("guessed.wav")][..], &edit[1..]].concat());
        }
    }
}

#[test]
fn a_part_of_a_ts_with_a_late_sound_is_in_place() {
    // The sound starts 0.6 s after the picture. (As in joEdit 4.0, FFmpeg's clock can be a block of the sound off.)
    let source = "aevalsrc=0.3*sin(2*PI*(200+300*t)*t):s=48000:d=1.37";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", source, &file("late-source.wav")]);
    let wanted = track(&file("late-source.wav")).1.remove(0);
    for (ending, codec) in [("ts", "aac"), ("mts", "aac"), ("mpg", "mp2")] {
        let video = file(&format!("late.{ending}"));
        let form: &[&str] = if ending == "mts" { &["-f", "mpegts"] } else { &[] };
        run_ffmpeg(&[&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=25:d=2.4", "-itsoffset", "0.6", "-f", "lavfi", "-i", source, "-c:a", codec, "-b:a", "192k"][..], form, &[&video]].concat());
        for (end, seconds) in [("1.3", 0.5), ("2.38", 1.17)] {
            let output = file("late-part.wav");
            let answer = ok_json(&["sound", "trim", &video, &output, "--start", "0.8", "--end", end]);
            assert!(answer["warnings"].is_null(), "{ending}: {answer}");
            let made = track(&output).1.remove(0);
            assert!((made.len() as f64 / 48000.0 - seconds).abs() < 0.03, "{ending} to {end}: {} samples", made.len());
            let off = |at: usize| made[2400..12000].iter().zip(&wanted[at + 2400..]).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>();
            let begins = (4800..19200).min_by(|a, b| off(*a).total_cmp(&off(*b))).unwrap();
            assert!((begins as f64 - 9600.0).abs() < 1700.0, "{ending} to {end} begins at sample {begins}");
        }
    }
}

#[test]
fn a_part_of_a_sound_is_whole_and_in_place() {
    // FFmpeg's own jump arrives a block late in some of these files.
    let input = file("whole-sweep.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc=0.3*sin(2*PI*(200+300*t)*t):s=48000:c=stereo:d=5", &input]);
    for (ending, codec) in [("wav", "pcm_s16le"), ("flac", "flac"), ("mkv", "aac"), ("m4a", "aac"), ("wma", "wmav2"), ("mp3", "libmp3lame")] {
        let sound = file(&format!("sweep.{ending}"));
        run_ffmpeg(&["-loglevel", "error", "-y", "-i", &input, "-c:a", codec, &sound]);
        let wanted = track(&sound).1.remove(0);
        for (from, to) in [(0.0313, 0.777), (3.1, 4.2)] {
            let output = file("part.wav");
            let plan = file("part.json");
            fs::write(&plan, serde_json::json!([{ "file": sound, "from": from, "to": to }]).to_string()).unwrap();
            for args in [vec!["sound", "trim", &sound, &output, "--start", &from.to_string(), "--end", &to.to_string()], vec!["sound", "timeline", &plan, &output]] {
                ok(&args);
                let made = track(&output).1.remove(0);
                assert!((made.len() as f64 - (to - from) * 48000.0).abs() <= 48.0, "{args:?}: {} samples", made.len());
                if ending == "wma" && from > 2.0 {
                    continue; // (its clock is a block or two off)
                }
                // (The first and the last moment fade on a timeline.) Files may round their times to 1 ms.
                let begin = (from * 48000.0) as usize;
                let part = &made[960..made.len() - 960];
                let off = (0..=96).map(|shift| part.iter().zip(&wanted[begin + 960 + shift - 48..]).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>()).fold(f64::MAX, f64::min);
                assert!(off < 0.05 * part.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>(), "{args:?}: {off}");
            }
        }
    }
    // Again and again, nothing is lost where it starts over.
    for (ending, codec) in [("flac", "flac"), ("m4a", "aac"), ("ogg", "libvorbis"), ("webm", "libopus"), ("mkv", "libvorbis")] {
        let sound = file(&format!("again.{ending}"));
        run_ffmpeg(&["-loglevel", "error", "-y", "-i", &input, "-t", "1.024", "-c:a", codec, &sound]);
        ok(&["sound", "loop", &sound, &file("again.wav"), "--times", "4"]);
        assert_eq!(track(&file("again.wav")).1[0].len(), 4 * 49152, "{ending}");
    }
    // Videos too, where a sound can start after the picture and rounds its times; and many of them in a row.
    for (ending, video, codec) in [("mkv", "libx264", "libvorbis"), ("webm", "libvpx-vp9", "libopus"), ("ts", "libx264", "aac"), ("mp4", "libx264", "aac")] {
        let clip = file(&format!("clip.{ending}"));
        let picture = ["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=25:d=1", "-itsoffset", "0.2", "-t", "1.1", "-i", &input];
        run_ffmpeg(&[&picture[..], &["-c:v", video, "-pix_fmt", "yuv420p", "-c:a", codec, &clip]].concat());
        ok(&["sound", "loop", &clip, &file("clips.mp4"), "--times", "4"]);
        ok(&["sound", "loop", &clip, &file("clips.wav"), "--times", "4"]);
        ok(&[&["sound", "concat"][..], &[clip.as_str(); 12], &[&file("clips.wav")]].concat());
        ok(&["sound", "mix", &clip, &input, &file("clips.wav")]);
    }
    // A FLAC so short that it is one block.
    let short = file("one-block.flac");
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &input, "-af", "atrim=end_sample=1234", &short]);
    ok(&["sound", "trim", &short, &file("part.wav"), "--start", "0.005", "--end", "0.02"]);
    assert_eq!(track(&file("part.wav")).1[0].len(), 720);
}

#[test]
#[cfg(unix)]
fn a_sound_that_cannot_be_read_fails_once() {
    // A file that does not say how long it is, and an FFmpeg that fails every time.
    let live = file("fails.mkv");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=duration=1", "-live", "1", &live]);
    let count = file("fails-count");
    let home = with_ffmpeg("fails", &format!("echo run >> \"{count}\"; [ $(wc -l < \"{count}\") -gt 20 ] || exit 1"));
    let run = Command::new(env!("CARGO_BIN_EXE_joedit")).args(["sound", "info", &live]).env("JOEDIT_HOME", home).output().unwrap();
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("ffmpeg failed"), "{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(fs::read_to_string(&count).unwrap().lines().count(), 1);
}

#[test]
fn a_damaged_sound_is_said_to_be_damaged() {
    // A FLAC file that was cut in half still says it lasts 4 s.
    let whole = file("whole.flac");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=d=4:a=0.2:r=48000", &whole]);
    let damaged = file("damaged.flac");
    let bytes = fs::read(&whole).unwrap();
    fs::write(&damaged, &bytes[..bytes.len() / 2]).unwrap();
    fs::write(file("damaged.json"), serde_json::json!([{ "file": damaged }]).to_string()).unwrap();
    let commands: &[&[&str]] = &[
        &["volume", &damaged, "OUT", "--factor", "1.2"], &["volume", &damaged, "OUT", "--factor", "0.5"], &["speed", &damaged, "OUT", "--factor", "1.5"], &["pitch", &damaged, "OUT", "--semitones", "5"],
        &["normalize", &damaged, "OUT"], &["fx", &damaged, "OUT", "--reverb", "room"], &["fade", &damaged, "OUT", "--in", "0.1"], &["convert", &damaged, "OUT"], &["reverse", &damaged, "OUT"],
        &["denoise", &damaged, "OUT"], &["eq", &damaged, "OUT", "--bass", "2"], &["loop", &damaged, "OUT", "--times", "2"], &["concat", &damaged, &whole, "OUT"], &["mix", &damaged, &whole, "OUT"],
        &["timeline", &file("damaged.json"), "OUT"],
    ];
    let output = file("damaged-out.wav");
    for command in commands {
        let args: Vec<&str> = command.iter().map(|arg| if *arg == "OUT" { &output[..] } else { arg }).collect();
        let answer = ok_json(&[&["sound"], &args[..]].concat());
        // Once, in the words every command uses.
        let warnings = answer["warnings"].as_array().unwrap();
        assert_eq!(warnings.len(), 1, "{command:?}: {answer}");
        assert!(warnings[0].as_str().unwrap().starts_with(&format!("\"{damaged}\" is damaged, and the result has only what could be read of it")), "{command:?}: {answer}");
    }
    // It never takes the place of the file.
    let before = fs::read(&damaged).unwrap();
    for edit in [&["volume", "--factor", "1.2"][..], &["volume", "--factor", "0.5"], &["normalize"]] {
        let run = cli(&[&["sound", edit[0], &damaged, &damaged], &edit[1..]].concat());
        assert!(run.code == 1 && run.stderr.contains("not replaced"), "{edit:?}: {} {}", run.stdout, run.stderr);
        assert!(fs::read(&damaged).unwrap() == before, "{edit:?}");
    }
    // The part that can be read is as good as any.
    let answer = ok_json(&["sound", "trim", &damaged, &output, "--start", "0", "--end", "1"]);
    assert_eq!(answer.get("warnings"), None, "{answer}");
}

#[test]
fn joined_sounds_keep_the_silence_before_a_late_one() {
    // A tone that starts 0.5 s after its picture, then another sound.
    let (video, tone, joined) = (file("late-join.mkv"), file("late-tone.wav"), file("late-joined.wav"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=d=1:r=48000", &tone]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=64x64:r=10:d=2", "-itsoffset", "0.5", "-i", &tone, "-map", "0:v", "-map", "1:a", "-c:a", "pcm_s16le", &video]);
    ok(&["sound", "concat", &video, &tone, &joined]);
    let (_, channels) = track(&joined);
    let first = channels[0].iter().position(|v| v.abs() > 0.01).unwrap();
    assert!((23990..24060).contains(&first) && channels[0].len() == 120_000, "starts at {first}, {} samples", channels[0].len());
}

#[test]
fn aac_is_whole_in_every_file_layout_and_rate() {
    for rate in [22050u32, 44100, 48000, 96000] {
        for (layout, count) in [("mono", 1), ("stereo", 2), ("5.1", 6), ("7.1", 8)] {
            // Every speaker plays its own tone and a high one (the bass speaker, the fourth, only a low one): 48 of AAC's
            // blocks of 1024 samples, and then a little more.
            let tone = |c: usize| if c == 3 { "0.1*sin(2*PI*60*t)".to_string() } else { format!("0.1*sin(2*PI*{}*t)+0.1*sin(2*PI*9000*t)", tone_of(c)) };
            let tones: Vec<String> = (0..count).map(tone).collect();
            for frames in [48 * 1024, 48 * 1024 + 300usize] {
                let input = file("grid.wav");
                let source = format!("aevalsrc={}:s={rate}:c={layout}:d=3,atrim=end_sample={frames}", tones.join("|"));
                run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &source, "-c:a", "pcm_s24le", &input]);
                let wanted = track(&input).1;
                for ending in ["aac", "m4a", "mp4", "mov", "mkv"] {
                    let (output, what) = (file(&format!("grid.{ending}")), format!("{ending}, {layout}, {rate} Hz, {frames} samples"));
                    if ending == "mkv" {
                        let codec = aac(aac_kbps(count as u32), count as u32);
                        run_ffmpeg(&[&["-loglevel", "error", "-y", "-i", &input][..], &codec.iter().map(String::as_str).collect::<Vec<_>>(), &[&output]].concat());
                    } else {
                        ok(&["sound", "convert", &input, &output]);
                    }
                    let decoded = Command::new(FFMPEG.as_str()).args(["-v", "error", "-i", &output, "-f", "null", "-"]).output().unwrap();
                    assert!(decoded.stderr.is_empty(), "{what}: {}", String::from_utf8_lossy(&decoded.stderr));
                    let (made_rate, made) = track(&output);
                    assert_eq!((made_rate, made.len()), (rate, wanted.len()), "{what}");
                    // A bare .aac cannot say that its first block comes before the sound. (The last block is always whole.)
                    let early = if ending == "aac" { 1024 } else { 0 };
                    assert_eq!(made[0].len(), (early + frames).next_multiple_of(1024), "{what}");
                    // In its place to the sample, treble and all: one sample away, the high tone alone differs by more.
                    for (c, (made, wanted)) in made.iter().zip(&wanted).enumerate() {
                        let power = |sound: &mut dyn Iterator<Item = f32>| sound.map(|v| f64::from(v).powi(2)).sum::<f64>();
                        let off = power(&mut made[early..].iter().zip(wanted).map(|(a, b)| a - b)) / power(&mut wanted.iter().copied());
                        assert!(off < 0.04, "{what}, channel {c}: {off}");
                    }
                }
            }
        }
    }
}

#[test]
fn aac_has_more_bits_for_more_channels() {
    // At least what joEdit 4.0 gave, which was FFmpeg's own choice in one place: 341 for 5.1 and 469 for 7.1.
    assert_eq!([0, 1, 2].map(aac_kbps), [192.0; 3]);
    assert!(aac_kbps(6) >= 341.0 && aac_kbps(8) >= 469.0);
}

#[test]
fn aac_keeps_what_is_heard_up_to_20_khz() {
    // (The fourth speaker of 5.1 is for the bass only.)
    let input = file("high.wav");
    for (layout, count) in [("mono", 1), ("stereo", 2), ("5.1", 6)] {
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=19000:r=48000:d=2", "-af", &format!("aformat=channel_layouts=mono,pan={layout}{}", (0..count).map(|n| format!("|c{n}=c0")).collect::<String>()), &input]);
        ok(&["sound", "convert", &input, &file("high.m4a")]);
        let level = |name: &str| track(&file(name)).1.iter().enumerate().filter(|(n, _)| *n != 3).map(|(_, samples)| 10.0 * (samples[9600..86400].iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / 76800.0).log10()).fold(f64::MAX, f64::min);
        near(level("high.m4a"), level("high.wav"), 1.0);
    }
}

#[test]
fn an_m4a_loops_without_a_gap() {
    // 1.024 s of a tone that ends where it begins.
    let input = file("loop.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc=0.3*sin(2*PI*375*t):s=48000:c=stereo:d=2,atrim=end_sample=49152", &input]);
    ok(&["sound", "convert", &input, &file("loop.m4a")]);
    let plan = file("loop.json");
    fs::write(&plan, serde_json::json!([{ "file": file("loop.m4a"), "loop": true }, { "file": file("loop.m4a"), "at": 7, "volume": 0 }]).to_string()).unwrap();
    ok(&["sound", "timeline", &plan, &file("looped.wav")]);
    let made = &track(&file("looped.wav")).1[0];
    // The same all the way: every 0.01 s, against the tone that never stops.
    let whole = strength(&made[48000..96000], 48000, 375.0);
    for start in (48000..336_000).step_by(480) {
        near(strength(&made[start..start + 640], 48000, 375.0) / whole, 1.0, 0.05);
    }
    near(strength(&made[48000..336_000], 48000, 375.0) / whole, 1.0, 0.02);
}

#[test]
fn aac_is_whole_at_every_bitrate() {
    let (input, output) = (tones("bitrates.wav", 48000, "stereo", 2, 48000), file("bitrates.m4a"));
    for kbps in [32.0, 192.0, 320.0, 512.0] {
        let codec = aac(kbps, 2);
        let mut args = vec!["-loglevel", "error", "-y", "-i", &input];
        args.extend(codec.iter().map(String::as_str));
        args.push(&output);
        run_ffmpeg(&args);
        let (_, channels) = track(&output);
        for (c, channel) in channels.iter().enumerate() {
            near(strength(&channel[9600..38400], 48000, tone_of(c)), 0.1, 0.01);
        }
    }
}

#[test]
fn pitch_takes_long_and_very_short_sounds() {
    // FFmpeg plays a sound at a whole number of samples a second, which adds up in half an hour.
    for (rate, seconds, semitones) in [("8000", 1800, "-4"), ("16000", 3600, "-9")] {
        let (input, output) = (file("long.wav"), file("long-lower.wav"));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("sine=sample_rate={rate}:duration={seconds}"), &input]);
        ok(&["sound", "pitch", &input, &output, "--semitones", semitones]);
        assert_eq!(probe(&output).unwrap().duration(), f64::from(seconds));
    }
    for frames in [7, 23] {
        let input = tones("few.wav", 48000, "stereo", 2, frames);
        ok(&["sound", "pitch", &input, &file("few-higher.wav"), "--semitones", "3"]);
        assert_eq!(track(&file("few-higher.wav")).1[0].len(), frames);
        // (denoise measures at 16 kHz, where so little sound becomes nothing.)
        let input = tones("few-slow.wav", 22050, "stereo", 2, frames);
        ok(&["sound", "denoise", &input, &file("few-clean.wav")]);
        let clean = track(&file("few-clean.wav")).1;
        assert!(clean[0].len() == frames && clean[0].iter().any(|v| v.abs() > 0.001), "{clean:?}");
    }
}

#[test]
fn normalize_makes_percussion_as_loud_as_asked() {
    // Four hits a second, each gone in a moment.
    let input = file("hits.wav");
    for (hz, fade) in [(95, 60), (440, 60), (1000, 60), (440, 30)] {
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("aevalsrc=0.85*cos(2*PI*{hz}*mod(t\\,0.25))*exp(-{fade}*mod(t\\,0.25)):s=48000:d=4"), "-c:a", "pcm_s24le", &input]);
        let answer = ok_json(&["sound", "normalize", &input, &file("hits-loud.wav")]);
        assert!(answer["after"].as_f64().unwrap() >= -14.5, "{hz} Hz, {fade}: {answer}");
        assert!(lufs_and_peak(&file("hits-loud.wav")).1 <= -1.5, "{answer}");
    }
}

#[test]
fn normalize_keeps_a_loud_bass_note_clean() {
    let input = file("bass.wav");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc=0.3*sin(2*PI*45*t)+0.05*sin(2*PI*1000*t):s=48000:d=4", "-c:a", "pcm_s24le", &input]);
    ok_json(&["sound", "normalize", &input, &file("bass-loud.wav"), "--lufs", "-10"]);
    let (_, channels) = track(&file("bass-loud.wav"));
    let note = &channels[0][48000..144_000];
    let added: f64 = (2..8).map(|n| strength(note, 48000, 45.0 * f64::from(n)).powi(2)).sum::<f64>().sqrt();
    assert!(added < 0.02 * strength(note, 48000, 45.0), "{added}");
}

#[test]
fn the_true_peak_is_the_one_listen_loudness_measures() {
    // A tone with a burst of the hardest sound there is: every sample at the top, up or down as it comes.
    for seed in 0..6u32 {
        let mut state = seed * 7919 + 1;
        let sound: Vec<f32> = (0..144_000)
            .map(|n| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if (48000..48200).contains(&n) { if state >> 31 == 0 { 0.85 } else { -0.85 } } else { 0.02 * (n as f32 * 0.04).sin() }
            })
            .collect();
        let input = file(&format!("burst-{seed}.wav"));
        sound::write_wav(&input, &[sound], 48000).unwrap();
        for kind in ["wav", "m4a"] {
            let output = file(&format!("burst-{seed}-loud.{kind}"));
            let answer = ok_json(&["sound", "normalize", &input, &output]);
            let measured = ok_json(&["listen", "loudness", &output])["peak"].as_f64().unwrap();
            assert!(measured <= -1.5, "{kind}, {seed}: {measured}");
            near(answer["peak"].as_f64().unwrap(), measured, 0.11);
        }
    }
}

#[test]
fn a_hit_at_the_very_end_is_kept() {
    for frames in [48000, 48001, 48049, 48191, 48239] {
        for before in [1, 48] {
            let mut sound = vec![0.0f32; frames];
            sound[frames - before] = 0.8;
            sound::write_wav(&file("last-hit.wav"), &[sound], 48000).unwrap();
            for speed in [0.5, 0.75, 1.25, 1.5, 2.0] {
                ok(&["sound", "speed", &file("last-hit.wav"), &file("last-hit-fast.wav"), "--factor", &speed.to_string()]);
                let made = &track(&file("last-hit-fast.wav")).1[0];
                let (at, top) = made.iter().enumerate().fold((0, 0.0f32), |most, (n, v)| if v.abs() > most.1 { (n, v.abs()) } else { most });
                assert!(top > 0.7, "{frames} samples, {before} from the end, at {speed}: {top}");
                assert!((at as f64 - (frames - before) as f64 / speed).abs() < 60.0, "{frames} samples, {before} from the end, at {speed}: it is at {at}");
            }
        }
    }
}

#[test]
fn a_sound_is_too_short_to_measure_by_its_own_length() {
    // 38399 samples of 96000 a second are just under 0.4 s, and would be 0.4 s at 48000.
    for (frames, measured) in [(38399, false), (38400, true)] {
        let answer = ok_json(&["sound", "normalize", &tones("almost.wav", 96000, "mono", 1, frames), &file("almost-loud.wav")]);
        assert_eq!(answer["reached"], measured, "{frames}: {answer}");
    }
}

#[test]
fn a_mix_is_exactly_as_long_as_its_sounds() {
    let (long, loops) = (file("mix-1s.wav"), file("mix-loop.wav"));
    sound::write_wav(&long, &[vec![0.05; 48000]], 48000).unwrap();
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=duration=2:sample_rate=48000", &loops]);
    let timeline = |clips: serde_json::Value| {
        fs::write(file("mix-exact.json"), clips.to_string()).unwrap();
        ok(&["sound", "timeline", &file("mix-exact.json"), &file("mix-exact.wav")]);
        track(&file("mix-exact.wav")).1[0].len()
    };
    // A loop stops with the last clip that plays once, also when it is longer itself; then its room rings out (0.708 s).
    assert_eq!(timeline(serde_json::json!([{ "file": long }, { "file": loops, "loop": true, "reverb": "room" }])), 48000 + 33984);
    assert_eq!(timeline(serde_json::json!([{ "file": loops, "loop": true }])), 96000);
    // One that starts after that plays once.
    assert_eq!(timeline(serde_json::json!([{ "file": long }, { "file": loops, "loop": true, "at": 1.5 }])), 72000 + 96000);
    // To the sample, however short.
    for frames in [1, 7, 48, 333] {
        assert_eq!(timeline(serde_json::json!([{ "file": long, "from": 0.25, "to": 0.25 + frames as f64 / 48000.0 }])), frames);
        sound::write_wav(&file("mix-tiny.wav"), &[vec![0.05; frames]], 48000).unwrap();
        assert_eq!(timeline(serde_json::json!([{ "file": file("mix-tiny.wav") }])), frames);
    }
}

#[test]
fn a_mix_of_many_short_clips_keeps_to_its_disk() {
    // 180 cuts just too short to go to the disk at once: 1.3 GB of samples, of which 1.05 GB may be kept.
    let input = file("cuts.flac");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=sample_rate=48000:duration=40", "-ac", "2", &input]);
    let clips: Vec<_> = (0..180).map(|n| serde_json::json!({ "file": input, "from": f64::from(n) / 10.0, "to": f64::from(n) / 10.0 + 19.75, "at": n * 20, "role": "effect", "volume": 0.5 })).collect();
    fs::write(file("cuts.json"), serde_json::json!(clips).to_string()).unwrap();
    let most = most_temporary("temporary-cuts", &["sound", "timeline", &file("cuts.json"), &file("cuts-mix.flac")]);
    assert!((900.0..1001.0).contains(&most), "{most} MB");
}

#[test]
fn fast_speech_keeps_its_rhythm() {
    // Syllables: a buzz that starts hard, 50 to 130 ms long, with 30 to 130 ms between them, for 12 s.
    let mut random = 7u32;
    let mut next = || {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(random >> 16) / 65536.0
    };
    let mut speech = Vec::new();
    while speech.len() < 48000 * 12 {
        let (length, pause, loud) = (2400 + (next() * 3840.0) as usize, 1440 + (next() * 4800.0) as usize, 0.1 + 0.3 * next());
        speech.extend((0..length).map(|n| {
            let t = n as f64 / 48000.0;
            let buzz: f64 = (1..30).map(|k| (2.0 * std::f64::consts::PI * 140.0 * f64::from(k) * t).cos() / f64::from(k)).sum();
            (loud * buzz / 4.0 * (1.0 - n as f64 / length as f64)) as f32
        }));
        speech.extend(std::iter::repeat_n(0.0f32, pause));
    }
    sound::write_wav(&file("syllables.wav"), &[speech.clone()], 48000).unwrap();
    for factor in [1.5, 2.0] {
        ok(&["sound", "speed", &file("syllables.wav"), &file("syllables-fast.wav"), "--factor", &factor.to_string()]);
        let made = track(&file("syllables-fast.wav")).1.remove(0);
        let levels = |sound: &[f32], step: usize| sound.chunks_exact(step).map(|part| (part.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / step as f64).sqrt()).collect::<Vec<_>>();
        let (before, after) = (levels(&speech, (960.0 * factor) as usize), levels(&made, 960));
        let count = before.len().min(after.len()) as f64;
        let mean = |levels: &[f64]| levels.iter().take(count as usize).sum::<f64>() / count;
        let (a, b) = (mean(&before), mean(&after));
        let sum = |f: &dyn Fn(f64, f64) -> f64| before.iter().zip(&after).map(|(x, y)| f(x - a, y - b)).sum::<f64>();
        let alike = sum(&|x, y| x * y) / (sum(&|x, _| x * x) * sum(&|_, y| y * y)).sqrt();
        assert!(alike > 0.97, "{factor}: {alike}");
    }
}
