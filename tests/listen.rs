//! Listen: hearing for AI agents. Pictures of sound, loudness, silences, beats, tonal balance and energy,
//! subtitles, transcripts (Parakeet, Whisper), sound search (CLAP) and who speaks when. Run with: cargo test --test listen

mod common;

use common::*;
use joedit::areas::listen::hearing_model;
use joedit::core::shared::{json, probe};
use regex::Regex;
use std::fs;
use std::path::Path;

#[test]
fn subtitles_turns_a_transcript_into_srt_and_vtt_files() {
    let words = json!({ "words": [
        { "word": "Hello", "start": 0.5, "end": 0.9 }, { "word": "there.", "start": 1.0, "end": 1.4 },
        { "word": "Second", "start": 3.0, "end": 3.5 }, { "word": "line", "start": 3.6, "end": 4.0 },
    ] });
    fs::write(file("sub-words.json"), words.to_string()).unwrap();
    let result = ok_json(&["listen", "subtitles", &file("sub-words.json"), &file("subs.srt")]);
    assert_eq!(result["lines"], 2);
    let srt = fs::read_to_string(file("subs.srt")).unwrap();
    let expected = Regex::new(r"^1\n00:00:00,500 --> 00:00:01,700\nHello there\.\n\n2\n00:00:03,000 --> 00:00:04,300\nSecond line\n").unwrap();
    assert!(expected.is_match(&srt), "{srt}");
    ok(&["listen", "subtitles", &file("sub-words.json"), &file("subs.vtt")]);
    let vtt = fs::read_to_string(file("subs.vtt")).unwrap();
    assert!(Regex::new(r"^WEBVTT\n\n00:00:00\.500 --> ").unwrap().is_match(&vtt), "{vtt}");
    // .txt is the plain text, a cue per line.
    ok(&["listen", "subtitles", &file("sub-words.json"), &file("subs.txt")]);
    assert_eq!(fs::read_to_string(file("subs.txt")).unwrap(), "Hello there.\nSecond line\n");
    assert_eq!(cli(&["listen", "subtitles", &file("sub-words.json"), &file("subs.json")]).code, 1);
}

#[test]
fn subtitle_lines_count_characters_like_javascript() {
    // An emoji is 2 UTF-16 units in JavaScript's .length: "😀😀😀😀 abc" is 12 long, over --max-chars 10,
    // so it is shown on two lines (one cue); at 12 it fits on one.
    let words = json!({ "words": [
        { "word": "😀😀😀😀", "start": 0.0, "end": 0.4 }, { "word": "abc", "start": 0.5, "end": 0.9 },
    ] });
    fs::write(file("emoji-words.json"), words.to_string()).unwrap();
    let text_lines = |srt: &str| fs::read_to_string(file(srt)).unwrap().lines().skip(2).take_while(|l| !l.is_empty()).count();
    let result = ok_json(&["listen", "subtitles", &file("emoji-words.json"), &file("emoji.srt"), "--max-chars", "10"]);
    assert_eq!((result["lines"].as_u64(), text_lines("emoji.srt")), (Some(1), 2));
    let result = ok_json(&["listen", "subtitles", &file("emoji-words.json"), &file("emoji.srt"), "--max-chars", "12"]);
    assert_eq!((result["lines"].as_u64(), text_lines("emoji.srt")), (Some(1), 1));
}

#[test]
fn subtitles_break_at_phrases_join_tiny_cues_and_stay_up_a_second() {
    // Even timing, one sentence of 14 words with a comma in it, then a lone "Yes." right after.
    let text = "Today we are going to talk about video editing, which is the art of telling stories. Yes.";
    let words: Vec<serde_json::Value> =
        text.split(' ').enumerate().map(|(n, w)| json!({ "word": w, "start": n as f64 * 0.3, "end": n as f64 * 0.3 + 0.25 })).collect();
    fs::write(file("phrase-words.json"), json!({ "words": words }).to_string()).unwrap();
    ok(&["listen", "subtitles", &file("phrase-words.json"), &file("phrase.srt"), "--max-chars", "32"]);
    let srt = fs::read_to_string(file("phrase.srt")).unwrap();
    let cues: Vec<&str> = srt.split("\n\n").filter(|c| !c.trim().is_empty()).collect();
    // Each cue: at most two lines of 32, and at least 1 s on screen.
    let stamp = Regex::new(r"(\d\d):(\d\d):(\d\d),(\d\d\d)").unwrap();
    for cue in &cues {
        let lines: Vec<&str> = cue.lines().collect();
        assert!(lines.len() <= 4 && lines[2..].iter().all(|l| l.encode_utf16().count() <= 32), "{cue}");
        let times: Vec<f64> = stamp
            .captures_iter(lines[1])
            .map(|c| c[1].parse::<f64>().unwrap() * 3600.0 + c[2].parse::<f64>().unwrap() * 60.0 + c[3].parse::<f64>().unwrap() + c[4].parse::<f64>().unwrap() / 1000.0)
            .collect();
        assert!(times[1] - times[0] >= 0.99, "{cue}");
    }
    // The one-word "Yes." is not a cue of its own, and the sentence breaks after "editing," (the comma).
    assert!(!cues.iter().any(|c| c.lines().skip(2).collect::<Vec<_>>().join(" ") == "Yes."), "{srt}");
    assert!(cues[0].lines().skip(2).collect::<Vec<_>>().join(" ").ends_with("editing,"), "{srt}");
}

#[test]
fn speakers_keeps_every_field_of_the_given_words() {
    if !has_model("speakers") {
        return skip("speakers model not installed");
    }
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=220:duration=3", &file("hum.wav")]);
    let transcript = json!({
        "language": "en",
        "text": "One two three",
        "words": [
            { "word": "One", "start": 0.2, "end": 0.8, "confidence": 0.91, "id": 7 },
            { "word": "two", "start": 0.9, "end": 1.5, "confidence": 0.5, "id": 8 },
            { "word": "three", "start": 1.6, "end": 2.4, "confidence": 0.75, "id": 9, "note": "kept" },
        ],
        "segments": [{ "start": 0.2, "end": 2.4, "text": "One two three" }],
    });
    fs::write(file("hum-words.json"), transcript.to_string()).unwrap();
    ok_json(&["listen", "speakers", &file("hum.wav"), &file("hum-speakers.json"), "--transcript", &file("hum-words.json")]);
    let saved: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("hum-speakers.json")).unwrap()).unwrap();
    let words = saved["words"].as_array().unwrap();
    assert_eq!(words.len(), 3);
    for (word, given) in words.iter().zip(transcript["words"].as_array().unwrap()) {
        for (key, value) in given.as_object().unwrap() {
            assert_eq!(&word[key], value, "{key} in {word}");
        }
        assert_eq!(word["speaker"], "S1");
    }
    assert_eq!(saved["language"], "en");
}

#[test]
fn wave_and_spectrum_make_pictures() {
    setup();
    ok(&["listen", "wave", &file("gap.wav"), &file("wave.png"), "--width", "800", "--height", "200"]);
    ok(&["listen", "spectrum", &file("in.mp4"), &file("spectrum.png")]);
    let wave = probe(&file("wave.png")).unwrap();
    assert_eq!((wave.streams[0].width, wave.streams[0].height, wave.streams[0].codec_name.as_str()), (800, 224, "png"));
    assert!(probe(&file("spectrum.png")).unwrap().streams[0].width >= 1200);
}

#[test]
fn loudness_measures_and_judges_the_sound() {
    setup();
    let quiet = ok_json(&["listen", "loudness", &file("gap.wav")]);
    assert!(quiet["lufs"].as_f64().unwrap() < -20.0);
    assert!(quiet["verdict"].as_str().unwrap().contains("too quiet"));
    assert!(quiet["issues"][0]["fix"].as_str().unwrap().contains("sound normalize"));
    // After normalize it should be near -14 LUFS and judged good.
    ok(&["sound", "normalize", &file("gap.wav"), &file("gap-normal.wav")]);
    let normal = ok_json(&["listen", "loudness", &file("gap-normal.wav")]);
    let lufs = normal["lufs"].as_f64().unwrap();
    assert!((lufs + 14.0).abs() < 1.5, "lufs {lufs}");
    assert_eq!(normal["verdict"], "good");
}

#[test]
fn silences_finds_the_gap() {
    setup();
    let result = ok_json(&["listen", "silences", &file("gap.wav")]);
    assert_eq!(result["count"], 1);
    near(result["silences"][0]["start"].as_f64().unwrap(), 2.0, 0.1);
    near(result["silences"][0]["end"].as_f64().unwrap(), 5.0, 0.1);
}

#[test]
fn beats_finds_120_bpm_in_a_click_track() {
    setup();
    let result = ok_json(&["listen", "beats", &file("click120.wav")]);
    let bpm = result["bpm"].as_f64().unwrap();
    assert!((bpm - 120.0).abs() <= 3.0, "bpm {bpm}");
    assert!(result["count"].as_u64().unwrap() >= 14);
    // Beats should land on the clicks (every 0.5s).
    for time in result["beats"].as_array().unwrap().iter().map(|t| t.as_f64().unwrap()) {
        let off_by = (time - (time * 2.0).round() / 2.0).abs();
        assert!(off_by < 0.06, "beat at {time} is not on a click");
    }
}

#[test]
fn beats_finds_downbeats_the_click_tracks_loud_first_click_of_each_bar() {
    // 120 BPM, the first click of every 4 is a loud low thump: downbeats every 2 seconds, from the start.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi",
        "-i", "aevalsrc='0.4*sin(2*PI*1000*t)*lt(mod(t,0.5),0.03)+0.9*sin(2*PI*60*t)*lt(mod(t,2),0.08)':s=44100:d=8",
        &file("bars120.wav"),
    ]);
    let result = ok_json(&["listen", "beats", &file("bars120.wav")]);
    assert!(result["bars"].as_u64().unwrap() >= 3, "{result}");
    for time in result["downbeats"].as_array().unwrap().iter().map(|t| t.as_f64().unwrap()) {
        assert!((time - (time / 2.0).round() * 2.0).abs() < 0.08, "downbeat at {time}");
    }
}

// Low hum for 3 seconds, then a bright tone joins (a "drop"). Made once: two tests read it at the same time, and
// writing it again under one of them handed it a half-written file (no drop in it).
fn make_drop() {
    static DROP: std::sync::Once = std::sync::Once::new();
    DROP.call_once(|| {
        run_ffmpeg(&[
            "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=f=60:d=6", "-f", "lavfi", "-i", "sine=f=4000:d=3",
            "-filter_complex", "[1]adelay=3000|3000,volume=4[b];[0][b]amix=inputs=2:duration=first", &file("drop.wav"),
        ]);
    });
}

#[test]
fn bands_describe_tonal_balance() {
    setup();
    make_drop();
    let bands = ok_json(&["listen", "bands", &file("drop.wav"), "--reference", &file("click120.wav")]);
    assert!(bands["bands"]["63 Hz"].as_f64().unwrap() > bands["bands"]["1 kHz"].as_f64().unwrap(), "{bands}");
    assert!(bands["difference"].get("4 kHz").is_some(), "{bands}");
}

#[test]
fn energy_finds_where_it_gets_loud() {
    make_drop();
    let energy = ok_json(&["listen", "energy", &file("drop.wav")]);
    let jumps = energy["jumps"].as_array().unwrap();
    assert!(jumps.iter().any(|j| (j["time"].as_f64().unwrap() - 3.0).abs() < 0.3), "{}", energy["jumps"]);
}

#[test]
fn beats_needs_at_least_3_seconds() {
    setup();
    // (The TypeScript test cut it with `sound trim`; ffmpeg does the same here while the sound area is being written.)
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("click120.wav"), "-t", "2", &file("short.wav")]);
    assert_eq!(cli(&["listen", "beats", &file("short.wav")]).code, 1);
}

#[test]
fn speakers_tells_two_voices_apart_sentence_by_sentence() {
    if !has_whisper() || !has_model("speakers") || !cfg!(target_os = "macos") {
        return skip("whisper/speakers model missing (or not macOS)");
    }
    let lines = [
        ("Daniel", "Welcome back to the show. Today we are talking about editing video."),
        ("Samantha", "Thanks for having me. I have been looking forward to this."),
        ("Daniel", "Let's start with the basics. What does your workflow look like?"),
    ];
    for (n, (voice, text)) in lines.iter().enumerate() {
        let status = std::process::Command::new("say").args(["-v", voice, "-o", &file(&format!("talk{n}.aiff")), text]).status().unwrap();
        assert!(status.success());
    }
    let (a, b, c) = (file("talk0.aiff"), file("talk1.aiff"), file("talk2.aiff"));
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &a, "-i", &b, "-i", &c, "-filter_complex", "concat=n=3:v=0:a=1", &file("talk.wav")]);
    let result = ok_json(&["listen", "speakers", &file("talk.wav"), &file("talk.json")]);
    let names: Vec<&str> = result["speakers"].as_array().unwrap().iter().map(|s| s["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["S1", "S2"]);
    let saved: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("talk.json")).unwrap()).unwrap();
    let mut order: Vec<&str> = Vec::new();
    for segment in saved["segments"].as_array().unwrap() {
        let speaker = segment["speaker"].as_str().unwrap();
        if order.last() != Some(&speaker) {
            order.push(speaker);
        }
    }
    assert_eq!(order, ["S1", "S2", "S1"]);
    assert!(saved["words"].as_array().unwrap().iter().all(|w| w["speaker"].is_string()));
}

#[test]
fn find_hears_where_a_sound_is_and_skips_silence() {
    if !has_model("sounds") {
        return skip("sounds model not installed");
    }
    ok(&["sound", "sfx", &file("boom.wav"), "--type", "boom"]);
    ok(&["sound", "sfx", &file("ding.wav"), "--type", "ding"]);
    // boom 0-4 s, silence 4-8 s, ding 8-12 s
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-i", &file("boom.wav"), "-i", &file("ding.wav"), "-filter_complex",
        "[0]aresample=48000,apad=whole_dur=8[a];[1]aresample=48000,apad=whole_dur=4[b];[a][b]concat=n=2:v=0:a=1", "-ac", "1", &file("scene.wav"),
    ]);
    let bell = ok_json(&["listen", "find", &file("scene.wav"), "--query", "bell", "--top", "1"]);
    assert!(bell["matches"][0]["start"].as_f64().unwrap() >= 6.0 && bell["matches"][0]["score"].as_f64().unwrap() > 0.3, "{bell}");
    let boom = ok_json(&["listen", "find", &file("scene.wav"), "--query", "explosion", "--top", "1"]);
    assert!(boom["matches"][0]["end"].as_f64().unwrap() <= 6.0, "{boom}");
    assert!(boom["searched"].as_u64().unwrap() < 6, "the silent windows are skipped");
}

#[test]
fn transcribe_gives_words_with_times() {
    if !has_whisper() || !cfg!(target_os = "macos") {
        return skip("whisper model not installed (or not macOS)");
    }
    let status = std::process::Command::new("say").args(["-o", &file("speech.aiff"), "Hello world. This is a test."]).status().unwrap();
    assert!(status.success());
    let result = ok_json(&["listen", "transcribe", &file("speech.aiff"), &file("speech.json")]);
    assert!(result["text"].as_str().unwrap().to_lowercase().contains("hello"), "{result}");
    assert!(result["words"].as_u64().unwrap() >= 5, "{result}");
    // .txt is the plain text.
    ok(&["listen", "transcribe", &file("speech.aiff"), &file("speech.txt")]);
    let text = fs::read_to_string(file("speech.txt")).unwrap();
    assert!(text.to_lowercase().contains("hello") && !text.contains('{'), "{text}");
    // The transcript says how long the file it was made from is (so a cut version is noticed).
    let saved: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("speech.json")).unwrap()).unwrap();
    let length = joedit::core::shared::probe(&file("speech.aiff")).unwrap().duration();
    assert!((saved["duration"].as_f64().unwrap() - length).abs() < 0.01, "{}", saved["duration"]);
}

// ---------- v3 audit fixes ----------

// macOS speech (the voice tests' source), `seconds` long or more: a paragraph said `times` times with pauses.
fn spoken(name: &str, times: usize) -> String {
    let text = "Okay, welcome back to the channel. Today we are going to fix a broken motor. The first thing you need is a meter. Let's get started.";
    let status = std::process::Command::new("say").args(["-o", &file(&format!("{name}-once.aiff")), text]).status().unwrap();
    assert!(status.success());
    let once = file(&format!("{name}-once.aiff"));
    let mut args: Vec<String> = ["-loglevel", "error", "-y"].map(String::from).to_vec();
    for _ in 0..times {
        args.extend(["-i".to_string(), once.clone()]);
    }
    let parts: String = (0..times).map(|n| format!("[{n}:a]aresample=16000,apad=pad_dur=0.8[p{n}];")).collect();
    let labels: String = (0..times).map(|n| format!("[p{n}]")).collect();
    args.extend(["-filter_complex".to_string(), format!("{parts}{labels}concat=n={times}:v=0:a=1"), "-ac".to_string(), "1".to_string(), file(&format!("{name}.wav"))]);
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    run_ffmpeg(&refs);
    file(&format!("{name}.wav"))
}

#[test]
fn transcribe_hears_no_words_in_tones_music_and_noise() {
    if !has_whisper() {
        return skip("whisper model not installed");
    }
    setup();
    // A steady tone (in.mp4), beeps, and pink noise: Whisper used to write "I'm sorry.", "you" or "Thank you." here.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*1000*t)*lt(mod(t,0.71),0.1)':s=16000:d=12", &file("beeps.wav")]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=c=pink:a=0.1:d=12:r=16000", &file("pink.wav")]);
    for sound in [file("in.mp4"), file("beeps.wav"), file("pink.wav")] {
        let result = ok_json(&["listen", "transcribe", &sound, &file("nothing.json")]);
        assert_eq!(result["words"], 0, "{sound}: {result}");
        assert!(result["note"].as_str().unwrap().contains("No speech"), "{result}");
    }
    // Burning captions of nothing says so, instead of burning an invented word.
    let run = cli(&["video", "captions", &file("in.mp4"), &file("x.mp4")]);
    assert!(run.code == 1 && run.stderr.contains("No speech"), "{}", run.stderr);
}

#[test]
fn transcribe_reads_long_sound_window_after_window_without_losing_or_repeating_sentences() {
    if !has_whisper() || !cfg!(target_os = "macos") {
        return skip("whisper model not installed (or not macOS)");
    }
    // About 80 s: the paragraph 9 times, so sentences fall across the 30 s windows.
    let sound = spoken("long-talk", 9);
    ok(&["listen", "transcribe", &sound, &file("long-talk.json")]);
    let saved: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("long-talk.json")).unwrap()).unwrap();
    let words = saved["words"].as_array().unwrap();
    let starts: Vec<f64> = words.iter().map(|w| w["start"].as_f64().unwrap()).collect();
    assert!(starts.windows(2).all(|w| w[1] >= w[0]), "times go backwards");
    let text: String = words.iter().map(|w| w["word"].as_str().unwrap().to_lowercase()).collect::<Vec<_>>().join(" ");
    let text = Regex::new(r"[^a-z ]").unwrap().replace_all(&text, "").to_string();
    for phrase in ["welcome back to the channel", "fix a broken motor", "first thing you need is a meter"] {
        assert_eq!(text.matches(phrase).count(), 9, "{phrase}: {text}");
    }
}

#[test]
fn transcribe_finds_the_language_from_the_speech_not_a_noisy_intro() {
    if !has_whisper() || !cfg!(target_os = "macos") {
        return skip("whisper model not installed (or not macOS)");
    }
    let talk = spoken("intro-talk", 1);
    // 35 s of loud pink noise first (it used to be heard as "nn", Norwegian Nynorsk).
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=c=pink:a=0.1:d=35:r=16000", "-i", &talk,
        "-filter_complex", "[0][1]concat=n=2:v=0:a=1", &file("noisy-intro.wav"),
    ]);
    let result = ok_json(&["listen", "transcribe", &file("noisy-intro.wav"), &file("noisy-intro.json")]);
    assert_eq!(result["language"], "en", "{result}");
    assert!(result["text"].as_str().unwrap().to_lowercase().contains("broken motor"), "{result}");
    // The note says where there was no speech (not "a stretch of 30 s").
    let note = result["note"].as_str().unwrap_or_default();
    assert!(note.starts_with("No speech in 0-") || !has_model("speaker-turns"), "{result}"); // (that model tells speech from noise)
}

#[test]
fn beats_finds_no_beat_in_silence_and_follows_a_tempo_change() {
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "8", &file("quiet.wav")]);
    let silent = ok_json(&["listen", "beats", &file("quiet.wav")]);
    assert_eq!((silent["bpm"].as_f64(), silent["count"].as_u64()), (Some(0.0), Some(0)), "{silent}");
    assert!(silent["note"].as_str().unwrap().contains("silent"), "{silent}");
    // Speech-like sound without a pulse (noise bursts at random-ish times): no beat.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='random(0)*0.5*gt(sin(2*PI*0.37*t)*sin(2*PI*1.13*t)*sin(2*PI*2.71*t),0.1)':s=11025:d=12", &file("bursts.wav")]);
    let loose = ok_json(&["listen", "beats", &file("bursts.wav")]);
    assert!(loose["confidence"].as_f64().unwrap() < 0.15 && loose["count"] == 0, "{loose}");
    // 104 BPM for 10 s, then 135 BPM: the beats follow the change.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi",
        "-i", "aevalsrc='0.8*sin(2*PI*1000*t)*if(lt(t,10),lt(mod(t,60/104),0.03),lt(mod(t-10,60/135),0.03))':s=44100:d=20",
        &file("speedup.wav"),
    ]);
    let result = ok_json(&["listen", "beats", &file("speedup.wav")]);
    assert!(result["confidence"].as_f64().unwrap() > 0.3, "{result}");
    assert!(result["tempo"].as_array().unwrap().iter().any(|t| (t[1].as_f64().unwrap() - 135.0).abs() < 3.0), "{result}");
    let clicks: Vec<f64> = (0..18).map(|k| k as f64 * 60.0 / 104.0).chain((0..23).map(|k| 10.0 + k as f64 * 60.0 / 135.0)).collect();
    let late: Vec<f64> = result["beats"].as_array().unwrap().iter().map(|b| b.as_f64().unwrap()).filter(|b| *b > 11.0).collect();
    assert!(late.len() >= 18, "{result}");
    for beat in late {
        let off = clicks.iter().map(|c| (c - beat).abs()).fold(f64::INFINITY, f64::min);
        assert!(off < 0.05, "beat at {beat} is {off} s from a click");
    }
}

#[test]
fn loudness_of_short_sounds_bands_of_silence_and_energy_of_long_sounds() {
    setup();
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=f=1000:d=0.1", "-af", "volume=-12dB", &file("blip.wav")]);
    let blip = ok_json(&["listen", "loudness", &file("blip.wav")]);
    assert!(blip["verdict"].as_str().unwrap().contains("too short"), "{blip}");
    assert!(blip["peak"].as_f64().unwrap() > -35.0 && blip["rms"].is_number(), "{blip}");
    // A video without sound: a clear message, not an ffmpeg error.
    let run = cli(&["listen", "loudness", &file("silent.mp4")]);
    assert!(run.code == 1 && run.stderr.contains("No audio"), "{}", run.stderr);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", "300", &file("long-quiet.wav")]);
    let bands = ok_json(&["listen", "bands", &file("long-quiet.wav")]);
    assert_eq!((bands["verdict"].as_str(), bands["strongest"].is_null()), (Some("silent"), true), "{bands}");
    // 5 minutes at the default 0.1 s would be 3000 numbers per list: at most 1200.
    let energy = ok_json(&["listen", "energy", &file("long-quiet.wav")]);
    assert!(energy["full"].as_array().unwrap().len() <= 1200 && energy["note"].is_string(), "{}", energy["every"]);
}

#[test]
fn hear_describes_a_sound_stretch_by_stretch() {
    setup();
    let folder = file("heard");
    let result = ok_json(&["listen", "hear", &file("gap.wav"), "--output", &folder]);
    assert!(Path::new(result["wave"].as_str().unwrap()).exists());
    assert_eq!(result["silences"][0]["start"], 2);
    assert!(result["loudness"]["lufs"].as_f64().unwrap() < 0.0, "{result}");
    assert!(result["beats"].is_object(), "{result}");
    // 2 s of tone, the silence, then tone again: the silence is its own stretch, between two that sound.
    let stretches = result["sounds"].as_array().unwrap();
    assert_eq!(stretches.len(), 3, "{result}");
    assert_eq!((&stretches[1]["start"], &stretches[1]["end"], &stretches[1]["kind"]), (&serde_json::json!(2), &serde_json::json!(4), &serde_json::json!("silence")), "{result}");
    assert_ne!(stretches[0]["kind"], "silence");
    near(result["shares"]["silence"].as_f64().unwrap(), 0.29, 0.01);
    if !has_model("sounds") {
        assert_eq!(stretches[0]["kind"], "sound");
        assert!(result["notUsed"].as_str().unwrap().contains("sounds"), "{result}");
    }
    // A video's sound too; a picture has none.
    let video = ok_json(&["listen", "hear", &file("in.mp4"), "--output", &file("heard-video"), "--window", "1"]);
    assert_eq!(video["every"], 1);
    let picture = cli(&["listen", "hear", &file("in.png")]);
    assert_eq!(picture.code, 1);
    assert!(picture.stderr.contains("look watch"), "{}", picture.stderr);
}

#[test]
fn hear_writes_down_the_speech_and_names_it() {
    if !has_whisper() || !has_model("sounds") || !cfg!(target_os = "macos") {
        return skip("whisper or sounds model not installed (or not macOS)");
    }
    let speech = spoken("hear-talk", 1);
    let result = ok_json(&["listen", "hear", &speech, "--output", &file("heard-talk")]);
    assert_eq!(result["sounds"][0]["kind"], "speech", "{result}");
    assert!(result["shares"]["speech"].as_f64().unwrap() > 0.5, "{result}");
    let transcript = &result["transcript"];
    assert_eq!(transcript["language"], "en", "{result}");
    assert!(transcript["segments"][0]["text"].as_str().unwrap().to_lowercase().contains("welcome"), "{result}");
    assert!(Path::new(transcript["file"].as_str().unwrap()).exists());
}

#[test]
fn hear_covers_short_sounds_sound_that_ends_early_and_refuses_tiny_windows() {
    setup();
    // A file ffprobe cannot read says so; it is not "no sound".
    fs::write(file("broken.wav"), "not a sound").unwrap();
    let broken = cli(&["listen", "hear", &file("broken.wav")]);
    assert_eq!(broken.code, 1);
    assert!(!broken.stderr.contains("has no sound") && broken.stderr.contains("Cannot read"), "{}", broken.stderr);
    for window in ["0", "0.1"] {
        let run = cli(&["listen", "hear", &file("gap.wav"), "--window", window]);
        assert_eq!(run.code, 1);
        assert!(run.stderr.contains("--window"), "{}", run.stderr);
    }
    // 30 ms of sound is one stretch.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.03", &file("hear-blip.wav")]);
    let blip = ok_json(&["listen", "hear", &file("hear-blip.wav"), "--output", &file("heard-blip")]);
    assert_eq!(blip["sounds"].as_array().unwrap().len(), 1, "{blip}");
    // 4 s of picture with 2 s of sound: the rest is silence, and the shares add up to all of it.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:d=4", "-f", "lavfi", "-i", "sine=frequency=300:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("sound-ends.mp4"),
    ]);
    let ends = ok_json(&["listen", "hear", &file("sound-ends.mp4"), "--output", &file("heard-ends"), "--window", "1"]);
    let stretches = ends["sounds"].as_array().unwrap();
    let last = &stretches[stretches.len() - 1];
    assert_eq!((&last["kind"], &last["end"]), (&serde_json::json!("silence"), &ends["duration"]), "{ends}");
    near(last["start"].as_f64().unwrap(), 2.0, 0.1);
    let total: f64 = ends["shares"].as_object().unwrap().values().map(|s| s.as_f64().unwrap()).sum();
    near(total, 1.0, 0.03);
}

#[test]
fn hear_names_long_windows_the_same_every_time() {
    if !has_model("sounds") {
        return skip("sounds model not installed");
    }
    setup();
    // 24 s of a tone and noise taking turns, heard 12 s at a time (CLAP hears 10 s).
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-f", "lavfi", "-i", "anoisesrc=color=pink:duration=3:seed=1",
        "-filter_complex", "[0][1][0][1][0][1][0][1]concat=n=8:v=0:a=1", &file("tone-and-noise.wav"),
    ]);
    let hear = || ok_json(&["listen", "hear", &file("tone-and-noise.wav"), "--output", &file("heard-long"), "--window", "12"])["sounds"].clone();
    assert_eq!(hear(), hear());
}

// ---------- 4.1: any file, and the right words, speakers and bars ----------

#[test]
fn times_are_times_in_the_file_when_the_sound_starts_later_than_the_picture() {
    // 8 s of picture; the sound track begins at 3 s with a click every half second.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:d=9", "-itsoffset", "3", "-f", "lavfi",
        "-i", "aevalsrc='0.8*sin(2*PI*1000*t)*lt(mod(t,0.5),0.03)':s=48000:d=6", "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &file("late.mp4"),
    ]);
    let quiet = ok_json(&["listen", "silences", &file("late.mp4"), "--min", "1"]);
    near(quiet["silences"][0]["end"].as_f64().unwrap(), 3.0, 0.05);
    let energy = ok_json(&["listen", "energy", &file("late.mp4")]);
    near(energy["jumps"][0]["time"].as_f64().unwrap(), 3.0, 0.3);
    let beats = ok_json(&["listen", "beats", &file("late.mp4")]);
    assert!((beats["bpm"].as_f64().unwrap() - 120.0).abs() < 2.0, "{beats}");
    let heard = ok_json(&["listen", "hear", &file("late.mp4"), "--output", &file("heard-late")]);
    let stretches = heard["sounds"].as_array().unwrap();
    assert_eq!(stretches[0]["kind"], "silence", "{heard}");
    assert_ne!(stretches.last().unwrap()["kind"], "silence", "{heard}"); // the clicks go on to the end
}

#[test]
fn a_file_without_a_length_and_every_rate_and_channel_count_are_heard() {
    // A recording that was streamed says no length: -live leaves it out.
    let tone = "sine=f=440:d=4";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", tone, "-c:a", "libopus", "-live", "1", "-f", "webm", &file("no-length.webm")]);
    assert_eq!(probe(&file("no-length.webm")).unwrap().duration(), 0.0, "the file must not say its length");
    let heard = ok_json(&["listen", "hear", &file("no-length.webm"), "--output", &file("heard-no-length")]);
    near(heard["duration"].as_f64().unwrap(), 4.0, 0.1);
    near(heard["sounds"][0]["end"].as_f64().unwrap(), 4.0, 0.1);
    for (name, rate, layout) in [("r8.wav", "8000", "mono"), ("r192.wav", "192000", "stereo"), ("surround.wav", "48000", "5.1")] {
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", tone, "-af", &format!("aformat=channel_layouts={layout}"), "-ar", rate, &file(name)]);
        let energy = ok_json(&["listen", "energy", &file(name), "--every", "0.5"]);
        assert_eq!(energy["full"].as_array().unwrap().len(), 8, "{name}: {energy}");
        assert_eq!(ok_json(&["listen", "silences", &file(name)])["count"], 0, "{name}");
    }
}

#[test]
fn a_sound_in_the_very_last_moment_is_heard() {
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*800*t)*gt(t,4.21)':s=48000:d=4.25", &file("last-blip.wav")]);
    let energy = ok_json(&["listen", "energy", &file("last-blip.wav")]);
    let last = energy["full"].as_array().unwrap().last().unwrap().as_f64().unwrap();
    assert!(last > -20.0, "{energy}");
    // Shorter than one step: still one number.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=0.05", &file("tiny.wav")]);
    assert_eq!(ok_json(&["listen", "energy", &file("tiny.wav")])["full"].as_array().unwrap().len(), 1);
}

#[test]
fn a_steady_hum_has_no_beat() {
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='0.05*sin(2*PI*60*t)+0.02*sin(2*PI*120*t)':s=16000:d=12", &file("hum60.wav")]);
    let hum = ok_json(&["listen", "beats", &file("hum60.wav")]);
    assert_eq!((hum["bpm"].as_f64(), hum["count"].as_u64()), (Some(0.0), Some(0)), "{hum}");
}

#[test]
fn beats_hears_the_bars_of_a_waltz_without_drums() {
    if !has_model("beats") || !has_asset("instruments") {
        return skip("beats model or instruments missing");
    }
    // Low note, chord, chord: 12 bars of piano, a melody note on top of every bar.
    let mut notes = Vec::new();
    for bar in 0..12 {
        let (at, root) = (bar * 3, [48, 45, 41, 43][bar % 4]);
        notes.push(json!([root - 12, at, 1, 105]));
        notes.push(json!([root + 28, at, 2, 95]));
        notes.push(json!([root + 26, at + 2, 1, 80]));
        for beat in 1..3 {
            notes.extend([12, 16, 19].map(|step| json!([root + step, at + beat, 0.5, 70])));
        }
    }
    let waltz = json!({ "tempo": 132, "beatsPerBar": 3, "tracks": [{ "instrument": "piano", "notes": notes }] });
    fs::write(file("waltz.json"), waltz.to_string()).unwrap();
    let made = cli(&["music", "compose", &file("waltz.json"), &file("waltz.wav")]);
    assert_eq!(made.code, 0, "{}", made.stderr);
    let result = ok_json(&["listen", "beats", &file("waltz.wav")]);
    assert!((result["bpm"].as_f64().unwrap() - 132.0).abs() < 1.0, "{result}");
    // The first beats of bars are three beats apart.
    let bars: Vec<f64> = result["downbeats"].as_array().unwrap().iter().map(|t| t.as_f64().unwrap()).collect();
    let right = bars.windows(2).filter(|pair| (pair[1] - pair[0] - 3.0 * 60.0 / 132.0).abs() < 0.05).count();
    assert!(bars.len() >= 8 && right * 10 >= (bars.len() - 1) * 8, "{result}");
}

#[test]
fn words_start_and_end_where_the_voice_does_around_a_pause() {
    if !has_whisper() || !cfg!(target_os = "macos") {
        return skip("whisper model not installed (or not macOS)");
    }
    // Two sentences with 1.5 s of exact silence between them, over quiet noise.
    for (name, text) in [("first", "The meeting starts at nine."), ("second", "Bring your own coffee.")] {
        let status = std::process::Command::new("say").args(["-o", &file(&format!("{name}-said.aiff")), text]).status().unwrap();
        assert!(status.success());
        let trim = "aresample=16000,silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse";
        run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file(&format!("{name}-said.aiff")), "-af", trim, "-ac", "1", &file(&format!("{name}-said.wav"))]);
    }
    let length = probe(&file("first-said.wav")).unwrap().duration();
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-i", &file("first-said.wav"), "-i", &file("second-said.wav"), "-f", "lavfi", "-i", "anoisesrc=c=pink:a=0.004:d=20:r=16000",
        "-filter_complex", "[0]apad=pad_dur=1.5[a];[a][1]concat=n=2:v=0:a=1[v];[v][2]amix=inputs=2:duration=first:normalize=0", &file("paused.wav"),
    ]);
    ok(&["listen", "transcribe", &file("paused.wav"), &file("paused.json")]);
    let saved: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("paused.json")).unwrap()).unwrap();
    let words = saved["words"].as_array().unwrap();
    let bring = words.iter().position(|w| w["word"].as_str().unwrap().to_lowercase().starts_with("bring")).expect("\"Bring\" is heard");
    near(words[bring - 1]["end"].as_f64().unwrap(), length, 0.12);
    near(words[bring]["start"].as_f64().unwrap(), length + 1.5, 0.08);
}

#[test]
fn a_word_in_a_very_short_sound_starts_inside_it() {
    if !has_whisper() || !cfg!(target_os = "macos") {
        return skip("whisper model not installed (or not macOS)");
    }
    let status = std::process::Command::new("say").args(["-o", &file("yes.aiff"), "Yes."]).status().unwrap();
    assert!(status.success());
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("yes.aiff"), "-t", "0.35", &file("yes.wav")]);
    ok(&["listen", "transcribe", &file("yes.wav"), &file("yes.json")]);
    let saved: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("yes.json")).unwrap()).unwrap();
    let words = saved["words"].as_array().unwrap();
    assert!(!words.is_empty(), "{saved}");
    for word in words {
        assert!(word["start"].as_f64().unwrap() < 0.34 && word["end"].as_f64().unwrap() <= 0.36, "{word}");
    }
}

// Clicks that die away in 30 ms, at a steady tempo.
fn clicks(name: &str, bpm: f64, seconds: f64) -> String {
    let every = 60.0 / bpm;
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("aevalsrc='0.7*sin(2*PI*1400*mod(t,{every}))*exp(-mod(t,{every})*100)*lt(mod(t,{every}),0.03)':s=16000:d={seconds}"), &file(name)]);
    file(name)
}

#[test]
fn beats_of_bare_clicks_are_the_clicks_themselves() {
    for (bpm, count) in [(60.0, 20), (90.0, 30), (180.0, 60)] {
        let result = ok_json(&["listen", "beats", &clicks(&format!("clicks{bpm}.wav"), bpm, 20.0)]);
        near(result["bpm"].as_f64().unwrap(), bpm, 0.3);
        let beats: Vec<f64> = result["beats"].as_array().unwrap().iter().map(|t| t.as_f64().unwrap()).collect();
        assert!((count - 1..=count).contains(&beats.len()), "{result}"); // (the last click may be too near the end to be heard as a beat)
        assert!(beats.iter().all(|t| *t < 20.0 && (t - (t * bpm / 60.0).round() * 60.0 / bpm).abs() < 0.05), "{result}");
    }
}

#[test]
fn beats_follows_a_waltz_with_drums() {
    if !has_asset("instruments") {
        return skip("instruments asset not installed");
    }
    // 132 BPM: bass and chords, with a kick on one and a snare on two and three.
    let mut notes = Vec::new();
    for bar in 0..12 {
        let (at, root) = (bar * 3, [48, 45, 41, 43][bar % 4]);
        notes.extend([serde_json::json!([root - 12, at, 1, 105]), serde_json::json!([root + 28, at, 2, 95]), serde_json::json!([root + 26, at + 2, 1, 80])]);
        for beat in [1, 2] {
            notes.extend([12, 16, 19].map(|step| serde_json::json!([root + step, at + beat, 0.5, 70])));
        }
    }
    let drums: Vec<_> = (0..36).map(|beat| serde_json::json!([if beat % 3 == 0 { 36 } else { 38 }, beat, 0.25, 105])).collect();
    let score = serde_json::json!({ "tempo": 132, "beatsPerBar": 3, "tracks": [{ "instrument": "piano", "notes": notes }, { "instrument": "drums", "notes": drums }] });
    fs::write(file("drum-waltz.json"), score.to_string()).unwrap();
    ok(&["music", "compose", &file("drum-waltz.json"), &file("drum-waltz.wav")]);
    let result = ok_json(&["listen", "beats", &file("drum-waltz.wav")]);
    near(result["bpm"].as_f64().unwrap(), 132.0, 1.0);
    let beats = result["beats"].as_array().unwrap();
    near(beats[1].as_f64().unwrap() - beats[0].as_f64().unwrap(), 60.0 / 132.0, 0.03);
}

#[test]
fn of_several_sound_tracks_the_one_a_player_takes_is_heard() {
    // A silent first track, and a tone in the second, which is the default one.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:d=4", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=4", "-f", "lavfi", "-i", "sine=f=440:d=4",
        "-map", "0", "-map", "1", "-map", "2", "-disposition:a:0", "0", "-disposition:a:1", "default", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", &file("two-tracks.mp4"),
    ]);
    let energy = ok_json(&["listen", "energy", &file("two-tracks.mp4"), "--every", "1"]);
    assert!(energy["full"][1].as_f64().unwrap() > -40.0, "{energy}");
    assert_eq!(ok_json(&["listen", "silences", &file("two-tracks.mp4")])["count"], 0);
    let heard = ok_json(&["listen", "hear", &file("two-tracks.mp4"), "--output", &file("heard-two-tracks")]);
    assert_eq!(heard["shares"]["silence"], 0, "{heard}");
    // The picture of the wave shows the tone too: it is blue away from the middle line.
    let wave = image::open(heard["wave"].as_str().unwrap()).unwrap().to_rgb8();
    let [_, _, blue] = wave.get_pixel(wave.width() / 2, 120 + 6).0;
    assert!(blue > 150, "{blue}");
}

#[test]
fn hear_takes_a_healthy_sound_of_a_twentieth_of_a_second() {
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:r=16000:d=0.05", &file("twentieth.wav")]);
    let heard = ok_json(&["listen", "hear", &file("twentieth.wav"), "--output", &file("heard-twentieth")]);
    near(heard["duration"].as_f64().unwrap(), 0.05, 0.001);
}

#[test]
fn loud_noise_with_a_gap_at_any_sample_is_heard() {
    if !has_model("speech") {
        return skip("speech model not installed");
    }
    // The parts it is heard in meet at a sample that is no round number of seconds.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=c=pink:a=0.1:d=32:r=16000:seed=343", "-af", "aeval='if(between(n,255360,258559),0,val(0))'", &file("noise-gap.wav"),
    ]);
    let result = ok_json(&["listen", "transcribe", &file("noise-gap.wav"), &file("noise-gap.json"), "--language", "en"]);
    assert_eq!(result["words"], 0, "{result}");
}

#[test]
fn languages_without_spaces_get_short_timed_phrases_and_the_right_model() {
    if !has_whisper() || !cfg!(target_os = "macos") {
        return skip("whisper model not installed (or not macOS)");
    }
    let text = "今日はいい天気ですね。明日は友達と一緒に電車で京都に行きます。駅で待っています。";
    let status = std::process::Command::new("say").args(["-v", "Kyoko", "-o", &file("kyoko.aiff"), text]).status().unwrap();
    if !status.success() {
        return skip("no Japanese voice");
    }
    let length = probe(&file("kyoko.aiff")).unwrap().duration();
    ok(&["listen", "transcribe", &file("kyoko.aiff"), &file("kyoko.json"), "--language", "ja"]);
    let saved: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("kyoko.json")).unwrap()).unwrap();
    let words = saved["words"].as_array().unwrap();
    assert!(words.len() >= 6, "{saved}");
    assert!(words.iter().all(|w| w["word"].as_str().unwrap().chars().count() <= 10), "{saved}");
    assert!(words.last().unwrap()["end"].as_f64().unwrap() > length - 1.5, "{saved}");
    assert!(!saved["text"].as_str().unwrap().contains(' '), "{saved}");
    assert!(saved["segments"].as_array().unwrap().len() >= 2, "{saved}"); // (it may write "、" between the first two)
    // Subtitles go to the end too.
    ok(&["listen", "transcribe", &file("kyoko.aiff"), &file("kyoko.srt"), "--language", "ja"]);
    assert!(fs::read_to_string(file("kyoko.srt")).unwrap().contains("駅"));
    if has_model("speech") {
        let refused = cli(&["listen", "transcribe", &file("kyoko.aiff"), &file("kyoko2.json"), "--language", "ja", "--model", "speech"]);
        assert_eq!(refused.code, 1);
        assert!(refused.stderr.contains("japanese") && refused.stderr.contains("--model turbo"), "{}", refused.stderr);
    }
}

#[test]
fn the_caches_of_heard_words_know_which_model_hears() {
    // Films and movies put this name into the key of the words they keep.
    let usual = hearing_model("");
    assert_eq!(usual, if has_model("speech") { "speech 4.1" } else { "base 4.1" });
    assert_eq!(hearing_model("auto"), usual);
    assert_eq!(hearing_model("turbo"), "turbo 4.1"); // (words made before 4.1 are heard again)
}

#[test]
fn the_times_of_fast_short_words_only_rise() {
    if !has_model("speech") || !cfg!(target_os = "macos") {
        return skip("speech model not installed (or not macOS)");
    }
    let text = "Wait. No, I did. It was, oh, a long time ago. He said so. She did it. I, um, saw it. We go. You know it. It is. So be it. To be or not to be, that is it.";
    let status = std::process::Command::new("say").args(["-v", "Moira", "-r", "260", "-o", &file("moira.aiff"), text]).status().unwrap();
    if !status.success() {
        return skip("no voice Moira");
    }
    ok(&["listen", "transcribe", &file("moira.aiff"), &file("moira.json"), "--language", "en"]);
    let saved: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("moira.json")).unwrap()).unwrap();
    let times: Vec<[f64; 2]> = saved["words"].as_array().unwrap().iter().map(|w| [w["start"].as_f64().unwrap(), w["end"].as_f64().unwrap()]).collect();
    assert!(times.len() > 30, "{saved}");
    assert!(times.iter().all(|[start, end]| start < end) && times.windows(2).all(|w| w[0][1] <= w[1][0]), "{saved}");
}

#[test]
fn speech_that_the_speech_model_writes_nothing_for_is_heard_again() {
    if !has_model("speech") || !has_model("speaker-turns") || !has_whisper() || !cfg!(target_os = "macos") {
        return skip("speech, speaker-turns or whisper model not installed (or not macOS)");
    }
    // English, then six seconds of Korean, which the speech model leaves out, then English.
    let speak = |voice: &str, text: &str, name: &str| std::process::Command::new("say").args(["-v", voice, "-o", &file(name), text]).status().unwrap().success();
    let english = "Okay, welcome back to the channel. Today we are going to fix a broken motor.";
    if !speak("Samantha", english, "lost-a.aiff") || !speak("Yuna", "오늘은 날씨가 좋네요. 내일은 친구와 함께 기차로 부산에 갑니다. 역에서 기다리고 있어요.", "lost-b.aiff") {
        return skip("no Korean voice");
    }
    let join = "[0]aresample=16000[a];[1]aresample=16000[b];[2]aresample=16000[c];[a][b][c]concat=n=3:v=0:a=1";
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("lost-a.aiff"), "-i", &file("lost-b.aiff"), "-i", &file("lost-a.aiff"), "-filter_complex", join, "-ac", "1", &file("lost.wav")]);
    let [from, to] = [0.0, probe(&file("lost-b.aiff")).unwrap().duration()].map(|t| t + probe(&file("lost-a.aiff")).unwrap().duration());
    let result = ok_json(&["listen", "transcribe", &file("lost.wav"), &file("lost.json"), "--language", "en"]);
    let saved: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("lost.json")).unwrap()).unwrap();
    // It is written down, or the answer says that somebody speaks there.
    let written = saved["words"].as_array().unwrap().iter().any(|w| (from + 1.0..to - 1.0).contains(&w["start"].as_f64().unwrap()));
    assert!(written || result["note"].as_str().unwrap_or("").contains("Somebody speaks"), "{result}");
}

#[test]
fn a_word_after_a_long_silence_is_heard_where_it_is_and_nothing_is_made_up() {
    if !has_model("speech") || !has_model("speaker-turns") || !cfg!(target_os = "macos") {
        return skip("speech or speaker-turns model not installed (or not macOS)");
    }
    for voice in ["Samantha", "Fred"] {
        let status = std::process::Command::new("say").args(["-v", voice, "-o", &file("stop.aiff"), "Stop!"]).status().unwrap();
        assert!(status.success());
        let length = probe(&file("stop.aiff")).unwrap().duration();
        for after in [0, 10] {
            run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("stop.aiff"), "-af", &format!("aresample=16000,adelay=32000:all=1,apad=pad_dur={after}"), &file("stop.wav")]);
            let result = ok_json(&["listen", "transcribe", &file("stop.wav"), &file("stop.json")]);
            assert_eq!(result["words"], 1, "{voice}, {after} s after: {result}");
            assert!(result["text"].as_str().unwrap().to_lowercase().starts_with("stop"), "{voice}, {after} s after: {result}");
            let saved: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("stop.json")).unwrap()).unwrap();
            let [start, end] = ["start", "end"].map(|key| saved["words"][0][key].as_f64().unwrap());
            assert!(start > 31.9 && start < 32.2 && end < 32.0 + length + 0.05, "{voice}, {after} s after: {saved}");
        }
    }
}

#[test]
fn short_soft_clicks_are_beats_and_no_words() {
    let pulse = "aevalsrc=0.71716*sin(0.42*mod(n+5440\\,8000))*max(0\\,1-mod(n+5440\\,8000)/160):s=16000:d=24";
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", pulse, "-c:a", "pcm_s16le", &file("pulse.wav")]);
    let beats = ok_json(&["listen", "beats", &file("pulse.wav")]);
    near(beats["bpm"].as_f64().unwrap(), 120.0, 0.2);
    assert_eq!((beats["beats"].as_array().unwrap().len(), beats["bars"].as_u64().unwrap()), (48, 12), "{beats}");
    if has_model("speech") && has_model("speaker-turns") {
        assert_eq!(ok_json(&["listen", "transcribe", &file("pulse.wav"), &file("pulse.json")])["words"], 0);
    }
}

// A little piece for piano and drums: a kick on the first beat of a bar, a snare on the others, `hats` hi-hats a beat.
fn little_piece(tempo: u32, in_a_bar: u32, bars: u32, hats: u32) -> serde_json::Value {
    let piano: Vec<_> = (0..in_a_bar).map(|beat| serde_json::json!([if beat == 0 { "C3" } else { "G3" }, beat, 0.48, if beat == 0 { 110 } else { 75 }])).collect();
    let mut drums = Vec::new();
    for beat in 0..in_a_bar {
        drums.push(serde_json::json!([if beat == 0 { 36 } else { 38 }, beat, 0.16, if beat == 0 { 118 } else { 95 }]));
        drums.extend((0..hats).map(|hat| serde_json::json!([42, f64::from(beat) + f64::from(hat) / f64::from(hats), 0.08, 70])));
    }
    let track = |instrument: &str, notes: Vec<serde_json::Value>| serde_json::json!({ "instrument": instrument, "notes": notes, "repeat": bars, "length": in_a_bar });
    serde_json::json!({ "tempo": tempo, "beatsPerBar": in_a_bar, "bars": bars, "tracks": [track("piano", piano), track("drums", drums)] })
}

#[test]
fn beats_of_composed_music_are_those_of_the_score() {
    if !has_asset("instruments") {
        return skip("instruments asset not installed");
    }
    // (Whether it goes in two or in four nobody can hear in the second one: both are right.)
    for (tempo, in_a_bar, bars, hats, heard) in [(96, 2, 12, 3, &[2][..]), (120, 2, 24, 2, &[2, 4]), (120, 3, 16, 1, &[3]), (160, 4, 12, 2, &[4]), (132, 4, 12, 1, &[4])] {
        fs::write(file("piece.json"), little_piece(tempo, in_a_bar, bars, hats).to_string()).unwrap();
        ok(&["music", "compose", &file("piece.json"), &file("piece.wav")]);
        let beats = ok_json(&["listen", "beats", &file("piece.wav")]);
        near(beats["bpm"].as_f64().unwrap(), f64::from(tempo), 0.5);
        let bar_lines: Vec<f64> = beats["downbeats"].as_array().unwrap().iter().map(|t| t.as_f64().unwrap()).collect();
        let beat = 60.0 / f64::from(tempo);
        let count = ((bar_lines[1] - bar_lines[0]) / beat).round() as u32;
        // (Without the model, two and four in a bar sound the same.)
        let guessed = !has_model("beats") && in_a_bar == 2 && count == 4;
        assert!(heard.contains(&count) || guessed, "{tempo} BPM in {in_a_bar}: bars of {count}");
        near(bar_lines[0], 0.0, 0.1);
        assert!(bar_lines.windows(2).all(|pair| (pair[1] - pair[0] - f64::from(count) * beat).abs() < 0.05), "{tempo} BPM in {in_a_bar}: {bar_lines:?}");
    }
    // A whole song: the model knows its beat, whatever repeats in the loudness.
    for tempo in [80, 150] {
        ok(&["music", "starter", "rock", &file("rock.json")]);
        let mut rock: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("rock.json")).unwrap()).unwrap();
        rock["tempo"] = tempo.into();
        fs::write(file("rock.json"), rock.to_string()).unwrap();
        ok(&["music", "compose", &file("rock.json"), &file("rock.wav")]);
        if has_model("beats") {
            near(ok_json(&["listen", "beats", &file("rock.wav")])["bpm"].as_f64().unwrap(), f64::from(tempo), 0.5);
        }
    }
}

#[test]
fn a_moment_of_digital_silence_is_silence() {
    for length in ["0.05", "0.2", "0.45"] {
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", length, &file("nothing.wav")]);
        let heard = ok_json(&["listen", "hear", &file("nothing.wav"), "--output", &file("heard-nothing")]);
        assert_eq!(heard["sounds"][0]["kind"], "silence", "{length} s: {heard}");
    }
}

#[test]
fn no_subtitle_stays_up_past_the_end_of_the_file() {
    setup();
    fs::write(file("short-cue.json"), r#"{"duration":2.0,"words":[{"word":"Go.","start":1.7,"end":1.9}]}"#).unwrap();
    ok(&["listen", "subtitles", &file("short-cue.json"), &file("short-cue.srt")]);
    let srt = fs::read_to_string(file("short-cue.srt")).unwrap();
    assert!(srt.contains("--> 00:00:02,000"), "{srt}");
}
