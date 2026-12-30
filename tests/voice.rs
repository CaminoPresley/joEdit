//! The voice area: Kokoro speech (ONNX Runtime, espeak-ng sounds), macOS say, voice cloning with consent
//! (the clone model) and stems (the stems model). Run with: cargo test --test voice

mod common;

use common::*;
use joedit::areas::{listen, sound, voice};
use joedit::core::shared::has_program;
use std::process::Command;
use std::sync::LazyLock;

const SENTENCE: &str = "The quick brown fox jumps over the lazy dog.";

// A short voice sample for clone: macOS say, or a tone where there is no say (clone refuses before it listens).
static SAMPLE: LazyLock<String> = LazyLock::new(|| {
    let sample = file("sample.aiff");
    if has_program("say") {
        let status = Command::new("say").args(["-o", &sample, "This is a sample of my voice for the test."]).status().expect("say");
        assert!(status.success());
    } else {
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=200:duration=3", &sample]);
    }
    sample
});

fn duration(path: &str) -> f64 {
    sound::info(path).unwrap().duration
}

#[test]
fn speak_with_kokoro_in_english_and_spanish() {
    if !has_model("kokoro") {
        return skip("kokoro model not installed");
    }
    let result = ok_json(&["voice", "speak", &file("fox.wav"), "--text", SENTENCE, "--voice", "am_michael"]);
    assert_eq!(result["engine"], "kokoro");
    assert_eq!(result["voice"], "am_michael");
    assert!(result["duration"].as_f64().unwrap() > 1.5);
    near(duration(&file("fox.wav")), result["duration"].as_f64().unwrap(), 0.1);
    // Spanish words (with accents) become espeak sounds.
    let spanish = ok_json(&["voice", "speak", &file("hola-es.wav"), "--text", "Hola a todos. Mañana vamos a la playa.", "--voice", "ef_dora"]);
    assert!(spanish["duration"].as_f64().unwrap() > 1.5);
    assert_eq!(cli(&["voice", "speak", &file("x.wav"), "--text", "hi", "--voice", "zz_nobody"]).code, 1);
    assert_eq!(cli(&["voice", "speak", &file("x.wav"), "--text", "  "]).code, 1);
}

#[test]
fn numbers_signs_and_short_forms_are_read_as_a_narrator_says_them() {
    for (text, said) in [
        ("Dr. Smith lives on St. James St. now.", "Doctor Smith lives on Saint James Street now."),
        ("He lives on Baker St. She left.", "He lives on Baker Street. She left."),
        ("Prof. Miller met Gov. Clark and Sam Smith Jr. on Mt. Everest.", "Professor Miller met Governor Clark and Sam Smith Junior on Mount Everest."),
        ("It costs $2.5M, or $1,250.50 a month.", "It costs 2 point 5 million dollars, or 1250 dollars and 50 cents a month."),
        ("It costs $.99 on 5th Ave.", "It costs 99 cents on 5th Avenue."),
        ("Pay €20 now, then $5/month.", "Pay 20 euros now, then 5 dollars per month."),
        ("Meet me at 10:30 am on 12/29/2026.", "Meet me at 10 30 AM on December 29th, 20 26."),
        ("It starts on 2027-01-01.", "It starts on January 1st, 20 27."),
        ("5kg at 60 mph, -3°C outside", "5 kilograms at 60 miles per hour, minus 3 degrees Celsius outside"),
        ("I ran a 5 km race, 5 km in all.", "I ran a 5 kilometer race, 5 kilometers in all."),
        ("A 5 to 10 km walk for ages 5–7.", "A 5 to 10 kilometer walk for ages 5 to 7."),
        ("Mix 1/2 cup of milk, 1 1/2 cups of flour.", "Mix one half cup of milk, 1 and a half cups of flour."),
        ("Call 212-555-0142.", "Call 2 1 2, 5 5 5, 0 1 4 2."),
        ("+44 20 7946 0958 in 1984", "4 4, 2 0, 7 9 4 6, 0 9 5 8 in 19 84"),
        ("Go to www.example.com/start", "Go to W W W dot example dot com slash start"),
        ("Mail joe@example.org.", "Mail joe at example dot org."),
        ("Henry VIII, Chapter IV", "Henry the 8th, Chapter 4"),
        ("He and/or she codes in C# at 1920x1080.", "He and or she codes in C sharp at 19 20 by 1080."),
    ] {
        assert_eq!(voice::reading(text, "af_heart"), said);
    }
}

#[test]
fn what_may_mean_two_things_is_read_as_in_4_0() {
    for text in [
        "Please tell James I will be late.",
        "I said no. 5 children agreed.",
        "Run it in src/lib today.",
        "Part 1/2 is here.",
        "Meet on 5/6/99.",
        "A V8 engine and 5m views on 5g.",
        "The IV drip.",
        "- red - yellow - green",
        "Click File → Save.",
        "Rev. B is out, for Gen. Z too.",
        "She stopped.It was late.",
        "Go to Baker St. Paul came.",
        "He wrote to the Gov. Clark replied.",
        "The 5 km run, 10 kg bags and 10 1/2 inch nails.",
        "A 5 lb. bag.",
        "A Boeing 737–800, Figure 2–3, and 9–11.",
        "Meet at 5 am.",
        // Each of these was once read worse than in 4.0.
        "The TV ad reached 5 m viewers.",
        "There are 5 m households in the region.",
        "She scored 9/11 on the exam.",
        "He answered 9/11 questions correctly.",
        "The class read 9/11 chapters.",
        "We will meet on 24/7 at noon.",
        "The voters chose No. 5 ballots were blank.",
        "He checked No. 5 people checked Yes.",
        "Select No. 5 seconds later, try again.",
        "You should answer No. 5 points are at stake.",
        "May 1, 2, or 3 people join the tour?",
        "Give Mar 4 tickets and Dan 2.",
        "Use the word zuzzub in a sentence.",
        "The word uzzub comes before apple.",
    ] {
        assert_eq!(voice::reading(text, "af_heart").replace('-', "."), text.replace('-', "."));
    }
    for (text, said) in [
        ("My initials are E.g. and his are I.e.", "My initials are E-g- and his are I-e."),
        ("The project will cost $1-2 million.", "The project will cost 1 dollar-2 million."),
        ("It is a $5-10 million deal.", "It is a 5 dollars-10 million deal."),
        ("John 3:08 says so.", "John 3 oh 8 says so."),
        ("It measured 123.4567 meters.", "It measured 123 point 4 5 6 7 meters."),
        ("Call 555-1234.", "Call 555 to 12 34."),
    ] {
        assert_eq!(voice::reading(text, "af_heart"), said);
    }
    // The other languages are left to espeak-ng, as in 4.0.
    for (voice, text) in [
        ("ef_dora", "La proporción es de 1:10."),
        ("ef_dora", "Leí Juan 3:16 en voz alta."),
        ("ef_dora", "El corredor terminó en 2:01."),
        ("ff_siwis", "Le livre de J. M. Leclerc est arrivé."),
        ("ff_siwis", "Le rapport est de 1:10."),
        ("ff_siwis", "Lisez Jean 3:16 à haute voix."),
        ("ff_siwis", "Le coureur a terminé en 2:01."),
        ("if_sara", "Il rapporto è di 1:10."),
        ("if_sara", "Leggi Giovanni 3:16 ad alta voce."),
        ("if_sara", "Il corridore ha finito in 2:01."),
        ("pf_dora", "A proporção é de 1:10."),
        ("pf_dora", "Leia João 3:16 em voz alta."),
        ("pf_dora", "O corredor terminou em 2:01."),
    ] {
        assert_eq!(voice::reading(text, voice), text);
    }
}

#[test]
fn a_film_keeps_the_sounds_of_4_0() {
    let film = |text: &str| voice::film_sounds(&voice::reading(text, "af_heart"), "af_heart").unwrap();
    assert_eq!(film("The housing opened (at 9)."), "ðə hˈaʊsɪŋ oʊpənˈɛd «æt nˈaɪn».");
    assert_eq!(film("Prices start at $5/month."), "pɹˈaɪsᵻz stˈɑːɹt æt fˈaɪv dˈɑːlɚz pɚ mˈʌnθ.");
}

#[test]
fn words_have_the_sounds_kokoro_learned() {
    let us = |text: &str| voice::sounds(&voice::reading(text, "af_heart"), "af_heart").unwrap();
    // From the list of words, also with an ending; the sentence around them stays as it was.
    assert_eq!(us("The housing opened."), "ðə hˈWzɪŋ ˈOpᵊnd.");
    // Words that are written the same, told apart by the words beside them.
    for (text, sounds) in [
        ("I use it.", "I jˈuz ɪt."),
        ("They make use of it.", "ðA mˌAk jˈus ʌv ɪt."),
        ("They live here.", "ðA lˈɪv hˈɪɹ."),
        ("The show is live.", "ðə ʃˈO ɪz lˈIv."),
        ("The band is playing live tonight.", "ðə bˈænd ɪz plˈAɪŋ lˈIv tənˈIt."),
        ("A cat has nine lives.", "ɐ kˈæt hɐz nˈIn lˈIvz."),
        ("My mother lives here.", "mI mˈʌðəɹ lˈɪvz hˈɪɹ."),
        ("I have read it.", "I hæv ɹˈɛd ɪt."),
        ("I will read it.", "I wɪl ɹˈid ɪt."),
        ("Did she read it yesterday?", "dˈɪd ʃi ɹˈid ɪt jˈɛstəɹdˌA?"),
        ("She read it yesterday.", "ʃi ɹˈɛd ɪt jˈɛstəɹdˌA."),
        ("I heard the wind through my window.", "I hˈɜɹd ðə wˈɪnd θɹu mI wˈɪndO."),
        ("Please stand close.", "plˈiz stˈænd klˈOs."),
        ("Please close the door.", "plˈiz klˈOz ðə dˈɔɹ."),
        ("They record a song.", "ðA ɹᵻkˈɔɹd ɐ sˈɔŋ."),
        // An ending alone is no word made from another.
        ("Add the suffix –ing to the verb.", "ˈæd ðə sˈʌfɪks ˈɪŋ tə ðə vˈɜɹb."),
        ("The ending –ed marks the past.", "ðɪ ˈɛndɪŋ ˈɛd mˈɑɹks ðə pˈæst."),
        // Said as they are written, where a reading would change what is meant.
        ("Please tell James I will be late.", "plˈiz tˈɛl ʤˈAmz I wɪl bi lˈAt."),
        ("It measured 123.4567 meters.", "ɪt mˈɛʒəɹd wˈʌn hˈʌndɹɪd twˈɛnti θɹˈi pˈYnt fˈɔɹ fˈIv sˈɪks sˈɛvən mˈiTəɹz."),
        ("I said no. 5 children agreed.", "I sˈɛd nˈO. fˈIv ʧˈɪldɹᵊn əɡɹˈid."),
        ("Save the file in src/lib and run npm test.", "sˈAv ðə fˈIl ɪn ˌɛsˌɑɹsˈi slˈæʃ lˈɪb ænd ɹˈʌn ˌɛnpˌiˈɛm tˈɛst."),
        // The words that stand in for listed ones while espeak-ng reads, in the text itself.
        ("Use the word zuzzub in a sentence.", "jˈus ðə wˈɜɹd zˈʌzʌb ɪn ɐ sˈɛntəns."),
        ("The word uzzub comes before apple.", "ðə wˈɜɹd ˈʌzʌb kˈʌmz bᵻfˌɔɹ ˈæpᵊl."),
        ("Two GPSs start Mon. at noon.", "tˈu ʤˌipˌiˈɛsᵻz stˈɑɹt mˈɑn. æt nˈun."),
        ("He lives on Baker St. She left.", "hi lˈɪvz ˌɔn bˈAkəɹ stɹˈit. ʃi lˈɛft."),
    ] {
        assert_eq!(us(text), sounds, "{text}");
    }
    // Brackets and quotes make a pause.
    assert!(us("He (the captain) said “go”.").contains('('));
    // A word of another language is said, not the mark espeak-ng puts beside it.
    assert!(!voice::sounds("Le week-end avec le marketing", "ff_siwis").unwrap().contains("(en)"));
}

#[test]
fn odd_text_is_read_without_a_fault() {
    let bits = [
        "", " ", "-", "–", "—", "–ing", "–ed", "éed", "ñing", "ééing", "ßs", "’s", "'s", "s", "ed", "ing", "ies", "aaing", "bbed", "🎉", "🎉ing", "日本", "日本ed", "é", "É", "Ünal's", "naïve", "№", "½", "¼ed",
        "1", "12", "1984s", "1984", "٣٤٥٦", "１９８４", "3.14", ".5", "5.", "1,250", "$", "$.99", "$5", "€٥.٥", "£", "%", "#", "#é", "&", "@", "a@b", "a@b.com", "www.", "www.é.com", "https://", "/", "//", "1/2", "12/29/2026",
        "99/99/9999", "2026-13-45", "Jan. 99", "May 0,", "May 99.", "St.", "St. É", "Élan St.", "No. 5", "U.S.", "É.U.", "a.m.", "5 am", "Henry XXXX", "Chapter IVX", "XIV", "°", "5°", "-5°C", "1x", "10x10", "16:9", "99:99", ":", "...", "…",
        "(", ")", "[", "\"", "“", "«", "»", "'", "’", "\n", "\n\n", "\t", "\u{301}", "\u{200d}", "\u{feff}", "\u{a0}", "¿", "¡", "+44 20 7946 0958", "+٤٤ ٢٠", "(212) 555-0142", "a", "I", "A", "APIs", "ÉÉs", "read", "close", "lives", "tear",
    ];
    // The same made-up strings every time.
    let mut seed = 1u64;
    let mut next = |most: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % most
    };
    // So long that a pattern may give up on them.
    let long = ["A.".repeat(400), "9".repeat(2060), "a.b.".repeat(600), format!("${}", "9,999".repeat(400)), "x@".repeat(500), "5–".repeat(800), "12:".repeat(700), format!("www.{}com", "a.".repeat(900))];
    for text in &long {
        let read = voice::reading(text, "af_heart");
        voice::sounds(&read, "af_heart").unwrap();
        voice::film_sounds(&read, "af_heart").unwrap();
    }
    for bit in bits {
        for voice in ["af_heart", "bf_emma", "ef_dora", "ff_siwis", "if_sara", "pf_dora"] {
            voice::sounds(&voice::reading(bit, voice), voice).unwrap();
            voice::film_sounds(&voice::reading(bit, voice), voice).unwrap();
        }
    }
    for n in 0..5000 {
        let text: String = (0..1 + next(6)).map(|_| bits[next(bits.len())].to_string() + ["", " ", " "][next(3)]).collect();
        let voice = ["af_heart", "bf_emma", "af_heart", "bf_emma", "ef_dora", "ff_siwis", "if_sara", "pf_dora"][n % 8];
        let read = std::panic::catch_unwind(|| {
            let read = voice::reading(&text, voice);
            // espeak-ng takes some milliseconds a piece: one in five is also turned into sounds.
            if n % 10 < 2 { voice::sounds(&read, voice).map(|_| ()) } else { Ok(()) }
        });
        assert!(matches!(read, Ok(Ok(()))), "{voice}: {text:?}");
    }
}

#[test]
fn a_missing_espeak_language_file_is_written_again_so_speech_stays_the_same() {
    if !has_model("kokoro") {
        return skip("kokoro model not installed");
    }
    let text = "O cidadão português comeu pão.";
    let first = ok_json(&["voice", "speak", &file("pt-first.wav"), "--text", text, "--voice", "pf_dora"]);
    // The system cleaned an old file out of the espeak-ng data (its Brazilian Portuguese settings).
    let data = std::env::temp_dir().join("joedit-espeak-ng-data-0.3.0");
    let language_file = data.join("lang").join("roa").join("pt-BR");
    assert!(language_file.exists(), "{}", language_file.display());
    std::fs::remove_file(&language_file).unwrap();
    let again = ok_json(&["voice", "speak", &file("pt-again.wav"), "--text", text, "--voice", "pf_dora"]);
    assert!(language_file.exists());
    assert_eq!(again["duration"], first["duration"]);
    assert_eq!(std::fs::read(file("pt-again.wav")).unwrap(), std::fs::read(file("pt-first.wav")).unwrap());
}

#[test]
fn speak_with_kokoro_says_the_words_with_word_times() {
    if !has_model("kokoro") || !has_whisper() {
        return skip("kokoro or whisper model not installed");
    }
    let result = ok_json(&["voice", "speak", &file("spoken.wav"), "--text", SENTENCE, "--voice", "am_michael", "--words", &file("spoken.json")]);
    assert!(result["duration"].as_f64().unwrap() > 1.5);
    assert!(result["words"].as_u64().unwrap() >= 9);
    // The word times use the script's own spelling.
    let words: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(file("spoken.json")).unwrap()).unwrap();
    let last = words["words"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(last["word"], "dog.");
    assert!(last["end"].as_f64().unwrap() <= result["duration"].as_f64().unwrap() + 0.1);
    let heard = ok_json(&["listen", "transcribe", &file("spoken.wav"), &file("heard.json"), "--model", "base"]);
    assert!(heard["text"].as_str().unwrap().to_lowercase().contains("quick brown fox"));
    assert_eq!(heard["language"], "en");
    assert_eq!(cli(&["voice", "speak", &file("x.wav"), "--text", "hi", "--voice", "zz_nobody"]).code, 1);
}

#[test]
fn speak_in_spanish_and_transcribe_finds_the_language() {
    if !has_model("kokoro") || !has_whisper() {
        return skip("kokoro or whisper model not installed");
    }
    ok(&["voice", "speak", &file("hola.wav"), "--text", "Hola a todos. Bienvenidos a nuestro estudio.", "--voice", "ef_dora"]);
    let heard = ok_json(&["listen", "transcribe", &file("hola.wav"), &file("hola.json")]);
    assert_eq!(heard["language"], "es");
    assert!(heard["text"].as_str().unwrap().to_lowercase().contains("bienvenidos"));
}

#[test]
fn speak_with_macos_say() {
    if !has_program("say") {
        return skip("say is macOS only");
    }
    ok(&["voice", "speak", &file("say.wav"), "--text", SENTENCE, "--engine", "say"]);
    assert!(duration(&file("say.wav")) > 1.5);
}

#[test]
fn every_word_of_a_voice_over_lies_inside_the_speech() {
    if !has_model("kokoro") || !has_whisper() {
        return skip("kokoro or whisper model not installed");
    }
    // Kokoro leaves a little silence before and after what it says.
    for (voice, text) in [("af_heart", "The old man walked slowly to the door."), ("am_michael", "The rain stopped, and she opened the door.")] {
        ok(&["voice", "speak", &file("door.wav"), "--text", text, "--voice", voice, "--words", &file("door.json")]);
        let energy = ok_json(&["listen", "energy", &file("door.wav"), "--every", "0.05"]);
        let loud: Vec<bool> = energy["full"].as_array().unwrap().iter().map(|level| level.as_f64().unwrap() > -45.0).collect();
        let first = loud.iter().position(|loud| *loud).unwrap() as f64 * 0.05;
        let last = (loud.iter().rposition(|loud| *loud).unwrap() + 1) as f64 * 0.05;
        let words: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(file("door.json")).unwrap()).unwrap();
        let words = words["words"].as_array().unwrap();
        assert_eq!(words.len(), text.split(' ').count());
        for word in words {
            let [start, end] = ["start", "end"].map(|key| word[key].as_f64().unwrap());
            assert!(start > first - 0.1 && end < last + 0.1 && end - start > 0.02, "{word} is not inside {first}-{last}");
        }
    }
}

#[test]
fn voices_lists_kokoro_and_say() {
    let result = ok_json(&["voice", "voices"]);
    let kokoro = result["kokoro"].as_array().unwrap();
    assert_eq!(kokoro.len(), 35);
    assert_eq!(kokoro[0]["name"], "af_heart");
    assert_eq!(result["say"].as_array().unwrap().is_empty(), !has_program("say"));
    assert_eq!(result["expressive"].as_array().unwrap().len(), voice::EXPRESSIVE_VOICES.len());
    assert!(result["tags"].as_array().unwrap().iter().any(|t| t == "[Laughter]"));
}

// ---------- The expressive voice ----------

#[test]
fn tags_and_styles_without_the_expressive_voice_still_speak_and_say_so() {
    if !has_model("kokoro") {
        return skip("kokoro model not installed");
    }
    // A Kokoro voice was asked for by name: it speaks, without direction and without reading the tag aloud.
    let words = file("tagged.json");
    let result = ok_json(&["voice", "speak", &file("tagged.wav"), "--text", "[laugh] Good evening. [door slams]", "--voice", "af_heart", "--style", "warm"]);
    assert_eq!(result["engine"], "kokoro");
    let warnings = result["warnings"].to_string();
    assert!(warnings.contains("style was left out") && warnings.contains("[door slams]"), "{warnings}");
    if has_whisper() {
        let heard = ok_json(&["listen", "transcribe", &file("tagged.wav"), &words, "--model", "base"]);
        assert_eq!(heard["text"].as_str().unwrap().trim().to_lowercase().trim_end_matches('.'), "good evening", "{heard}");
    }
}

#[test]
fn the_expressive_voice_refuses_what_it_cannot_do() {
    let home = fake_home("expressive-home");
    let result = cli_in(&home, &home, &["voice", "speak", "x.wav", "--text", "Hello.", "--engine", "expressive"], &[]);
    assert_eq!(result.code, 1);
    assert!(result.stderr.contains("joedit "), "{}", result.stderr);
    let result = cli(&["voice", "speak", &file("x.wav"), "--text", "Hello.", "--engine", "opera"]);
    assert!(result.code == 1 && result.stderr.contains("expressive"), "{}", result.stderr);
    if !has_model("expressive") {
        return skip("expressive model not installed");
    }
    for (args, words) in [(["--voice", "nobody"], "charlotte"), (["--language", "xx"], "speaks en")] {
        let result = cli(&[&["voice", "speak", &file("x.wav"), "--text", "Hello.", "--engine", "expressive"][..], &args].concat());
        assert!(result.code == 1 && result.stderr.contains(words), "{args:?}: {}", result.stderr);
    }
}

#[test]
fn a_style_makes_the_expressive_voice_speak_at_the_level_of_the_others() {
    if !has_model("expressive") {
        return skip("expressive model not installed");
    }
    let output = file("directed.wav");
    let result = ok_json(&["voice", "speak", &output, "--text", "[sigh] The bread is not ready yet.", "--style", "tired, quiet, close"]);
    assert_eq!(result["engine"], "expressive");
    assert_eq!(result["voice"], "james");
    assert!(result.get("warnings").is_none(), "{result}");
    assert!(duration(&output) > 1.0);
    near(listen::loudness(&output).unwrap().lufs, -20.0, 2.5);
    if has_whisper() {
        let heard = ok_json(&["listen", "transcribe", &output, &file("directed.json"), "--model", "base"]);
        assert!(heard["text"].as_str().unwrap().to_lowercase().contains("bread is not ready yet"), "{heard}");
    }
}

// ---------- A photo that talks ----------

#[test]
fn talk_needs_consent_and_names_the_install() {
    setup();
    let result = cli(&["video", "talk", &file("in.png"), &file("sound.mp3"), &file("talk.mp4")]);
    assert_eq!(result.code, 1);
    assert!(result.stderr.contains("--consent"), "{}", result.stderr);
    let home = fake_home("talk-home");
    let result = cli_in(&home, &home, &["video", "talk", &file("in.png"), &file("sound.mp3"), "talk.mp4", "--consent", "A drawn test picture, nobody real"], &[]);
    assert_eq!(result.code, 1);
    assert!(result.stderr.contains("joedit "), "{}", result.stderr);
    assert!(!home.join("talk.mp4").exists());
}

#[test]
fn clone_refuses_to_run_without_consent() {
    let result = cli(&["voice", "clone", &file("cloned-x.wav"), "--sample", &SAMPLE, "--text", "Hello there."]);
    assert_eq!(result.code, 1);
    assert!(result.stderr.contains("--consent"), "{}", result.stderr);
}

#[test]
fn clone_with_consent_writes_the_voice_and_a_consent_record() {
    if !has_model("clone") {
        return skip("clone model not installed");
    }
    if !has_program("say") {
        return skip("the voice sample is made with macOS say");
    }
    let consent = "Test voice made with macOS say by the developer";
    let result = ok_json(&["voice", "clone", &file("cloned.wav"), "--sample", &SAMPLE, "--text", "A brand new sentence.", "--consent", consent]);
    assert!(duration(&file("cloned.wav")) > 0.5);
    assert_eq!(result["device"], "cpu");
    assert!(result["seconds"].as_f64().unwrap() > 0.0);
    assert_eq!(result["consentFile"], format!("{}.consent.txt", file("cloned.wav")));
    let record = std::fs::read_to_string(file("cloned.wav.consent.txt")).unwrap();
    assert!(record.contains(consent));
    assert!(regex::Regex::new(r"sha256 [0-9a-f]{64}").unwrap().is_match(&record));
    // The record names the file that was made, not the temporary name it had while it was written.
    assert!(record.contains("output: cloned.wav (watermarked"), "{record}");
    assert!(!record.contains(".joedit-"), "{record}");
    // The speech carries Perth's watermark (the sample does not), and the consent is in its metadata.
    assert!(voice::watermark_score(&file("cloned.wav")).unwrap() > 0.9);
    assert!(voice::watermark_score(&SAMPLE).unwrap() < 0.5);
    assert!(String::from_utf8_lossy(&std::fs::read(file("cloned.wav")).unwrap()).contains(consent));
    // It says the words.
    if has_whisper() {
        let heard = ok_json(&["listen", "transcribe", &file("cloned.wav"), &file("cloned.json"), "--model", "base"]);
        assert!(heard["text"].as_str().unwrap().to_lowercase().contains("brand new sentence"), "{heard}");
    }
}

#[test]
fn clone_speaks_with_any_emotion_and_pace() {
    if !has_model("clone") {
        return skip("clone model not installed");
    }
    if !has_program("say") {
        return skip("the voice sample is made with macOS say");
    }
    let consent = "Test voice made by the developer for a test";
    // --pace 0 runs without guidance (one pass instead of two); --emotion 1 is the most expressive.
    // More than 300 letters are said in two parts.
    let long = "The boats came home before the evening, and the harbor was quiet again. ".repeat(5);
    ok_json(&["voice", "clone", &file("cloned-long.wav"), "--sample", &SAMPLE, "--text", &long, "--consent", consent]);
    assert!(duration(&file("cloned-long.wav")) > 12.0);
    for (name, emotion, pace) in [("plain", "0.25", "0"), ("excited", "1", "1")] {
        let output = file(&format!("cloned-{name}.wav"));
        ok_json(&["voice", "clone", &output, "--sample", &SAMPLE, "--text", "Hello there.", "--consent", consent, "--emotion", emotion, "--pace", pace]);
        assert!(duration(&output) > 0.3, "{name}");
    }
}

#[test]
fn stems_separates_a_voice_from_drums() {
    if !has_model("stems") {
        return skip("stems model not installed");
    }
    if !has_program("say") {
        return skip("the voice is made with macOS say");
    }
    // 6s of drums, with speech only from 2s to about 4.5s.
    let status = Command::new("say").args(["-o", &file("words.aiff"), "Separate my voice from these drums please."]).status().unwrap();
    assert!(status.success());
    run_ffmpeg(&[
        "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "aevalsrc='0.7*sin(2*PI*(50+80*exp(-mod(t,0.5)*30))*t)*exp(-mod(t,0.5)*10)':s=44100:d=6",
        "-i", &file("words.aiff"),
        "-filter_complex", "[1:a]aresample=44100,adelay=2000|2000[v];[0:a][v]amix=inputs=2:normalize=0:duration=first",
        &file("band.wav"),
    ]);
    let result = ok_json(&["voice", "stems", &file("band.wav"), &file("stems"), "--only", "vocals"]);
    assert_eq!(result["stems"], serde_json::json!(["vocals", "without-vocals"]));
    // The vocal stem is much louder while the voice speaks than before it starts.
    let vocals = file("stems/vocals.wav");
    assert!(loudness(&vocals, 1.8) < loudness(&vocals, 0.0) - 10.0);
    assert!(!std::path::Path::new(&file("stems/drums.wav")).exists());
}

#[test]
fn stems_run_on_the_processor_when_it_is_not_certain_which_card_has_the_memory() {
    if !cfg!(windows) || !has_model("stems") {
        return skip("needs Windows and the stems model");
    }
    // nvidia-smi names a big card first and a small one after it: which one the model would run on is not known.
    let folder = DIR.join("two-cards");
    std::fs::create_dir_all(&folder).unwrap();
    // Windows looks for a program beside the one that starts it first.
    std::fs::copy(env!("CARGO_BIN_EXE_fake-program"), folder.join("nvidia-smi.exe")).unwrap();
    std::fs::copy(env!("CARGO_BIN_EXE_joedit"), folder.join("joedit.exe")).unwrap();
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", "-ac", "2", &file("second.wav")]);
    let cards = "NVIDIA Big, 24576, 24000\nNVIDIA Small, 4096, 4000";
    let run = std::process::Command::new(folder.join("joedit.exe")).args(["voice", "stems", &file("second.wav"), &file("two-cards-stems")]).env("JOEDIT_HOME", lib()).env("NVIDIA_SMI", cards).output().unwrap();
    let said = String::from_utf8_lossy(&run.stdout);
    assert!(said.contains(r#""device":"cpu""#), "{said} {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn stems_gives_four_stems_that_follow_the_music_across_pieces() {
    if !has_model("stems") {
        return skip("stems model not installed");
    }
    // 12 s (the model hears 7.8 s at a time: three overlapping pieces, the last one short): a bass tone for the first
    // 6 s, then kick drums alone.
    run_ffmpeg(&[
        "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "aevalsrc='if(lt(t,6),0.5*sin(2*PI*55*t),0.8*sin(2*PI*(50+80*exp(-mod(t,0.5)*30))*t)*exp(-mod(t,0.5)*10))':s=48000:d=12",
        "-ac", "2", &file("parts.wav"),
    ]);
    let result = ok_json(&["voice", "stems", &file("parts.wav"), &file("four")]);
    assert_eq!(result["stems"], serde_json::json!(["drums", "bass", "other", "vocals"]), "{result}");
    // The processor alone makes the same stems as the graphics card (where there is one for it).
    let on_cpu = cli_with(&["voice", "stems", &file("parts.wav"), &file("four-cpu")], &[("JOEDIT_AI_CPU", "1")]);
    assert!(on_cpu.stdout.contains(r#""device":"cpu""#), "{} {}", on_cpu.stdout, on_cpu.stderr);
    for name in ["drums", "bass", "other", "vocals"] {
        let samples = |folder: &str| -> Vec<f64> {
            let bytes = std::fs::read(file(&format!("{folder}/{name}.wav"))).unwrap();
            bytes[44..].chunks_exact(2).map(|s| f64::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0).collect()
        };
        let (here, cpu) = (samples("four"), samples("four-cpu"));
        assert_eq!(here.len(), cpu.len());
        let apart = (here.iter().zip(&cpu).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / here.len() as f64).sqrt();
        assert!(apart < 0.001, "{name}: {apart} apart on the {}", result["device"]);
        let info = sound::info(&file(&format!("four/{name}.wav"))).unwrap();
        assert!((info.duration - 12.0).abs() < 0.05, "{name}: {}", info.duration);
    }
    // The tone is bass, the kicks are drums, and each stem is quiet where its part is not playing.
    let (bass, drums) = (file("four/bass.wav"), file("four/drums.wav"));
    assert!(loudness(&bass, 5.0) > loudness(&drums, 5.0) + 10.0);
    // The last 5 s, cut out to measure them alone.
    let end = |name: &str| {
        run_ffmpeg(&["-loglevel", "error", "-y", "-ss", "7", "-i", &file(&format!("four/{name}.wav")), &file(&format!("end-{name}.wav"))]);
        loudness(&file(&format!("end-{name}.wav")), 0.0)
    };
    assert!(end("drums") > end("bass") + 10.0);
    // Splitting another song into the same folder with --only leaves no stem of the first song behind.
    ok_json(&["voice", "stems", &file("parts.wav"), &file("four"), "--only", "bass"]);
    for name in ["drums", "other", "vocals"] {
        assert!(!std::path::Path::new(&file(&format!("four/{name}.wav"))).exists(), "{name}.wav is left from the earlier split");
    }
    // The one stem and the rest are the whole song again.
    run_ffmpeg(&["-loglevel", "error", "-y", "-i", &file("parts.wav"), "-ar", "44100", "-c:a", "pcm_s16le", "-fflags", "+bitexact", &file("parts-16.wav")]);
    let samples = |path: &str| -> Vec<i32> { std::fs::read(file(path)).unwrap()[44..].chunks_exact(2).map(|s| i32::from(i16::from_le_bytes([s[0], s[1]]))).collect() };
    let (song, bass, rest) = (samples("parts-16.wav"), samples("four/bass.wav"), samples("four/without-bass.wav"));
    assert_eq!((song.len(), song.len()), (bass.len(), rest.len()));
    assert!(song.iter().zip(bass.iter().zip(&rest)).all(|(song, (bass, rest))| (song - bass - rest).abs() <= 3));
}

#[test]
fn a_new_paragraph_is_a_longer_pause_than_a_new_sentence() {
    if !has_model("kokoro") {
        return skip("kokoro model not installed");
    }
    // The longest silence inside the speech, in seconds.
    let pause = |name: &str, text: &str| {
        ok(&["voice", "speak", &file(name), "--text", text]);
        let bytes = std::fs::read(file(name)).unwrap();
        let loud: Vec<bool> = bytes[44..].chunks_exact(480).map(|step| step.chunks_exact(2).any(|s| i16::from_le_bytes([s[0], s[1]]).unsigned_abs() > 300)).collect();
        let (first, last) = (loud.iter().position(|l| *l).unwrap(), loud.iter().rposition(|l| *l).unwrap());
        loud[first..last].split(|l| *l).map(<[bool]>::len).max().unwrap() as f64 / 100.0
    };
    let sentences = pause("sentences.wav", "The boats are home. The harbor is quiet.");
    let paragraphs = pause("paragraphs.wav", "The boats are home.\n\nThe harbor is quiet.");
    assert!((0.25..0.85).contains(&sentences) && (0.85..1.2).contains(&paragraphs), "{sentences} {paragraphs}");
}

#[test]
fn a_voice_over_in_a_film_is_as_long_as_its_words_without_longer_pauses() {
    if !has_model("kokoro") {
        return skip("kokoro model not installed");
    }
    let seconds = |text: &str, narration: bool| {
        voice::speak(&file("over.wav"), text, &voice::SpeakOptions { narration, ..Default::default() }).unwrap();
        duration(&file("over.wav"))
    };
    // The lengths joEdit 4.0 gave them: films are cut to these.
    near(seconds("- red\n- yellow\n- green", false), 1.9, 0.02);
    near(seconds("- butter\n- sugar\n- flour\n- salt", false), 2.17, 0.02);
    let text = "The boats are home.\n\nThe harbor is quiet.\n\nThe lights go out.\n\nGood night.";
    let (film, spoken) = (seconds(text, false), seconds(text, true));
    near(film, 4.58, 0.02);
    assert!(film + 1.0 < spoken, "{film} {spoken}");
}

#[test]
fn a_movie_voice_over_is_spoken_mixed_and_captioned() {
    if !has_model("kokoro") || !has_whisper() {
        return skip("kokoro/whisper model missing");
    }
    let movie = serde_json::json!({
        "size": "320x180",
        "scenes": [{ "color": "#203040", "duration": 4 }],
        "voiceover": { "text": SENTENCE, "voice": "af_heart", "at": 0.3 },
        "captions": { "style": "bold" },
    });
    std::fs::write(file("vo.json"), movie.to_string()).unwrap();
    let result = ok_json(&["movie", "render", &file("vo.json"), &file("vo.mp4")]);
    assert!(result.get("warnings").is_none());
    frame_at(&file("vo.mp4"), 1.5, &file("vo.png"));
    frame_at(&file("vo.mp4"), 0.05, &file("vo-start.png"));
    assert!(region_diff(&file("vo-start.png"), &file("vo.png"), "320x60+0+110") > 0.03, "no captions at 1.5s");
    assert!(loudness(&file("vo.mp4"), 0.0) > -40.0);
}

#[test]
fn speak_refuses_unknown_engines_and_speeds_out_of_range() {
    let refused = |args: &[&str], words: &str| {
        let run = cli(args);
        assert_eq!(run.code, 1, "{args:?} should fail");
        assert!(run.stderr.contains(words), "{args:?}: {}", run.stderr);
    };
    refused(&["voice", "speak", &file("x.wav"), "--text", "hi", "--engine", "nope"], "Unknown engine");
    refused(&["voice", "speak", &file("x.wav"), "--text", "hi", "--speed", "0"], "--speed");
    refused(&["voice", "speak", &file("x.wav"), "--text", "hi", "--speed", "10"], "--speed");
    refused(&["voice", "speak", &file("x.wav"), "--text", "🎉🎉🎉"], "nothing to say");
    let consent = "Test voice made by the developer for a test";
    refused(&["voice", "clone", &file("x.wav"), "--sample", &SAMPLE, "--text", "Hi.", "--consent", consent, "--emotion", "5"], "--emotion");
    // A sample that is too short is refused before any work, and so is a file with no sound for stems.
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=0.5", &file("blip.wav")]);
    refused(&["voice", "clone", &file("x.wav"), "--sample", &file("blip.wav"), "--text", "Hi.", "--consent", consent], "seconds");
    setup();
    refused(&["voice", "stems", &file("silent.mp4"), &file("no-stems")], "no sound");
}

#[test]
fn script_words_line_up_with_the_words_heard() {
    use joedit::areas::listen::Word;
    let heard = |words: &[(&str, f64, f64)]| -> Vec<Word> { words.iter().map(|&(word, start, end)| Word { word: word.into(), start, end, speaker: None }).collect() };
    // "joEdit" was heard as two words, and "3.0.0" as five: the script's words get their times.
    let script = ["This", "is", "joEdit,", "version", "3.0.0."];
    let said = heard(&[
        ("This", 0.0, 0.2), ("is", 0.2, 0.4), ("Joe", 0.4, 0.6), ("Edit,", 0.6, 0.9), ("version", 1.0, 1.4),
        ("three", 1.5, 1.7), ("point", 1.7, 1.9), ("oh", 1.9, 2.0), ("point", 2.0, 2.2), ("oh.", 2.2, 2.4),
    ]);
    let times = joedit::areas::voice::line_up(&script, &said);
    assert_eq!(times, vec![(0.0, 0.2), (0.2, 0.4), (0.4, 0.9), (1.0, 1.4), (1.5, 2.4)]);
    // A word that was not heard at all shares the gap it was said in.
    let times = joedit::areas::voice::line_up(&["one", "two", "three"], &heard(&[("one", 0.0, 0.3), ("three", 1.0, 1.3)]));
    assert_eq!(times[1], (0.3, 1.0));
    // With no gap it takes a little of the word after it, or of the last word.
    let times = joedit::areas::voice::line_up(&["one", "two", "three"], &heard(&[("one", 0.0, 0.3), ("three", 0.3, 0.6)]));
    assert_eq!(times, vec![(0.0, 0.3), (0.3, 0.36), (0.36, 0.6)]);
    let times = joedit::areas::voice::line_up(&["one", "two"], &heard(&[("one", 0.0, 0.3)]));
    assert_eq!(times, vec![(0.0, 0.24), (0.24, 0.3)]);
    // Times that need no change stay as they are, so they never overlap.
    let times = joedit::areas::voice::line_up(&["one", "two"], &heard(&[("one", 0.0, 0.304), ("two", 0.304, 0.309)]));
    assert_eq!(times, vec![(0.0, 0.304), (0.304, 0.309)]);
}

#[test]
fn speak_says_every_word_of_a_long_sentence_and_no_emoji() {
    if !has_model("kokoro") || !has_whisper() {
        return skip("kokoro or whisper model not installed");
    }
    // 160 words with no full stop: too many sounds to say at once, so it is split at a comma or a space.
    let colors = ["red", "green", "blue", "gold", "white"];
    let words: Vec<String> = (0..20).map(|n| format!("the {} lantern glowed over the quiet harbor", colors[n % 5])).collect();
    let text = format!("{} and finally the tired sailors walked home", words.join(" "));
    ok(&["voice", "speak", &file("long.wav"), "--text", &text]);
    ok(&["listen", "transcribe", &file("long.wav"), &file("long.json"), "--model", "base"]);
    let heard: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(file("long.json")).unwrap()).unwrap();
    // Whisper writes British or American spelling as it likes ("harbour" or "harbor"): both count.
    let heard = heard["text"].as_str().unwrap().to_lowercase().replace("harbour", "harbor");
    assert!(heard.contains("walked home") && heard.matches("harbor").count() >= 18, "{heard}");
    // Emoji are left out (not read as "party popper"), with a warning.
    let result = ok_json(&["voice", "speak", &file("emoji.wav"), "--text", "Hello 🎉 world 😀"]);
    assert!(result["warnings"][0].as_str().unwrap().contains("Emoji"), "{result}");
    let said = ok_json(&["listen", "transcribe", &file("emoji.wav"), &file("emoji.json"), "--model", "base"])["text"].as_str().unwrap().to_lowercase();
    assert!(!said.contains("party") && !said.contains("grin"), "{said}");
    // Text mostly in a script the Kokoro voices cannot read is refused with what to use instead.
    let japanese = cli(&["voice", "speak", &file("x.wav"), "--text", "これは日本語の文章です", "--engine", "kokoro"]);
    assert!(japanese.code == 1 && japanese.stderr.contains("Japanese") && japanese.stderr.contains("say"), "{}", japanese.stderr);
}

#[test]
fn speak_words_keep_the_scripts_spelling() {
    if !has_model("kokoro") || !has_whisper() {
        return skip("kokoro or whisper model not installed");
    }
    let script = "This is joEdit speaking, version 3.0.0, made for agents.";
    let result = ok_json(&["voice", "speak", &file("brand.wav"), "--text", script, "--words", &file("brand.json")]);
    assert_eq!(result["words"], 9);
    let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(file("brand.json")).unwrap()).unwrap();
    let words: Vec<&str> = saved["words"].as_array().unwrap().iter().map(|w| w["word"].as_str().unwrap()).collect();
    assert_eq!(words, script.split_whitespace().collect::<Vec<_>>());
    let starts: Vec<f64> = saved["words"].as_array().unwrap().iter().map(|w| w["start"].as_f64().unwrap()).collect();
    assert!(starts.windows(2).all(|p| p[0] <= p[1]), "{starts:?}");
    // A subtitle file works too.
    ok(&["voice", "speak", &file("brand2.wav"), "--text", script, "--words", &file("brand.srt")]);
    assert!(std::fs::read_to_string(file("brand.srt")).unwrap().contains("joEdit"));
}

#[test]
fn speak_with_say_writes_word_times_too() {
    if !has_program("say") || !has_whisper() {
        return skip("say is macOS only (and needs the whisper model)");
    }
    let result = ok_json(&["voice", "speak", &file("say-words.wav"), "--text", SENTENCE, "--engine", "say", "--words", &file("say-words.json")]);
    assert_eq!(result["words"], 9);
    let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(file("say-words.json")).unwrap()).unwrap();
    assert_eq!(saved["words"][8]["word"], "dog.");
}

#[test]
#[cfg(unix)]
fn a_talking_photo_is_made_in_every_video_format() {
    let home = fake_home("talk-formats-home");
    paint(&file("face.png"), 64, 48, |_, _| [200, 160, 140, 255]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=1", &file("words.wav")]);
    fake_audio_engine(&home, "talk", &file("words.wav"), 64, 48);
    for (name, codecs) in [("talk.mp4", ["h264", "aac"]), ("talk.webm", ["vp9", "opus"]), ("talk.mov", ["h264", "aac"])] {
        let made = cli_in(&home, &home, &["video", "talk", &file("face.png"), &file("words.wav"), name, "--consent", "A drawn test picture, nobody real"], &[]);
        assert_eq!(made.code, 0, "{name}: {}", made.stderr);
        let info = joedit::core::shared::probe(&home.join(name).to_string_lossy()).unwrap();
        near(info.duration(), 1.0, 0.1);
        let codec = |stream: Option<&joedit::core::shared::Stream>| stream.map(|s| s.codec_name.clone()).unwrap_or_default();
        assert_eq!([codec(info.video()), codec(info.audio())], codecs, "{name}");
    }
}

#[test]
#[cfg(unix)]
fn the_only_voice_installed_speaks_plain_text() {
    let home = fake_home("expressive-only-home");
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=1", &file("take.wav")]);
    fake_audio_engine(&home, "expressive", &file("take.wav"), 2, 2);
    let speak = |args: &[&str]| cli_in(&home, &home, &[&["voice", "speak", "said.wav", "--text", "Good evening."][..], args].concat(), &[]);
    let plain = speak(&[]);
    assert_eq!(plain.code, 0, "{}", plain.stderr);
    assert!(plain.stdout.contains(r#""engine": "expressive""#) || plain.stdout.contains(r#""engine":"expressive""#), "{}", plain.stdout);
    // A plain voice asked for by name still needs its own model.
    let named = speak(&["--voice", "af_heart"]);
    assert!(named.code == 1 && named.stderr.contains("install kokoro"), "{}", named.stderr);
}

#[test]
fn a_mistyped_voice_is_an_error_also_without_the_expressive_voice() {
    let home = fake_home("mistyped-home");
    let result = cli_in(&home, &home, &["voice", "speak", "x.wav", "--text", "Hello.", "--voice", "zz_nobody"], &[]);
    assert!(result.code == 1 && result.stderr.contains("Unknown voice \"zz_nobody\""), "{}", result.stderr);
}
