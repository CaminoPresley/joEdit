# voice: speech, cloning and stems

`joedit voice <command>`. In a film, a shot's `line` is spoken for you, before its clip is made. How to write and direct a read: `joedit guide prompts` and `sound`.
```
speak <out.wav> --text "..." [--file script.txt] [--voice af_heart|james|"a description"] [--style "warm, unhurried"] [--speed 1] [--words words.json]
      [--engine auto|kokoro|expressive|say] [--language en|zh|de|es|fr|ja|ko] [--seed N]
voices                                      → the Kokoro, expressive and macOS say voices, and the tags the expressive one says
clone <out.wav> --sample voice.wav (--text "..." | --file script.txt) --consent "who agreed, and when" [--emotion 0.5] [--pace 0.5]
stems <music> <folder> [--only vocals|drums|bass|other] [--model htdemucs]   → vocals.wav drums.wav bass.wav other.wav
```
- **`--style`** directs the expressive engine the way you'd direct a person: "tired, amused, close to the microphone, slower on the last sentence". Speak each line of a film separately, make two or three with different directions, and keep the one with the
  right thought behind it.
- **The expressive engine** (`install expressive`, Ming 3.0) speaks English, Chinese, German, Spanish, French, Japanese and Korean. Its voices are `james`, `emma`, `george` and `charlotte`, or a description (`--voice "an elderly British man, deep and slow"`): repeat the same description word for word and it is
  the same person in every line. Tags in the text are performed: `[Laughter]`, `[Sigh]`, `[Breathing]`, `[Cough]`, `[Uhm]`, `[Surprise-oh]`. With `speech` (or `whisper`) installed joEdit listens back and tries other seeds when words went missing; `--seed` starts from another one. A line takes 6 to 14 s on an M5 Pro, about 6 on an RTX 4060.
- **`--engine auto`** speaks plain text with Kokoro, and takes the expressive engine when you ask for a style, a tag, a language or one of its voices (or when it is the only one here). A Kokoro voice takes no direction: `--voice af_heart --style ...` warns and speaks it plainly.
- `speak` with Kokoro (`install kokoro`): natural voices in American and British English, plus Spanish, French, Italian and Portuguese. Good picks: `af_heart` (warm), `am_michael` (warm male), `bm_george` (classic narrator), `af_bella` (lively). `--words` saves the time of every word, ready for `video captions --transcript` (or a `.srt`/`.vtt` file); every word keeps the script's own spelling (names like "joEdit", numbers like "3.0.0"). `--engine say` uses the built-in macOS voices (any language they have). `--speed` is 0.5-2. Emoji are left out (a voice would read their names). Kokoro voices read the Latin alphabet: a few words in another script are left out with a warning, and text mostly in another script (Japanese, Arabic …) is refused with what to use instead. Long sentences are spoken whole: a sentence too long to say at once is split at a comma or a space.
- **Write the script as you would print it**: in English a Kokoro voice reads "$2.5M", "12/29/2026", "10:30 AM", "5 kg", "2 1/2 cups", "Dr. Lee", "St. James St.", "Henry VIII", "212-555-0142", "www.site.com", "vs.", "3.0.0" and "U.S." the way a narrator does. Spanish, French, Italian and Portuguese read money, times, decimals, common units, web addresses and titles; write out their dates, fractions, telephone numbers and Roman numerals. What may mean two things is said as it is written ("5/6/2026", "part 1/2", "555-1234", "src/lib"), so write such a thing in words too. In `speak` and `clone` an empty line starts a new paragraph, with a longer pause; in a film or a movie it does not, so the length of a voice-over stays what it was. Brackets, quotes and long dashes ( — ) are heard as short pauses. When a name comes out wrong, spell it as it sounds.
- `clone` (`install clone`, Chatterbox, runs inside joEdit on the CPU) speaks new words in the voice of a 5–20 second sample, in English. It needs `--consent` with a sentence about whose voice it is and that they agreed; that statement is saved in `<out>.consent.txt` (with a fingerprint of the sample) and in the file's metadata, and the speech carries Chatterbox's inaudible Perth watermark. `--emotion` 0.25 (calm) … 1 (very expressive); `--pace` lower is slower and more deliberate (0 = plain, no guidance); both are 0..1. A long script is said in parts of a few sentences, as long as you like, with a longer pause at an empty line. A sample under 2 seconds, or with no sound, is refused. The first clone in a run loads the models (`loadSeconds`); clones after it in the same run (a movie's lines) start at once.
- `stems` (`install stems`, Demucs v4) splits any song or video sound; about 1.5 s of work per 10 s of music on an Apple Silicon processor. `--only vocals` gives `vocals.wav` and `without-vocals.wav`: voice isolation from noisy footage, karaoke backing tracks, remixes, or ducking a song's music under new speech. `without-` is the song minus that stem, so nothing else goes missing. When a stem would clip, all are turned down by the same amount (the answer says how much): mixed together at one level they are the song again. An hour of sound takes no more memory than a minute, and about 1.3 GB of room on the disk per stem and hour while it works.

**Narration over finished pictures, no microphone**
```
joedit voice speak narration.wav --file script.txt --voice bm_george --words words.json
joedit sound duck music.mp3 narration.wav mix.wav
joedit video add-audio visuals.mp4 narrated.mp4 --audio mix.wav
joedit video captions narrated.mp4 final.mp4 --transcript words.json --style minimal
```
(or a film's `line`s, or `"voiceover"` in a movie file, which do all of this)

Related: `sound`, `video` (`talk`, `captions`), `listen` (`transcribe`, `speakers`).
