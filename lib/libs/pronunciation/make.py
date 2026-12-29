"""Writes english.txt.gz: how English words sound, in the alphabet the Kokoro voices learned (voice.rs reads it).
One line per word, sorted: the word, its American sounds and its British ones, with tabs between (empty: not known).
The sounds are those of Misaki, the reader Kokoro was made with (github.com/hexgrad/misaki, Apache-2.0).
Words that are said in more than one way are left out, and so are the small words that change with the sentence:
voice.rs asks espeak-ng for those.   Run: python3 make.py"""
import gzip, json, os, urllib.request

REVISION = "fba1236595f2d2bf21d414ba6e57d25256afada3"
SMALL_WORDS = set("""a an the to of in on at by for from with into as and or but if than then so that this these those there
i me my mine we us our you your he him his she her it its they them their who whom whose which what when where why how
is am are was were be been being do does did done have has had having will would shall should can could may might must
not no nor i'm i'd i'll i've we're we'd we'll we've you're you'd you'll you've he's he'd he'll she's she'd she'll it's it'd
it'll they're they'd they'll they've that's there's here's what's who's let's some any just""".split())

# Words Misaki's list lacks and the espeak-ng in joEdit says wrong ("time-i-out"): American, British.
MORE = {
    "macbook": ("mˈækbˌʊk", "mˈakbˌʊk"), "timeout": ("tˈImˌWt", "tˈImWt"), "timeouts": ("tˈImˌWts", "tˈImWts"),
    "bowed": ("bˈWd", "bˈWd"), "bowing": ("bˈWɪŋ", "bˈWɪŋ"), "jameson": ("ʤˈAmsən", "ʤˈAmsən"), "bateman": ("bˈAtmən", "bˈAtmən"),
    "salesmen": ("sˈAlzmən", "sˈAlzmən"), "salespeople": ("sˈAlzpˌipᵊl", "sˈAlzpˌiːpᵊl"), "linemen": ("lˈInmən", "lˈInmən"),
    "wiseman": ("wˈIzmən", "wˈIzmən"), "statesmen": ("stˈAtsmən", "stˈAtsmən"), "tradesmen": ("tɹˈAdzmən", "tɹˈAdzmən"),
    "spokesmen": ("spˈOksmən", "spˈQksmən"), "cavemen": ("kˈAvmˌɛn", "kˈAvmɛn"), "whiteman": ("wˈItmən", "wˈItmən"),
    "stoneman": ("stˈOnmən", "stˈQnmən"), "roseanne": ("ɹOzˈæn", "ɹQzˈan"), "moseley": ("mˈOzli", "mˈQzli"), "whiteley": ("wˈItli", "wˈItli"),
    "lineker": ("lˈInəkəɹ", "lˈInɪkə"), "robeson": ("ɹˈObsən", "ɹˈQbsən"), "rosemont": ("ɹˈOzmˌɑnt", "ɹˈQzmɒnt"),
    "marylebone": ("mˈæɹələbˌOn", "mˈaɹɪləbən"), "gameday": ("ɡˈAmdˌA", "ɡˈAmdA"), "gameboy": ("ɡˈAmbˌY", "ɡˈAmbY"),
    "gamescom": ("ɡˈAmzkˌɑm", "ɡˈAmzkɒm"), "rosebush": ("ɹˈOzbˌʊʃ", "ɹˈQzbʊʃ"), "placemat": ("plˈAsmˌæt", "plˈAsmat"), "placemats": ("plˈAsmˌæts", "plˈAsmats"),
}

def words(name):
    address = f"https://raw.githubusercontent.com/hexgrad/misaki/{REVISION}/misaki/data/{name}_gold.json"
    found = json.load(urllib.request.urlopen(address))
    fits = lambda word, sounds: isinstance(sounds, str) and len(word) > 1 and " " not in word and word.lower() not in SMALL_WORDS
    # Kokoro 1.0 says the American tap as T and the caught t of "button" as t.
    return {word: sounds.replace("ɾ", "T").replace("ʔ", "t") for word, sounds in found.items() if fits(word, sounds)}

american, british = words("us"), words("gb")
for word, (us, gb) in MORE.items():
    american.setdefault(word, us)
    british.setdefault(word, gb)
lines = sorted((f"{word}\t{american.get(word, '')}\t{british.get(word, '')}" for word in american | british), key=lambda line: line.split("\t")[0].encode())
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "english.txt.gz"), "wb") as file:
    file.write(gzip.compress("\n".join(lines).encode(), 9, mtime=0))
print(len(lines), "words")
