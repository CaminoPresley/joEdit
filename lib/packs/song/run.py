# Whole songs from a description (and lyrics) with ACE-Step 1.5, plus singing over an instrumental, remaking one
# part of a song, and producing a track again (cover).
# Usage: python run.py <work-folder> --prompt "..." [--lyrics "..."] [--duration 30] [--bpm N] [--key "A minor"] [--time 4]
#                      [--seed N] [--steps N] [--model turbo|sft|base|xl] [--task song|sing|repaint|cover]
#                      [--source song.wav] [--start S] [--end S] [--strength 0.5] [--guidance 7]
#   song     a new song from the description (and lyrics). An instrumental gets section tags for its length
#            (intro, verse, chorus, bridge, outro), so it has a form instead of wandering.
#   sing     a vocal track sung over --source (an instrumental), from --lyrics; the base model's "lego" task.
#   repaint  remakes --start..--end seconds of --source to the description (and lyrics), keeping the rest.
#   cover    plays and produces --source again to the description: its form, chords and timing stay
#            (--strength: how closely, 0..1).
# Prints one line of JSON: {"file", "duration", "seed", "model", "device", "tier", "lm", "backend", "offload", "seconds", "ramGb"}, plus "vramGb" on NVIDIA.
# Runs as a joEdit worker too (see ../joedit_pack.py): the models stay loaded between songs.
# The models (several GB) download into checkpoints/ next to this pack's environment when it is installed;
# `install song --extra sft,base,xl` adds the bigger models (JOEDIT_EXTRA).
import argparse
import contextlib
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joedit_pack

warnings.filterwarnings("ignore")

# The music models: turbo is fast (8 steps, no guidance); sft follows the prompt more closely (guided, ~32 steps);
# base can also add a track to existing music (sing); xl is the 4-billion-parameter sft (best, biggest).
MODELS = {"turbo": "acestep-v15-turbo", "sft": "acestep-v15-sft", "base": "acestep-v15-base", "xl": "acestep-v15-xl-sft"}
STEPS = {"turbo": 8, "sft": 32, "base": 32, "xl": 32}
# How much of the work goes into a song's outline (the noisy first steps) rather than its detail: ACE-Step's own
# setting for every model in its app and its server.
SHIFT = 3.0

parser = argparse.ArgumentParser()
parser.add_argument("folder")
parser.add_argument("--prompt", required=True)
parser.add_argument("--lyrics", default="")
parser.add_argument("--duration", type=float, default=30)
parser.add_argument("--bpm", type=int, default=None)
parser.add_argument("--seed", type=int, default=-1)
parser.add_argument("--steps", type=int, default=0)  # 0 = the model's own (turbo 8, the others 32); turbo takes at most 20
parser.add_argument("--model", default="", choices=["", *MODELS])  # "" = turbo (base for sing)
parser.add_argument("--task", default="song", choices=["song", "sing", "repaint", "cover"])
parser.add_argument("--source", default=None)
parser.add_argument("--start", type=float, default=0)
parser.add_argument("--end", type=float, default=-1)
parser.add_argument("--language", default="unknown")  # the lyrics' language (en, es, ja …): sing and repaint can't detect it
parser.add_argument("--guidance", type=float, default=7.0)  # how closely the guided models follow the prompt (turbo ignores it)
parser.add_argument("--key", default="")  # "A minor", "F# major" ("" = the model decides)
parser.add_argument("--time", default="")  # beats per bar: 2, 3, 4 or 6 ("" = the model decides)
parser.add_argument("--strength", type=float, default=0.5)  # cover: how closely it keeps the source (0..1)

# Keep ACE-Step's models inside joEdit's pack folder (lib/.packs/song/checkpoints).
home = os.path.dirname(os.path.dirname(sys.executable))
os.environ.setdefault("ACESTEP_PROJECT_ROOT", home)
os.environ.setdefault("ACESTEP_CHECKPOINTS_DIR", os.path.join(home, "checkpoints"))
CHECKPOINTS = os.environ["ACESTEP_CHECKPOINTS_DIR"]


def load(downloading=False):
    import torch
    from acestep.gpu_config import find_best_lm_model_on_disk, get_global_gpu_config, get_gpu_config, resolve_lm_backend
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler

    apple = torch.backends.mps.is_available()
    # ACE-Step's own settings for this GPU's memory (tiers: <=4, 4-6, 6-8, 8-12, 12-16, 16-20, 20-24 GB, more):
    # whether parts wait in RAM until they run (offload), and which language model fits.
    gpu = get_gpu_config()
    offload = gpu.offload_to_cpu_default
    on_disk = sorted(name for name in os.listdir(CHECKPOINTS) if name.startswith("acestep-5Hz-lm-")) if os.path.isdir(CHECKPOINTS) else []
    # The tier's language model if it is on disk, else the 1.7B that `install song` adds. Tiers under 6 GB skip it (no "thinking").
    use_lm = downloading or gpu.init_lm_default
    lm_model = (find_best_lm_model_on_disk(gpu.recommended_lm_model, on_disk) or "acestep-5Hz-lm-1.7B") if use_lm else None
    # vLLM is the fast engine on Linux NVIDIA; Windows has no vLLM, so it uses plain PyTorch ("pt"); Macs use MLX.
    backend = "pt" if sys.platform == "win32" else resolve_lm_backend(None, gpu)

    device = "mps" if apple else "cuda" if torch.cuda.is_available() else "cpu"
    models = {"dit": light_handler() if apple else AceStepHandler(), "model": None, "llm": LLMHandler(), "lm": lm_model, "backend": backend if lm_model else None,
              "offload": offload, "offload_dit": gpu.offload_dit_to_cpu_default, "tier": gpu.tier, "device": device,
              "turns": joedit_pack.Turns() if offload and device == "cuda" else None}
    load_quickly()
    # On all but the biggest cards ACE-Step stops planning a song after 8 minutes, and the rest of a longer one is silent.
    # (By its own notes the length hardly changes what a song takes of the card.)
    get_global_gpu_config().max_duration_with_lm = 600
    # The music model first: loading it takes more memory than keeping it does.
    use_model(models, "turbo")
    if lm_model:
        status, ok = models["llm"].initialize(
            checkpoint_dir=CHECKPOINTS, lm_model_path=lm_model, backend=backend, device="auto", offload_to_cpu=offload, dtype=None,
        )
        if not ok:
            raise SystemExit(f"ACE-Step language model failed to load: {status}")
    if models["turns"] and models["backend"] == "pt":
        turns, llm = models["turns"], models["llm"]
        turns.add("llm", llm.llm, os.path.join(CHECKPOINTS, lm_model))
        llm._load_model_context = lambda: turn(turns, "llm")
    if apple:
        torch.mps.empty_cache()  # what loading left behind
    return models


def load_quickly():
    """Three slow things in ACE-Step's language model, without what makes them slow."""
    import torch
    from acestep import llm_inference
    from transformers.models.qwen3 import modeling_qwen3

    tokenizer, model = llm_inference.AutoTokenizer, llm_inference.AutoModelForCausalLM

    class Tokenizer:
        # 65,000 of its words are special, and transformers compares each with all the others (13 s) when it gets them as a
        # list. The tokenizer's own file has them too, marked as special.
        from_pretrained = staticmethod(lambda path, **options: tokenizer.from_pretrained(path, additional_special_tokens=[], **options))

    class Model:
        # As the numbers in the file, not first as twice as big ones.
        from_pretrained = staticmethod(lambda path, **options: model.from_pretrained(path, torch_dtype="auto", **options))

    llm_inference.AutoTokenizer, llm_inference.AutoModelForCausalLM = Tokenizer, Model
    if torch.cuda.is_available():
        # Two steps for the card instead of six, 113 times a word: a quarter less time, as exact. (In one step it is less exact.)
        modeling_qwen3.Qwen3RMSNorm.forward = lambda norm, x: norm.weight * torch.nn.functional.rms_norm(x, norm.weight.shape, None, norm.variance_epsilon)


working = []  # the parts of the models at work now, the innermost last


@contextlib.contextmanager
def turn(turns, name):
    """ACE-Step's own way to put a part on the card copies it there and back up to three times a song."""
    turns.give(name, beside=1.2)
    working.append(name)
    try:
        yield
    finally:
        working.pop()
        if working:  # (the part it was called from may have made room)
            turns.give(working[-1], beside=1.2)


def light_handler():
    """ACE-Step's handler for Macs, lighter: ACE-Step runs the music model in MLX but keeps PyTorch's copy of it too, and
    everything in 32-bit, which fills a 24 GB Mac. Here that copy goes once MLX has it, and the models run in bfloat16,
    the precision they are published in (and run in on NVIDIA)."""
    import gc

    import mlx.core as mx
    import torch
    from acestep.handler import AceStepHandler
    from mlx.utils import tree_map

    half = lambda value: value.astype(mx.bfloat16)
    # The decoder that makes the sound runs in float16: half the memory at its peak, and what that changes is 51 dB
    # under the music (its own error is 14 dB under it).
    os.environ.setdefault("ACESTEP_MLX_VAE_FP16", "1")

    def failed(**_):
        # ACE-Step calls this while it handles the error that stopped MLX: that one is told.
        error = sys.exc_info()[1]
        reason = f"{type(error).__name__}: {error}"
        if any(word in reason.lower() for word in ("memory", "malloc", "allocat")):
            raise RuntimeError(f"the music model ran out of memory: close other programs, or make a shorter song ({reason})")
        raise RuntimeError(f"the music model stopped ({reason})")

    class LightHandler(AceStepHandler):
        def _load_main_model_from_checkpoint(self, **options):
            self.dtype = torch.bfloat16
            return super()._load_main_model_from_checkpoint(**options)

        def _init_mlx_dit(self, compile_model=False):
            if not super()._init_mlx_dit(compile_model):
                return False
            decoder, rope = self.mlx_decoder, self.mlx_decoder.rotary_emb
            self.model.decoder = None
            self.model.generate_audio = failed  # what ACE-Step tries when MLX fails: PyTorch's copy, which is gone
            decoder.update(tree_map(half, decoder.parameters()))
            rope._cos, rope._sin = half(rope._cos), half(rope._sin)
            mx.eval(decoder.parameters(), rope._cos, rope._sin)
            # The time of each step is worked out in 32-bit, then used in 16-bit.
            for name in ("time_embed", "time_embed_r"):
                setattr(decoder, name, lambda t, embed=getattr(decoder, name): tuple(half(value) for value in embed(t)))

            def step(hidden_states, timestep, timestep_r, encoder_hidden_states, context_latents, **options):
                velocity, cache = decoder(half(hidden_states), timestep, timestep_r, half(encoder_hidden_states), half(context_latents), **options)
                return velocity.astype(mx.float32), cache

            self.mlx_decoder = step
            # What stays shares its blocks of memory with the copy that went: only moving it out and back frees them.
            staying = [self.model, self.text_encoder, self.vae]
            for part in staying:
                part.to("cpu")
            gc.collect()
            torch.mps.empty_cache()
            mx.clear_cache()
            for part in staying:
                part.to("mps")
            return True

        def _mlx_run_diffusion(self, **options):
            # The finished song's latents stay in 32-bit for the decoder that makes the sound.
            self.dtype = torch.float32
            try:
                return super()._mlx_run_diffusion(**options)
            finally:
                self.dtype = torch.bfloat16

    return LightHandler()


def drop_model(models):
    """Free the music model's memory."""
    import gc
    import torch

    models["model"] = models["dit"].model = models["dit"].mlx_decoder = None
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def use_model(models, name):
    """Load this music model (one at a time: switching swaps it, the language model stays)."""
    if models["model"] == name:
        return
    if not os.path.isdir(os.path.join(CHECKPOINTS, MODELS[name])):
        raise SystemExit(f'The "{name}" song model is not installed. Run: joedit install song --extra {name}')
    # Free the model in use first (ACE-Step only does this on NVIDIA), so two never share the memory.
    if models["model"]:
        drop_model(models)
    status, ok = models["dit"].initialize_service(
        project_root=home, config_path=MODELS[name], device="auto",
        offload_to_cpu=models["offload"], offload_dit_to_cpu=models["offload_dit"],
    )
    if not ok:  # what did load must not stay; the next request loads its own model
        drop_model(models)
    if not ok and "out of memory" in status:
        raise SystemExit(f'The "{name}" song model does not fit in this computer\'s free memory '
                         "(xl needs about 10 GB for itself). "
                         "Use --model turbo or sft, or close other programs.")
    if not ok:
        raise SystemExit(f"ACE-Step music model {name} failed to load: {status}")
    if models["turns"]:
        turns, dit = models["turns"], models["dit"]
        for part, folder, kind in (("model", MODELS[name], dit.dtype), ("vae", "vae", dit._get_vae_dtype()), ("text_encoder", "Qwen3-Embedding-0.6B", dit.dtype)):
            turns.add(part, getattr(dit, part).to(kind), os.path.join(CHECKPOINTS, folder))
        dit.silence_latent = dit.silence_latent.to("cuda", dit.dtype)
        dit._load_model_context = lambda part: turn(turns, part)
    models["model"] = name


# `joedit install song` runs this once: it downloads the models, then loads them to check; after that every run is offline.
# JOEDIT_EXTRA (from `install song --extra sft,xl`) adds the bigger music models.
def download():
    from acestep.model_downloader import ensure_main_model
    from huggingface_hub import snapshot_download

    extra = [name.strip() for name in os.environ.get("JOEDIT_EXTRA", "").split(",") if name.strip()]
    for name in extra:
        if name not in MODELS:
            raise SystemExit(f"Unknown song model {name}. Models: {', '.join(MODELS)}")
    # The main download first: turbo, the VAE, the text encoder and the 1.7B language model, which load() needs.
    ok, status = ensure_main_model(CHECKPOINTS)
    if not ok:
        raise SystemExit(f"ACE-Step download failed: {status}")
    for name in extra:
        snapshot_download("ACE-Step/" + MODELS[name], local_dir=os.path.join(CHECKPOINTS, MODELS[name]))
    load(downloading=True)
    return {"downloaded": "ACE-Step 1.5", "extra": extra}


def seed_everything(seed, device):
    """A fixed seed seeds every random source: ACE-Step only seeds its language model when it makes several songs at once."""
    import random

    import numpy
    import torch

    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS
    if device == "mps":
        import mlx.core

        mlx.core.random.seed(seed)


def instrumental_form(duration):
    """Section tags for an instrumental of this length (joEdit asks for about 4 s more than the song gets): a form for the model to follow."""
    if duration < 28:
        return "[Instrumental]"
    parts = ["Intro", "Verse", "Chorus", "Outro"] if duration < 54 else ["Intro", "Verse", "Chorus", "Verse", "Chorus", "Bridge", "Chorus", "Outro"]
    return "\n\n".join(f"[{part}]\n[Instrumental]" for part in parts)


def make(models, args, progress):
    from acestep.constants import TASK_INSTRUCTIONS
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    name = args.model or ("base" if args.task == "sing" else "turbo")
    if args.task == "sing" and name != "base":
        raise SystemExit("sing uses the base model (the only one that adds a track to existing music).")
    if args.task != "song" and not args.source:
        raise SystemExit(f"{args.task} needs --source (the music to work on).")
    if models["model"] != name:
        progress(phase=f"loading the {name} model")
        use_model(models, name)
    if args.seed >= 0:
        seed_everything(args.seed, models["device"])

    lyrics = args.lyrics.strip()
    common = dict(caption=args.prompt, bpm=args.bpm, inference_steps=args.steps or STEPS[name], seed=args.seed, guidance_scale=args.guidance,
                  keyscale=args.key, timesignature=args.time, shift=SHIFT)
    if args.task == "song":
        params = GenerationParams(
            task_type="text2music", thinking=bool(models["lm"]),  # the language model plans the song first when there is one
            lyrics=lyrics or instrumental_form(args.duration), instrumental=not lyrics, duration=args.duration, **common,
        )
    elif args.task == "cover":
        # "cover": the source's structure (form, chords, timing) is kept and played again to the description.
        params = GenerationParams(
            task_type="cover", instruction=TASK_INSTRUCTIONS["cover"], src_audio=args.source, audio_cover_strength=args.strength,
            thinking=False, lyrics=lyrics or "[Instrumental]", instrumental=not lyrics, vocal_language=args.language,
            duration=args.duration, **common,
        )
    elif args.task == "sing":
        # "lego": the base model writes one new track (here the lead vocal) that fits the music it hears.
        params = GenerationParams(
            task_type="lego", instruction=TASK_INSTRUCTIONS["lego"].format(TRACK_NAME="VOCALS"), src_audio=args.source,
            thinking=False, lyrics=lyrics, instrumental=False, vocal_language=args.language,
            repainting_start=args.start, repainting_end=args.end, **common,
        )
    else:
        # "repaint": the part between start and end is made again; the music around it stays as it was.
        params = GenerationParams(
            task_type="repaint", instruction=TASK_INSTRUCTIONS["repaint"], src_audio=args.source, thinking=False,
            lyrics=lyrics or "[Instrumental]", instrumental=not lyrics, vocal_language=args.language,
            repainting_start=args.start, repainting_end=args.end, **common,
        )
    # A fixed seed (>= 0) makes the same song again; -1 picks a new random one.
    fixed = args.seed >= 0
    config = GenerationConfig(batch_size=1, audio_format="wav", use_random_seed=not fixed, seeds=[args.seed] if fixed else None)
    # ACE-Step reports progress as a fraction with a description.
    report = lambda fraction, desc=None, **_: progress(round(fraction * 100), 100, phase=desc)
    try:
        result = generate_music(models["dit"], models["llm"], params=params, config=config, save_dir=args.folder, progress=report)
    finally:
        if models["turns"]:
            models["turns"].clear()
    if not result.success:
        raise SystemExit(f"Song generation failed: {result.status_message}")
    audio = result.audios[0]
    return {
        "file": audio["path"], "duration": args.duration, "seed": audio.get("params", {}).get("seed", args.seed), "model": name,
        "device": models["device"], "tier": models["tier"], "lm": models["lm"], "backend": models["backend"], "offload": models["offload"],
    }


if __name__ == "__main__":
    joedit_pack.main("song", parser, download, load, make)
