# The Wan 2.2 video models on NVIDIA GPUs, with PyTorch and diffusers. (run.py uses wan_mlx.py on Macs instead.)
#
# How it fits on small computers (the --memory plan, picked from the GPU and RAM unless given):
#   full     22 GB+: everything on the GPU, up to 1280x704.
#   gpu      14-22 GB: the video model on the GPU, the text model only while reading the prompt; up to 960x544.
#   offload  10-14 GB: the video model streams onto the GPU layer by layer; up to 832x480.
#   small    under 10 GB: a 4-bit 5B model (saved once, then loaded quickly), or the 14B one layer by layer; up to 832x480.
#   cpu      no NVIDIA GPU: only to check that it works; very slow.
# Only one model at a time is in memory when RAM is tight. The VAE works in tiles below 22 GB.
import gc
import os
import shutil
import time

import numpy
import torch

import joedit_pack

MAX_SIZE = {"full": (1280, 704), "gpu": (960, 544), "offload": (832, 480), "small": (832, 480), "cpu": (512, 288)}
DISTILLED = "{0}_noise_260412/wan2.2_i2v_A14b_{0}_noise_lightx2v_4step_720p_260412-Q5_K_S.gguf"


def in_4bit(kind, config, source, part, **options):
    """A model in 4-bit numbers: made from the full one the first time the "small" plan runs, then read from the saved copy.
    The copy's name says what it was made of: the model's revision (the name of its folder) and the kind of 4-bit numbers."""
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    folder = os.path.join(home, "fastwan-4bit")
    name = f"{part}-nf4-bfloat16-{os.path.basename(os.path.normpath(source))[:12]}"
    saved, unfinished = os.path.join(folder, name), os.path.join(folder, "unfinished")
    if not os.path.exists(saved):
        shutil.rmtree(unfinished, ignore_errors=True)
        config = config(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        kind.from_pretrained(source, subfolder=part, quantization_config=config, **options).save_pretrained(unfinished)
        gc.collect()
        rename(unfinished, saved)  # only a whole copy gets the name
        for old in os.listdir(folder):  # copies of an earlier revision, and joEdit 3's, which were named after the part alone
            if old != name and (old == part or old.startswith(f"{part}-")):
                shutil.rmtree(os.path.join(folder, old), ignore_errors=True)
    return kind.from_pretrained(saved, **options)


def rename(old, new):
    for _ in range(50):  # Windows refuses while a virus scanner is still reading the new files
        try:
            return os.rename(old, new)
        except PermissionError:
            time.sleep(0.2)
    os.rename(old, new)


def packed_weights(file):
    """The weights of a .gguf file, left in the file: the system reads them when they are used and keeps them while there
    is memory to spare. (Copied into memory, as diffusers does, two 10 GB models push everything else out of 32 GB.)"""
    import warnings

    from diffusers.quantizers.gguf.utils import GGUFParameter
    from gguf import GGMLQuantizationType, GGUFReader

    plain = (GGMLQuantizationType.F32, GGMLQuantizationType.F16)
    weights = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (PyTorch would rather have numbers it may change; nothing here does)
        for part in GGUFReader(file).tensors:
            values = torch.from_numpy(part.data)
            weights[part.name] = values if part.tensor_type in plain else GGUFParameter(values, quant_type=part.tensor_type)
    return weights


def by_block(network, device):
    """Run a model block by block: each is copied onto the GPU for its turn and then let go. The weights stay where they
    are and are never copied back (diffusers' group offload does that, which would bring them all into memory)."""
    for name, part in network.named_children():
        if name != "blocks":
            part.to(device)
    for own in network._parameters.values():
        own.data = own.data.to(device)
    for block in network.blocks:
        home = [(weight, weight.data) for weight in block.parameters()]

        def come(*_, home=home):
            for weight, kept in home:
                weight.data = kept.to(device)

        def leave(*_, home=home):
            for weight, kept in home:
                weight.data = kept

        block.register_forward_pre_hook(come)
        block.register_forward_hook(leave, always_call=True)  # (also when it fails or is stopped)
    return network


class TinyDecoder:
    """The 2.2 VAE's decoder in small (TAEW2.2-Super by madebyollin, MIT), as on Macs: hard to tell apart, twenty times faster
    and under 1 GB. Every block sees the frame it is on and the one before."""

    def __init__(self, path, device):
        from safetensors.torch import load_file

        self.weights = {name.removeprefix("decoder."): weight.to(device, torch.float16) for name, weight in load_file(path).items() if name.startswith("decoder.")}
        self.memory = {}

    def _conv(self, name, x, **options):
        return torch.nn.functional.conv2d(x, self.weights[f"{name}.weight"], self.weights.get(f"{name}.bias"), **options)

    def _block(self, n, x):
        both = torch.cat([x, self.memory.get(n, torch.zeros_like(x))], 1)
        self.memory[n] = x
        both = self._conv(f"{n}.conv.0", both, padding=3, groups=both.shape[1])
        return x + self._conv(f"{n}.conv.3", self._conv(f"{n}.conv.1", both).relu())

    def _grow(self, stage, x):
        if stage == 3:
            x = torch.nn.functional.pixel_shuffle(self._conv("22", x, padding=1), 2)[0].float().clamp(0, 1)
            yield (x * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
            return
        first = 1 + 7 * stage
        for n in range(3):
            x = self._block(first + n, x)
        x = torch.nn.functional.pixel_shuffle(self._conv(f"{first + 3}", x, padding=1).relu(), 2)
        for frame in self._conv(f"{first + 6}.conv", x).split(self.weights[f"{first + 6}.conv.weight"].shape[1], 1):
            yield from self._grow(stage + 1, frame)

    def decode(self, latents):
        """The finished latents (1, 48, times, height, width) as pictures, one at a time: arrays of (height, width, 3) bytes."""
        with torch.no_grad():
            for n in range(latents.shape[2]):
                for k, frame in enumerate(self._grow(0, self._conv("0", latents[:, :, n].half()))):
                    if n or k == 3:  # (the first latent is one frame: the three before it are not real)
                        yield frame


class Engine:
    def __init__(self, places):
        self.places = places
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ram = float(os.environ.get("JOEDIT_RAM_GB") or 0)
        self.memory = "cpu"
        self.loaded = {}  # "network" and "vae": (what it is, the model)
        self.small = {}  # the 4-bit models of the "small" plan, which take turns on the card
        self.turns = joedit_pack.Turns()
        self.tokenizer = None

    def plan(self, wanted):
        """Which way to run, and the biggest size it renders."""
        if self.device == "cpu":
            self.memory = "cpu"
        elif wanted != "auto":
            self.memory = wanted
        else:
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            self.memory = "full" if vram >= 22 else "gpu" if vram >= 14 else "offload" if vram >= 10 and self.ram >= 24 else "small"
        return self.memory, MAX_SIZE[self.memory]

    def _get(self, slot, what, make):
        """The model in this slot, loaded when it is not the one asked for."""
        if self.loaded.get(slot, (None,))[0] != what:
            self._drop(slot)
            self.loaded[slot] = (what, make())
        return self.loaded[slot][1]

    def _small(self, name, load):
        """A 4-bit model, alone on the card. It is loaded once: until its next turn its weights wait in their files."""
        if name not in self.small:
            self.turns.clear()
            model = load()
            self.turns.add(name, model, model.config._name_or_path)
            self.small[name] = model
        self.turns.give(name)
        return self.small[name]

    def _drop(self, *slots):
        for slot in slots:
            self.loaded.pop(slot, None)
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def rest(self):
        """Leave the card between the parts of the work. Only what there is room for beside everything else stays."""
        self.turns.clear()
        if self.memory != "full" and self.ram < 48:
            self._drop("network")
        self._drop(*(["vae"] if self.memory in ("small", "offload") else []))

    def words(self, prompt):
        """The prompt as the numbers the video model reads (umT5): (512, 4096), zeros after the words."""
        from transformers import BitsAndBytesConfig, T5TokenizerFast, UMT5EncoderModel

        if self.ram < 48 or self.memory == "small":
            self._drop("network")  # the text model (11 GB) and the video model do not fit together
        source, options = self.places["text"], {"torch_dtype": torch.bfloat16}

        def load():
            if self.memory == "small":
                return self._small("text", lambda: in_4bit(UMT5EncoderModel, BitsAndBytesConfig, source, "text_encoder", **options))
            # On the GPU when it is big, else on the CPU (slower, but only once per prompt).
            return UMT5EncoderModel.from_pretrained(source, subfolder="text_encoder", **options).to("cuda" if self.memory == "full" else "cpu")

        if not self.tokenizer:
            self.tokenizer = T5TokenizerFast.from_pretrained(source, subfolder="tokenizer")  # (AutoTokenizer wants a config.json this repo lacks)
        tokens = self.tokenizer([" ".join(prompt.split())], max_length=512, truncation=True, return_tensors="pt")
        with torch.no_grad():
            text = load()
            hidden = text(tokens.input_ids.to(text.device), tokens.attention_mask.to(text.device)).last_hidden_state[0]
        words = numpy.zeros((512, hidden.shape[-1]), numpy.float32)
        words[: len(hidden)] = hidden.float().cpu().numpy()
        del text, hidden
        self.turns.clear()
        self._drop()
        return words

    def network(self, model, part):
        """The video model as a function: (latents, words, noise of each frame 0..1000, tick) to the direction towards noise."""
        from diffusers import WanTransformer3DModel

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        def load():
            if model == "wan-14b":
                from diffusers import GGUFQuantizationConfig

                network = WanTransformer3DModel.from_single_file(
                    packed_weights(os.path.join(self.places["distilled"], DISTILLED.format(part))), config=self.places["wan-14b"], subfolder="transformer",
                    quantization_config=GGUFQuantizationConfig(compute_dtype=dtype), torch_dtype=dtype)
                return by_block(network, self.device) if self.memory in ("small", "offload") else network.to(self.device)
            network = WanTransformer3DModel.from_pretrained(self.places[model], subfolder="transformer", torch_dtype=dtype)
            if self.memory == "offload":  # the weights stay in RAM; two blocks at a time go onto the GPU, while the ones before are working
                network.enable_group_offload(onload_device=torch.device(self.device), offload_device=torch.device("cpu"),
                                             offload_type="block_level", num_blocks_per_group=2, use_stream=self.device == "cuda")
                return network
            return network.to(self.device)

        def run(latents, words, noise, tick):
            if self.memory in ("small", "offload") and "vae" in self.loaded:
                # The VAE beside the network is a little too much for these GPUs, and Windows does not say so: it moves the
                # rest into ordinary memory, and every step takes 15 times as long. Loading it again takes 2 s.
                self._drop("vae")
            # Fetched here, not outside: whoever holds this function must not keep one 14B model alive while the next loads.
            if self.memory == "small" and model == "wan-5b":
                from diffusers import BitsAndBytesConfig

                self._drop("network")
                network = self._small(model, lambda: in_4bit(WanTransformer3DModel, BitsAndBytesConfig, self.places[model], "transformer", torch_dtype=dtype))
            else:
                network = self._get("network", (model, part, self.memory), load)
            blocks = len(network.blocks)
            done = [0]

            def count(*_):
                done[0] += 1
                tick(done[0], blocks)

            hooks = [block.register_forward_hook(count) for block in network.blocks]
            x = torch.from_numpy(numpy.asarray(latents, numpy.float32)).permute(3, 0, 1, 2)[None].to(self.device, dtype)
            words = torch.from_numpy(words)[None].to(self.device, dtype)
            if model == "wan-5b":  # every patch has its frame's noise
                noise = torch.tensor(numpy.asarray(noise, numpy.float32)).repeat_interleave(x.shape[3] * x.shape[4] // 4)[None]
            else:
                noise = torch.tensor([float(noise[0])])
            try:
                with torch.no_grad():
                    out = network(hidden_states=x, timestep=noise.to(self.device), encoder_hidden_states=words, return_dict=False)[0]
            finally:
                for hook in hooks:
                    hook.remove()
            return out[0].permute(1, 2, 3, 0).float().cpu().numpy()

        return run

    def _vae(self, model, width, height):
        from diffusers import AutoencoderKLWan

        def load():
            half = self.memory == "small"
            return AutoencoderKLWan.from_pretrained(self.places[model], subfolder="vae", torch_dtype=torch.bfloat16 if half else torch.float32).to(self.device)

        vae = self._get("vae", (model, self.memory), load)
        if self.memory != "full":
            # Two tiles along the long side (one up to 448 pixels), each as deep as the picture. The usual 256-pixel tiles
            # overlap so much that they draw everything more than twice.
            wide, long, short = width >= height, max(width, height), min(width, height)
            step = long if long <= 448 else -(-long // 64) * 32
            vae.enable_tiling(short if wide else step + 64, step + 64 if wide else short, short if wide else step, step if wide else short)
        side = lambda values: torch.tensor(values, device=vae.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        return vae, side(vae.config.latents_mean), side(vae.config.latents_std)

    def encode(self, model, pictures):
        """Pictures (1 frame, then fours; -1..1) as latents."""
        clip = numpy.concatenate(list(pictures))
        vae, mean, spread = self._vae(model, clip.shape[2], clip.shape[1])
        clip = torch.from_numpy(clip).permute(3, 0, 1, 2)[None].to(vae.device, vae.dtype)
        with torch.no_grad():
            latents = (vae.encode(clip).latent_dist.mode().float() - mean) / spread
        return latents[0].permute(1, 2, 3, 0).cpu().numpy()

    def decode(self, model, latents):
        """The finished latents as pictures, one at a time: arrays of (height, width, 3) bytes."""
        self.rest()
        try:
            if model == "wan-5b" and os.path.exists(self.places["tiny"]):
                latents = torch.from_numpy(latents.astype(numpy.float32)).permute(3, 0, 1, 2)[None].to(self.device)
                yield from TinyDecoder(self.places["tiny"], self.device).decode(latents)
            else:
                yield from self._decode(model, latents)
        finally:  # (also when not every picture was wanted)
            self.rest()

    def _decode(self, model, latents):
        block = 16 if model == "wan-5b" else 8  # pixels a latent covers
        vae, mean, spread = self._vae(model, latents.shape[2] * block, latents.shape[1] * block)
        latents = torch.from_numpy(latents.astype(numpy.float32)).permute(3, 0, 1, 2)[None].to(vae.device)
        with torch.no_grad():
            clip = vae.decode((latents * spread + mean).to(vae.dtype), return_dict=False)[0][0]  # 3 x frames x height x width, -1..1
        for n in range(clip.shape[1]):  # (a frame at a time, so the whole clip is never in RAM as full numbers)
            yield ((clip[:, n].float().clamp(-1, 1) + 1) * 127.5 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
