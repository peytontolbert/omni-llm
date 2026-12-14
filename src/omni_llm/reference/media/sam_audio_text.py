"""Offline SAM Audio text-prompt separation with the upstream separation and DACVAE code.

Only the text-conditioned inference components are loaded.
Load upstream inference modules in the isolated worker, omitting their eager
optional imports. Only the unconditioned-video branch is valid in this worker.
"""

import ast
import sys
import types
import json
import torch
import soundfile as sf
from safetensors import safe_open
from omni_llm.config import checkpoint_path, SOURCES as RUNTIME


def package(name, path):
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    sys.modules[name] = mod
    return mod


def leaf(name, path, *, omit=(), inject=None, exclude_classes=()):
    """Read an upstream Python module without importing optional training packages."""
    tree = ast.parse(path.read_text(), filename=str(path))
    tree.body = [
        n
        for n in tree.body
        if not (
            isinstance(n, ast.ImportFrom)
            and n.module in omit
            or isinstance(n, ast.Import)
            and all(a.name in omit for a in n.names)
            or isinstance(n, ast.ClassDef)
            and n.name in exclude_classes
        )
    ]
    mod = types.ModuleType(name)
    mod.__package__ = name.rpartition(".")[0]
    mod.__file__ = str(path)
    mod.__dict__.update(inject or {})
    sys.modules[name] = mod
    import __future__

    exec(
        compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag),
        mod.__dict__,
    )
    return mod


def separate(path, prompt):
    from torchaudio.functional import resample
    from transformers import AutoTokenizer, T5Config, T5EncoderModel
    from accelerate import init_empty_weights

    sam = RUNTIME / "sam-audio/sam_audio"
    dac = RUNTIME / "dacvae/dacvae"
    core = RUNTIME / "perception_models/core"
    for name, root in [
        ("sam_audio", sam),
        ("sam_audio.model", sam / "model"),
        ("core", core),
        ("core.audio_visual_encoder", core / "audio_visual_encoder"),
        ("dacvae", dac),
        ("dacvae.nn", dac / "nn"),
        ("dacvae.model", dac / "model"),
    ]:
        package(name, root)
    from sam_audio.model.config import SAMAudioConfig
    from dacvae.nn.bottleneck import VAEBottleneck

    layers = leaf(
        "dacvae.model.networks",
        dac / "model/dacvae.py",
        omit=("audiotools.ml", "base"),
        exclude_classes=("DAC", "DACVAE"),
    )
    codec = leaf("sam_audio.model.codec", sam / "model/codec.py", omit=("dacvae",))

    class Codec(codec.DACVAE):
        def __init__(self, cfg):
            torch.nn.Module.__init__(self)
            self.encoder = layers.Encoder(
                cfg.encoder_dim, cfg.encoder_rates, cfg.latent_dim
            )
            self.decoder = layers.Decoder(
                cfg.latent_dim, cfg.decoder_dim, cfg.decoder_rates, [8, 5, 4, 2]
            )
            self.quantizer = VAEBottleneck(
                cfg.latent_dim, cfg.codebook_size, cfg.codebook_dim
            )
            self.hop_length = cfg.hop_length
            self.sample_rate = cfg.sample_rate

    from sam_audio.model.text_encoder import T5TextEncoder

    class TextEncoder(T5TextEncoder):
        def __init__(self, cfg):
            torch.nn.Module.__init__(self)
            # The local MusicGen release includes the frozen t5-base encoder.
            root = checkpoint_path("facebook/musicgen-small")
            spec = json.loads((root / "config.json").read_text())["text_encoder"]
            if spec["_name_or_path"] != cfg.name:
                raise ValueError("Unexpected SAM Audio text encoder")
            with init_empty_weights():
                self.model = T5EncoderModel(T5Config.from_dict(spec))
            with safe_open(root / "model.safetensors", framework="pt") as f:
                weights = {
                    k.removeprefix("text_encoder."): f.get_tensor(k)
                    for k in f.keys()
                    if k.startswith("text_encoder.")
                }
            if "shared.weight" not in weights:
                weights["shared.weight"] = weights["encoder.embed_tokens.weight"]
            weights["encoder.embed_tokens.weight"] = weights["shared.weight"]
            self.model.load_state_dict(weights, strict=True, assign=True)
            self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
            self.pad_mode = cfg.pad_mode
            self.max_length = cfg.max_length

    proc = leaf(
        "sam_audio.processor", sam / "processor.py", omit=("torchcodec.decoders",)
    )

    # Constructor records the width of the upstream zero video features when no video is supplied.
    def no_video(cfg):
        return types.SimpleNamespace(dim=cfg.dim)

    def no_ranker(cfg):
        if cfg is not None:
            raise ValueError("This path only supports single-candidate text separation")
        return None

    module = leaf(
        "sam_audio.model.model",
        sam / "model/model.py",
        omit=(
            "core.audio_visual_encoder",
            "sam_audio.model.vision_encoder",
            "sam_audio.ranking",
            "sam_audio.model.codec",
            "sam_audio.model.text_encoder",
        ),
        inject=dict(
            PerceptionEncoder=no_video,
            create_ranker=no_ranker,
            DACVAE=Codec,
            T5TextEncoder=TextEncoder,
        ),
    )
    root = checkpoint_path("facebook/sam-audio-base")
    cfg = json.loads((root / "config.json").read_text())
    cfg.update(text_ranker=None, visual_ranker=None, span_predictor=None)
    model = module.SAMAudio(SAMAudioConfig(**cfg))
    raw = torch.load(
        root / "checkpoint.pt", map_location="cpu", weights_only=True, mmap=True
    )
    active = {
        k: v
        for k, v in raw.items()
        if not k.startswith(
            ("vision_encoder.", "text_ranker.", "visual_ranker.", "span_predictor.")
        )
    }
    missing, unexpected = torch.nn.Module.load_state_dict(
        model, active, strict=False, assign=True
    )
    if unexpected or any(not k.startswith("text_encoder.") for k in missing):
        raise RuntimeError(
            f"SAM Audio checkpoint mismatch: {missing[:4]}, {unexpected[:4]}"
        )
    model.eval().cuda()
    processor = proc.SAMAudioProcessor.from_pretrained(str(root))
    data, rate = sf.read(path, always_2d=True, dtype="float32")
    mono = resample(
        torch.from_numpy(data.mean(axis=1))[None], rate, processor.audio_sampling_rate
    )
    batch = processor(audios=[mono], descriptions=[prompt]).to("cuda")
    result = model.separate(batch, reranking_candidates=1, predict_spans=False)
    return result, processor.audio_sampling_rate
