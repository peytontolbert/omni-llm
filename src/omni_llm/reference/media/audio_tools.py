"""Offline audio generation and reference-conditioned speech."""

from pathlib import Path
import soundfile as sf
import torch
from omni_llm.config import checkpoint_path


def run(mode, prompt, paths, out, seed):
    torch.manual_seed(seed)
    if mode == "music":
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        ckpt = checkpoint_path("facebook/musicgen-small")
        processor = AutoProcessor.from_pretrained(ckpt, local_files_only=True)
        model = (
            MusicgenForConditionalGeneration.from_pretrained(
                ckpt, torch_dtype=torch.float16, local_files_only=True
            )
            .eval()
            .cuda()
        )
        inputs = processor(text=[prompt], padding=True, return_tensors="pt").to("cuda")
        audio = model.generate(**inputs, do_sample=True, max_new_tokens=150)[0]
        rate = model.config.audio_encoder.sampling_rate
    elif mode == "sound":
        from omni_llm.reference.media.audiogen_native import generate

        audio, rate = generate(prompt)
    elif mode == "separate":
        from omni_llm.reference.media.sam_audio_text import separate

        result, rate = separate(paths["audio"], prompt)
        for name, value in (("target", result.target), ("residual", result.residual)):
            sf.write(
                out / (name + ".wav"), value[0].squeeze().cpu().float().numpy(), rate
            )
        return [
            ("target.wav", "Selected sound", "audio"),
            ("residual.wav", "Remaining audio", "audio"),
        ]
    elif mode == "speech":
        from f5_tts.api import F5TTS
        root = checkpoint_path("SWivid/F5-TTS/F5TTS_Base")
        engine = F5TTS(ckpt_file=str(root / "model_1200000.safetensors"),
                       vocab_file=str(root / "vocab.txt"), local_path=str(checkpoint_path("charactr/vocos-mel-24khz")))
        engine.infer(ref_file=paths["audio"], ref_text=paths["transcript"], gen_text=prompt,
                     file_wave=str(out / "audio.wav"), seed=seed)
        return [("audio.wav", "Synthesized speech", "audio")]
    else:
        raise ValueError(mode)
    sf.write(out / "audio.wav", audio.float().cpu().numpy().T, rate)
    return [("audio.wav", "Music" if mode == "music" else "Sound effect", "audio")]
