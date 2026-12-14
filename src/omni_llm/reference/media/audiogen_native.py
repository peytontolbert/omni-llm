"""Load AudioGen's released four-codebook LM, T5 conditioning and 16 kHz decoder."""

import os
import sys
import torch
from accelerate import init_empty_weights
from transformers import (
    AutoTokenizer,
    MusicgenDecoderConfig,
    MusicgenForCausalLM,
    T5EncoderModel,
)
from omni_llm.config import checkpoint_path, SOURCES as RUNTIME


def decoder_weights(weights):
    result = {}
    for name, value in weights.items():
        if name.startswith("condition_provider."):
            continue
        for old, new in (
            ("transformer.", "model.decoder."),
            ("cross_attention", "encoder_attn"),
            ("norm_cross", "encoder_attn_layer_norm"),
            ("norm1", "self_attn_layer_norm"),
            ("norm2", "final_layer_norm"),
            ("linear1", "fc1"),
            ("linear2", "fc2"),
            ("out_norm.", "model.decoder.layer_norm."),
            ("linears.", "lm_heads."),
            ("emb.", "model.decoder.embed_tokens."),
        ):
            name = name.replace(old, new)
        if name.endswith("in_proj_weight"):
            for letter, part in zip("qkv", value.chunk(3)):
                result[name.replace("in_proj_weight", letter + "_proj.weight")] = part
        else:
            result[name] = value
    return result


def sample_codes(decoder, cond, text_mask, frames=200):
    """Sample the four staggered streams using AudioGen's guidance and top-k."""
    count, pad = decoder.config.num_codebooks, decoder.config.pad_token_id
    start = torch.full((count, 1), pad, device=cond.device, dtype=torch.long)
    last, pattern = decoder.build_delay_pattern_mask(start, pad, frames + count)
    states = torch.cat((cond, torch.zeros_like(cond)))
    mask = torch.cat((text_mask, torch.zeros_like(text_mask)))
    sequence = [last]
    cache = None
    for column in range(1, pattern.shape[1]):
        result = decoder(
            input_ids=last.repeat(2, 1),
            encoder_hidden_states=states,
            encoder_attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
        )
        cache = result.past_key_values
        conditioned, unconditioned = result.logits[:, -1].float().chunk(2)
        logits = unconditioned + 3.0 * (conditioned - unconditioned)
        values, indices = logits.topk(min(250, logits.shape[-1]))
        sample = indices.gather(1, torch.multinomial(values.softmax(-1), 1))
        slot = pattern[:, column : column + 1]
        last = torch.where(slot == -1, sample, slot)
        sequence.append(last)
    return torch.cat(sequence, dim=1)[pattern == -1].reshape(1, count, frames)


def generate(prompt):
    from omegaconf import OmegaConf

    sys.path.insert(0, str(RUNTIME / "julius"))
    from encodec.modules.seanet import SEANetDecoder

    model_dir = checkpoint_path("facebook/audiogen-medium")
    lm = torch.load(
        model_dir / "state_dict.bin", mmap=True, map_location="cpu", weights_only=False
    )
    cfg = OmegaConf.create(lm["xp.cfg"])
    spec = cfg.transformer_lm
    weights = lm["best_state"]
    t5 = os.getenv("AUDIOGEN_T5", str(checkpoint_path("google-t5/t5-large")))
    tokenizer = AutoTokenizer.from_pretrained(t5, local_files_only=True)
    encoder = (
        T5EncoderModel.from_pretrained(t5, local_files_only=True, dtype=torch.float16)
        .cuda()
        .eval()
    )
    text = tokenizer([prompt], return_tensors="pt").to("cuda")
    hidden = encoder(**text).last_hidden_state
    del encoder
    prefix = "condition_provider.conditioners.description.output_proj."
    cond = torch.nn.functional.linear(
        hidden,
        weights[prefix + "weight"].to(hidden),
        weights[prefix + "bias"].to(hidden),
    )
    decoder_cfg = MusicgenDecoderConfig(
        hidden_size=spec.dim,
        ffn_dim=spec.hidden_scale * spec.dim,
        num_hidden_layers=spec.num_layers,
        num_attention_heads=spec.num_heads,
        num_codebooks=spec.n_q,
        vocab_size=spec.card,
        pad_token_id=spec.card,
        bos_token_id=spec.card,
        activation_function=spec.activation,
    )
    with init_empty_weights():
        decoder = MusicgenForCausalLM(decoder_cfg)
    decoder.load_state_dict(decoder_weights(weights), strict=True, assign=True)
    decoder.half().cuda().eval()
    codes = sample_codes(decoder, cond, text.attention_mask)
    del decoder
    codec = torch.load(
        model_dir / "compression_state_dict.bin",
        mmap=True,
        map_location="cpu",
        weights_only=False,
    )
    params = OmegaConf.create(codec["xp.cfg"])
    net = params.seanet
    decoder = SEANetDecoder(
        channels=params.channels,
        dimension=net.dimension,
        n_filters=net.n_filters,
        ratios=list(net.ratios),
        causal=params.encodec.causal,
        true_skip=net.true_skip,
        lstm=net.lstm,
        pad_mode=net.pad_mode,
    )
    weights = codec["best_state"]
    decoder.load_state_dict(
        {
            k.removeprefix("decoder."): v
            for k, v in weights.items()
            if k.startswith("decoder.")
        },
        strict=True,
    )
    embeddings = sum(
        torch.nn.functional.embedding(
            codes[:, i], weights[f"quantizer.vq.layers.{i}._codebook.embed"].cuda()
        )
        for i in range(spec.n_q)
    )
    return decoder.eval().cuda()(embeddings.transpose(1, 2))[0], params.sample_rate
