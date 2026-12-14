"""Dense 12B Gemma 4 GGUF text forward, with an interchangeable sequence mixer."""

import math

import gguf
import numpy as np
import torch
import torch.nn.functional as F


def rms(x, eps, weight=None):
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (y if weight is None else y * weight).to(x.dtype)


def apply_rope(x, cos, sin):
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


class Gemma4:
    def __init__(self, path, devices, *, block_limit=None, load_vocabulary=True):
        reader = gguf.GGUFReader(str(path))
        fields = reader.fields
        if fields["general.architecture"].contents() != "gemma4":
            raise ValueError("GGUF conversion supports the dense Gemma 4 12B text checkpoint.")
        self.layers = fields["gemma4.block_count"].contents()
        if (self.layers != 48 or fields["gemma4.embedding_length_per_layer_input"].contents()
                or fields["gemma4.attention.shared_kv_layers"].contents()):
            raise ValueError("This implementation supports the dense Gemma 4 12B text decoder.")
        if block_limit is not None:
            if not 1 <= block_limit <= self.layers:
                raise ValueError("Block limit is outside the checkpoint.")
            self.layers = block_limit
        self.devices = [torch.device(d) for d in devices]
        self.eps = fields["gemma4.attention.layer_norm_rms_epsilon"].contents()
        self.softcap = fields["gemma4.final_logit_softcapping"].contents()
        self.window = fields["gemma4.attention.sliding_window"].contents()
        self.max_context = fields["gemma4.context_length"].contents()
        self.sliding = fields["gemma4.attention.sliding_window_pattern"].contents()
        self.heads = fields["gemma4.attention.head_count"].contents()
        self.bos = fields["tokenizer.ggml.bos_token_id"].contents()
        self.blocks = [{} for _ in range(self.layers)]
        self.shared = {}
        for t in reader.tensors:
            if t.name.startswith("blk."):
                _, number, name, _ = t.name.split(".")
                i = int(number)
                if i >= self.layers:
                    continue
                dest = self.devices[i * len(self.devices) // self.layers]
                bank = self.blocks[i]
            else:
                name = t.name.removesuffix(".weight")
                if name == "token_embd" and not load_vocabulary:
                    continue
                bank, dest = self.shared, self.devices[0]
            shape = tuple(reversed(t.shape.tolist()))
            dtype = torch.float16 if len(shape) == 2 else torch.float32
            tensor = torch.empty(shape, dtype=dtype, device=dest)
            for start in range(0, shape[0], 1024):
                chunk = gguf.dequantize(t.data[start:start + 1024], t.tensor_type)
                tensor[start:start + 1024].copy_(torch.from_numpy(np.array(chunk, copy=True)))
            bank[name] = tensor
        self.freqs = []
        for i, w in enumerate(self.blocks):
            dim = w["attn_q_norm"].numel()
            base = fields["gemma4.rope.freq_base_swa" if self.sliding[i] else "gemma4.rope.freq_base"].contents()
            inv = base ** (-torch.arange(0, dim, 2, device=w["attn_q"].device).float() / dim)
            if not self.sliding[i]:
                inv = inv / self.shared["rope_freqs"].to(inv.device)
            self.freqs.append(inv)

    def layer_device(self, i):
        return self.freqs[i].device

    def embed(self, ids):
        embedding = self.shared["token_embd"]
        return F.embedding(ids.to(embedding.device), embedding) * math.sqrt(embedding.shape[1])

    def logits(self, x):
        embedding = self.shared["token_embd"]
        x = rms(x.to(embedding.device), self.eps, self.shared["output_norm"])
        logits = F.linear(x, embedding).float()
        return self.softcap * torch.tanh(logits / self.softcap)

    def qkv(self, i, x, offset):
        w = self.blocks[i]
        x = rms(x, self.eps, w["attn_norm"])
        dim = w["attn_q_norm"].numel()
        q = F.linear(x, w["attn_q"]).unflatten(-1, (-1, dim))
        k = F.linear(x, w["attn_k"]).unflatten(-1, (-1, dim))
        v = F.linear(x, w["attn_v"]).unflatten(-1, (-1, dim)) if "attn_v" in w else k
        phase = torch.arange(offset, offset + x.shape[1], device=x.device)[:, None] * self.freqs[i]
        cos, sin = phase.cos()[:, None, :], phase.sin()[:, None, :]
        q = apply_rope(rms(q, self.eps, w["attn_q_norm"]), cos, sin)
        k = apply_rope(rms(k, self.eps, w["attn_k_norm"]), cos, sin)
        return q, k, rms(v, self.eps)

    def attention(self, i, q, k, v, *, mask=None):
        repeats = q.shape[2] // k.shape[2]
        k = k.repeat_interleave(repeats, 2)
        v = v.repeat_interleave(repeats, 2)
        if self.sliding[i] and q.shape[1] > self.window:
            if mask is not None:
                raise ValueError("Explicit encoder masks must fit the Gemma sliding window.")
            pieces = []
            for start in range(0, q.shape[1], 128):
                stop = min(start + 128, q.shape[1])
                lo = max(0, start + 1 - self.window)
                distance = (torch.arange(start, stop, device=q.device)[:, None]
                            - torch.arange(lo, stop, device=q.device))
                allowed = (distance >= 0) & (distance < self.window)
                pieces.append(F.scaled_dot_product_attention(
                    q[:, start:stop].transpose(1, 2), k[:, lo:stop].transpose(1, 2),
                    v[:, lo:stop].transpose(1, 2), attn_mask=allowed, scale=1.).transpose(1, 2))
            return torch.cat(pieces, dim=1)
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, is_causal=mask is None, scale=1.
        ).transpose(1, 2)

    def finish_block(self, i, x, mixed, *, attention_delta=None):
        if x.shape[1] > 4096:
            # Attention is complete. These projections and normalizations act independently per token.
            return torch.cat([
                self.finish_block(i, states, context, attention_delta=attention_delta)
                for states, context in zip(x.split(512, dim=1), mixed.split(512, dim=1), strict=True)
            ], dim=1)
        w = self.blocks[i]
        attn = F.linear(mixed.flatten(2).to(x.dtype), w["attn_output"])
        if attention_delta is not None:
            attn = attn + attention_delta(attn)
        x = x + rms(attn, self.eps, w["post_attention_norm"])
        inp = rms(x, self.eps, w["ffn_norm"])
        gates = F.gelu(F.linear(inp, w["ffn_gate"]), approximate="tanh")
        ffn = F.linear(gates * F.linear(inp, w["ffn_up"]), w["ffn_down"])
        return ((x + rms(ffn, self.eps, w["post_ffw_norm"])) * w["layer_output_scale"]).to(x.dtype)
