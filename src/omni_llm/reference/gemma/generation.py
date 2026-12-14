"""Greedy token generation for the Gemma planner."""
import torch


@torch.inference_mode()
def generate(
    subjects,
    model,
    tokenizer,
    max_tokens=2400,
    *,
    instruction,
    prefix,
    end,
    visual_tokens=None,
):
    image_count = 0
    if visual_tokens is not None:
        if visual_tokens.ndim != 3 or visual_tokens.shape[0] != len(subjects):
            raise ValueError("Expected one spatial token sequence per subject.")
        image_count = visual_tokens.shape[1]

    def ids(subject):
        text = (
            "<|turn>user\n"
            + instruction
            + subject
            + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
            + prefix
        )
        if image_count:
            start, tail = text.split("\n", 1)
            return (
                [model.bos]
                + tokenizer.encode(start + "\n<|image>", add_special_tokens=False).ids
                + [tokenizer.token_to_id("<|image|>")] * image_count
                + tokenizer.encode("<image|>\n" + tail, add_special_tokens=False).ids
            )
        return [model.bos] + tokenizer.encode(text, add_special_tokens=False).ids

    rows = [ids(s) for s in subjects]
    width = max(map(len, rows))
    device = model.layer_device(0)
    mask = torch.tensor(
        [[False] * (width - len(r)) + [True] * len(r) for r in rows], device=device
    )
    tokens = torch.tensor([[0] * (width - len(r)) + r for r in rows], device=device)
    image_positions = (
        (tokens == tokenizer.token_to_id("<|image|>")) if image_count else None
    )
    if image_count and not torch.all(image_positions.sum(1) == image_count):
        raise ValueError("Unexpected image placeholders in prompt")
    cache = {}
    outputs = [[] for _ in rows]
    finished = {}
    stop = {tokenizer.token_to_id(t) for t in ("<turn|>", "<eos>")}
    for step in range(max_tokens):
        state = model.embed(tokens)
        if step == 0 and image_count:
            state[image_positions] = visual_tokens.to(state).reshape(
                -1, state.shape[-1]
            )
        for i in range(model.layers):
            state = state.to(model.layer_device(i))
            q, k, v = model.qkv(i, state, 0 if step == 0 else width + step - 1)
            if step:
                pk, pv = cache[i]
                k = torch.cat((pk, k), 1)
                v = torch.cat((pv, v), 1)
            if model.sliding[i]:
                k = k[:, -model.window :]
                v = v[:, -model.window :]
            cache[i] = k, v
            allowed = mask[:, -k.shape[1] :].to(state.device)[:, None, None, :]
            if step == 0:
                allowed = (
                    allowed
                    & torch.ones(
                        width, width, device=state.device, dtype=torch.bool
                    ).tril()
                )
                if image_count:
                    positions = image_positions.to(state.device)
                    allowed = allowed | (
                        positions[:, None, :, None] & positions[:, None, None, :]
                    )
            state = model.finish_block(
                i, state, model.attention(i, q, k, v, mask=allowed)
            )
        tokens = model.logits(state[:, -1]).argmax(-1, keepdim=True)
        mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
        for j, t in enumerate(tokens.flatten().tolist()):
            if j in finished:
                continue
            outputs[j].append(t)
            answer = prefix + tokenizer.decode(outputs[j], skip_special_tokens=False)
            if end in answer or t in stop or step + 1 == max_tokens:
                finished[j] = answer
                yield j, answer
        if len(finished) == len(rows):
            break
