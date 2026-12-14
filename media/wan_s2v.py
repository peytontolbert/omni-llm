"""Stage each S2V block on GPU for its full upstream attention and audio-injection step."""

from types import SimpleNamespace

from lightx2v import infer
from lightx2v.models.networks.wan.infer.s2v import wan_ops
from lightx2v.models.networks.wan.infer.s2v.transformer_infer import (
    WanS2VTransformerInfer,
)


class GPUBlocks:
    """Indexable view used by LightX2V's S2V block loop on a single GPU."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.current = None

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, index):
        block = self.blocks[index]
        if block is not self.current:
            self.release()
            block.to_cuda()
            self.current = block
        return block

    def release(self):
        if self.current is not None:
            self.current.to_cpu()
            self.current = None


if __name__ == "__main__":
    # Both kernels consume packed Q/K/V and the same cumulative offsets.
    if wan_ops.flash_attn_interface is None:
        from flash_attn import flash_attn_varlen_func

        def packed_attention(*, seqused_q=None, seqused_k=None, **packed):
            if seqused_q is not None or seqused_k is not None:
                raise ValueError("S2V requires unpacking truncated sequences")
            return flash_attn_varlen_func(**packed)

        wan_ops.flash_attn_interface = SimpleNamespace(
            flash_attn_varlen_func=packed_attention
        )

    original = WanS2VTransformerInfer.infer_without_offload

    def run_blocks(self, blocks, x, pre_infer_out):
        if not self.config.get("cpu_offload"):
            return original(self, blocks, x, pre_infer_out)
        resident = GPUBlocks(blocks)
        try:
            return original(self, resident, x, pre_infer_out)
        finally:
            resident.release()

    WanS2VTransformerInfer.infer_without_offload = run_blocks
    infer.main()
