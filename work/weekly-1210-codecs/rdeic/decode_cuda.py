"""Keep official entropy decoding on CPU and offload the FP32 RDEIC renderer."""
import sys
from pathlib import Path

import codec

CPU_LOAD = codec.load_model


def offload_load(torch, requested_device):
    if requested_device != "cuda":
        return CPU_LOAD(torch, requested_device)
    from einops import rearrange
    from ldm.modules.attention import CrossAttention

    model, receipt = CPU_LOAD(torch, "cpu")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for module in (model.model, model.control_model, model.first_stage_model):
        module.to(device)
    for name, value in model.named_buffers(recurse=False):
        setattr(model, name, value.to(device))
    model._device = device

    # Exact attention formula over query chunks to bound peak VRAM at Kodak dimensions.
    def attention(self, x, context=None, mask=None):
        context = x if context is None else context
        q, k, v = (
            rearrange(tensor, "b n (h d) -> (b h) n d", h=self.heads)
            for tensor in (self.to_q(x), self.to_k(context), self.to_v(context))
        )
        if mask is not None:
            mask = rearrange(mask, "b ... -> b (...)").repeat_interleave(self.heads, dim=0)[:, None, :]
        parts = []
        for chunk in q.split(512, dim=1):
            scores = torch.bmm(chunk, k.transpose(1, 2)) * self.scale
            if mask is not None:
                scores.masked_fill_(~mask, -torch.finfo(scores.dtype).max)
            parts.append(torch.bmm(scores.softmax(dim=-1), v))
        merged = rearrange(torch.cat(parts, dim=1), "(b h) n d -> b n (h d)", h=self.heads)
        return self.to_out(merged)

    CrossAttention.forward = attention
    cpu_latent = model.apply_condition_decompress
    cpu_text = model.get_learned_conditioning
    model.apply_condition_decompress = lambda path: tuple(t.to(device) for t in cpu_latent(path))
    model.get_learned_conditioning = lambda text: cpu_text(text).to(device)
    receipt.update(device="split-cpu-cuda-fp32", entropy_device="cpu", attention_query_chunk=512,
                   decode_adapter_sha256=codec.sha(Path(__file__)), cuda_gpu=torch.cuda.get_device_name(0))
    return model, receipt


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "decode" or "--device" in sys.argv:
        raise SystemExit("Use decode --limit N; the adapter chooses CUDA rendering and CPU entropy.")
    sys.argv += ["--device", "cuda"]
    codec.load_model = offload_load
    codec.main()
