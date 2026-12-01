"""Load Baidu's original Unlimited-SVG weights for GPUs that use FP16."""
import shutil
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
from transformers import AutoConfig, AutoModel


def _empty_model(directory):
    # Keep the hub files intact. Only the code/config goes through Transformers'
    # local custom-module loader. The checkpoint stays in its download directory.
    with TemporaryDirectory() as temporary:
        code = Path(temporary) / "unlimited_svg_fp16"
        code.mkdir()
        for name in ("config.json", "configuration_deepseek_v2.py", "modeling_deepseekv2.py",
                     "deepencoder.py", "conversation.py"):
            shutil.copyfile(directory / name, code / name)

        name = "modeling_unlimitedsvg.py"
        source = (directory / name).read_text(encoding="utf-8")
        # Baidu's pinned infer() fixes both CUDA autocast and image tensors to BF16.
        # Its blank crop tensors also need the model dtype. Skip its global
        # torch initialization override because all parameters are already loaded.
        source = source.replace("torch.bfloat16", "self.dtype")
        source = source.replace("torch.zeros((1, 3, image_size, image_size))",
                                "torch.zeros((1, 3, image_size, image_size), dtype=self.dtype)")
        source = source.replace("torch.zeros((1, 3, base_size, base_size))",
                                "torch.zeros((1, 3, base_size, base_size), dtype=self.dtype)")
        source = source.replace("        self.disable_torch_init()\n", "")
        (code / name).write_text(source, encoding="utf-8")

        config = AutoConfig.from_pretrained(code, trust_remote_code=True)
        with init_empty_weights(include_buffers=False):
            return AutoModel.from_config(config, trust_remote_code=True, attn_implementation="eager")


def load_fp16(directory):
    low_memory = torch.cuda.mem_get_info()[0] < 9 * 2**30
    model = _empty_model(directory).eval().requires_grad_(False)
    # This deterministic position buffer is initialized by the architecture and
    # is the one persistent entry Baidu omits from its single-shard checkpoint.
    expected = set(model.state_dict()) - {"model.vision_model.embeddings.position_ids"}
    weights = directory / "model-00001-of-000001.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as shard:
        if set(shard.keys()) != expected:
            raise ValueError("The FP16 backend needs the pinned Baidu Unlimited-SVG checkpoint.")
        for name in shard.keys():
            set_module_tensor_to_device(
                model, name, "cuda", value=shard.get_tensor(name), dtype=torch.float16, clear_cache=False
            )
    # Non-checkpoint buffers, including RotaryEmbedding's caches, start on CPU.
    if low_memory:
        original_generate = model.generate

        @wraps(original_generate)
        def generate(*args, **kwargs):
            # Greedy decoding consumes only the last position. Keep the original
            # head projection and discard earlier rows before the FP32 cast/copy.
            with model.lm_head.register_forward_hook(lambda head, inputs, scores: scores[:, -1:, :]):
                return original_generate(*args, **kwargs)

        model.generate = generate
    return model.cuda()
