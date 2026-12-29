"""CPU-only, checkpoint-free 512-token comparison using actual IQ source methods."""
import ast
import json
import math
from pathlib import Path
import subprocess

import torch
from torch import nn
from torch.nn import functional as F

from iq_model.attention.compressed import CompressedContextConfig
from iq_model.state.mamba3_cpu import CPUConfig, CPUMamba3State, Mamba3CPU
from iq_runtime import model as runtime_model
from iq_runtime.cache import IQSession
from iq_runtime.config import ATTENTION_MODES, LAYERS

DEVICE = torch.device('cpu')
DTYPE = torch.bfloat16


def reference_method(class_name):
    """Use the committed Block/Model.forward without loading real checkpoint weights."""
    path = Path(runtime_model.__file__)
    tree = ast.parse(path.read_text())
    cls = next(node for node in ast.walk(tree)
               if isinstance(node, ast.ClassDef) and node.name == class_name)
    forward = next(node for node in cls.body
                   if isinstance(node, ast.FunctionDef) and node.name == 'forward')
    namespace = dict(vars(runtime_model), device=DEVICE, dtype=DTYPE,
                     CPUMamba3State=CPUMamba3State, Mamba3CPU=Mamba3CPU,
                     aux_layers=3, LAYERS=LAYERS)
    exec(compile(ast.Module(body=[forward], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['forward']


class Block(nn.Module):
    mixer: runtime_model.AttentionMixer | Mamba3CPU
    forward = reference_method('Block')

    def __init__(self, index, width, generator, scale):
        super().__init__()
        self.i = index

        def weight(rows, cols):
            return (torch.randn(rows, cols, generator=generator) *
                    (scale / math.sqrt(cols))).to(DTYPE)

        self.register_buffer('norm_weight', torch.ones(width, dtype=DTYPE))
        self.register_buffer('norm2_weight', torch.ones(width, dtype=DTYPE))
        self.register_buffer('mlp_fc1_weight', weight(4*width, width))
        self.register_buffer('mlp_fc2_weight', weight(width, 2*width))
        if index in LAYERS:
            attention_config = CompressedContextConfig(
                width, 4, 8, width, 8, 1024, sliding_window=128,
                csa_compress_rate=4, hca_compress_rate=128, o_groups=2,
                o_lora_rank=16, index_n_heads=4, index_head_dim=8, index_topk=32,
            )
            self.mixer = runtime_model.AttentionMixer(attention_config, ATTENTION_MODES[index]).to(DTYPE).eval()
        else:
            mamba_config = CPUConfig(width, 24, d_state=16, headdim=16, mimo_rank=4, chunk_size=8)
            mixer = Mamba3CPU(mamba_config, layer_idx=index-1, dtype=DTYPE, device=DEVICE)
            self.mixer = mixer.eval()
            core = mixer.core
            with torch.no_grad():
                core.in_proj.weight.copy_(weight(core.in_proj.weight.shape[0], width))
                core.out_proj.weight.copy_(weight(width, core.out_proj.weight.shape[1]))


class Model(nn.Module):
    head: torch.Tensor
    forward = reference_method('Model')

    def __init__(self, seed, scale):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        width = 32
        self.blocks = nn.ModuleList(Block(i, width, generator, scale) for i in range(1, 25))
        self.register_buffer('embedding', (torch.randn(128, width, generator=generator)*.2).bfloat16())
        self.register_buffer('head', (torch.randn(128, width, generator=generator)*.2).bfloat16())
        self.register_buffer('final_norm', torch.ones(width, dtype=DTYPE))
        self.eval()


@torch.inference_mode()
def run(seed, scale):
    model = Model(seed, scale)
    generator = torch.Generator().manual_seed(seed+200)
    ids = torch.randint(0, 128, (512,), generator=generator).tolist()
    session = IQSession(
        model, 512, DEVICE, DTYPE, runtime_model.parallel_prefill,
        CPUMamba3State, LAYERS, static_decode=True, prefill_tile_tokens=8,
    )
    try:
        session.run(ids[:510])
        for index in range(510, 512):
            reference_layers = {}

            def capture(block, inputs, result):
                reference_layers[block.i] = result[0][:, -1:].clone()

            hooks = [block.register_forward_hook(capture) for block in model.blocks]
            try:
                hidden, _ = model(torch.tensor([ids[:index+1]]), torch.tensor([index]),
                                  torch.zeros(1, dtype=torch.long), torch.zeros(1))
            finally:
                for hook in hooks:
                    hook.remove()
            reference = F.linear(hidden[:, -1], model.head).float().squeeze(0)
            live = {}
            cached = session.run([ids[index]], decode_observer=lambda block, x, y: live.update({block.i: y}))
            error = (cached-reference).abs()
            finite = bool(torch.isfinite(cached).all() and torch.isfinite(reference).all())
            same_token = bool(cached.argmax() == reference.argmax())
            passed = bool(finite and same_token and (error <= .05 + .01*reference.abs()).all())
            print(json.dumps({
                'seed': seed, 'scale': scale, 'tokens': index+1,
                'max_abs': float(error.max()), 'rms': float(error.square().mean().sqrt()),
                'top1': same_token, 'passed': passed,
                'layer_max': {i: float((live[i]-reference_layers[i]).abs().max()) for i in LAYERS},
            }), flush=True)
            if not passed:
                raise AssertionError('synthetic full-prefix/cached parity failed')
    finally:
        session.close()


def main():
    torch.set_num_threads(1)
    print(json.dumps({
        'torch': torch.__version__, 'device': 'cpu',
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'fixture': 'synthetic 24-layer reduced-width BF16; no checkpoint',
    }), flush=True)
    for seed, scale in ((1, .65), (2, .65), (3, 1.), (4, 1.)):
        run(seed, scale)


if __name__ == '__main__':
    main()
