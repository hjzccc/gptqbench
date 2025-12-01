"""
Simplified Marlin benchmark using GPTQModel's actual quantization code.

This avoids custom packing bugs by using the library's tested quantization.
"""

import torch
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gptqmodel.nn_modules.qlinear.marlin import MarlinQuantLinear
# from gptqmodel.utils.model import find_layers
import torch.nn as nn

device = torch.device("cuda:0")
torch.cuda.set_device(device)

ACCUM_DTYPE = torch.bfloat16
batch_sizes = np.array([16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])
num_repeats = 10
num_warmups = 2
num_graph_repeats = 100


def align_to(x, alignment):
    return ((x + alignment - 1) // alignment) * alignment


class SimpleMLP(nn.Module):
    """SwiGLU MLP for benchmarking."""
    def __init__(self, hidden_size, intermediate_size, dtype=torch.bfloat16):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.down_proj(gate * torch.nn.functional.silu(up))


@torch.inference_mode()
def benchmark_bf16(hidden_size, intermediate_size):
    """BF16 baseline."""
    results = []

    mlp = SimpleMLP(hidden_size, intermediate_size, dtype=ACCUM_DTYPE).to(device)

    for m in batch_sizes:
        print(f"    BF16: M={m}")
        m_aligned = align_to(m, 16)

        x = torch.randn(m_aligned, hidden_size, device=device, dtype=ACCUM_DTYPE)

        def run():
            return mlp(x)

        # CUDA graph
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        for _ in range(3):
            run()
        torch.cuda.synchronize()

        with torch.cuda.graph(graph, stream=stream):
            for _ in range(num_graph_repeats):
                run()

        for _ in range(num_warmups):
            graph.replay()

        torch.cuda.synchronize()
        times = []
        for _ in range(num_repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end) / num_graph_repeats)

        results.append(np.mean(times))

    return results


@torch.inference_mode()
def benchmark_marlin(hidden_size, intermediate_size, bits=4, group_size=128):
    """Marlin quantized benchmark."""
    print(f"  Creating Marlin {bits}-bit quantized MLP...")

    # Marlin requires specific alignment
    H = align_to(hidden_size, 64)
    I = align_to(intermediate_size, 64)

    # Create Marlin quantized layers
    # Move to device BEFORE post_init() which needs CUDA device properties
    gate_up_proj = MarlinQuantLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=True,
        in_features=H,
        out_features=2*I,
        bias=False,
    ).to(device)

    down_proj = MarlinQuantLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=True,
        in_features=I,
        out_features=H,
        bias=False,
    ).to(device)

    # Fill with random quantized weights BEFORE post_init()
    # (In real usage, these would come from quantizing a pretrained model)
    print("  Initializing random quantized weights...")

    # For gate_up_proj
    maxq = 2 ** bits - 1
    gate_up_proj.qweight.data = torch.randint(0, 2**31-1, gate_up_proj.qweight.shape,
                                               dtype=torch.int32, device=device)
    gate_up_proj.scales.data = torch.randn(gate_up_proj.scales.shape,
                                            dtype=torch.float16, device=device) * 0.01
    gate_up_proj.g_idx.data = torch.arange(H, dtype=torch.int32, device=device) // group_size

    # For down_proj
    down_proj.qweight.data = torch.randint(0, 2**31-1, down_proj.qweight.shape,
                                            dtype=torch.int32, device=device)
    down_proj.scales.data = torch.randn(down_proj.scales.shape,
                                         dtype=torch.float16, device=device) * 0.01
    down_proj.g_idx.data = torch.arange(I, dtype=torch.int32, device=device) // group_size

    # NOW call post_init() to repack the random weights to Marlin format
    gate_up_proj.post_init()
    down_proj.post_init()

    results = []

    for m in batch_sizes:
        print(f"    Marlin {bits}-bit: M={m}")
        m_aligned = align_to(m, 16)

        # Marlin requires FP16
        x = torch.randn(m_aligned, H, device=device, dtype=torch.float16)

        def run():
            gate_up = gate_up_proj(x)
            gate, up = gate_up[:, :I], gate_up[:, I:]
            act = gate * torch.nn.functional.silu(up)
            return down_proj(act)

        # CUDA graph
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        for _ in range(3):
            run()
        torch.cuda.synchronize()

        with torch.cuda.graph(graph, stream=stream):
            for _ in range(num_graph_repeats):
                run()

        for _ in range(num_warmups):
            graph.replay()

        torch.cuda.synchronize()
        times = []
        for _ in range(num_repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end) / num_graph_repeats)

        results.append(np.mean(times))

    return results


# Run benchmark
print("="*80)
print("Marlin Benchmark: BF16 vs Marlin 4-bit")
print("Using GPTQModel's native MarlinQuantLinear")
print("="*80)

config = {"name": "Qwen2.5-32B", "hidden_size": 5120, "intermediate_size": 27648}
H = config["hidden_size"]
I = config["intermediate_size"]

print(f"\n{config['name']}: hidden={H}, intermediate={I}")

print("\n[1/2] Running BF16 baseline...")
bf16_times = benchmark_bf16(H, I)

print("\n[2/2] Running Marlin 4-bit...")
marlin_times = benchmark_marlin(H, I, bits=4, group_size=128)

# Print results
print(f"\nResults for {config['name']}:")
print(f"{'Batch':<10} {'BF16 (ms)':<15} {'Marlin4 (ms)':<15} {'Speedup':<10}")
print("-" * 60)

for i, m in enumerate(batch_sizes):
    m_aligned = align_to(m, 16)
    speedup = bf16_times[i] / marlin_times[i] if marlin_times[i] > 0 else 0
    print(f"{m_aligned:<10} {bf16_times[i]:<15.3f} {marlin_times[i]:<15.3f} {speedup:<10.2f}x")

print("\n" + "="*80)
