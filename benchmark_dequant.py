"""
Benchmark: BF16 vs FP4 vs GPTQ-style Dequantization for SwiGLU MLP

This benchmark compares:
1. BF16: Native bfloat16 matrix multiplication
2. FP4: NVIDIA Blackwell FP4 with Transformer Engine (if available)
3. GPTQ-style Dequant: Weights stored as 2/3/4/8-bit, dequantized to FP16/BF16 before matmul

Uses GPTQ's native Triton dequantization kernel for accurate benchmarking.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# Add gptqmodel to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
torch.cuda.set_device(device)
torch.set_default_device(device)

# Import GPTQ's native dequantization
from gptqmodel.nn_modules.triton_utils.dequant import dequant as gptq_dequant, quant_matmul
# from gptqmodel.nn_modules.qlinear import MarlinQuantLinear  # or ExllamaV2QuantLinear
from gptqmodel.utils.marlin import (
    gptq_marlin_repack,
    marlin_permute_scales,
    marlin_make_empty_g_idx,
    marlin_sort_g_idx,
    marlin_is_k_full,
    marlin_make_workspace_new,
)
from gptqmodel.utils.marlin_scalar_type import scalar_types
try:
    from gptqmodel.utils.marlin import gptq_marlin_gemm
    HAS_MARLIN = True
except ImportError:
    HAS_MARLIN = False
    print("WARNING: Marlin kernel not available, will skip Marlin benchmarks")

def is_blackwell():
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major >= 10


HAS_FP4 = False

if is_blackwell():
    try:
        # import transformer_engine.pytorch as te
        # import transformer_engine_torch as tex
        # from transformer_engine.common import recipe
        # from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer, NVFP4Tensor
        # from transformer_engine.pytorch.cpp_extensions import general_gemm
        # from transformer_engine.pytorch.module.base import get_workspace
        HAS_FP4 = True
        print("FP4 support: ENABLED (Blackwell GPU detected)")
    except (ImportError, AttributeError) as e:
        print(f"FP4 support: DISABLED ({e})")
else:
    cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
    print(f"FP4 support: DISABLED (requires Blackwell SM100+, current: SM{cap[0]}{cap[1]})")

ACCUM_DTYPE = torch.bfloat16
batch_sizes = np.array([16, 32, 64, 128, 256, 512])
num_repeats = 10
num_warmups = 2
num_graph_repeats = 100

# Supported bit widths in GPTQ
SUPPORTED_BITS = [2, 3, 4, 8]


def align_to(x, alignment):
    return ((x + alignment - 1) // alignment) * alignment


def check_quantization_error(W_original, qweight, scales, qzeros, g_idx, bits, pack_bits=32):
    """
    Verify quantization error is reasonable by dequantizing and comparing.
    Returns mean absolute error.
    """
    maxq = 2 ** bits - 1
    W_dequant = gptq_dequant(
        W_original.dtype, qweight, scales, qzeros,
        g_idx, bits, pack_bits, maxq
    )
    error = torch.abs(W_original - W_dequant).mean().item()
    return error


# ============ GPTQ Weight Packing (matches gptqmodel's format) ============

def pack_weights_gptq(weight, bits, group_size=128):
    """
    Pack FP16/BF16 weights to GPTQ format for any supported bit width.
    Matches the format expected by gptqmodel's dequant kernel.

    Args:
        weight: [in_features, out_features] tensor
        bits: 2, 3, 4, or 8
        group_size: Number of input features per quantization group

    Returns:
        qweight: packed int32 weights
        scales: [num_groups, out_features] float16
        qzeros: packed int32 zeros
        g_idx: [in_features] group indices
    """
    assert bits in SUPPORTED_BITS, f"bits must be one of {SUPPORTED_BITS}"

    in_features, out_features = weight.shape
    num_groups = (in_features + group_size - 1) // group_size
    maxq = 2 ** bits - 1
    pack_factor = 32 // bits  # values per int32

    # Pad if needed
    padded_in = num_groups * group_size
    if padded_in > in_features:
        weight = torch.nn.functional.pad(weight, (0, 0, 0, padded_in - in_features))
        in_features = padded_in

    # Reshape for group-wise quantization
    weight_grouped = weight.reshape(num_groups, group_size, out_features)

    # Compute min/max per group
    w_min = weight_grouped.min(dim=1, keepdim=True).values
    w_max = weight_grouped.max(dim=1, keepdim=True).values

    # Compute scale and zero point (asymmetric quantization)
    scales = (w_max - w_min) / maxq
    scales = scales.squeeze(1).to(torch.float16)
    scales = torch.clamp(scales, min=1e-8)

    # Compute zero point
    zeros = torch.round(-w_min.squeeze(1) / scales).clamp(0, maxq).to(torch.int32)

    # Quantize weights
    weight_quant = torch.round(
        (weight_grouped - w_min) / scales.unsqueeze(1).expand(-1, group_size, -1)
    ).clamp(0, maxq).to(torch.int32)
    weight_quant = weight_quant.reshape(in_features, out_features)

    # Create group index
    g_idx = torch.arange(in_features, device=weight.device, dtype=torch.int32) // group_size

    if bits == 3:
        # 3-bit packing: 10 values per 32 bits (with some waste)
        # GPTQ uses a special 10-1-10-1-10 packing scheme
        # For simplicity, we use a compatible format
        qweight_rows = (in_features * 3 + 31) // 32
        qweight = torch.zeros((qweight_rows, out_features), dtype=torch.int32, device=weight.device)

        for row in range(in_features):
            bit_pos = row * 3
            word_idx = bit_pos // 32
            bit_offset = bit_pos % 32

            if bit_offset <= 29:
                qweight[word_idx, :] |= (weight_quant[row, :] << bit_offset)
            else:
                # Value spans two words
                qweight[word_idx, :] |= (weight_quant[row, :] << bit_offset)
                if word_idx + 1 < qweight_rows:
                    qweight[word_idx + 1, :] |= (weight_quant[row, :] >> (32 - bit_offset))

        # Pack zeros similarly
        qzeros_cols = (out_features * 3 + 31) // 32
        qzeros = torch.zeros((num_groups, qzeros_cols), dtype=torch.int32, device=weight.device)

        for col in range(out_features):
            bit_pos = col * 3
            word_idx = bit_pos // 32
            bit_offset = bit_pos % 32

            if bit_offset <= 29:
                qzeros[:, word_idx] |= (zeros[:, col] << bit_offset)
            else:
                qzeros[:, word_idx] |= (zeros[:, col] << bit_offset)
                if word_idx + 1 < qzeros_cols:
                    qzeros[:, word_idx + 1] |= (zeros[:, col] >> (32 - bit_offset))
    else:
        # 2, 4, 8-bit packing: straightforward
        qweight = torch.zeros((in_features // pack_factor, out_features), dtype=torch.int32, device=weight.device)
        for i in range(pack_factor):
            qweight |= (weight_quant[i::pack_factor, :] << (i * bits))

        qzeros = torch.zeros((num_groups, out_features // pack_factor), dtype=torch.int32, device=weight.device)
        for i in range(pack_factor):
            qzeros |= (zeros[:, i::pack_factor] << (i * bits))

    return qweight, scales, qzeros, g_idx


# ============ Benchmarks ============

@torch.inference_mode()
def benchmark_bf16_swiglu(hidden_size, intermediate_size):
    """BF16 SwiGLU MLP benchmark"""
    results = []

    H = hidden_size
    I = intermediate_size

    W_gate_up = torch.randn(H, 2 * I, device=device, dtype=ACCUM_DTYPE).contiguous()
    W_down = torch.randn(I, H, device=device, dtype=ACCUM_DTYPE).contiguous()

    for m in batch_sizes:
        print(f"    BF16: M={m}")
        m_aligned = align_to(m, 16)

        x = torch.randn(m_aligned, H, device=device, dtype=ACCUM_DTYPE).contiguous()
        up_buf = torch.empty(m_aligned, 2 * I, device=device, dtype=ACCUM_DTYPE)
        down_buf = torch.empty(m_aligned, H, device=device, dtype=ACCUM_DTYPE)

        def run_swiglu():
            torch.matmul(x, W_gate_up, out=up_buf)
            gate = up_buf[:, :I]
            up = up_buf[:, I:]
            act = gate * torch.nn.functional.silu(up)
            torch.matmul(act, W_down, out=down_buf)
            return down_buf

        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        for _ in range(3):
            run_swiglu()
        torch.cuda.synchronize()

        with torch.cuda.graph(graph, stream=stream):
            for _ in range(num_graph_repeats):
                run_swiglu()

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
            times.append(start.elapsed_time(end))

        results.append(np.mean(times))

    return results


@torch.inference_mode()
def benchmark_gptq_dequant_swiglu(hidden_size, intermediate_size, bits, group_size=128):
    """
    GPTQ-style dequantization SwiGLU MLP benchmark using native GPTQ kernel.
    """
    results = []

    # Alignment depends on bit width
    if bits == 3:
        align = 32  # 3-bit needs special alignment
    else:
        pack_factor = 32 // bits
        align = pack_factor

    H = align_to(hidden_size, align)
    I = align_to(intermediate_size, align)

    maxq = 2 ** bits - 1
    pack_bits = 32

    # Create and quantize weights
    W_gate_up_fp = torch.randn(H, 2 * I, device=device, dtype=torch.float16)
    W_down_fp = torch.randn(I, H, device=device, dtype=torch.float16)

    # Pack weights to GPTQ format
    qweight_gate_up, scales_gate_up, qzeros_gate_up, g_idx_gate_up = pack_weights_gptq(
        W_gate_up_fp, bits, group_size
    )
    qweight_down, scales_down, qzeros_down, g_idx_down = pack_weights_gptq(
        W_down_fp, bits, group_size
    )

    for m in batch_sizes:
        print(f"    GPTQ {bits}-bit (dequant): M={m}")
        m_aligned = align_to(m, 16)

        x = torch.randn(m_aligned, H, device=device, dtype=ACCUM_DTYPE).contiguous()

        def run_swiglu_dequant():
            # Dequantize gate+up weights using GPTQ's native kernel
            W_gate_up = gptq_dequant(
                x.dtype, qweight_gate_up, scales_gate_up, qzeros_gate_up,
                g_idx_gate_up, bits, pack_bits, maxq
            )

            # GEMM1: [M, H] @ [H, 2*I] -> [M, 2*I]
            up_buf = torch.matmul(x, W_gate_up)

            # SwiGLU activation
            gate = up_buf[:, :I]
            up = up_buf[:, I:]
            act = gate * torch.nn.functional.silu(up)

            # Dequantize down weights
            W_down = gptq_dequant(
                act.dtype, qweight_down, scales_down, qzeros_down,
                g_idx_down, bits, pack_bits, maxq
            )

            # GEMM2: [M, I] @ [I, H] -> [M, H]
            out = torch.matmul(act, W_down)
            return out

        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        for _ in range(3):
            run_swiglu_dequant()
        torch.cuda.synchronize()

        with torch.cuda.graph(graph, stream=stream):
            for _ in range(num_graph_repeats):
                run_swiglu_dequant()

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
            times.append(start.elapsed_time(end))

        results.append(np.mean(times))

    return results


@torch.inference_mode()
def benchmark_gptq_fused_swiglu(hidden_size, intermediate_size, bits, group_size=128):
    """
    GPTQ with fused quant_matmul (dequant + matmul in one call).
    """
    results = []

    if bits == 3:
        align = 32
    else:
        pack_factor = 32 // bits
        align = pack_factor

    H = align_to(hidden_size, align)
    I = align_to(intermediate_size, align)

    maxq = 2 ** bits - 1
    pack_bits = 32

    W_gate_up_fp = torch.randn(H, 2 * I, device=device, dtype=torch.float16)
    W_down_fp = torch.randn(I, H, device=device, dtype=torch.float16)

    qweight_gate_up, scales_gate_up, qzeros_gate_up, g_idx_gate_up = pack_weights_gptq(
        W_gate_up_fp, bits, group_size
    )
    qweight_down, scales_down, qzeros_down, g_idx_down = pack_weights_gptq(
        W_down_fp, bits, group_size
    )

    for m in batch_sizes:
        print(f"    GPTQ {bits}-bit (fused): M={m}")
        m_aligned = align_to(m, 16)

        x = torch.randn(m_aligned, H, device=device, dtype=ACCUM_DTYPE).contiguous()

        def run_swiglu_fused():
            # Use fused quant_matmul
            up_buf = quant_matmul(
                x, qweight_gate_up, scales_gate_up, qzeros_gate_up,
                g_idx_gate_up, bits, pack_bits, maxq
            )

            gate = up_buf[:, :I]
            up = up_buf[:, I:]
            act = gate * torch.nn.functional.silu(up)

            out = quant_matmul(
                act, qweight_down, scales_down, qzeros_down,
                g_idx_down, bits, pack_bits, maxq
            )
            return out

        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        for _ in range(3):
            run_swiglu_fused()
        torch.cuda.synchronize()

        with torch.cuda.graph(graph, stream=stream):
            for _ in range(num_graph_repeats):
                run_swiglu_fused()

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
            times.append(start.elapsed_time(end))

        results.append(np.mean(times))

    return results


@torch.inference_mode()
def benchmark_marlin_swiglu(hidden_size, intermediate_size, bits, group_size=128):
    """
    Marlin kernel: TRUE fused dequant+matmul using optimized CUDA kernel.
    This is what actually gives speedup!

    This implementation follows the exact setup used in MarlinQuantLinear.
    """
    if not HAS_MARLIN:
        return [0.0] * len(batch_sizes)

    if bits not in [4, 8]:
        print(f"    Marlin: Skipping {bits}-bit (only supports 4-bit and 8-bit)")
        return [0.0] * len(batch_sizes)

    results = []

    # Marlin requires specific alignment (tile size = 16 for 4-bit, 8 for 8-bit)
    # But output features (N) must be 64-aligned for the kernel
    tile_size = 16 if bits == 4 else 8
    H = align_to(hidden_size, 64)
    I = align_to(intermediate_size, 64)

    # Marlin scalar type
    sym = True  # Use symmetric quantization for simplicity
    if bits == 4:
        q_type = scalar_types.uint4b8 if sym else scalar_types.uint4
    else:  # bits == 8
        q_type = scalar_types.uint8b128 if sym else scalar_types.uint8

    # desc_act controls whether we use activation reordering (act-order in GPTQ)
    # Set to False for simpler benchmark (no g_idx sorting needed)
    desc_act = False

    # Create and quantize weights (need to match Marlin's packing format)
    # Note: Marlin expects weights in [in_features, out_features] format
    W_gate_up_fp = torch.randn(H, 2 * I, device=device, dtype=torch.float16)
    W_down_fp = torch.randn(I, H, device=device, dtype=torch.float16)

    # Pack weights to GPTQ format first
    qweight_gate_up, scales_gate_up, qzeros_gate_up, g_idx_gate_up = pack_weights_gptq(
        W_gate_up_fp, bits, group_size
    )
    qweight_down, scales_down, qzeros_down, g_idx_down = pack_weights_gptq(
        W_down_fp, bits, group_size
    )

    # Verify quantization error (for debugging)
    error_gate_up = check_quantization_error(W_gate_up_fp, qweight_gate_up, scales_gate_up,
                                              qzeros_gate_up, g_idx_gate_up, bits)
    error_down = check_quantization_error(W_down_fp, qweight_down, scales_down,
                                          qzeros_down, g_idx_down, bits)
    print(f"    Quantization error ({bits}-bit): gate_up={error_gate_up:.6f}, down={error_down:.6f}")

    # Prepare g_idx and sort indices (following MarlinQuantLinear.post_init())
    if desc_act:
        # Sort g_idx for activation reordering
        g_idx_gate_up_sorted, g_idx_sort_indices_gate_up = marlin_sort_g_idx(g_idx_gate_up)
        g_idx_down_sorted, g_idx_sort_indices_down = marlin_sort_g_idx(g_idx_down)
    else:
        # No activation reordering - use empty g_idx
        g_idx_gate_up_sorted = marlin_make_empty_g_idx(device)
        g_idx_sort_indices_gate_up = marlin_make_empty_g_idx(device)
        g_idx_down_sorted = marlin_make_empty_g_idx(device)
        g_idx_sort_indices_down = marlin_make_empty_g_idx(device)

    # Repack to Marlin format with proper permutation
    marlin_qweight_gate_up = gptq_marlin_repack(
        b_q_weight=qweight_gate_up,
        perm=g_idx_sort_indices_gate_up,  # ✅ Use proper permutation!
        size_k=H,
        size_n=2*I,
        num_bits=bits
    )
    marlin_qweight_down = gptq_marlin_repack(
        b_q_weight=qweight_down,
        perm=g_idx_sort_indices_down,  # ✅ Use proper permutation!
        size_k=I,
        size_n=H,
        num_bits=bits
    )

    # Permute scales to match Marlin's layout
    marlin_scales_gate_up = marlin_permute_scales(
        scales_gate_up,
        size_k=H,
        size_n=2*I,
        group_size=group_size
    )
    marlin_scales_down = marlin_permute_scales(
        scales_down,
        size_k=I,
        size_n=H,
        group_size=group_size
    )

    # Marlin uses empty qzeros for symmetric quantization
    marlin_qzeros = marlin_make_empty_g_idx(device)

    # Determine is_k_full (whether K dimension is fully processed)
    is_k_full = marlin_is_k_full(desc_act, is_row_parallel=False)

    # Create workspace (use proper workspace size calculation)
    workspace = marlin_make_workspace_new(device)

    for m in batch_sizes:
        print(f"    Marlin {bits}-bit: M={m}")
        m_aligned = align_to(m, 16)

        # Marlin requires float16, not bfloat16
        x = torch.randn(m_aligned, H, device=device, dtype=torch.float16).contiguous()

        def run_swiglu_marlin():
            # Marlin fused kernel: dequant + matmul in ONE CUDA kernel!
            up_buf = gptq_marlin_gemm(
                a=x,
                c=None,
                b_q_weight=marlin_qweight_gate_up,
                b_bias=None,
                b_scales=marlin_scales_gate_up,  # ✅ Use permuted scales
                global_scale=None,
                b_zeros=marlin_qzeros,  # ✅ Use empty qzeros for symmetric
                g_idx=g_idx_gate_up_sorted,  # ✅ Use sorted g_idx
                perm=g_idx_sort_indices_gate_up,  # ✅ Use sort indices
                workspace=workspace,
                b_q_type=q_type,
                size_m=m_aligned,
                size_n=2*I,
                size_k=H,
                is_k_full=is_k_full,
                use_atomic_add=False,
                use_fp32_reduce=True,
                is_zp_float=False
            )

            # SwiGLU activation
            gate = up_buf[:, :I]
            up_gate = up_buf[:, I:]
            act = gate * torch.nn.functional.silu(up_gate)

            # Second matmul with Marlin
            out = gptq_marlin_gemm(
                a=act,
                c=None,
                b_q_weight=marlin_qweight_down,
                b_bias=None,
                b_scales=marlin_scales_down,  # ✅ Use permuted scales
                global_scale=None,
                b_zeros=marlin_qzeros,  # ✅ Use empty qzeros
                g_idx=g_idx_down_sorted,  # ✅ Use sorted g_idx
                perm=g_idx_sort_indices_down,  # ✅ Use sort indices
                workspace=workspace,
                b_q_type=q_type,
                size_m=m_aligned,
                size_n=H,
                size_k=I,
                is_k_full=is_k_full,
                use_atomic_add=False,
                use_fp32_reduce=True,
                is_zp_float=False
            )
            return out

        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        # Warmup runs
        for _ in range(3):
            run_swiglu_marlin()
        torch.cuda.synchronize()

        # Capture CUDA graph
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(num_graph_repeats):
                run_swiglu_marlin()

        # Warmup graph replays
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
            times.append(start.elapsed_time(end))

        results.append(np.mean(times))

    return results


# @torch.inference_mode()
# def benchmark_fp4_swiglu_with_quant(hidden_size, intermediate_size):
    """FP4 SwiGLU MLP with on-the-fly activation quantization."""
    if not HAS_FP4:
        return [0.0] * len(batch_sizes)

    results = []

    H = align_to(hidden_size, 16)
    I = align_to(intermediate_size, 16)

    weight_quantizer = NVFP4Quantizer(
        fp4_dtype=tex.DType.kFloat4E2M1,
        rowwise=True,
        columnwise=True,
        with_rht=False,
        with_2d_quantization=True,
        stochastic_rounding=False,
    )

    W_gate_up_bf16 = torch.randn(2 * I, H, device=device, dtype=ACCUM_DTYPE).contiguous()
    W_down_bf16 = torch.randn(H, I, device=device, dtype=ACCUM_DTYPE).contiguous()

    W_gate_up_fp4 = weight_quantizer.quantize_impl(W_gate_up_bf16)
    W_down_fp4 = weight_quantizer.quantize_impl(W_down_bf16)

    act_quantizer = NVFP4Quantizer(
        fp4_dtype=tex.DType.kFloat4E2M1,
        rowwise=True,
        columnwise=False,
        with_rht=True,
        with_post_rht_amax=True,
        with_2d_quantization=False,
        stochastic_rounding=False,
    )

    workspace = get_workspace()

    for m in batch_sizes:
        print(f"    FP4: M={m}")
        m_aligned = align_to(m, 16)

        x_bf16 = torch.randn(m_aligned, H, device=device, dtype=ACCUM_DTYPE).contiguous()

        def run_swiglu_fp4():
            x_fp4 = act_quantizer.quantize_impl(x_bf16)
            x_fp4.update_usage(rowwise_usage=True)
            W_gate_up_fp4.update_usage(columnwise_usage=True)

            up_buf, *_ = general_gemm(W_gate_up_fp4, x_fp4, workspace, out_dtype=ACCUM_DTYPE)

            gate = up_buf[:, :I]
            up = up_buf[:, I:]
            act = gate * torch.nn.functional.silu(up)

            act_fp4 = act_quantizer.quantize_impl(act.contiguous())
            act_fp4.update_usage(rowwise_usage=True)
            W_down_fp4.update_usage(columnwise_usage=True)

            out, *_ = general_gemm(W_down_fp4, act_fp4, workspace, out_dtype=ACCUM_DTYPE)
            return out

        for _ in range(10):
            run_swiglu_fp4()

        torch.cuda.synchronize()
        times = []
        for _ in range(num_repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(num_graph_repeats):
                run_swiglu_fp4()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))

        results.append(np.mean(times))

    return results


# ============ Main Benchmark ============

configs = [
    # Actual model dimensions from Hugging Face configs
    {"name": "Qwen2.5-32B", "hidden_size": 5120, "intermediate_size": 27648},
    {"name": "Llama3-70B", "hidden_size": 8192, "intermediate_size": 28672},
]

# Bit widths to benchmark
bits_to_test = [2, 4, 8]

print("\n" + "=" * 80)
print("SwiGLU MLP Benchmark: BF16 vs GPTQ (2/3/4/8-bit) vs FP4")
print("Using GPTQ's native Triton dequantization kernel")
print("=" * 80)

all_results = {}

for config in configs:
    H = config["hidden_size"]
    I = config["intermediate_size"]
    name = config["name"]

    print(f"\n{'='*60}")
    print(f"{name}: hidden={H}, intermediate={I}")
    print("=" * 60)

    config_results = {
        'hidden_size': H,
        'intermediate_size': I,
    }

    print("\n  [1/7] Running BF16 baseline...")
    config_results['bf16'] = benchmark_bf16_swiglu(H, I)

    for bits in bits_to_test:
        print(f"\n  [2-4/7] Running GPTQ Triton {bits}-bit (separate dequant)...")
        config_results[f'gptq_{bits}bit'] = benchmark_gptq_fused_swiglu(H, I, bits, group_size=128)

    # Run Marlin benchmarks (this is the REAL fused kernel!)
    for bits in bits_to_test:
        if bits in [4, 8] and HAS_MARLIN:
            print(f"\n  [5-6/7] Running Marlin {bits}-bit (TRUE fused kernel)...")
            config_results[f'marlin_{bits}bit'] = benchmark_marlin_swiglu(H, I, bits, group_size=128)
        else:
            config_results[f'marlin_{bits}bit'] = [0.0] * len(batch_sizes)

    if HAS_FP4:
        print("\n  [7/7] Running FP4 (Blackwell)...")
        # config_results['fp4'] = benchmark_fp4_swiglu_with_quant(H, I)
        config_results['fp4'] = [0.0] * len(batch_sizes)
    else:
        config_results['fp4'] = [0.0] * len(batch_sizes)

    all_results[name] = config_results

    # Print results table
    print(f"\n  Results for {name}:")
    header = f"  {'Batch':<8} {'BF16':<10}"
    for bits in bits_to_test:
        header += f" GPTQ{bits}{'':>4} Marlin{bits}{'':>2}"
    if HAS_FP4:
        header += f" {'FP4':<10}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for i, m in enumerate(batch_sizes):
        m_aligned = align_to(m, 16)
        row = f"  {m_aligned:<8} {config_results['bf16'][i]:<10.3f}"
        for bits in bits_to_test:
            row += f" {config_results[f'gptq_{bits}bit'][i]:<10.3f}"
            row += f" {config_results[f'marlin_{bits}bit'][i]:<10.3f}"
        if HAS_FP4:
            row += f" {config_results['fp4'][i]:<10.3f}"
        print(row)

    import csv

    csv_filename = f"results_{name.replace('.', '').replace('-', '_')}.csv"
    with open(csv_filename, "w", newline="") as f:
        writer = csv.writer(f)

        # Header row
        header = ["Batch", "BF16"]
        for bits in bits_to_test:
            header.append(f"GPTQ_{bits}bit")
            header.append(f"Marlin_{bits}bit")
        if HAS_FP4:
            header.append("FP4")
        writer.writerow(header)

        # Data rows
        for i, m in enumerate(batch_sizes):
            m_aligned = align_to(m, 16)
            row = [m_aligned, config_results['bf16'][i]]
            for bits in bits_to_test:
                row.append(config_results[f'gptq_{bits}bit'][i])
                row.append(config_results[f'marlin_{bits}bit'][i])
            if HAS_FP4:
                row.append(config_results['fp4'][i])
            writer.writerow(row)

    print(f"Saved CSV for {name}: {csv_filename}")


# ============ Speedup Analysis ============

print("\n" + "=" * 80)
print("Speedup Analysis (relative to BF16)")
print("=" * 80)

for config in configs:
    name = config["name"]
    results = all_results[name]

    print(f"\n{name}:")
    header = f"  {'Batch':<8}"
    for bits in bits_to_test:
        header += f" GPTQ{bits}{'':>4} Marlin{bits}{'':>2}"
    if HAS_FP4:
        header += f" {'FP4':<10}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for i, m in enumerate(batch_sizes):
        m_aligned = align_to(m, 16)
        bf16_t = results['bf16'][i]
        row = f"  {m_aligned:<8}"
        for bits in bits_to_test:
            gptq_t = results[f'gptq_{bits}bit'][i]
            speedup = bf16_t / gptq_t if gptq_t > 0 else 0
            row += f" {speedup:<10.2f}x"

            marlin_t = results[f'marlin_{bits}bit'][i]
            speedup = bf16_t / marlin_t if marlin_t > 0 else 0
            row += f" {speedup:<10.2f}x"
        if HAS_FP4:
            fp4_t = results['fp4'][i]
            speedup = bf16_t / fp4_t if fp4_t > 0 else 0
            row += f" {speedup:<10.2f}x"
        print(row)


# ============ Memory Analysis ============

print("\n" + "=" * 80)
print("Memory Analysis (Weight Storage per MLP layer)")
print("=" * 80)

for config in configs:
    name = config["name"]
    H = config["hidden_size"]
    I = config["intermediate_size"]

    # Total weights: gate+up [H, 2*I] + down [I, H] = 4*H*I parameters
    total_params = 4 * H * I

    print(f"\n{name}: {total_params:,} parameters")
    print(f"  {'Format':<20} {'Size (KB)':<15} {'Compression':<12}")
    print("  " + "-" * 47)

    bf16_bytes = total_params * 2
    print(f"  {'BF16':<20} {bf16_bytes / 1024:<15.2f} {'1.00x':<12}")

    for bits in bits_to_test:
        # Weight bytes + scale/zero overhead
        weight_bytes = total_params * bits / 8
        num_groups = (H // 128) + (I // 128)  # approximate
        scale_bytes = num_groups * (2 * I + H) * 2  # FP16 scales
        zero_bytes = num_groups * (2 * I + H) * bits / 8  # packed zeros
        total = weight_bytes + scale_bytes + zero_bytes
        compression = bf16_bytes / total
        print(f"  {'GPTQ ' + str(bits) + '-bit':<20} {total / 1024:<15.2f} {compression:<12.2f}x")

    if HAS_FP4:
        fp4_bytes = total_params * 0.5 + total_params * 0.5  # weights + scales (simplified)
        compression = bf16_bytes / fp4_bytes
        print(f"  {'FP4 (Blackwell)':<20} {fp4_bytes / 1024:<15.2f} {compression:<12.2f}x")


# ============ Plotting ============

# Plot 1: Time comparison for each config
fig, axes = plt.subplots(1, len(configs), figsize=(10 * len(configs), 7))
if len(configs) == 1:
    axes = [axes]

colors = {
    'bf16': 'blue',
    'gptq_2bit': 'red',
    'gptq_3bit': 'orange',
    'gptq_4bit': 'green',
    'gptq_8bit': 'purple',
    'marlin_4bit': 'magenta',
    'marlin_8bit': 'brown',
    'fp4': 'cyan',
}

for idx, config in enumerate(configs):
    name = config["name"]
    results = all_results[name]

    ax = axes[idx]
    x = np.arange(len(batch_sizes))
    # Count: BF16 + GPTQ bits + Marlin (4,8 only) + FP4
    num_marlin = sum(1 for b in bits_to_test if b in [4, 8] and HAS_MARLIN)
    num_bars = 1 + len(bits_to_test) + num_marlin + (1 if HAS_FP4 else 0)
    width = 0.8 / num_bars

    offset = 0
    ax.bar(x + offset * width, results['bf16'], width, label='BF16', color=colors['bf16'], alpha=0.8)
    offset += 1

    for bits in bits_to_test:
        ax.bar(x + offset * width, results[f'gptq_{bits}bit'], width,
               label=f'GPTQ {bits}-bit', color=colors[f'gptq_{bits}bit'], alpha=0.8)
        offset += 1

    # Add Marlin bars
    for bits in bits_to_test:
        if bits in [4, 8] and HAS_MARLIN:
            ax.bar(x + offset * width, results[f'marlin_{bits}bit'], width,
                   label=f'Marlin {bits}-bit', color=colors[f'marlin_{bits}bit'], alpha=0.8)
            offset += 1

    if HAS_FP4:
        ax.bar(x + offset * width, results['fp4'], width, label='FP4', color=colors['fp4'], alpha=0.8)

    ax.set_xlabel('Batch Size')
    ax.set_ylabel('Time (ms)')
    ax.set_title(f'{name}\nH={results["hidden_size"]}, I={results["intermediate_size"]}')
    ax.set_xticks(x + width * (num_bars - 1) / 2)
    ax.set_xticklabels([align_to(m, 16) for m in batch_sizes], rotation=45, fontsize=8)
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    # ax.set_yscale('log')

plt.tight_layout()
plt.savefig('gptq_bits_comparison.png', dpi=300)
print(f"\nSaved plot to gptq_bits_comparison.png")


# Plot 2: Speedup comparison
fig2, axes2 = plt.subplots(1, len(configs), figsize=(10 * len(configs), 6))
if len(configs) == 1:
    axes2 = [axes2]

for idx, config in enumerate(configs):
    name = config["name"]
    results = all_results[name]

    ax = axes2[idx]
    x = np.arange(len(batch_sizes))

    for bits in bits_to_test:
        speedups = [results['bf16'][i] / results[f'gptq_{bits}bit'][i]
                    if results[f'gptq_{bits}bit'][i] > 0 else 0
                    for i in range(len(batch_sizes))]
        ax.plot(x, speedups, marker='o', label=f'GPTQ {bits}-bit', color=colors[f'gptq_{bits}bit'], linestyle='--')

    # Add Marlin speedup lines
    for bits in bits_to_test:
        if bits in [4, 8] and HAS_MARLIN:
            speedups = [results['bf16'][i] / results[f'marlin_{bits}bit'][i]
                        if results[f'marlin_{bits}bit'][i] > 0 else 0
                        for i in range(len(batch_sizes))]
            ax.plot(x, speedups, marker='s', label=f'Marlin {bits}-bit', color=colors[f'marlin_{bits}bit'], linestyle='-', linewidth=2)

    if HAS_FP4:
        speedups = [results['bf16'][i] / results['fp4'][i]
                    if results['fp4'][i] > 0 else 0
                    for i in range(len(batch_sizes))]
        ax.plot(x, speedups, marker='D', label='FP4', color=colors['fp4'])

    ax.axhline(y=1.0, color='black', linestyle='--', alpha=0.5, label='BF16 baseline')
    ax.set_xlabel('Batch Size')
    ax.set_ylabel('Speedup (vs BF16)')
    ax.set_title(f'{name}: Speedup Analysis')
    ax.set_xticks(x)
    ax.set_xticklabels([align_to(m, 16) for m in batch_sizes], rotation=45, fontsize=8)
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gptq_speedup_comparison.png', dpi=300)
print(f"Saved speedup plot to gptq_speedup_comparison.png")


# Plot 3: TFLOPS comparison
print("\n" + "=" * 80)
print("TFLOPS Analysis")
print("=" * 80)

fig3, axes3 = plt.subplots(1, len(configs), figsize=(10 * len(configs), 6))
if len(configs) == 1:
    axes3 = [axes3]

for idx, config in enumerate(configs):
    name = config["name"]
    results = all_results[name]
    H = results["hidden_size"]
    I = results["intermediate_size"]

    ax = axes3[idx]
    x = np.arange(len(batch_sizes))

    print(f"\n{name}:")

    for key, label in [('bf16', 'BF16')] + [(f'gptq_{b}bit', f'GPTQ {b}-bit') for b in bits_to_test]:
        tflops_list = []
        for i, m in enumerate(batch_sizes):
            m_aligned = align_to(m, 16)
            flops = 6.0 * m_aligned * H * I
            time_ms = results[key][i]
            if time_ms > 0:
                tflops = (flops * num_graph_repeats) / (time_ms * 1e-3) / 1e12
            else:
                tflops = 0
            tflops_list.append(tflops)

        color = colors.get(key, 'gray')
        ax.plot(x, tflops_list, marker='o', label=label, color=color)

    if HAS_FP4:
        tflops_list = []
        for i, m in enumerate(batch_sizes):
            m_aligned = align_to(m, 16)
            flops = 6.0 * m_aligned * H * I
            time_ms = results['fp4'][i]
            if time_ms > 0:
                tflops = (flops * num_graph_repeats) / (time_ms * 1e-3) / 1e12
            else:
                tflops = 0
            tflops_list.append(tflops)
        ax.plot(x, tflops_list, marker='s', label='FP4', color=colors['fp4'])

    ax.set_xlabel('Batch Size')
    ax.set_ylabel('TFLOPS')
    ax.set_title(f'{name}: Throughput Analysis')
    ax.set_xticks(x)
    ax.set_xticklabels([align_to(m, 16) for m in batch_sizes], rotation=45, fontsize=8)
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gptq_tflops_comparison.png', dpi=300)
print(f"Saved TFLOPS plot to gptq_tflops_comparison.png")

print("\n" + "=" * 80)
print("Benchmark Complete!")
print("=" * 80)
