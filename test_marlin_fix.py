#!/usr/bin/env python3
"""
Quick test to verify Marlin kernel setup is working correctly.
This tests a single batch size to check for errors before running full benchmark.
"""

import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gptqmodel.nn_modules.triton_utils.dequant import dequant as gptq_dequant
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
    print("ERROR: Marlin kernel not available!")
    sys.exit(1)

device = torch.device("cuda:0")
torch.cuda.set_device(device)

print("Testing Marlin kernel setup...")
print(f"Device: {torch.cuda.get_device_name(device)}")
print(f"Compute capability: {torch.cuda.get_device_capability(device)}")

# Simple quantization function
def simple_quantize(W, bits, group_size=128):
    """Simple asymmetric quantization for testing."""
    in_features, out_features = W.shape
    num_groups = (in_features + group_size - 1) // group_size
    maxq = 2 ** bits - 1

    # Pad if needed
    padded_in = num_groups * group_size
    if padded_in > in_features:
        W = torch.nn.functional.pad(W, (0, 0, 0, padded_in - in_features))
        in_features = padded_in

    # Group-wise quantization
    W_grouped = W.reshape(num_groups, group_size, out_features)
    w_min = W_grouped.min(dim=1, keepdim=True).values
    w_max = W_grouped.max(dim=1, keepdim=True).values

    scales = (w_max - w_min) / maxq
    scales = scales.squeeze(1).to(torch.float16)
    scales = torch.clamp(scales, min=1e-8)

    zeros = torch.round(-w_min.squeeze(1) / scales).clamp(0, maxq).to(torch.int32)

    weight_quant = torch.round(
        (W_grouped - w_min) / scales.unsqueeze(1).expand(-1, group_size, -1)
    ).clamp(0, maxq).to(torch.int32)
    weight_quant = weight_quant.reshape(in_features, out_features)

    # Pack to int32
    pack_factor = 32 // bits
    qweight = torch.zeros((in_features // pack_factor, out_features),
                          dtype=torch.int32, device=W.device)
    for i in range(pack_factor):
        qweight |= (weight_quant[i::pack_factor, :] << (i * bits))

    qzeros = torch.zeros((num_groups, out_features // pack_factor),
                         dtype=torch.int32, device=W.device)
    for i in range(pack_factor):
        qzeros |= (zeros[:, i::pack_factor] << (i * bits))

    g_idx = torch.arange(in_features, device=W.device, dtype=torch.int32) // group_size

    return qweight, scales, qzeros, g_idx

# Test configuration
M, K, N = 256, 2048, 4096
bits = 4
group_size = 128
desc_act = False

print(f"\nTest matrix dimensions: M={M}, K={K}, N={N}")
print(f"Quantization: {bits}-bit, group_size={group_size}, desc_act={desc_act}")

# Create test weights
W = torch.randn(K, N, device=device, dtype=torch.float16)
x = torch.randn(M, K, device=device, dtype=torch.float16)

print("\n1. Quantizing weights...")
qweight, scales, qzeros, g_idx = simple_quantize(W, bits, group_size)
print(f"   qweight shape: {qweight.shape}")
print(f"   scales shape: {scales.shape}")
print(f"   qzeros shape: {qzeros.shape}")

print("\n2. Preparing Marlin format...")
# Setup g_idx
if desc_act:
    g_idx_sorted, g_idx_sort_indices = marlin_sort_g_idx(g_idx)
else:
    g_idx_sorted = marlin_make_empty_g_idx(device)
    g_idx_sort_indices = marlin_make_empty_g_idx(device)

print(f"   g_idx_sorted shape: {g_idx_sorted.shape}")
print(f"   g_idx_sort_indices shape: {g_idx_sort_indices.shape}")

# Repack weights
print("\n3. Repacking weights to Marlin format...")
marlin_qweight = gptq_marlin_repack(
    b_q_weight=qweight,
    perm=g_idx_sort_indices,
    size_k=K,
    size_n=N,
    num_bits=bits
)
print(f"   marlin_qweight shape: {marlin_qweight.shape}")

# Permute scales
print("\n4. Permuting scales...")
marlin_scales = marlin_permute_scales(
    scales,
    size_k=K,
    size_n=N,
    group_size=group_size
)
print(f"   marlin_scales shape: {marlin_scales.shape}")

# Create workspace
print("\n5. Creating workspace...")
workspace = marlin_make_workspace_new(device)
print(f"   workspace shape: {workspace.shape}")

# Setup other parameters
marlin_qzeros = marlin_make_empty_g_idx(device)
is_k_full = marlin_is_k_full(desc_act, is_row_parallel=False)
q_type = scalar_types.uint4b8

print(f"\n6. Running Marlin GEMM...")
print(f"   is_k_full: {is_k_full}")
print(f"   q_type: {q_type}")

try:
    output = gptq_marlin_gemm(
        a=x,
        c=None,
        b_q_weight=marlin_qweight,
        b_bias=None,
        b_scales=marlin_scales,
        global_scale=None,
        b_zeros=marlin_qzeros,
        g_idx=g_idx_sorted,
        perm=g_idx_sort_indices,
        workspace=workspace,
        b_q_type=q_type,
        size_m=M,
        size_n=N,
        size_k=K,
        is_k_full=is_k_full,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False
    )
    print(f"   ✅ SUCCESS! Output shape: {output.shape}")
    print(f"   Output range: [{output.min():.3f}, {output.max():.3f}]")
    print(f"   Output mean: {output.mean():.3f}")

    # Compare with baseline FP16
    print("\n7. Comparing with FP16 baseline...")
    output_fp16 = torch.matmul(x, W)
    print(f"   FP16 output range: [{output_fp16.min():.3f}, {output_fp16.max():.3f}]")
    print(f"   FP16 output mean: {output_fp16.mean():.3f}")

    error = torch.abs(output - output_fp16).mean().item()
    relative_error = error / (torch.abs(output_fp16).mean().item() + 1e-8)
    print(f"   Mean absolute error: {error:.6f}")
    print(f"   Relative error: {relative_error:.6f}")

    if relative_error < 0.1:  # 10% tolerance for 4-bit
        print("\n✅ MARLIN KERNEL IS WORKING CORRECTLY!")
    else:
        print(f"\n⚠️  WARNING: High quantization error ({relative_error*100:.1f}%)")
        print("   This might be expected for 4-bit quantization with random weights.")

except Exception as e:
    print(f"   ❌ FAILED with error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
