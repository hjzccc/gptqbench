"""
Demonstrates the CORRECT vs WRONG way to pack GPTQ weights.

This shows why your benchmark was giving wrong results.
"""

import torch

device = torch.device("cuda:0")

def pack_weights_WRONG(weight_quant, bits):
    """
    WRONG: Your original code - packs strided values
    This is what was in your benchmark_dequant.py
    """
    in_features, out_features = weight_quant.shape
    pack_factor = 32 // bits

    qweight = torch.zeros((in_features // pack_factor, out_features),
                          dtype=torch.int32, device=weight_quant.device)

    # WRONG: This takes every pack_factor'th element
    for i in range(pack_factor):
        qweight |= (weight_quant[i::pack_factor, :] << (i * bits))

    return qweight


def pack_weights_CORRECT(weight_quant, bits):
    """
    CORRECT: Packs consecutive values together
    This is what GPTQ actually expects
    """
    in_features, out_features = weight_quant.shape
    pack_factor = 32 // bits

    qweight = torch.zeros((in_features // pack_factor, out_features),
                          dtype=torch.int32, device=weight_quant.device)

    # CORRECT: Pack consecutive rows together
    for row in range(qweight.shape[0]):
        for i in range(pack_factor):
            src_row = row * pack_factor + i
            qweight[row, :] |= (weight_quant[src_row, :] << (i * bits))

    return qweight


# Test with 4-bit quantization
bits = 4
pack_factor = 8  # 32 bits / 4 bits = 8 values per int32

# Create test data: 16 rows, 4 columns
# Values 0-15 for easy visualization
weight_quant = torch.arange(16, device=device).unsqueeze(1).repeat(1, 4).to(torch.int32)
print("Input weight_quant (16 rows, 4 cols):")
print(weight_quant[:, 0].cpu().numpy())  # Show first column: [0,1,2,...,15]

print("\n" + "="*60)
print("WRONG PACKING (your original code):")
print("="*60)
qweight_wrong = pack_weights_WRONG(weight_quant, bits)
print(f"Shape: {qweight_wrong.shape}")  # Should be [2, 4]
print(f"qweight_wrong[0, 0] = 0x{qweight_wrong[0, 0].item():08x}")
print(f"qweight_wrong[1, 0] = 0x{qweight_wrong[1, 0].item():08x}")

# Decode what got packed
print("\nWhat got packed into qweight_wrong[0, 0]:")
for i in range(pack_factor):
    val = (qweight_wrong[0, 0].item() >> (i * bits)) & 0xF
    print(f"  Position {i}: value = {val} (should be {i}, but is {i} from weight_quant[{i}, 0])")

print("\nWhat got packed into qweight_wrong[1, 0]:")
for i in range(pack_factor):
    val = (qweight_wrong[1, 0].item() >> (i * bits)) & 0xF
    print(f"  Position {i}: value = {val} (should be {8+i}, but is {i+1} from weight_quant[{i+1}, 0])")

print("\n❌ WRONG: Packed [0,1,2,3,4,5,6,7] and [1,2,3,4,5,6,7,8]")
print("   This creates OVERLAP and skips values!")

print("\n" + "="*60)
print("CORRECT PACKING:")
print("="*60)
qweight_correct = pack_weights_CORRECT(weight_quant, bits)
print(f"Shape: {qweight_correct.shape}")  # Should be [2, 4]
print(f"qweight_correct[0, 0] = 0x{qweight_correct[0, 0].item():08x}")
print(f"qweight_correct[1, 0] = 0x{qweight_correct[1, 0].item():08x}")

# Decode what got packed
print("\nWhat got packed into qweight_correct[0, 0]:")
for i in range(pack_factor):
    val = (qweight_correct[0, 0].item() >> (i * bits)) & 0xF
    expected = i
    print(f"  Position {i}: value = {val} (expected {expected}) {'✓' if val == expected else '✗'}")

print("\nWhat got packed into qweight_correct[1, 0]:")
for i in range(pack_factor):
    val = (qweight_correct[1, 0].item() >> (i * bits)) & 0xF
    expected = 8 + i
    print(f"  Position {i}: value = {val} (expected {expected}) {'✓' if val == expected else '✗'}")

print("\n✅ CORRECT: Packed [0,1,2,3,4,5,6,7] and [8,9,10,11,12,13,14,15]")
print("   All values in order, no overlap!")

print("\n" + "="*60)
print("IMPACT ON DEQUANTIZATION:")
print("="*60)
print("When GPTQ dequantizes:")
print("  - It expects qweight[0] to contain weight_quant[0:8]")
print("  - It expects qweight[1] to contain weight_quant[8:16]")
print("")
print("With WRONG packing:")
print("  - qweight[0] contains weight_quant[0,1,2,3,4,5,6,7] ✓ (accidentally correct!)")
print("  - qweight[1] contains weight_quant[1,2,3,4,5,6,7,8] ✗ (should be 8-15!)")
print("")
print("This causes:")
print("  1. Incorrect dequantized weights")
print("  2. Poor kernel performance (wrong memory access patterns)")
print("  3. No benefit from quantization (corrupted data)")
