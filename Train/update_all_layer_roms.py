# update_all_layer_roms.py
# ============================================================================
# SCRIPT CHINH - Export tat ca weights va thresholds tu Brevitas model
# Chay script nay SAU KHI train model xong
# ============================================================================

import torch
import numpy as np
import os
import re
import shutil
from model import ParkNet

# ============================================================================
# CAU HINH
# ============================================================================
MODEL_PATH = "best_parknet.pth"
ROM_DIR = "../sources_1/new"
WEIGHTS_DIR = "../sources_1/new/weights"
SIM_DIR = "C:/Users/tiend/Documents/documents/dai_hoc/DA2/Project/ParkNet/project_1/project_1.sim/sim_1/behav/xsim"

# ============================================================================
# HAM TIEN ICH
# ============================================================================
def to_hex_4bit(val):
    """Convert 4-bit signed value to hex char (two's complement)."""
    val = int(val)
    if val < 0:
        val = 16 + val
    return format(val & 0xF, 'X')

def weights_2d_to_hex(weights_2d):
    """Convert 2D weight array to hex string (MSB first)."""
    hex_str = ""
    for i in range(weights_2d.shape[0]):
        for j in range(weights_2d.shape[1]):
            hex_str = to_hex_4bit(weights_2d[i, j]) + hex_str
    return hex_str

def thresh_to_hex(thresh_list, bits=20):
    """Convert threshold list to hex (MSB first)."""
    hex_str = ""
    hex_chars = bits // 4
    for t in reversed(thresh_list):
        if t < 0:
            t = (1 << bits) + t
        t = t & ((1 << bits) - 1)
        hex_str += format(t, f'0{hex_chars}X')
    return hex_str

def thresholds_to_hex_packed(thresh_list, n_filters, bits_per_thresh):
    """Pack thresholds for all filters into single hex string."""
    all_bits = ""
    for filt in range(n_filters):
        for t in reversed(thresh_list):
            t_val = max(0, min(t, (1 << bits_per_thresh) - 1))
            all_bits += format(t_val, f'0{bits_per_thresh}b')
    
    # Convert to hex
    while len(all_bits) % 4 != 0:
        all_bits = '0' + all_bits
    
    hex_str = ""
    for i in range(0, len(all_bits), 4):
        hex_str += format(int(all_bits[i:i+4], 2), 'X')
    
    return hex_str, len(all_bits)

# ============================================================================
# MAIN
# ============================================================================
def main():
    print("="*70)
    print("  EXPORT ALL WEIGHTS & THRESHOLDS FROM BREVITAS MODEL")
    print("="*70)
    
    # Load model
    model = ParkNet(num_classes=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()
    print(f"Loaded model: {MODEL_PATH}\n")
    
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    
    # =========================================================================
    # GET ALL SCALES FROM MODEL
    # =========================================================================
    print("Getting scales from model...")
    dummy = torch.randn(1, 3, 64, 64)
    
    with torch.no_grad():
        x = model.quant_inp(dummy)
        inp_scale = x.scale.item()
        
        # Conv1
        x = model.conv1(x)
        x = model.relu1(x)
        relu1_scale = x.scale.item()
        x = model.pool1(x)
        pool1_scale = x.scale.item()
        
        # Conv2
        x = model.conv2(x)
        x = model.relu2(x)
        relu2_scale = x.scale.item()
        x = model.pool2(x)
        pool2_scale = x.scale.item()
        
        # Conv3
        x = model.conv3(x)
        x = model.relu3(x)
        relu3_scale = x.scale.item()
        x = model.pool3(x)
        pool3_scale = x.scale.item()
        
        # FC1
        x = x.view(1, -1)
        x = model.fc1(x)
        x = model.relu4(x)
        relu_fc1_scale = x.scale.item()
    
    conv1_w_scale = model.conv1.quant_weight().scale.item()
    conv2_w_scale = model.conv2.quant_weight().scale.item()
    conv3_w_scale = model.conv3.quant_weight().scale.item()
    fc1_w_scale = model.fc1.quant_weight().scale.item()
    fc2_w_scale = model.fc2.quant_weight().scale.item()
    
    print(f"  Input scale: {inp_scale:.6f}")
    print(f"  Conv1 weight scale: {conv1_w_scale:.6f}, ReLU1 scale: {relu1_scale:.6f}")
    print(f"  Conv2 weight scale: {conv2_w_scale:.6f}, ReLU2 scale: {relu2_scale:.6f}")
    print(f"  Conv3 weight scale: {conv3_w_scale:.6f}, ReLU3 scale: {relu3_scale:.6f}")
    print(f"  FC1 weight scale: {fc1_w_scale:.6f}, ReLU_FC1 scale: {relu_fc1_scale:.6f}")
    print(f"  FC2 weight scale: {fc2_w_scale:.6f}")
    
    # =========================================================================
    # CALCULATE THRESHOLDS
    # =========================================================================
    print("\nCalculating thresholds...")
    
    # Conv1: thresh[k] = k * relu_scale / (inp_scale * weight_scale)
    scale_ratio_1 = relu1_scale / (inp_scale * conv1_w_scale)
    thresh_conv1 = [int(round(k * scale_ratio_1)) for k in range(1, 16)]
    print(f"  Conv1 thresholds (ratio={scale_ratio_1:.2f}): {thresh_conv1}")
    
    # Conv2
    scale_ratio_2 = relu2_scale / (pool1_scale * conv2_w_scale)
    thresh_conv2 = [int(round(k * scale_ratio_2)) for k in range(1, 16)]
    print(f"  Conv2 thresholds (ratio={scale_ratio_2:.2f}): {thresh_conv2}")
    
    # Conv3
    scale_ratio_3 = relu3_scale / (pool2_scale * conv3_w_scale)
    thresh_conv3 = [int(round(k * scale_ratio_3)) for k in range(1, 16)]
    print(f"  Conv3 thresholds (ratio={scale_ratio_3:.2f}): {thresh_conv3}")
    
    # FC1
    scale_ratio_fc1 = relu_fc1_scale / (pool3_scale * fc1_w_scale)
    thresh_fc1 = [int(round(k * scale_ratio_fc1)) for k in range(1, 16)]
    print(f"  FC1 thresholds (ratio={scale_ratio_fc1:.2f}): {thresh_fc1}")
    
    # =========================================================================
    # LAYER1_ROM.V - Conv1 weights + thresholds
    # =========================================================================
    print("\n" + "="*70)
    print("Updating layer1_rom.v...")
    
    conv1_int = model.conv1.quant_weight().int().detach().numpy().astype(np.int8)
    conv1_R = conv1_int[:, 0, :, :].reshape(32, 9)
    conv1_G = conv1_int[:, 1, :, :].reshape(32, 9)
    conv1_B = conv1_int[:, 2, :, :].reshape(32, 9)
    
    hex_R = weights_2d_to_hex(conv1_R)
    hex_G = weights_2d_to_hex(conv1_G)
    hex_B = weights_2d_to_hex(conv1_B)
    hex_thresh1, bits_thresh1 = thresholds_to_hex_packed(thresh_conv1, 32, 19)
    
    layer1_path = os.path.join(ROM_DIR, "layer1_rom.v")
    with open(layer1_path, 'r', encoding='latin-1') as f:
        content = f.read()
    
    content = re.sub(r"assign\s+weights_flat_R\s*=\s*\d+'h[0-9A-Fa-f]+;",
                     f"assign weights_flat_R = {len(hex_R)*4}'h{hex_R};", content)
    content = re.sub(r"assign\s+weights_flat_G\s*=\s*\d+'h[0-9A-Fa-f]+;",
                     f"assign weights_flat_G = {len(hex_G)*4}'h{hex_G};", content)
    content = re.sub(r"assign\s+weights_flat_B\s*=\s*\d+'h[0-9A-Fa-f]+;",
                     f"assign weights_flat_B = {len(hex_B)*4}'h{hex_B};", content)
    content = re.sub(r"assign\s+thresholds_flat_all\s*=\s*\d+'h[0-9A-Fa-f]+;",
                     f"assign thresholds_flat_all = {bits_thresh1}'h{hex_thresh1};", content)
    
    with open(layer1_path, 'w', encoding='latin-1') as f:
        f.write(content)
    print(f"  Updated: layer1_rom.v")
    print(f"  Weights range: [{conv1_int.min()}, {conv1_int.max()}]")
    
    # =========================================================================
    # LAYER2_ROM.V - Conv2 weights + thresholds
    # =========================================================================
    print("\nUpdating layer2_rom.v...")
    
    conv2_int = model.conv2.quant_weight().int().detach().numpy().astype(np.int8)
    conv2_flat = conv2_int.reshape(64, -1)
    hex_conv2 = weights_2d_to_hex(conv2_flat)
    hex_thresh2, bits_thresh2 = thresholds_to_hex_packed(thresh_conv2, 64, 24)
    
    layer2_path = os.path.join(ROM_DIR, "layer2_rom.v")
    with open(layer2_path, 'r', encoding='latin-1') as f:
        content = f.read()
    
    content = re.sub(r"assign\s+weights_flat_all\s*=\s*\d+'h[0-9A-Fa-f]+;",
                     f"assign weights_flat_all = {len(hex_conv2)*4}'h{hex_conv2};", content)
    content = re.sub(r"assign\s+thresholds_flat_all\s*=\s*\d+'h[0-9A-Fa-f]+;",
                     f"assign thresholds_flat_all = {bits_thresh2}'h{hex_thresh2};", content)
    
    with open(layer2_path, 'w', encoding='latin-1') as f:
        f.write(content)
    print(f"  Updated: layer2_rom.v")
    print(f"  Weights range: [{conv2_int.min()}, {conv2_int.max()}]")
    
    # =========================================================================
    # LAYER3_ROM.V - Conv3 weights + thresholds
    # =========================================================================
    print("\nUpdating layer3_rom.v...")
    
    conv3_int = model.conv3.quant_weight().int().detach().numpy().astype(np.int8)
    conv3_flat = conv3_int.reshape(64, -1)
    hex_conv3 = weights_2d_to_hex(conv3_flat)
    hex_thresh3, bits_thresh3 = thresholds_to_hex_packed(thresh_conv3, 64, 24)
    
    layer3_path = os.path.join(ROM_DIR, "layer3_rom.v")
    with open(layer3_path, 'r', encoding='latin-1') as f:
        content = f.read()
    
    content = re.sub(r"assign\s+weights_flat_all\s*=\s*\d+'h[0-9A-Fa-f]+;",
                     f"assign weights_flat_all = {len(hex_conv3)*4}'h{hex_conv3};", content)
    content = re.sub(r"assign\s+thresholds_flat_all\s*=\s*\d+'h[0-9A-Fa-f]+;",
                     f"assign thresholds_flat_all = {bits_thresh3}'h{hex_thresh3};", content)
    
    with open(layer3_path, 'w', encoding='latin-1') as f:
        f.write(content)
    print(f"  Updated: layer3_rom.v")
    print(f"  Weights range: [{conv3_int.min()}, {conv3_int.max()}]")
    
    # =========================================================================
    # FC1 WEIGHTS & THRESHOLDS (.mem files)
    # =========================================================================
    print("\nUpdating fc1_weights.mem & fc1_thresholds.mem...")
    
    fc1_int = model.fc1.quant_weight().int().detach().numpy().astype(np.int8)
    
    # Weights
    fc1_weights_path = os.path.join(WEIGHTS_DIR, "fc1_weights.mem")
    with open(fc1_weights_path, 'w') as f:
        for neuron in range(128):
            row_hex = ""
            for inp in range(4096):
                row_hex = to_hex_4bit(fc1_int[neuron, inp]) + row_hex
            f.write(row_hex + '\n')
    print(f"  Updated: fc1_weights.mem")
    print(f"  Weights range: [{fc1_int.min()}, {fc1_int.max()}]")
    
    # Thresholds
    fc1_thresh_path = os.path.join(WEIGHTS_DIR, "fc1_thresholds.mem")
    hex_line = thresh_to_hex(thresh_fc1, 20)
    with open(fc1_thresh_path, 'w') as f:
        for neuron in range(128):
            f.write(hex_line + '\n')
    print(f"  Updated: fc1_thresholds.mem")
    
    # =========================================================================
    # FC2_ROM.V
    # =========================================================================
    print("\nUpdating fc2_rom.v...")
    
    fc2_int = model.fc2.quant_weight().int().detach().numpy().astype(np.int8)
    hex_fc2 = weights_2d_to_hex(fc2_int)
    
    fc2_content = f'''`timescale 1ns/1ps

//=============================================================================
// Module: fc2_rom - AUTO-GENERATED from Brevitas
//=============================================================================

module fc2_rom #(
    parameter INPUT_SIZE  = 128,
    parameter OUTPUT_SIZE = 2,
    parameter WEIGHT_W    = 4
)(
    output wire signed [OUTPUT_SIZE*INPUT_SIZE*WEIGHT_W-1:0] weights_flat
);
    // Weights from Brevitas (Scale: {fc2_w_scale:.6f})
    assign weights_flat = {len(hex_fc2)*4}'h{hex_fc2};

endmodule
'''
    
    fc2_path = os.path.join(ROM_DIR, "fc2_rom.v")
    with open(fc2_path, 'w', encoding='utf-8') as f:
        f.write(fc2_content)
    print(f"  Updated: fc2_rom.v")
    print(f"  Weights range: [{fc2_int.min()}, {fc2_int.max()}]")
    
    # =========================================================================
    # COPY TO SIMULATION DIRECTORY
    # =========================================================================
    print("\n" + "="*70)
    print("Copying to simulation directory...")
    
    if os.path.exists(SIM_DIR):
        shutil.copy(fc1_weights_path, os.path.join(SIM_DIR, "fc1_weights.mem"))
        shutil.copy(fc1_thresh_path, os.path.join(SIM_DIR, "fc1_thresholds.mem"))
        print(f"  Copied fc1_weights.mem to {SIM_DIR}")
        print(f"  Copied fc1_thresholds.mem to {SIM_DIR}")
    else:
        print(f"  WARNING: Simulation directory not found!")
        print(f"  Please copy fc1_weights.mem and fc1_thresholds.mem manually to:")
        print(f"  {SIM_DIR}")
    
    # =========================================================================
    # DONE
    # =========================================================================
    print("\n" + "="*70)
    print("  DONE!")
    print("="*70)
    print("""
  FILES UPDATED:
  - layer1_rom.v (Conv1 weights + thresholds)
  - layer2_rom.v (Conv2 weights + thresholds)
  - layer3_rom.v (Conv3 weights + thresholds)
  - fc1_weights.mem (FC1 weights)
  - fc1_thresholds.mem (FC1 thresholds)
  - fc2_rom.v (FC2 weights)
  
  NEXT STEPS:
  1. CLOSE VIVADO COMPLETELY
  2. Reopen Vivado project
  3. Re-run simulation
  4. Generate golden references: python batch_test.py --num 5 --seed 42
  5. Copy test data: python batch_test.py --copy 0
  6. Re-run Vivado simulation
  7. Test: python compare_single_test.py --case 0
""")

if __name__ == '__main__':
    main()
