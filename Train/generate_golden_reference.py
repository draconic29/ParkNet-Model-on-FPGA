# generate_golden_reference.py
# Tạo golden reference data để so sánh với Verilog simulation
# Chạy inference từng layer và export kết quả

import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
from PIL import Image
import os

from model import ParkNet

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
MODEL_PATH = "best_parknet.pth"
TEST_IMAGE_PATH = "test_image.jpg"  # Ảnh test (sẽ tạo nếu không có)
OUTPUT_DIR = "../sim_1/test_data"   # Output cho Vivado simulation
INPUT_SIZE = (64, 64)

# Quantization params (khớp với Verilog)
DATA_WIDTH = 4
WEIGHT_WIDTH = 4

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def quantize_to_4bit_unsigned(x, num_levels=16):
    """Quantize tensor về 4-bit unsigned (0-15)"""
    x_min = x.min()
    x_max = x.max()
    
    if x_max - x_min > 0:
        x_norm = (x - x_min) / (x_max - x_min)
    else:
        x_norm = torch.zeros_like(x)
    
    x_quant = torch.round(x_norm * (num_levels - 1)).clamp(0, num_levels - 1)
    return x_quant.to(torch.int32)


def tensor_to_hex_file(tensor, filepath, bits_per_value=4):
    """
    Export tensor sang file hex cho Verilog $readmemh
    Format: 1 dòng = 1 pixel (tất cả channels concatenated)
    """
    if len(tensor.shape) == 4:
        # [1, C, H, W] -> [H*W, C]
        tensor = tensor.squeeze(0).permute(1, 2, 0).reshape(-1, tensor.shape[1])
    elif len(tensor.shape) == 3:
        # [C, H, W] -> [H*W, C]
        tensor = tensor.permute(1, 2, 0).reshape(-1, tensor.shape[0])
    
    tensor = tensor.numpy().astype(np.int32)
    
    with open(filepath, 'w') as f:
        for row in tensor:
            # Pack channels into hex string (MSB = last channel)
            hex_str = ""
            for val in reversed(row):
                if bits_per_value == 4:
                    hex_str += format(int(val) & 0xF, 'X')
                elif bits_per_value == 8:
                    hex_str += format(int(val) & 0xFF, '02X')
            f.write(hex_str + '\n')
    
    print(f"[OK] Saved: {filepath} ({tensor.shape[0]} lines)")


def rgb_image_to_hex(image_tensor, filepath):
    """
    Export RGB image (64x64x3) sang hex file
    Format: 1 dòng = 1 pixel RGB (24-bit = 6 hex chars)
    """
    # image_tensor: [1, 3, 64, 64] hoặc [3, 64, 64]
    if len(image_tensor.shape) == 4:
        image_tensor = image_tensor.squeeze(0)
    
    # [3, 64, 64] -> [64, 64, 3]
    img = image_tensor.permute(1, 2, 0)
    
    # Scale to 0-255
    img = (img * 255).clamp(0, 255).to(torch.int32)
    
    with open(filepath, 'w') as f:
        for y in range(img.shape[0]):
            for x in range(img.shape[1]):
                r, g, b = img[y, x, 0].item(), img[y, x, 1].item(), img[y, x, 2].item()
                hex_str = f"{r:02X}{g:02X}{b:02X}"
                f.write(hex_str + '\n')
    
    print(f"[OK] Saved: {filepath} (4096 pixels)")


# ==============================================================================
# MODIFIED PARKNET FOR LAYER-BY-LAYER OUTPUT
# ==============================================================================

class ParkNetDebug(nn.Module):
    """ParkNet với output từng layer để debug"""
    def __init__(self, base_model):
        super().__init__()
        self.base = base_model
        
    def forward(self, x):
        outputs = {}
        
        # Input (quantized)
        x = self.base.quant_inp(x)
        outputs['input'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        
        # Layer 1: Conv -> ReLU -> Pool
        x = self.base.conv1(x)
        outputs['conv1_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        x = self.base.relu1(x)
        outputs['relu1_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        x = self.base.pool1(x)
        outputs['pool1_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        
        # Layer 2
        x = self.base.conv2(x)
        outputs['conv2_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        x = self.base.relu2(x)
        outputs['relu2_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        x = self.base.pool2(x)
        outputs['pool2_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        
        # Layer 3
        x = self.base.conv3(x)
        outputs['conv3_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        x = self.base.relu3(x)
        outputs['relu3_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        x = self.base.pool3(x)
        outputs['pool3_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        
        # Flatten
        x_flat = x.reshape(x.shape[0], -1)
        outputs['flatten'] = x_flat.value.clone() if hasattr(x_flat, 'value') else x_flat.clone()
        
        # FC1
        x = self.base.fc1(x_flat)
        outputs['fc1_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        x = self.base.relu4(x)
        outputs['relu4_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        
        # FC2
        x = self.base.fc2(x)
        outputs['fc2_out'] = x.value.clone() if hasattr(x, 'value') else x.clone()
        
        # Prediction
        outputs['prediction'] = torch.argmax(x, dim=1)
        
        return outputs


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("="*60)
    print("  GOLDEN REFERENCE GENERATOR")
    print("="*60)
    
    device = torch.device("cpu")  # CPU để dễ debug
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # =========================================================================
    # 1. LOAD MODEL
    # =========================================================================
    print("\n[LOADING] Loading model...")
    base_model = ParkNet(num_classes=2)
    
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}!")
        return
    
    base_model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    base_model.eval()
    
    model = ParkNetDebug(base_model)
    model.eval()
    print("[OK] Model loaded!")
    
    # =========================================================================
    # 2. LOAD/CREATE TEST IMAGE
    # =========================================================================
    print("\n[IMAGE] Preparing test image...")
    
    transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor(),
    ])
    
    if os.path.exists(TEST_IMAGE_PATH):
        img = Image.open(TEST_IMAGE_PATH).convert('RGB')
        img_tensor = transform(img).unsqueeze(0)
        print(f"   Loaded: {TEST_IMAGE_PATH}")
    else:
        # Tạo ảnh test pattern
        print("   Creating test pattern image...")
        # Gradient pattern để dễ debug
        img_tensor = torch.zeros(1, 3, 64, 64)
        for y in range(64):
            for x in range(64):
                img_tensor[0, 0, y, x] = x / 63.0  # R: horizontal gradient
                img_tensor[0, 1, y, x] = y / 63.0  # G: vertical gradient
                img_tensor[0, 2, y, x] = (x + y) / 126.0  # B: diagonal
        
        # Save as image
        img_pil = transforms.ToPILImage()(img_tensor.squeeze(0))
        img_pil.save(os.path.join(OUTPUT_DIR, "test_pattern.png"))
        print(f"   Saved: test_pattern.png")
    
    # =========================================================================
    # 3. EXPORT INPUT IMAGE
    # =========================================================================
    print("\n[EXPORT] Exporting input image for Verilog...")
    
    rgb_image_to_hex(img_tensor, os.path.join(OUTPUT_DIR, "image_64x64.txt"))
    
    # =========================================================================
    # 4. RUN INFERENCE
    # =========================================================================
    print("\n[INFERENCE] Running inference...")
    
    with torch.no_grad():
        outputs = model(img_tensor)
    
    # =========================================================================
    # 5. EXPORT LAYER OUTPUTS
    # =========================================================================
    print("\n[EXPORT] Exporting layer outputs...")
    
    # Layer 1 output (after pool): [1, 32, 32, 32] for Python (same padding)
    # Verilog uses valid padding: [1, 32, 31, 31]
    pool1 = outputs['pool1_out']
    print(f"   Pool1 shape: {pool1.shape}")
    pool1_quant = quantize_to_4bit_unsigned(pool1)
    tensor_to_hex_file(pool1_quant, os.path.join(OUTPUT_DIR, "golden_layer1_output.txt"))
    
    # Layer 2 output
    pool2 = outputs['pool2_out']
    print(f"   Pool2 shape: {pool2.shape}")
    pool2_quant = quantize_to_4bit_unsigned(pool2)
    tensor_to_hex_file(pool2_quant, os.path.join(OUTPUT_DIR, "golden_layer2_output.txt"))
    
    # Layer 3 output
    pool3 = outputs['pool3_out']
    print(f"   Pool3 shape: {pool3.shape}")
    pool3_quant = quantize_to_4bit_unsigned(pool3)
    tensor_to_hex_file(pool3_quant, os.path.join(OUTPUT_DIR, "golden_layer3_output.txt"))
    
    # FC1 output (after ReLU)
    relu4 = outputs['relu4_out']
    print(f"   FC1/ReLU4 shape: {relu4.shape}")
    relu4_quant = quantize_to_4bit_unsigned(relu4)
    with open(os.path.join(OUTPUT_DIR, "golden_fc1_output.txt"), 'w') as f:
        hex_str = ""
        for val in reversed(relu4_quant.squeeze().tolist()):
            hex_str += format(int(val), 'X')
        f.write(hex_str + '\n')
    print(f"[OK] Saved: golden_fc1_output.txt")
    
    # FC2 output (raw scores)
    fc2 = outputs['fc2_out']
    print(f"   FC2 shape: {fc2.shape}")
    with open(os.path.join(OUTPUT_DIR, "golden_fc2_output.txt"), 'w') as f:
        scores = fc2.squeeze().tolist()
        f.write(f"Class 0 score: {scores[0]:.6f}\n")
        f.write(f"Class 1 score: {scores[1]:.6f}\n")
        f.write(f"Prediction: {outputs['prediction'].item()}\n")
    print(f"[OK] Saved: golden_fc2_output.txt")
    
    # =========================================================================
    # 6. SUMMARY
    # =========================================================================
    print("\n" + "="*60)
    print("  SUMMARY")
    print("="*60)
    
    pred = outputs['prediction'].item()
    print(f"\n[RESULT] Prediction: Class {pred} ({'Occupied' if pred == 1 else 'Empty'})")
    print(f"   Score Class 0: {fc2[0, 0].item():.4f}")
    print(f"   Score Class 1: {fc2[0, 1].item():.4f}")
    
    print(f"\n[FILES] Saved in: {os.path.abspath(OUTPUT_DIR)}")
    print("   - image_64x64.txt          (input for tb_cnn_layer1)")
    print("   - golden_layer1_output.txt (expected output of Layer 1)")
    print("   - golden_layer2_output.txt (expected output of Layer 2)")
    print("   - golden_layer3_output.txt (expected output of Layer 3)")
    print("   - golden_fc1_output.txt    (expected output of FC1)")
    print("   - golden_fc2_output.txt    (expected final result)")
    
    print("\n" + "="*60)
    print("  VERIFICATION GUIDE")
    print("="*60)
    print("""
[WARNING] LUU Y QUAN TRONG:
    
    Model Python sử dụng SAME PADDING (padding=1)
    Code Verilog hiện tại dùng VALID PADDING
    
    Kích thước output sẽ KHÁC NHAU:
    
    Layer  | Python (Same) | Verilog (Valid)
    -------|---------------|----------------
    Conv1  | 64x64x32      | 62x62x32
    Pool1  | 32x32x32      | 31x31x32
    Conv2  | 32x32x64      | 29x29x64
    Pool2  | 16x16x64      | 14x14x64
    Conv3  | 16x16x64      | 12x12x64
    Pool3  | 8x8x64        | 6x6x64
    FC1 in | 4096          | 2304
    
    Để so sánh chính xác, cần:
    1. Sửa model Python dùng padding=0, HOẶC
    2. Sửa Verilog thêm padding
""")


if __name__ == '__main__':
    main()
