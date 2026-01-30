# calibrate_thresholds.py
# Calibrate thresholds dua tren phan phoi thuc te cua data
# Chay nhieu anh qua model, thu thap statistics, tinh thresholds toi uu

import torch
import numpy as np
import os
from torchvision import datasets, transforms
from model import ParkNet

# ==============================================================================
# CONFIG
# ==============================================================================
MODEL_PATH = "best_parknet.pth"
DATA_DIR = r'C:\Users\tiend\Downloads\PKLot'
NUM_CALIBRATION_IMAGES = 500  # So anh de calibrate
OUTPUT_DIR = "../sources_1/new/weights"

# ==============================================================================
# LOAD MODEL
# ==============================================================================
def load_model():
    model = ParkNet(num_classes=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()
    return model

# ==============================================================================
# COLLECT ACCUMULATOR STATISTICS
# ==============================================================================
def collect_accumulator_stats(model, dataloader, num_images=500):
    """
    Chay nhieu anh qua model, thu thap gia tri accumulator truoc ReLU
    de tinh thresholds chinh xac hon
    """
    
    # Storage cho statistics
    stats = {
        'conv1_acc': [],  # Accumulator values truoc ReLU1
        'conv2_acc': [],
        'conv3_acc': [],
        'fc1_acc': [],
    }
    
    count = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            if count >= num_images:
                break
            
            # Forward pass - thu thap intermediate values
            x = model.quant_inp(images)
            
            # Conv1 - lay gia tri TRUOC relu (sau conv)
            conv1_out = model.conv1(x)
            if hasattr(conv1_out, 'value'):
                stats['conv1_acc'].append(conv1_out.value.numpy().flatten())
            else:
                stats['conv1_acc'].append(conv1_out.detach().numpy().flatten())
            
            x = model.relu1(conv1_out)
            x = model.pool1(x)
            
            # Conv2
            conv2_out = model.conv2(x)
            if hasattr(conv2_out, 'value'):
                stats['conv2_acc'].append(conv2_out.value.numpy().flatten())
            else:
                stats['conv2_acc'].append(conv2_out.detach().numpy().flatten())
            
            x = model.relu2(conv2_out)
            x = model.pool2(x)
            
            # Conv3
            conv3_out = model.conv3(x)
            if hasattr(conv3_out, 'value'):
                stats['conv3_acc'].append(conv3_out.value.numpy().flatten())
            else:
                stats['conv3_acc'].append(conv3_out.detach().numpy().flatten())
            
            x = model.relu3(conv3_out)
            x = model.pool3(x)
            
            # FC1
            x_flat = x.view(x.shape[0], -1)
            fc1_out = model.fc1(x_flat)
            if hasattr(fc1_out, 'value'):
                stats['fc1_acc'].append(fc1_out.value.numpy().flatten())
            else:
                stats['fc1_acc'].append(fc1_out.detach().numpy().flatten())
            
            count += 1
            if count % 50 == 0:
                print(f"  Processed {count}/{num_images} images...")
    
    # Concatenate all samples
    for key in stats:
        stats[key] = np.concatenate(stats[key])
    
    return stats


def compute_optimal_thresholds(acc_values, num_levels=16):
    """
    Tinh thresholds toi uu dua tren phan phoi thuc te
    
    Voi ReLU quantization:
    - Output 0 neu acc < thresh[0]
    - Output k neu thresh[k-1] <= acc < thresh[k]
    - Output 15 neu acc >= thresh[14]
    
    Cach tinh: Chia phan phoi cac gia tri DUONG thanh 15 bins deu nhau
    """
    
    # Chi xet gia tri duong (sau ReLU)
    positive_values = acc_values[acc_values > 0]
    
    if len(positive_values) == 0:
        print("  Warning: No positive values!")
        return [0] * 15
    
    # Tinh percentiles de chia thanh 15 bins
    # thresh[0] la nguong de output = 1 (khong phai 0)
    # Chon thresh[0] nho de khong bo qua qua nhieu gia tri nho
    
    # Cach 1: Dua tren percentiles
    percentiles = np.linspace(0, 100, num_levels)  # 0, 6.67, 13.33, ..., 100
    thresholds_percentile = np.percentile(positive_values, percentiles[1:])  # Bo percentile 0
    
    # Cach 2: Dua tren max value (chia deu)
    max_val = np.percentile(positive_values, 99)  # Bo outliers
    thresholds_linear = [(i * max_val / 15) for i in range(1, 16)]
    
    # Su dung cach 2 (linear) vi no phu hop voi cach Verilog tinh
    thresholds = [int(round(t)) for t in thresholds_linear]
    
    return thresholds


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    print("="*60)
    print("  THRESHOLD CALIBRATION")
    print("="*60)
    
    # Load model
    print("\n[1] Loading model...")
    model = load_model()
    print("  Model loaded!")
    
    # Load calibration data
    print("\n[2] Loading calibration data...")
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    
    dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, 'valid'),
        transform=transform
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=True
    )
    
    print(f"  Dataset: {len(dataset)} images")
    
    # Collect statistics
    print(f"\n[3] Collecting accumulator statistics ({NUM_CALIBRATION_IMAGES} images)...")
    stats = collect_accumulator_stats(model, dataloader, NUM_CALIBRATION_IMAGES)
    
    # Print statistics
    print("\n[4] Accumulator Statistics:")
    for layer, values in stats.items():
        pos_ratio = np.sum(values > 0) / len(values) * 100
        print(f"  {layer}:")
        print(f"    Range: [{values.min():.2f}, {values.max():.2f}]")
        print(f"    Mean: {values.mean():.2f}, Std: {values.std():.2f}")
        print(f"    Positive ratio: {pos_ratio:.1f}%")
    
    # Compute optimal thresholds
    print("\n[5] Computing optimal thresholds...")
    
    thresholds = {}
    for layer, values in stats.items():
        thresholds[layer] = compute_optimal_thresholds(values)
        print(f"  {layer}: {thresholds[layer]}")
    
    # Compare with current thresholds (from scales)
    print("\n[6] Comparing with scale-based thresholds...")
    
    # Get scales from model
    dummy = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        x = model.quant_inp(dummy)
        inp_scale = x.scale.item()
        
        x = model.conv1(x)
        x = model.relu1(x)
        relu1_scale = x.scale.item()
        x = model.pool1(x)
        
        x = model.conv2(x)
        x = model.relu2(x)
        relu2_scale = x.scale.item()
        x = model.pool2(x)
        
        x = model.conv3(x)
        x = model.relu3(x)
        relu3_scale = x.scale.item()
        x = model.pool3(x)
        
        x = x.view(1, -1)
        x = model.fc1(x)
        x = model.relu4(x)
        relu_fc1_scale = x.scale.item()
    
    conv1_w_scale = model.conv1.quant_weight().scale.item()
    conv2_w_scale = model.conv2.quant_weight().scale.item()
    conv3_w_scale = model.conv3.quant_weight().scale.item()
    fc1_w_scale = model.fc1.quant_weight().scale.item()
    
    # Current thresholds (from scales)
    scale_ratio_1 = relu1_scale / (inp_scale * conv1_w_scale)
    scale_thresh_1 = [int(round(k * scale_ratio_1)) for k in range(1, 16)]
    
    scale_ratio_2 = relu2_scale / (relu1_scale * conv2_w_scale)
    scale_thresh_2 = [int(round(k * scale_ratio_2)) for k in range(1, 16)]
    
    scale_ratio_3 = relu3_scale / (relu2_scale * conv3_w_scale)
    scale_thresh_3 = [int(round(k * scale_ratio_3)) for k in range(1, 16)]
    
    print(f"\n  Conv1 scale-based: {scale_thresh_1}")
    print(f"  Conv1 calibrated:  {thresholds['conv1_acc']}")
    
    print(f"\n  Conv2 scale-based: {scale_thresh_2}")
    print(f"  Conv2 calibrated:  {thresholds['conv2_acc']}")
    
    print(f"\n  Conv3 scale-based: {scale_thresh_3}")
    print(f"  Conv3 calibrated:  {thresholds['conv3_acc']}")
    
    # Save calibrated thresholds
    print("\n[7] Saving calibrated thresholds...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    with open(os.path.join(OUTPUT_DIR, "calibrated_thresholds.txt"), 'w') as f:
        f.write("# Calibrated thresholds from {} images\n\n".format(NUM_CALIBRATION_IMAGES))
        for layer, thresh in thresholds.items():
            f.write(f"{layer}: {thresh}\n")
    
    print(f"  Saved to: {OUTPUT_DIR}/calibrated_thresholds.txt")
    
    print("\n" + "="*60)
    print("  RECOMMENDATION")
    print("="*60)
    print("""
  Neu calibrated thresholds KHAC NHIEU so voi scale-based:
  -> Su dung calibrated thresholds co the cai thien accuracy
  
  Cach ap dung:
  1. Cap nhat thresholds trong update_all_layer_roms.py
  2. Chay lai: python update_all_layer_roms.py
  3. Re-run Vivado simulation
  4. Test lai voi test_helper.py
""")


if __name__ == '__main__':
    main()
