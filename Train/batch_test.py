# batch_test.py
# Script để test với nhiều ảnh từ dataset PKLot
# Sinh golden reference và chuẩn bị dữ liệu cho Verilog simulation

import torch
import torch.nn as nn
import numpy as np
from torchvision import datasets, transforms
from PIL import Image
import os
import random
import shutil

from model import ParkNet
from generate_golden_reference import (
    quantize_to_4bit_unsigned, 
    tensor_to_hex_file,
    rgb_image_to_hex
)

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
MODEL_PATH = "best_parknet.pth"
DATA_DIR = r'C:\Users\tiend\Downloads\PKLot'                # Dataset PKLot
OUTPUT_DIR = "../sim_1/test_data"                           # Output cho Vivado
VIVADO_SIM_DIR = r"C:\Users\tiend\Documents\documents\dai_hoc\DA2\Project\ParkNet\project_1\project_1.sim\sim_1\behav\xsim"

INPUT_SIZE = (64, 64)
NUM_TEST_IMAGES = 10    # Số ảnh để test
USE_VALIDATION = True   # True = lấy từ valid, False = lấy từ train

# ==============================================================================
# LOAD MODEL
# ==============================================================================

def load_model():
    """Load trained ParkNet model"""
    model = ParkNet(num_classes=2)
    
    if os.path.exists(MODEL_PATH):
        checkpoint = torch.load(MODEL_PATH, map_location='cpu')
        model.load_state_dict(checkpoint)
        print(f"[OK] Loaded model from {MODEL_PATH}")
    else:
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        return None
    
    model.eval()
    return model


# ==============================================================================
# EXTRACT RANDOM IMAGES FROM DATASET
# ==============================================================================

def get_random_images(num_images, use_validation=True):
    """
    Lấy ngẫu nhiên num_images ảnh từ dataset PKLot
    
    Returns:
        List of tuples: [(image_path, true_label, class_name), ...]
    """
    subset = 'valid' if use_validation else 'train'
    data_path = os.path.join(DATA_DIR, subset)
    
    if not os.path.exists(data_path):
        print(f"[ERROR] Dataset not found: {data_path}")
        return []
    
    # Liệt kê tất cả ảnh
    all_images = []
    classes = sorted(os.listdir(data_path))
    
    for label_idx, class_name in enumerate(classes):
        class_path = os.path.join(data_path, class_name)
        if os.path.isdir(class_path):
            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    img_path = os.path.join(class_path, img_name)
                    all_images.append((img_path, label_idx, class_name))
    
    print(f"[INFO] Found {len(all_images)} images in {subset} set")
    print(f"   Classes: {classes}")
    
    # Random sample
    if num_images > len(all_images):
        num_images = len(all_images)
    
    selected = random.sample(all_images, num_images)
    return selected


# ==============================================================================
# RUN INFERENCE FOR ONE IMAGE
# ==============================================================================

def to_tensor(x):
    """
    Convert QuantTensor (Brevitas) về PyTorch tensor thông thường
    """
    if hasattr(x, 'value'):
        return x.value
    elif hasattr(x, 'tensor'):
        return x.tensor
    return x


def run_inference(model, image_path):
    """
    Chạy inference cho 1 ảnh và trả về kết quả từng layer
    
    Returns:
        dict với keys: input_tensor, layer1_out, layer2_out, layer3_out, fc1_out, fc2_out, prediction
    """
    transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor(),
    ])
    
    # Load image
    img = Image.open(image_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0)  # [1, 3, 64, 64]
    
    results = {'input_tensor': input_tensor}
    
    with torch.no_grad():
        # Layer 1: Conv -> ReLU -> MaxPool
        x = model.conv1(input_tensor)
        x = model.relu1(x)
        x_tensor = to_tensor(x)
        results['layer1_conv'] = x_tensor.clone()
        x = model.pool1(x)
        x_tensor = to_tensor(x)
        results['layer1_out'] = quantize_to_4bit_unsigned(x_tensor)
        
        # Layer 2: Conv -> ReLU -> MaxPool
        x = model.conv2(x)
        x = model.relu2(x)
        x_tensor = to_tensor(x)
        results['layer2_conv'] = x_tensor.clone()
        x = model.pool2(x)
        x_tensor = to_tensor(x)
        results['layer2_out'] = quantize_to_4bit_unsigned(x_tensor)
        
        # Layer 3: Conv -> ReLU -> MaxPool
        x = model.conv3(x)
        x = model.relu3(x)
        x_tensor = to_tensor(x)
        results['layer3_conv'] = x_tensor.clone()
        x = model.pool3(x)
        x_tensor = to_tensor(x)
        results['layer3_out'] = quantize_to_4bit_unsigned(x_tensor)
        
        # Flatten + FC1 + ReLU
        x_tensor = to_tensor(x)
        x_flat = x_tensor.view(x_tensor.size(0), -1)
        fc1_out = model.fc1(x_flat)
        fc1_relu = model.relu4(fc1_out)
        fc1_tensor = to_tensor(fc1_relu)
        results['fc1_out'] = quantize_to_4bit_unsigned(fc1_tensor)
        
        # FC2
        fc2_out = model.fc2(fc1_relu)
        fc2_tensor = to_tensor(fc2_out)
        results['fc2_out'] = fc2_tensor
        
        # Prediction
        prediction = fc2_tensor.argmax(dim=1).item()
        results['prediction'] = prediction
        results['scores'] = fc2_tensor.squeeze().tolist()
    
    return results


# ==============================================================================
# EXPORT DATA FOR ONE IMAGE
# ==============================================================================

def export_test_case(image_path, results, test_idx, output_base):
    """
    Export dữ liệu cho 1 test case
    
    Tạo folder: test_case_XXX/
        - input_image.txt   (RGB image hex)
        - golden_layer1.txt
        - golden_layer2.txt  
        - golden_layer3.txt
        - golden_fc1.txt
        - golden_fc2.txt
        - info.txt          (metadata)
    """
    case_dir = os.path.join(output_base, f"test_case_{test_idx:03d}")
    os.makedirs(case_dir, exist_ok=True)
    
    # Input image - KHÔNG scale ở đây vì rgb_image_to_hex sẽ tự scale
    input_tensor = results['input_tensor']
    rgb_image_to_hex(input_tensor, os.path.join(case_dir, "input_image.txt"))
    
    # Layer outputs
    tensor_to_hex_file(results['layer1_out'], 
                       os.path.join(case_dir, "golden_layer1.txt"))
    tensor_to_hex_file(results['layer2_out'], 
                       os.path.join(case_dir, "golden_layer2.txt"))
    tensor_to_hex_file(results['layer3_out'], 
                       os.path.join(case_dir, "golden_layer3.txt"))
    
    # FC1 output
    fc1_out = results['fc1_out']  # [1, 128]
    with open(os.path.join(case_dir, "golden_fc1.txt"), 'w') as f:
        for val in fc1_out.squeeze().numpy():
            f.write(f"{int(val):X}\n")
    print(f"[OK] Saved: {case_dir}/golden_fc1.txt")
    
    # FC2 output + prediction
    with open(os.path.join(case_dir, "golden_fc2.txt"), 'w') as f:
        f.write(f"Score Class 0: {results['scores'][0]:.6f}\n")
        f.write(f"Score Class 1: {results['scores'][1]:.6f}\n")
        f.write(f"Prediction: {results['prediction']}\n")
    print(f"[OK] Saved: {case_dir}/golden_fc2.txt")
    
    # Info file
    with open(os.path.join(case_dir, "info.txt"), 'w') as f:
        f.write(f"Test Case: {test_idx}\n")
        f.write(f"Source Image: {image_path}\n")
        f.write(f"Expected Prediction: {results['prediction']}\n")
        f.write(f"Scores: {results['scores']}\n")
    
    return case_dir


# ==============================================================================
# BATCH TEST
# ==============================================================================

def run_batch_test(num_images=NUM_TEST_IMAGES):
    """Chạy batch test với nhiều ảnh"""
    
    print("="*60)
    print("  BATCH TEST - ParkNet Verilog Verification")
    print("="*60)
    
    # Load model
    model = load_model()
    if model is None:
        return
    
    # Get random images
    images = get_random_images(num_images, USE_VALIDATION)
    if not images:
        return
    
    # Create output directory
    batch_output_dir = os.path.join(OUTPUT_DIR, "batch_tests")
    os.makedirs(batch_output_dir, exist_ok=True)
    
    # Summary file
    summary_path = os.path.join(batch_output_dir, "test_summary.txt")
    
    results_summary = []
    
    print(f"\n[PROCESSING] {len(images)} images...")
    print("-"*60)
    
    for idx, (img_path, true_label, class_name) in enumerate(images):
        print(f"\n[{idx+1}/{len(images)}] Processing: {os.path.basename(img_path)}")
        print(f"         True Label: {true_label} ({class_name})")
        
        # Run inference
        results = run_inference(model, img_path)
        
        print(f"         Prediction: {results['prediction']}")
        print(f"         Scores: {results['scores']}")
        
        correct = (results['prediction'] == true_label)
        status = "[CORRECT]" if correct else "[WRONG]"
        print(f"         Status: {status}")
        
        # Export test case
        case_dir = export_test_case(img_path, results, idx, batch_output_dir)
        
        results_summary.append({
            'index': idx,
            'image': os.path.basename(img_path),
            'true_label': true_label,
            'class_name': class_name,
            'prediction': results['prediction'],
            'correct': correct,
            'case_dir': case_dir
        })
    
    # Write summary
    print("\n" + "="*60)
    print("  SUMMARY")
    print("="*60)
    
    correct_count = sum(1 for r in results_summary if r['correct'])
    
    with open(summary_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("  BATCH TEST SUMMARY\n")
        f.write("="*60 + "\n\n")
        
        for r in results_summary:
            status = "CORRECT" if r['correct'] else "WRONG"
            line = f"[{r['index']:3d}] {r['image'][:30]:30s} | True: {r['true_label']} | Pred: {r['prediction']} | {status}\n"
            f.write(line)
            print(line, end='')
        
        f.write(f"\n" + "-"*60 + "\n")
        f.write(f"Python Model Accuracy: {correct_count}/{len(results_summary)} ({100*correct_count/len(results_summary):.1f}%)\n")
    
    print("-"*60)
    print(f"Python Model Accuracy: {correct_count}/{len(results_summary)} ({100*correct_count/len(results_summary):.1f}%)")
    print(f"\n[SAVED] Test cases saved to: {batch_output_dir}")
    print(f"[SAVED] Summary saved to: {summary_path}")
    
    # Instructions
    print("\n" + "="*60)
    print("  NEXT STEPS FOR VERILOG VERIFICATION")
    print("="*60)
    print("\nUse test_helper.py for Verilog testing workflow.")
    
    return results_summary


# ==============================================================================
# COPY SINGLE TEST CASE TO VIVADO
# ==============================================================================

def copy_test_case_to_vivado(test_idx):
    """
    Copy 1 test case cụ thể vào thư mục simulation Vivado
    để sẵn sàng chạy
    """
    batch_dir = os.path.join(OUTPUT_DIR, "batch_tests")
    case_dir = os.path.join(batch_dir, f"test_case_{test_idx:03d}")
    
    if not os.path.exists(case_dir):
        print(f"[ERROR] Test case not found: {case_dir}")
        return False
    
    if not os.path.exists(VIVADO_SIM_DIR):
        print(f"[ERROR] Vivado sim dir not found: {VIVADO_SIM_DIR}")
        return False
    
    # Copy input image
    src_input = os.path.join(case_dir, "input_image.txt")
    dst_input = os.path.join(VIVADO_SIM_DIR, "input_image.txt")
    
    if os.path.exists(src_input):
        shutil.copy(src_input, dst_input)
        print(f"[OK] Copied input image to: {dst_input}")
    
    # Copy golden files for comparison
    for fname in ["golden_layer1.txt", "golden_layer2.txt", "golden_layer3.txt", 
                  "golden_fc1.txt", "golden_fc2.txt"]:
        src = os.path.join(case_dir, fname)
        dst = os.path.join(VIVADO_SIM_DIR, fname)
        if os.path.exists(src):
            shutil.copy(src, dst)
            print(f"[OK] Copied {fname}")
    
    # Show info
    info_path = os.path.join(case_dir, "info.txt")
    if os.path.exists(info_path):
        print(f"\n[INFO] Test Case Info:")
        with open(info_path, 'r') as f:
            print(f.read())
    
    print(f"\n[OK] Test case {test_idx} ready in Vivado simulation directory!")
    print("   Now run simulation in Vivado and compare outputs")
    
    return True


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Batch Test for ParkNet Verilog Verification')
    parser.add_argument('--num', type=int, default=NUM_TEST_IMAGES, 
                        help=f'Number of test images (default: {NUM_TEST_IMAGES})')
    parser.add_argument('--copy', type=int, default=None,
                        help='Copy specific test case to Vivado (e.g., --copy 0)')
    parser.add_argument('--use-train', action='store_true',
                        help='Use training set instead of validation')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    if args.seed:
        random.seed(args.seed)
        print(f"[SEED] Random seed set to: {args.seed}")
    
    if args.copy is not None:
        # Copy mode: copy specific test case to Vivado
        copy_test_case_to_vivado(args.copy)
    else:
        # Batch test mode
        USE_VALIDATION = not args.use_train
        run_batch_test(args.num)
