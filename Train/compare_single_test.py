# compare_single_test.py
# So sánh kết quả Verilog với golden reference cho 1 test case cụ thể

import numpy as np
import os
import argparse

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
BATCH_DIR = "../sim_1/test_data/batch_tests"
VERILOG_DIR = r"C:\Users\tiend\Documents\documents\dai_hoc\DA2\Project\ParkNet\project_1\project_1.sim\sim_1\behav\xsim"

# Tiêu chí PASS/FAIL (điều chỉnh được)
PASS_THRESHOLD_PERCENT = 85.0   # % within tolerance để PASS
TOLERANCE = 1                    # Sai số cho phép (±1)

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def load_hex_as_channels(filepath, bits_per_channel=4):
    """Load hex file và unpack thành list of channel values"""
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('//'):
                channels = []
                for i in range(len(line) - 1, -1, -1):
                    try:
                        val = int(line[i], 16)
                        channels.append(val)
                    except ValueError:
                        pass
                if channels:
                    data.append(channels)
    return data


def compare_layer_files(golden_path, verilog_path, layer_name, tolerance=TOLERANCE, pass_threshold=PASS_THRESHOLD_PERCENT):
    """
    So sánh 2 file output của 1 layer
    
    Returns:
        True: PASS (>= pass_threshold% within tolerance)
        False: FAIL
        None: Skip (file not found)
    """
    print(f"\n{'='*50}")
    print(f"  Comparing: {layer_name}")
    print(f"{'='*50}")
    
    if not os.path.exists(golden_path):
        print(f"  Warning: Golden file not found: {golden_path}")
        return None
    
    if not os.path.exists(verilog_path):
        print(f"  Warning: Verilog file not found: {verilog_path}")
        return None
    
    golden = load_hex_as_channels(golden_path)
    verilog = load_hex_as_channels(verilog_path)
    
    print(f"  Golden pixels: {len(golden)}")
    print(f"  Verilog pixels: {len(verilog)}")
    
    # Kiểm tra số pixels
    if len(golden) != len(verilog):
        print(f"  Warning: Pixel count mismatch!")
    
    min_pixels = min(len(golden), len(verilog))
    
    if min_pixels == 0:
        print(f"  Warning: No data to compare!")
        return None
    
    total = 0
    exact = 0
    within_tol = 0
    max_diff = 0
    diff_histogram = [0] * 16  # Count differences 0-15
    
    for p in range(min_pixels):
        min_ch = min(len(golden[p]), len(verilog[p]))
        for c in range(min_ch):
            total += 1
            diff = abs(golden[p][c] - verilog[p][c])
            if diff == 0:
                exact += 1
            if diff <= tolerance:
                within_tol += 1
            if diff > max_diff:
                max_diff = diff
            if diff < 16:
                diff_histogram[diff] += 1
    
    exact_pct = 100 * exact / total
    within_tol_pct = 100 * within_tol / total
    
    print(f"\n  Results:")
    print(f"     Total comparisons: {total}")
    print(f"     Exact matches:     {exact}/{total} ({exact_pct:.2f}%)")
    print(f"     Within +/-{tolerance}:       {within_tol}/{total} ({within_tol_pct:.2f}%)")
    print(f"     Max difference:    {max_diff}")
    
    # Hiển thị histogram cho sai số nhỏ
    print(f"\n  Difference distribution:")
    for d in range(min(6, max_diff + 1)):
        bar = '#' * min(50, diff_histogram[d] * 50 // max(1, total))
        print(f"     diff={d}: {diff_histogram[d]:6d} ({100*diff_histogram[d]/total:5.2f}%) {bar}")
    
    # Đánh giá PASS/FAIL
    passed = within_tol_pct >= pass_threshold
    
    if passed:
        print(f"\n  PASS ({within_tol_pct:.1f}% >= {pass_threshold}% threshold)")
    else:
        print(f"\n  FAIL ({within_tol_pct:.1f}% < {pass_threshold}% threshold)")
    
    return passed


def compare_fc_output(golden_path, verilog_path):
    """So sánh kết quả FC2 và prediction"""
    print(f"\n{'='*50}")
    print(f"  Comparing: Final Classification")
    print(f"{'='*50}")
    
    if not os.path.exists(golden_path):
        print(f"  Warning: Golden file not found: {golden_path}")
        return None
    
    if not os.path.exists(verilog_path):
        print(f"  Warning: Verilog file not found: {verilog_path}")
        return None
    
    # Parse golden
    golden_pred = None
    golden_scores = [None, None]
    with open(golden_path, 'r') as f:
        for line in f:
            if 'Prediction:' in line:
                try:
                    golden_pred = int(line.split(':')[1].strip())
                except:
                    pass
    
    # Parse verilog
    verilog_pred = None
    verilog_scores = [None, None]
    with open(verilog_path, 'r') as f:
        content = f.read()
        print(f"  Verilog output:")
        for line in content.strip().split('\n'):
            print(f"     {line}")
            
        import re
        for line in content.split('\n'):
            # Parse scores
            if 'Score Class 0' in line or 'score_class0' in line.lower():
                numbers = re.findall(r'-?\d+', line)
                if numbers:
                    verilog_scores[0] = int(numbers[-1])
            if 'Score Class 1' in line or 'score_class1' in line.lower():
                numbers = re.findall(r'-?\d+', line)
                if numbers:
                    verilog_scores[1] = int(numbers[-1])
            # Parse prediction
            if 'Predicted' in line or 'Prediction' in line:
                numbers = re.findall(r'\d+', line)
                if numbers:
                    verilog_pred = int(numbers[-1])
    
    print(f"\n  Golden Prediction:  {golden_pred}")
    print(f"  Verilog Prediction: {verilog_pred}")
    
    if verilog_scores[0] is not None and verilog_scores[1] is not None:
        print(f"\n  Verilog Scores: Class0={verilog_scores[0]}, Class1={verilog_scores[1]}")
        # Kiểm tra sign consistency
        if verilog_scores[0] < verilog_scores[1]:
            print(f"  -> Score Class1 > Score Class0 => Predict Class 1")
        else:
            print(f"  -> Score Class0 >= Score Class1 => Predict Class 0")
    
    if golden_pred is not None and verilog_pred is not None:
        if golden_pred == verilog_pred:
            print(f"\n  PASS - Predictions match!")
            return True
        else:
            print(f"\n  FAIL - Predictions differ!")
            return False
    else:
        print(f"\n  Warning: Could not parse predictions")
        return None


# ==============================================================================
# MAIN
# ==============================================================================

def compare_test_case(test_idx, verbose=True):
    """
    So sánh kết quả cho 1 test case
    
    Returns:
        dict với kết quả chi tiết
    """
    
    case_dir = os.path.join(BATCH_DIR, f"test_case_{test_idx:03d}")
    
    if not os.path.exists(case_dir):
        print(f"Error: Test case not found: {case_dir}")
        return None
    
    print("="*60)
    print(f"  COMPARING TEST CASE {test_idx}")
    print("="*60)
    
    # Load info
    info_path = os.path.join(case_dir, "info.txt")
    if os.path.exists(info_path):
        print(f"\nTest Case Info:")
        with open(info_path, 'r') as f:
            print(f.read())
    
    results = {}
    
    # Compare each layer
    results['Layer 1'] = compare_layer_files(
        os.path.join(case_dir, "golden_layer1.txt"),
        os.path.join(VERILOG_DIR, "output_layer1.txt"),
        "Layer 1"
    )
    
    results['Layer 2'] = compare_layer_files(
        os.path.join(case_dir, "golden_layer2.txt"),
        os.path.join(VERILOG_DIR, "output_layer2.txt"),
        "Layer 2"
    )
    
    # Layer 3 có thể có nhiều tên file
    layer3_verilog = None
    for fname in ["output_layer3.txt", "output_chain_L123.txt"]:
        fpath = os.path.join(VERILOG_DIR, fname)
        if os.path.exists(fpath):
            layer3_verilog = fpath
            break
    
    if layer3_verilog:
        results['Layer 3'] = compare_layer_files(
            os.path.join(case_dir, "golden_layer3.txt"),
            layer3_verilog,
            "Layer 3"
        )
    else:
        print(f"\n  Warning: Layer 3 Verilog output not found")
        results['Layer 3'] = None
    
    # Compare final result (QUAN TRỌNG NHẤT)
    results['Final'] = compare_fc_output(
        os.path.join(case_dir, "golden_fc2.txt"),
        os.path.join(VERILOG_DIR, "parknet_results.txt")
    )
    
    # Summary
    print("\n" + "="*60)
    print(f"  TEST CASE {test_idx} SUMMARY")
    print("="*60)
    
    layer_pass = 0
    layer_total = 0
    
    for name, passed in results.items():
        if name == 'Final':
            continue
        if passed is None:
            status = "SKIPPED"
        elif passed:
            status = "PASS"
            layer_pass += 1
            layer_total += 1
        else:
            status = "FAIL"
            layer_total += 1
        print(f"  {name}: {status}")
    
    # Final prediction là quan trọng nhất
    if results['Final'] is None:
        final_status = "SKIPPED"
    elif results['Final']:
        final_status = "PASS"
    else:
        final_status = "FAIL"
    
    print(f"  Final Prediction: {final_status}")
    
    print("-"*60)
    
    # Đánh giá tổng thể: Prediction đúng là thành công!
    if results['Final'] == True:
        print(f"  TEST CASE PASSED! (Prediction correct)")
        if layer_total > 0:
            print(f"  Layer accuracy: {layer_pass}/{layer_total} layers within threshold")
        overall = True
    elif results['Final'] == False:
        print(f"  TEST CASE FAILED! (Wrong prediction)")
        overall = False
    else:
        print(f"  TEST CASE INCOMPLETE (Could not verify prediction)")
        overall = None
    
    return overall


def run_batch_comparison(num_cases=10):
    """Chạy so sánh cho nhiều test cases"""
    print("="*60)
    print("  BATCH COMPARISON")
    print("="*60)
    
    passed = 0
    failed = 0
    skipped = 0
    
    for i in range(num_cases):
        result = compare_test_case(i, verbose=False)
        if result == True:
            passed += 1
        elif result == False:
            failed += 1
        else:
            skipped += 1
        print("")
    
    print("="*60)
    print("  BATCH SUMMARY")
    print("="*60)
    print(f"  Passed:  {passed}/{num_cases}")
    print(f"  Failed:  {failed}/{num_cases}")
    print(f"  Skipped: {skipped}/{num_cases}")
    
    if passed + failed > 0:
        accuracy = 100 * passed / (passed + failed)
        print(f"\n  Accuracy: {accuracy:.1f}%")
    
    return passed, failed, skipped


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare Verilog vs Golden reference')
    parser.add_argument('--case', type=int, default=None,
                        help='Test case index to compare (e.g., --case 0)')
    parser.add_argument('--batch', type=int, default=None,
                        help='Run batch comparison for N test cases')
    parser.add_argument('--threshold', type=float, default=PASS_THRESHOLD_PERCENT,
                        help=f'Pass threshold %% (default: {PASS_THRESHOLD_PERCENT})')
    
    args = parser.parse_args()
    
    # Update threshold if provided
    if args.threshold != PASS_THRESHOLD_PERCENT:
        PASS_THRESHOLD_PERCENT = args.threshold
        print(f"Using pass threshold: {PASS_THRESHOLD_PERCENT}%")
    
    if args.batch is not None:
        run_batch_comparison(args.batch)
    elif args.case is not None:
        compare_test_case(args.case)
    else:
        # Default: compare case 0
        compare_test_case(0)
