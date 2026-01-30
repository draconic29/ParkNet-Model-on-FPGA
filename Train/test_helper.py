# test_helper.py
# Script hỗ trợ test nhiều ảnh với Vivado simulation
# 
# Quy trình:
# 1. Chạy: python test_helper.py --setup N    (tạo N test cases)
# 2. Với mỗi case: python test_helper.py --load i  (load test case i vào sim dir)
# 3. Chạy tb_parknet_top trong Vivado
# 4. Chạy: python test_helper.py --save i     (lưu kết quả của test case i)
# 5. Sau khi test hết: python test_helper.py --compare N

import os
import sys
import shutil
import argparse

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
BATCH_DIR = "../sim_1/test_data/batch_tests"
SIM_DIR = r"C:\Users\tiend\Documents\documents\dai_hoc\DA2\Project\ParkNet\project_1\project_1.sim\sim_1\behav\xsim"

# ==============================================================================
# FUNCTIONS
# ==============================================================================

def setup_test_cases(num_cases, seed=None):
    """Tạo test cases bằng batch_test.py"""
    import subprocess
    import time
    
    # Nếu không chỉ định seed, dùng timestamp để random
    if seed is None:
        seed = int(time.time()) % 100000
    
    print(f"Creating {num_cases} test cases with seed={seed}...")
    # Sử dụng sys.executable để đảm bảo dùng đúng Python trong venv
    result = subprocess.run(
        [sys.executable, 'batch_test.py', '--num', str(num_cases), '--seed', str(seed)],
        capture_output=True, text=True
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
    return result.returncode == 0


def load_test_case(case_idx):
    """Copy input files của test case vào simulation directory"""
    case_dir = os.path.join(BATCH_DIR, f"test_case_{case_idx:03d}")
    
    if not os.path.exists(case_dir):
        print(f"Error: Test case {case_idx} not found at {case_dir}")
        return False
    
    # Files cần copy
    files_to_copy = [
        ("input_image.txt", "input_image.txt"),
        ("golden_layer3.txt", "golden_layer3.txt"),  # Cho tb_classifier nếu cần
    ]
    
    print(f"\n{'='*50}")
    print(f"  LOADING TEST CASE {case_idx}")
    print(f"{'='*50}")
    
    # Hiển thị info
    info_path = os.path.join(case_dir, "info.txt")
    if os.path.exists(info_path):
        with open(info_path, 'r') as f:
            print(f.read())
    
    # Copy files
    for src_name, dst_name in files_to_copy:
        src_path = os.path.join(case_dir, src_name)
        dst_path = os.path.join(SIM_DIR, dst_name)
        
        if os.path.exists(src_path):
            shutil.copy(src_path, dst_path)
            print(f"  Copied: {src_name} -> {SIM_DIR}")
        else:
            print(f"  Warning: {src_name} not found")
    
    print(f"\n  Next steps:")
    print(f"  1. Run tb_parknet_top in Vivado")
    print(f"  2. After simulation: python test_helper.py --save {case_idx}")
    
    return True


def save_result(case_idx):
    """Lưu kết quả simulation vào thư mục test case"""
    case_dir = os.path.join(BATCH_DIR, f"test_case_{case_idx:03d}")
    
    if not os.path.exists(case_dir):
        print(f"Error: Test case {case_idx} not found")
        return False
    
    # Files cần lưu
    result_files = [
        ("parknet_results.txt", "verilog_result.txt"),
        ("output_layer1.txt", "verilog_layer1.txt"),
        ("output_layer2.txt", "verilog_layer2.txt"),
        ("output_layer3.txt", "verilog_layer3.txt"),
        ("output_chain_L123.txt", "verilog_layer3.txt"),  # Alternative name
    ]
    
    print(f"\n{'='*50}")
    print(f"  SAVING RESULTS FOR TEST CASE {case_idx}")
    print(f"{'='*50}")
    
    saved_count = 0
    for src_name, dst_name in result_files:
        src_path = os.path.join(SIM_DIR, src_name)
        dst_path = os.path.join(case_dir, dst_name)
        
        if os.path.exists(src_path):
            shutil.copy(src_path, dst_path)
            print(f"  Saved: {src_name} -> {dst_name}")
            saved_count += 1
    
    if saved_count > 0:
        print(f"\n  Results saved to: {case_dir}")
        
        # Parse và hiển thị kết quả
        result_path = os.path.join(case_dir, "verilog_result.txt")
        if os.path.exists(result_path):
            print(f"\n  Verilog Result:")
            with open(result_path, 'r') as f:
                for line in f:
                    print(f"    {line.strip()}")
    else:
        print(f"  Warning: No result files found in {SIM_DIR}")
    
    return saved_count > 0


def compare_all(num_cases):
    """So sánh tất cả test cases đã có kết quả"""
    print(f"\n{'='*60}")
    print(f"  COMPARING ALL TEST CASES")
    print(f"{'='*60}")
    
    passed = 0
    failed = 0
    skipped = 0
    
    results = []
    
    for i in range(num_cases):
        case_dir = os.path.join(BATCH_DIR, f"test_case_{i:03d}")
        golden_path = os.path.join(case_dir, "golden_fc2.txt")
        verilog_path = os.path.join(case_dir, "verilog_result.txt")
        
        if not os.path.exists(case_dir):
            print(f"  Case {i}: NOT FOUND")
            skipped += 1
            results.append((i, "NOT_FOUND", None, None))
            continue
        
        if not os.path.exists(verilog_path):
            print(f"  Case {i}: NO VERILOG RESULT (run simulation first)")
            skipped += 1
            results.append((i, "NO_RESULT", None, None))
            continue
        
        # Parse golden prediction
        golden_pred = None
        with open(golden_path, 'r') as f:
            for line in f:
                if 'Prediction:' in line:
                    try:
                        golden_pred = int(line.split(':')[1].strip())
                    except:
                        pass
        
        # Parse verilog prediction
        verilog_pred = None
        import re
        with open(verilog_path, 'r') as f:
            for line in f:
                if 'Predicted' in line:
                    numbers = re.findall(r'\d+', line)
                    if numbers:
                        verilog_pred = int(numbers[-1])
        
        if golden_pred is not None and verilog_pred is not None:
            if golden_pred == verilog_pred:
                print(f"  Case {i}: PASS (Golden={golden_pred}, Verilog={verilog_pred})")
                passed += 1
                results.append((i, "PASS", golden_pred, verilog_pred))
            else:
                print(f"  Case {i}: FAIL (Golden={golden_pred}, Verilog={verilog_pred})")
                failed += 1
                results.append((i, "FAIL", golden_pred, verilog_pred))
        else:
            print(f"  Case {i}: PARSE ERROR")
            skipped += 1
            results.append((i, "ERROR", golden_pred, verilog_pred))
    
    # Summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  Total cases: {num_cases}")
    print(f"  Passed:      {passed}")
    print(f"  Failed:      {failed}")
    print(f"  Skipped:     {skipped}")
    
    if passed + failed > 0:
        accuracy = 100 * passed / (passed + failed)
        print(f"\n  Accuracy: {accuracy:.1f}%")
    
    return results


def show_status(num_cases):
    """Hiển thị trạng thái của các test cases"""
    print(f"\n{'='*60}")
    print(f"  TEST CASES STATUS")
    print(f"{'='*60}")
    
    for i in range(num_cases):
        case_dir = os.path.join(BATCH_DIR, f"test_case_{i:03d}")
        
        if not os.path.exists(case_dir):
            status = "NOT CREATED"
        elif os.path.exists(os.path.join(case_dir, "verilog_result.txt")):
            status = "TESTED"
        elif os.path.exists(os.path.join(case_dir, "input_image.txt")):
            status = "READY"
        else:
            status = "INCOMPLETE"
        
        print(f"  Case {i}: {status}")


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test Helper for ParkNet Vivado Simulation')
    
    parser.add_argument('--setup', type=int, metavar='N',
                        help='Create N test cases')
    parser.add_argument('--load', type=int, metavar='I',
                        help='Load test case I into simulation directory')
    parser.add_argument('--save', type=int, metavar='I',
                        help='Save simulation results for test case I')
    parser.add_argument('--compare', type=int, metavar='N',
                        help='Compare results for N test cases')
    parser.add_argument('--status', type=int, metavar='N',
                        help='Show status of N test cases')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for test case generation (default: random based on time)')
    
    args = parser.parse_args()
    
    if args.setup is not None:
        setup_test_cases(args.setup, args.seed)
    elif args.load is not None:
        load_test_case(args.load)
    elif args.save is not None:
        save_result(args.save)
    elif args.compare is not None:
        compare_all(args.compare)
    elif args.status is not None:
        show_status(args.status)
    else:
        # Show help
        parser.print_help()
        print("\n" + "="*60)
        print("  WORKFLOW")
        print("="*60)
        print("""
  1. Create test cases:
     python test_helper.py --setup 10

  2. For each test case i (0 to 9):
     a. Load test case:
        python test_helper.py --load i
     
     b. Run tb_parknet_top in Vivado
     
     c. Save results:
        python test_helper.py --save i

  3. Compare all results:
     python test_helper.py --compare 10

  4. Check status:
     python test_helper.py --status 10
""")
