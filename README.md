# ParkNet FPGA Implementation

CNN-based parking space detection on FPGA using W4A4 quantization.

## Project Structure

```
Code_Verilog/
├── Train/                          # Python scripts
│   ├── model.py                    # ParkNet model definition (Brevitas)
│   ├── train.py                    # Train model
│   ├── update_all_layer_roms.py    # Export weights & thresholds
│   ├── batch_test.py               # Generate test cases
│   ├── test_helper.py              # Vivado testing workflow
│   ├── compare_single_test.py      # Compare results
│   └── calibrate_thresholds.py     # Calibrate thresholds (optional)
│
├── sources_1/new/             # Verilog source files
│   ├── parknet_top.v          # Top module
│   ├── cnn_layer1_top.v       # CNN Layer 1
│   ├── cnn_layer2_top.v       # CNN Layer 2
│   ├── cnn_layer3_top.v       # CNN Layer 3
│   ├── classifier_top.v       # FC1 + FC2
│   └── weights/               # Weight files (.mem)
│
└── sim_1/new/                 # Testbenches
    ├── tb_parknet_top.v       # Full pipeline test
    └── test_data/             # Test cases
```

---

## Quick Start

### Step 1: Train Model (if needed)

```bash
cd Train
python train.py
```

Output: `best_parknet.pth`

### Step 2: Export Weights & Thresholds

```bash
python update_all_layer_roms.py
```

This updates:
- `layer1_rom.v`, `layer2_rom.v`, `layer3_rom.v` (Conv weights + thresholds)
- `fc1_weights.mem`, `fc1_thresholds.mem` (FC1)
- `fc2_rom.v` (FC2 weights)

### Step 3: Generate Test Cases

```bash
python test_helper.py --setup 10
```

Creates 10 test cases with golden references.

### Step 4: Run Vivado Simulation

For each test case:

```bash
# Load test case into simulation directory
python test_helper.py --load 0

# Run tb_parknet_top in Vivado (manually)

# Save results
python test_helper.py --save 0
```

Repeat for cases 1-9.

### Step 5: Compare Results

```bash
# Compare all cases
python test_helper.py --compare 10

# Or compare single case with details
python compare_single_test.py --case 0
```

---

## Commands Reference

| Command | Description |
|---------|-------------|
| `python update_all_layer_roms.py` | Export weights & thresholds from .pth |
| `python test_helper.py --setup N` | Create N test cases |
| `python test_helper.py --load i` | Load test case i to Vivado sim dir |
| `python test_helper.py --save i` | Save Vivado results for case i |
| `python test_helper.py --compare N` | Compare N test cases |
| `python test_helper.py --status N` | Show status of N cases |
| `python calibrate_thresholds.py` | Calibrate thresholds (optional) |

---

## Architecture

```
Input (64x64 RGB)
    │
    ▼
┌─────────────────┐
│   CNN Layer 1   │  Conv3x3(3→32) + ReLU + MaxPool2x2
│   Output: 32x32 │
└────────┬────────┘
         ▼
┌─────────────────┐
│   CNN Layer 2   │  Conv3x3(32→64) + ReLU + MaxPool2x2
│   Output: 16x16 │
└────────┬────────┘
         ▼
┌─────────────────┐
│   CNN Layer 3   │  Conv3x3(64→64) + ReLU + MaxPool2x2
│   Output: 8x8   │
└────────┬────────┘
         ▼
┌─────────────────┐
│   FC1 Layer     │  Linear(4096→128) + ReLU
└────────┬────────┘
         ▼
┌─────────────────┐
│   FC2 Layer     │  Linear(128→2)
└────────┬────────┘
         ▼
    Output: Class 0 (Empty) / Class 1 (Occupied)
```

---

## Quantization

- **Weights**: 4-bit signed (-8 to 7)
- **Activations**: 4-bit unsigned (0 to 15)
- **Input**: 8-bit unsigned (0 to 255)

---

## Expected Results

- Python Model Accuracy: ~90-95%
- Verilog Implementation: ~80-90% (due to quantization)

---

## Troubleshooting

### Verilog output all zeros
- Check if `input_image.txt` exists in simulation directory
- Verify weights are loaded correctly

### Low accuracy
- Run `calibrate_thresholds.py` and update thresholds
- Retrain model with more epochs

### Unicode errors in Python scripts
- All emojis have been replaced with ASCII text
