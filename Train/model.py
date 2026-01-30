# model.py
# Tương thích: Brevitas 0.9.1
import torch
import torch.nn as nn
import brevitas.nn as qnn
from brevitas.quant import Int8ActPerTensorFloat, Int8WeightPerTensorFloat, Uint8ActPerTensorFloat

# --- CẤU HÌNH LƯỢNG TỬ HÓA ---
# W4A4 (Weights 4-bit, Activations 4-bit) là cấu hình tối ưu cho FPGA Zynq-7000
BIT_WIDTH = 4 

class InputQuant(Uint8ActPerTensorFloat):
    """
    Lượng tử hóa đầu vào 8-bit.
    Quan trọng: scaling_impl_type='CONST' giúp FINN dễ dàng nhận diện và tối ưu.
    """
    scaling_impl_type = 'CONST'
    scaling_const = 1.0 / 255.0
    bit_width = 8
    min_val = 0.0
    max_val = 1.0
    signed = False
    collect_stats = False # Tắt thu thập thống kê vì đã dùng CONST

class CommonWeightQuant(Int8WeightPerTensorFloat):
    """Trọng số 4-bit có dấu. Dùng cho Conv và Linear."""
    scaling_min_val = 2e-16
    bit_width = BIT_WIDTH
    signed = True

class CommonActQuant(Int8ActPerTensorFloat):
    """Đầu ra sau ReLU 4-bit không dấu."""
    scaling_min_val = 2e-16
    bit_width = BIT_WIDTH
    signed = False
    min_val = 0.0
    max_val = 6.0 # Giúp ổn định giá trị scale ban đầu

# --- KIẾN TRÚC PARKNET ---
class ParkNet(nn.Module):
    def __init__(self, num_classes=2):
        super(ParkNet, self).__init__()
        
        # Lớp đầu vào (QuantIdentity)
        self.quant_inp = qnn.QuantIdentity(act_quant=InputQuant, return_quant_tensor=True)

        # Block 1: Conv -> ReLU -> Pool (with padding=1 for SAME padding)
        self.conv1 = qnn.QuantConv2d(3, 32, 3, padding=1, bias=False, weight_quant=CommonWeightQuant)
        self.relu1 = qnn.QuantReLU(act_quant=CommonActQuant, return_quant_tensor=True)
        self.pool1 = nn.MaxPool2d(2, 2)

        # Block 2
        self.conv2 = qnn.QuantConv2d(32, 64, 3, padding=1, bias=False, weight_quant=CommonWeightQuant)
        self.relu2 = qnn.QuantReLU(act_quant=CommonActQuant, return_quant_tensor=True)
        self.pool2 = nn.MaxPool2d(2, 2)

        # Block 3
        self.conv3 = qnn.QuantConv2d(64, 64, 3, padding=1, bias=False, weight_quant=CommonWeightQuant)
        self.relu3 = qnn.QuantReLU(act_quant=CommonActQuant, return_quant_tensor=True)
        self.pool3 = nn.MaxPool2d(2, 2)

        # Classifier
        # Input size với padding=1: 64x64 -> 64x64 -> pool -> 32x32 -> 32x32 -> pool -> 16x16 -> 16x16 -> pool -> 8x8
        # FC1 input: 8*8*64 = 4096
        self.fc1 = qnn.QuantLinear(64 * 8 * 8, 128, bias=False, weight_quant=CommonWeightQuant)
        self.relu4 = qnn.QuantReLU(act_quant=CommonActQuant, return_quant_tensor=True)
        self.fc2 = qnn.QuantLinear(128, num_classes, bias=False, weight_quant=CommonWeightQuant)

    def forward(self, x):
        # Đảm bảo input luôn đi qua lớp lượng tử hóa đầu tiên
        x = self.quant_inp(x)
        
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        
        # Flatten tensor 4D (N, C, H, W) thành 2D (N, C*H*W)
        x = x.reshape(x.shape[0], -1)
        
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return x