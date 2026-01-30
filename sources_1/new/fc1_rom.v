`timescale 1ns/1ps

//=============================================================================
// Module: fc1_rom
// Description: ROM chứa weights và thresholds cho FC1 Layer
//
// Kích thước (với padding=1):
// - Weights: 128 neurons × 4096 inputs × 4-bit = 2,097,152 bits (~256 KB)
// - Thresholds: 128 neurons × 15 thresholds × 20-bit = 38,400 bits (~4.7 KB)
//
// Cách sử dụng:
// 1. Chạy: python convert_fc1_for_verilog.py
// 2. Copy fc1_weights.mem và fc1_thresholds.mem vào thư mục simulation
//=============================================================================

module fc1_rom #(
    parameter INPUT_SIZE  = 4096,   // 8*8*64 (with padding=1)
    parameter OUTPUT_SIZE = 128,
    parameter WEIGHT_W    = 4,
    parameter ACC_W       = 20
)(
    // Input: Chọn neuron nào để đọc weights
    input  wire [$clog2(OUTPUT_SIZE)-1:0] neuron_idx,
    
    // Weights output cho 1 neuron: 4096 * 4 = 16384 bits
    output wire signed [INPUT_SIZE*WEIGHT_W-1:0] weights_out,
    
    // Thresholds output cho 1 neuron: 15 * 20 = 300 bits
    output wire signed [15*ACC_W-1:0] thresholds_out
);

    // =========================================================================
    // MEMORY ARRAYS
    // =========================================================================
    // Mỗi phần tử của mảng chứa weights/thresholds cho 1 neuron
    
    (* ram_style = "block" *)  // Hint cho Vivado dùng Block RAM
    reg [INPUT_SIZE*WEIGHT_W-1:0] weights_mem [0:OUTPUT_SIZE-1];
    
    (* ram_style = "distributed" *)  // Thresholds nhỏ hơn, dùng LUT
    reg [15*ACC_W-1:0] thresh_mem [0:OUTPUT_SIZE-1];
    
    // =========================================================================
    // LOAD TỪ FILE
    // =========================================================================
    initial begin
        // Đường dẫn tương đối từ thư mục simulation
        // Vivado: .sim/sim_1/behav/xsim/
        $readmemh("fc1_weights.mem", weights_mem);
        $readmemh("fc1_thresholds.mem", thresh_mem);
    end
    
    // =========================================================================
    // OUTPUT
    // =========================================================================
    assign weights_out    = weights_mem[neuron_idx];
    assign thresholds_out = thresh_mem[neuron_idx];

endmodule


//=============================================================================
// Module: fc1_rom_flat
// Description: Phiên bản output toàn bộ weights (cho parallel processing)
//              CHỈ DÙNG CHO SIMULATION vì quá lớn cho synthesis
//=============================================================================

module fc1_rom_flat #(
    parameter INPUT_SIZE  = 4096,   // 8*8*64 (with padding=1)
    parameter OUTPUT_SIZE = 128,
    parameter WEIGHT_W    = 4,
    parameter ACC_W       = 20
)(
    // Weights: 128 * 4096 * 4 = 2,097,152 bits
    output wire [OUTPUT_SIZE*INPUT_SIZE*WEIGHT_W-1:0] weights_flat,
    
    // Thresholds: 128 * 15 * 20 = 38,400 bits
    output wire [OUTPUT_SIZE*15*ACC_W-1:0] thresholds_flat
);

    // Memory arrays
    reg [INPUT_SIZE*WEIGHT_W-1:0] weights_mem [0:OUTPUT_SIZE-1];
    reg [15*ACC_W-1:0] thresh_mem [0:OUTPUT_SIZE-1];
    
    // Load từ file
    initial begin
        $readmemh("fc1_weights.mem", weights_mem);
        $readmemh("fc1_thresholds.mem", thresh_mem);
    end
    
    // Pack thành output vectors
    genvar i;
    generate
        for (i = 0; i < OUTPUT_SIZE; i = i + 1) begin : PACK_OUT
            assign weights_flat[(i+1)*INPUT_SIZE*WEIGHT_W-1 -: INPUT_SIZE*WEIGHT_W] = weights_mem[i];
            assign thresholds_flat[(i+1)*15*ACC_W-1 -: 15*ACC_W] = thresh_mem[i];
        end
    endgenerate

endmodule
