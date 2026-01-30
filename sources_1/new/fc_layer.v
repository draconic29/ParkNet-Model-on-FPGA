`timescale 1ns/1ps

//=============================================================================
// Module: fc_layer
// Description: Fully Connected Layer với lượng tử hóa 4-bit
//              Thực hiện phép tính: Y = ReLU(W * X)
//
// Thiết kế tối ưu cho FPGA:
// - Sử dụng DSP blocks cho phép nhân
// - Pipeline để đạt throughput cao
// - Hỗ trợ nhiều neurons song song
//=============================================================================

module fc_layer #(
    parameter INPUT_SIZE   = 2304,  // Số features đầu vào
    parameter OUTPUT_SIZE  = 128,   // Số neurons đầu ra
    parameter DATA_W       = 4,     // Độ rộng data (4-bit)
    parameter WEIGHT_W     = 4,     // Độ rộng weight (4-bit signed)
    parameter ACC_W        = 24,    // Độ rộng accumulator
    parameter USE_RELU     = 1      // 1: Có ReLU, 0: Không có (layer cuối)
)(
    input  wire clk,
    input  wire rst,
    
    // Input interface
    input  wire [INPUT_SIZE*DATA_W-1:0]  features_in,
    input  wire                          valid_in,
    
    // Weights interface (từ ROM)
    input  wire signed [OUTPUT_SIZE*INPUT_SIZE*WEIGHT_W-1:0] weights_flat,
    
    // Thresholds cho quantized ReLU (nếu USE_RELU=1)
    input  wire signed [OUTPUT_SIZE*15*ACC_W-1:0] thresh_flat,
    
    // Output interface
    output reg  [OUTPUT_SIZE*DATA_W-1:0] features_out,
    output reg                           valid_out
);

    // =========================================================================
    // LOCAL PARAMETERS
    // =========================================================================
    localparam WEIGHT_CHUNK = INPUT_SIZE * WEIGHT_W;
    localparam THRESH_CHUNK = 15 * ACC_W;
    
    // =========================================================================
    // PIPELINE REGISTERS
    // =========================================================================
    
    // Stage 1: Latch input
    reg [INPUT_SIZE*DATA_W-1:0] features_reg;
    reg valid_s1;
    
    // Stage 2: Compute (MAC) - kết quả tích lũy cho mỗi neuron
    reg signed [ACC_W-1:0] acc_results [0:OUTPUT_SIZE-1];
    reg valid_s2;
    
    // Stage 3: ReLU/Quantize
    reg [DATA_W-1:0] quant_results [0:OUTPUT_SIZE-1];
    reg valid_s3;
    
    // =========================================================================
    // UNPACK INPUTS
    // =========================================================================
    wire [DATA_W-1:0] features [0:INPUT_SIZE-1];
    
    genvar f;
    generate
        for (f = 0; f < INPUT_SIZE; f = f + 1) begin : UNPACK_FEATURES
            assign features[f] = features_in[(f+1)*DATA_W-1 -: DATA_W];
        end
    endgenerate
    
    // =========================================================================
    // STAGE 1: LATCH INPUT
    // =========================================================================
    always @(posedge clk) begin
        if (rst) begin
            features_reg <= 0;
            valid_s1     <= 0;
        end else begin
            features_reg <= features_in;
            valid_s1     <= valid_in;
        end
    end
    
    // =========================================================================
    // STAGE 2: MULTIPLY-ACCUMULATE (MAC)
    // Mỗi neuron tính: sum = Σ(weight[i] * feature[i])
    // =========================================================================
    integer i, j;
    reg signed [ACC_W-1:0] sum_temp;
    reg signed [DATA_W:0] feat_signed;
    reg signed [WEIGHT_W-1:0] weight_signed;
    reg signed [DATA_W+WEIGHT_W:0] product;
    
    always @(posedge clk) begin
        if (rst) begin
            valid_s2 <= 0;
            for (i = 0; i < OUTPUT_SIZE; i = i + 1) begin
                acc_results[i] <= 0;
            end
        end else begin
            valid_s2 <= valid_s1;
            
            if (valid_s1) begin
                // Tính song song cho tất cả neurons
                for (i = 0; i < OUTPUT_SIZE; i = i + 1) begin
                    sum_temp = 0;
                    
                    // MAC cho mỗi neuron
                    for (j = 0; j < INPUT_SIZE; j = j + 1) begin
                        // Lấy feature (unsigned -> signed với bit 0 ở đầu)
                        feat_signed = {1'b0, features_reg[(j+1)*DATA_W-1 -: DATA_W]};
                        
                        // Lấy weight (đã signed)
                        weight_signed = weights_flat[(i*INPUT_SIZE + j + 1)*WEIGHT_W - 1 -: WEIGHT_W];
                        
                        // Nhân và tích lũy
                        product = feat_signed * weight_signed;
                        sum_temp = sum_temp + product;
                    end
                    
                    acc_results[i] <= sum_temp;
                end
            end
        end
    end
    
    // =========================================================================
    // STAGE 3: RELU / QUANTIZATION
    // =========================================================================
    
    // Unpack thresholds
    wire signed [ACC_W-1:0] thresholds [0:OUTPUT_SIZE-1][0:14];
    
    genvar n, t;
    generate
        for (n = 0; n < OUTPUT_SIZE; n = n + 1) begin : UNPACK_THRESH_N
            for (t = 0; t < 15; t = t + 1) begin : UNPACK_THRESH_T
                assign thresholds[n][t] = thresh_flat[(n*15 + t + 1)*ACC_W - 1 -: ACC_W];
            end
        end
    endgenerate
    
    // Quantization logic
    always @(posedge clk) begin
        if (rst) begin
            valid_s3 <= 0;
            for (i = 0; i < OUTPUT_SIZE; i = i + 1) begin
                quant_results[i] <= 0;
            end
        end else begin
            valid_s3 <= valid_s2;
            
            if (valid_s2) begin
                for (i = 0; i < OUTPUT_SIZE; i = i + 1) begin
                    if (USE_RELU) begin
                        // Quantized ReLU với 15 thresholds -> output 0-15
                        if (acc_results[i] < thresholds[i][0])       quant_results[i] <= 4'd0;
                        else if (acc_results[i] < thresholds[i][1])  quant_results[i] <= 4'd1;
                        else if (acc_results[i] < thresholds[i][2])  quant_results[i] <= 4'd2;
                        else if (acc_results[i] < thresholds[i][3])  quant_results[i] <= 4'd3;
                        else if (acc_results[i] < thresholds[i][4])  quant_results[i] <= 4'd4;
                        else if (acc_results[i] < thresholds[i][5])  quant_results[i] <= 4'd5;
                        else if (acc_results[i] < thresholds[i][6])  quant_results[i] <= 4'd6;
                        else if (acc_results[i] < thresholds[i][7])  quant_results[i] <= 4'd7;
                        else if (acc_results[i] < thresholds[i][8])  quant_results[i] <= 4'd8;
                        else if (acc_results[i] < thresholds[i][9])  quant_results[i] <= 4'd9;
                        else if (acc_results[i] < thresholds[i][10]) quant_results[i] <= 4'd10;
                        else if (acc_results[i] < thresholds[i][11]) quant_results[i] <= 4'd11;
                        else if (acc_results[i] < thresholds[i][12]) quant_results[i] <= 4'd12;
                        else if (acc_results[i] < thresholds[i][13]) quant_results[i] <= 4'd13;
                        else if (acc_results[i] < thresholds[i][14]) quant_results[i] <= 4'd14;
                        else                                         quant_results[i] <= 4'd15;
                    end else begin
                        // Không có ReLU (layer cuối) - chỉ lấy 4-bit thấp của accumulator
                        // Hoặc có thể giữ nguyên giá trị signed để so sánh
                        quant_results[i] <= acc_results[i][DATA_W-1:0];
                    end
                end
            end
        end
    end
    
    // =========================================================================
    // OUTPUT PACKING
    // =========================================================================
    always @(posedge clk) begin
        if (rst) begin
            features_out <= 0;
            valid_out    <= 0;
        end else begin
            valid_out <= valid_s3;
            
            if (valid_s3) begin
                for (i = 0; i < OUTPUT_SIZE; i = i + 1) begin
                    features_out[(i+1)*DATA_W-1 -: DATA_W] <= quant_results[i];
                end
            end
        end
    end

endmodule
