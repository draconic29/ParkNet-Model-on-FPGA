`timescale 1ns/1ps

//=============================================================================
// Module: fc2_top
// Description: Fully Connected Layer 2 (Output Layer) cho ParkNet
//              Input:  128 features (từ FC1)
//              Output: 2 class scores + predicted class
//
// Đặc điểm:
// - Không có ReLU (layer cuối cùng)
// - Output là raw scores (signed) để so sánh
// - Argmax để xác định class dự đoán
//=============================================================================

module fc2_top #(
    parameter INPUT_SIZE  = 128,    // Số features đầu vào
    parameter OUTPUT_SIZE = 2,      // Số classes
    parameter DATA_W      = 4,      // Độ rộng input data
    parameter WEIGHT_W    = 4,      // Độ rộng weight
    parameter ACC_W       = 16      // Độ rộng accumulator (đủ cho 128 phép cộng)
)(
    input  wire clk,
    input  wire rst,
    
    // Input interface (từ FC1)
    input  wire [INPUT_SIZE*DATA_W-1:0] features_in,   // 512-bit
    input  wire                         valid_in,
    
    // Output interface
    output reg  signed [ACC_W-1:0] score_class0,       // Raw score cho class 0
    output reg  signed [ACC_W-1:0] score_class1,       // Raw score cho class 1
    output reg                     predicted_class,    // 0 hoặc 1
    output reg                     valid_out
);

    // =========================================================================
    // ROM WEIGHTS
    // =========================================================================
    wire signed [OUTPUT_SIZE*INPUT_SIZE*WEIGHT_W-1:0] weights_flat;
    
    fc2_rom #(
        .INPUT_SIZE(INPUT_SIZE),
        .OUTPUT_SIZE(OUTPUT_SIZE),
        .WEIGHT_W(WEIGHT_W)
    ) u_rom (
        .weights_flat(weights_flat)
    );
    
    // =========================================================================
    // STATE MACHINE
    // =========================================================================
    localparam IDLE    = 2'b00;
    localparam COMPUTE = 2'b01;
    localparam OUTPUT  = 2'b10;
    
    reg [1:0] state;
    reg [1:0] class_idx;
    
    // =========================================================================
    // COMPUTATION REGISTERS
    // =========================================================================
    reg [INPUT_SIZE*DATA_W-1:0] features_reg;
    reg signed [ACC_W-1:0] scores [0:OUTPUT_SIZE-1];
    
    // =========================================================================
    // MAC COMPUTATION
    // =========================================================================
    wire signed [INPUT_SIZE*WEIGHT_W-1:0] current_weights;
    assign current_weights = weights_flat[(class_idx+1)*INPUT_SIZE*WEIGHT_W-1 -: INPUT_SIZE*WEIGHT_W];
    
    integer j;
    reg signed [ACC_W-1:0] mac_result;
    reg signed [DATA_W:0] feat_s;
    reg signed [WEIGHT_W-1:0] wgt_s;
    reg signed [DATA_W+WEIGHT_W:0] prod;
    
    always @(*) begin
        mac_result = 0;
        for (j = 0; j < INPUT_SIZE; j = j + 1) begin
            feat_s = {1'b0, features_reg[(j+1)*DATA_W-1 -: DATA_W]};
            wgt_s  = current_weights[(j+1)*WEIGHT_W-1 -: WEIGHT_W];
            prod   = feat_s * wgt_s;
            mac_result = mac_result + prod;
        end
    end
    
    // =========================================================================
    // MAIN STATE MACHINE
    // =========================================================================
    always @(posedge clk) begin
        if (rst) begin
            state           <= IDLE;
            class_idx       <= 0;
            features_reg    <= 0;
            scores[0]       <= 0;
            scores[1]       <= 0;
            score_class0    <= 0;
            score_class1    <= 0;
            predicted_class <= 0;
            valid_out       <= 0;
            
        end else begin
            case (state)
                // -----------------------------------------------------
                // IDLE: Chờ input
                // -----------------------------------------------------
                IDLE: begin
                    valid_out <= 0;
                    class_idx <= 0;
                    
                    if (valid_in) begin
                        features_reg <= features_in;
                        state        <= COMPUTE;
                    end
                end
                
                // -----------------------------------------------------
                // COMPUTE: Tính score cho từng class
                // -----------------------------------------------------
                COMPUTE: begin
                    scores[class_idx] <= mac_result;
                    
                    if (class_idx == OUTPUT_SIZE - 1) begin
                        state <= OUTPUT;
                    end else begin
                        class_idx <= class_idx + 1;
                    end
                end
                
                // -----------------------------------------------------
                // OUTPUT: Xuất kết quả và argmax
                // -----------------------------------------------------
                OUTPUT: begin
                    score_class0 <= scores[0];
                    score_class1 <= mac_result;  // scores[1] chưa update, dùng mac_result
                    
                    // Argmax: so sánh 2 scores
                    if (mac_result > scores[0]) begin
                        predicted_class <= 1'b1;  // Class 1
                    end else begin
                        predicted_class <= 1'b0;  // Class 0
                    end
                    
                    valid_out <= 1;
                    state     <= IDLE;
                end
                
                default: state <= IDLE;
            endcase
        end
    end

endmodule
