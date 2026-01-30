`timescale 1ns/1ps

//=============================================================================
// Module: fc1_top
// Description: Fully Connected Layer 1 cho ParkNet
//              Input:  4096 features (8x8x64 từ CNN Layer 3 với padding=1)
//              Output: 128 features
//              Activation: Quantized ReLU (4-bit output)
//
// Thiết kế theo kiểu serial để tiết kiệm tài nguyên FPGA:
// - Xử lý từng neuron một
// - Sử dụng ROM với addressing để tiết kiệm bandwidth
//=============================================================================

module fc1_top #(
    parameter INPUT_SIZE  = 4096,   // 8*8*64 features (with padding=1)
    parameter OUTPUT_SIZE = 128,    // Số neurons
    parameter DATA_W      = 4,      // Độ rộng data
    parameter WEIGHT_W    = 4,      // Độ rộng weight
    parameter ACC_W       = 20      // Độ rộng accumulator
)(
    input  wire clk,
    input  wire rst,
    
    // Input interface (từ FC Buffer)
    input  wire [INPUT_SIZE*DATA_W-1:0] features_in,   // 16384-bit (4096 x 4-bit)
    input  wire                         valid_in,
    
    // Output interface
    output reg  [OUTPUT_SIZE*DATA_W-1:0] features_out, // 512-bit (128 x 4-bit)
    output reg                           valid_out
);

    // =========================================================================
    // ROM INTERFACE
    // =========================================================================
    reg [$clog2(OUTPUT_SIZE)-1:0] rom_addr;
    wire [INPUT_SIZE*WEIGHT_W-1:0] rom_weights;
    wire [15*ACC_W-1:0] rom_thresh;
    
    fc1_rom #(
        .INPUT_SIZE(INPUT_SIZE),
        .OUTPUT_SIZE(OUTPUT_SIZE),
        .WEIGHT_W(WEIGHT_W),
        .ACC_W(ACC_W)
    ) u_rom (
        .neuron_idx(rom_addr),
        .weights_out(rom_weights),
        .thresholds_out(rom_thresh)
    );
    
    // =========================================================================
    // STATE MACHINE
    // =========================================================================
    localparam IDLE    = 2'b00;
    localparam WAIT    = 2'b01;  // Chờ ROM output
    localparam COMPUTE = 2'b10;
    localparam OUTPUT_ST = 2'b11;
    
    reg [1:0] state;
    reg [$clog2(OUTPUT_SIZE):0] neuron_idx;
    
    // =========================================================================
    // COMPUTATION REGISTERS
    // =========================================================================
    reg [INPUT_SIZE*DATA_W-1:0] features_reg;
    reg signed [ACC_W-1:0] acc_reg;
    reg [DATA_W-1:0] output_buffer [0:OUTPUT_SIZE-1];
    
    // =========================================================================
    // UNPACK THRESHOLDS từ ROM
    // =========================================================================
    wire signed [ACC_W-1:0] thresh [0:14];
    genvar t;
    generate
        for (t = 0; t < 15; t = t + 1) begin : UNPACK_TH
            assign thresh[t] = rom_thresh[(t+1)*ACC_W-1 -: ACC_W];
        end
    endgenerate
    
    // =========================================================================
    // MAC COMPUTATION (Combinational)
    // =========================================================================
    integer j;
    reg signed [ACC_W-1:0] mac_result;
    reg signed [DATA_W:0] feat_s;
    reg signed [WEIGHT_W-1:0] wgt_s;
    reg signed [DATA_W+WEIGHT_W:0] prod;
    
    always @(*) begin
        mac_result = 0;
        for (j = 0; j < INPUT_SIZE; j = j + 1) begin
            feat_s = {1'b0, features_reg[(j+1)*DATA_W-1 -: DATA_W]};
            wgt_s  = rom_weights[(j+1)*WEIGHT_W-1 -: WEIGHT_W];
            prod   = feat_s * wgt_s;
            mac_result = mac_result + prod;
        end
    end
    
    // =========================================================================
    // QUANTIZATION (Combinational)
    // =========================================================================
    reg [DATA_W-1:0] quant_result;
    
    always @(*) begin
        if (acc_reg < thresh[0])       quant_result = 4'd0;
        else if (acc_reg < thresh[1])  quant_result = 4'd1;
        else if (acc_reg < thresh[2])  quant_result = 4'd2;
        else if (acc_reg < thresh[3])  quant_result = 4'd3;
        else if (acc_reg < thresh[4])  quant_result = 4'd4;
        else if (acc_reg < thresh[5])  quant_result = 4'd5;
        else if (acc_reg < thresh[6])  quant_result = 4'd6;
        else if (acc_reg < thresh[7])  quant_result = 4'd7;
        else if (acc_reg < thresh[8])  quant_result = 4'd8;
        else if (acc_reg < thresh[9])  quant_result = 4'd9;
        else if (acc_reg < thresh[10]) quant_result = 4'd10;
        else if (acc_reg < thresh[11]) quant_result = 4'd11;
        else if (acc_reg < thresh[12]) quant_result = 4'd12;
        else if (acc_reg < thresh[13]) quant_result = 4'd13;
        else if (acc_reg < thresh[14]) quant_result = 4'd14;
        else                           quant_result = 4'd15;
    end
    
    // =========================================================================
    // MAIN STATE MACHINE
    // =========================================================================
    integer i;
    
    always @(posedge clk) begin
        if (rst) begin
            state        <= IDLE;
            neuron_idx   <= 0;
            rom_addr     <= 0;
            features_reg <= 0;
            acc_reg      <= 0;
            valid_out    <= 0;
            features_out <= 0;
            
            for (i = 0; i < OUTPUT_SIZE; i = i + 1) begin
                output_buffer[i] <= 0;
            end
            
        end else begin
            case (state)
                // -----------------------------------------------------
                // IDLE: Chờ input valid
                // -----------------------------------------------------
                IDLE: begin
                    valid_out  <= 0;
                    neuron_idx <= 0;
                    rom_addr   <= 0;  // Request neuron 0 weights
                    
                    if (valid_in) begin
                        features_reg <= features_in;
                        state        <= WAIT;
                    end
                end
                
                // -----------------------------------------------------
                // WAIT: Chờ ROM trả về data (1 cycle latency)
                // -----------------------------------------------------
                WAIT: begin
                    state <= COMPUTE;
                end
                
                // -----------------------------------------------------
                // COMPUTE: Tính MAC và quantize
                // -----------------------------------------------------
                COMPUTE: begin
                    // Tính MAC cho neuron hiện tại (dùng data từ ROM)
                    acc_reg <= mac_result;
                    
                    // Lưu kết quả quantized của neuron trước đó
                    if (neuron_idx > 0) begin
                        output_buffer[neuron_idx-1] <= quant_result;
                    end
                    
                    // Request weights cho neuron tiếp theo
                    rom_addr <= neuron_idx + 1;
                    
                    // Chuyển sang neuron tiếp theo
                    if (neuron_idx == OUTPUT_SIZE - 1) begin
                        state <= OUTPUT_ST;
                    end else begin
                        neuron_idx <= neuron_idx + 1;
                        state      <= WAIT;  // Chờ ROM
                    end
                end
                
                // -----------------------------------------------------
                // OUTPUT: Xuất kết quả
                // -----------------------------------------------------
                OUTPUT_ST: begin
                    // Lưu neuron cuối cùng
                    output_buffer[OUTPUT_SIZE-1] <= quant_result;
                    
                    // Pack output buffer
                    for (i = 0; i < OUTPUT_SIZE-1; i = i + 1) begin
                        features_out[(i+1)*DATA_W-1 -: DATA_W] <= output_buffer[i];
                    end
                    // Đặt neuron cuối trực tiếp
                    features_out[OUTPUT_SIZE*DATA_W-1 -: DATA_W] <= quant_result;
                    
                    valid_out <= 1;
                    state     <= IDLE;
                end
                
                default: state <= IDLE;
            endcase
        end
    end

endmodule
