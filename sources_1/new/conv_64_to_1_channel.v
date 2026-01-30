`timescale 1ns/1ps

module conv_64_to_1_channel #(
    parameter N_INPUTS   = 64, // 64 kênh vào
    parameter PIXEL_W    = 4,
    parameter WEIGHT_W   = 4,
    parameter IS_INPUT_FEATURE = 1,
    parameter FINAL_SUM_W = 22
)
(
    input  wire clk,
    input  wire rst,
    // [FIX] Sửa tên cổng cho thống nhất với Layer Top
    input  wire [N_INPUTS*9*PIXEL_W-1:0]   windows_flat,  
    input  wire signed [N_INPUTS*9*WEIGHT_W-1:0] kernels_flat,
    input  wire                            valid_in,

    output reg signed [FINAL_SUM_W-1:0]    conv_out,
    output reg                             conv_valid_out
);

    // Chia đôi dữ liệu: 64 -> 32 Low + 32 High
    localparam HALF_N = 32;
    
    // Cắt dây Window
    wire [HALF_N*9*PIXEL_W-1:0] win_low  = windows_flat[HALF_N*9*PIXEL_W-1 : 0];
    wire [HALF_N*9*PIXEL_W-1:0] win_high = windows_flat[N_INPUTS*9*PIXEL_W-1 : HALF_N*9*PIXEL_W];

    // Cắt dây Kernel
    wire signed [HALF_N*9*WEIGHT_W-1:0] kern_low  = kernels_flat[HALF_N*9*WEIGHT_W-1 : 0];
    wire signed [HALF_N*9*WEIGHT_W-1:0] kern_high = kernels_flat[N_INPUTS*9*WEIGHT_W-1 : HALF_N*9*WEIGHT_W];

    wire signed [FINAL_SUM_W-1:0] sum_low, sum_high;
    wire valid_low, valid_high;

    // Instantiate 2 bộ Conv 32
    conv_32_to_1_channel #(
        .N_INPUTS(32), .PIXEL_W(PIXEL_W), .WEIGHT_W(WEIGHT_W), 
        .IS_INPUT_FEATURE(IS_INPUT_FEATURE), .FINAL_SUM_W(FINAL_SUM_W)
    ) u_conv_low (
        .clk(clk), .rst(rst),
        .windows_flat(win_low), .kernels_flat(kern_low), .valid_in(valid_in),
        .conv_out(sum_low), .conv_valid_out(valid_low)
    );

    conv_32_to_1_channel #(
        .N_INPUTS(32), .PIXEL_W(PIXEL_W), .WEIGHT_W(WEIGHT_W), 
        .IS_INPUT_FEATURE(IS_INPUT_FEATURE), .FINAL_SUM_W(FINAL_SUM_W)
    ) u_conv_high (
        .clk(clk), .rst(rst),
        .windows_flat(win_high), .kernels_flat(kern_high), .valid_in(valid_in),
        .conv_out(sum_high), .conv_valid_out(valid_high)
    );

    // Cộng gộp kết quả (Pipeline 1 nhịp)
    always @(posedge clk) begin
        if (rst) begin
            conv_out <= 0;
            conv_valid_out <= 0;
        end else begin
            conv_valid_out <= valid_low; 
            if (valid_low)
                conv_out <= sum_low + sum_high; // Cộng kết quả của 2 nhóm 32 kênh
            else
                conv_out <= 0;
        end
    end

endmodule