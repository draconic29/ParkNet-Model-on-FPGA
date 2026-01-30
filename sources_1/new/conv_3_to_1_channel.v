`timescale 1ns/1ps

module conv_3_to_1_channel #(
    parameter PIXEL_W  = 8,   
    parameter WEIGHT_W = 4,   
    parameter SUM_W_PER_CHANNEL = 17,
    parameter FINAL_SUM_W       = 19
)
(
    input  wire clk,
    input  wire rst,
    input  wire [PIXEL_W*9-1:0]        win_R_flat,
    input  wire [PIXEL_W*9-1:0]        win_G_flat,
    input  wire [PIXEL_W*9-1:0]        win_B_flat,
    input  wire                        valid_in,
    input  wire signed [WEIGHT_W*9-1:0] kern_R_flat,
    input  wire signed [WEIGHT_W*9-1:0] kern_G_flat,
    input  wire signed [WEIGHT_W*9-1:0] kern_B_flat,
    output wire signed [FINAL_SUM_W-1:0] conv_out,
    output wire                          conv_valid_out
);

    wire signed [SUM_W_PER_CHANNEL-1:0] sum_R, sum_G, sum_B;
    wire valid_R; // Các kênh đồng bộ nên chỉ cần 1 valid

    // Kênh Red
    parallel_conv_3x3 #(
        .DATA_W(PIXEL_W), .WEIGHT_W(WEIGHT_W), .IS_INPUT_FEATURE(1), .TOTAL_W(SUM_W_PER_CHANNEL)
    ) u_conv_R (
        .clk(clk), .rst(rst),
        .window_in_flat(win_R_flat), .window_valid_in(valid_in),
        .kernel_in_flat(kern_R_flat), .conv_out(sum_R), .conv_valid_out(valid_R)
    );
    
    // Kênh Green
    parallel_conv_3x3 #(
        .DATA_W(PIXEL_W), .WEIGHT_W(WEIGHT_W), .IS_INPUT_FEATURE(1), .TOTAL_W(SUM_W_PER_CHANNEL)
    ) u_conv_G (
        .clk(clk), .rst(rst),
        .window_in_flat(win_G_flat), .window_valid_in(valid_in),
        .kernel_in_flat(kern_G_flat), .conv_out(sum_G), .conv_valid_out()
    );

    // Kênh Blue
    parallel_conv_3x3 #(
        .DATA_W(PIXEL_W), .WEIGHT_W(WEIGHT_W), .IS_INPUT_FEATURE(1), .TOTAL_W(SUM_W_PER_CHANNEL)
    ) u_conv_B (
        .clk(clk), .rst(rst),
        .window_in_flat(win_B_flat), .window_valid_in(valid_in),
        .kernel_in_flat(kern_B_flat), .conv_out(sum_B), .conv_valid_out()
    );

    // Adder Stage: Cộng 3 kênh
    reg signed [FINAL_SUM_W-1:0] final_sum_reg;
    reg valid_out_reg;

    always @(posedge clk) begin
        if (rst) begin
            final_sum_reg <= 0;
            valid_out_reg <= 0;
        end else begin
            if (valid_R) begin
                final_sum_reg <= sum_R + sum_G + sum_B;
                valid_out_reg <= 1'b1;
            end else begin
                valid_out_reg <= 1'b0;
            end
        end
    end

    assign conv_out = final_sum_reg;
    assign conv_valid_out = valid_out_reg;
endmodule