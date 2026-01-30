`timescale 1ns/1ps

module parallel_conv_3x3 #(
    parameter DATA_W  = 8,
    parameter WEIGHT_W = 4,
    parameter IS_INPUT_FEATURE = 1, 
    
    localparam PRODUCT_W = DATA_W + WEIGHT_W + 1,
    parameter TOTAL_W = PRODUCT_W + 4 
)
(
    input  wire clk,
    input  wire rst,
    input  wire [DATA_W*9-1:0]        window_in_flat,
    input  wire                       window_valid_in,
    input  wire signed [WEIGHT_W*9-1:0] kernel_in_flat,
    output wire signed [TOTAL_W-1:0]  conv_out,
    output wire                       conv_valid_out
);

    // --- Unpack Inputs ---
    wire [DATA_W-1:0] window_in [0:8];
    wire signed [WEIGHT_W-1:0] kernel_in [0:8];
    
    genvar i;
    generate
        for (i = 0; i < 9; i = i + 1) begin : unpack_loop
            assign window_in[i] = window_in_flat[(i+1)*DATA_W-1 -: DATA_W];
            assign kernel_in[i] = kernel_in_flat[(i+1)*WEIGHT_W-1 -: WEIGHT_W];
        end
    endgenerate

    // --- Stage 1: 9 MACs ---
    wire signed [PRODUCT_W-1:0] products [0:8];
    reg  signed [PRODUCT_W-1:0] products_reg [0:8]; 
    reg                         valid_s1;

    generate
        for (i = 0; i < 9; i = i + 1) begin : mac_loop
            mac_unit #(
                .DATA_W(DATA_W),
                .WEIGHT_W(WEIGHT_W),
                .IS_INPUT_FEATURE(IS_INPUT_FEATURE)
            ) u_mac (
                .data_in(window_in[i]),
                .weight_in(kernel_in[i]),
                .product_out(products[i])
            );
        end
    endgenerate

    integer k; // Biến integer cho always block
    always @(posedge clk) begin
        if (rst) valid_s1 <= 0;
        else begin
            valid_s1 <= window_valid_in;
            for (k=0; k<9; k=k+1) products_reg[k] <= products[k];
        end
    end

    // --- Stage 2: Adder Tree (9 -> 5) ---
    reg signed [TOTAL_W-1:0] sum_s2 [0:4];
    reg valid_s2;
    always @(posedge clk) begin
        if (rst) valid_s2 <= 0;
        else begin
            valid_s2 <= valid_s1;
            sum_s2[0] <= products_reg[0] + products_reg[1];
            sum_s2[1] <= products_reg[2] + products_reg[3];
            sum_s2[2] <= products_reg[4] + products_reg[5];
            sum_s2[3] <= products_reg[6] + products_reg[7];
            sum_s2[4] <= products_reg[8];
        end
    end

    // --- Stage 3: Adder Tree (5 -> 3) ---
    reg signed [TOTAL_W-1:0] sum_s3 [0:2];
    reg valid_s3;
    always @(posedge clk) begin
        if (rst) valid_s3 <= 0;
        else begin
            valid_s3 <= valid_s2;
            sum_s3[0] <= sum_s2[0] + sum_s2[1];
            sum_s3[1] <= sum_s2[2] + sum_s2[3];
            sum_s3[2] <= sum_s2[4];
        end
    end

    // --- Stage 4: Adder Tree (3 -> 2) ---
    reg signed [TOTAL_W-1:0] sum_s4 [0:1];
    reg valid_s4;
    always @(posedge clk) begin
        if (rst) valid_s4 <= 0;
        else begin
            valid_s4 <= valid_s3;
            sum_s4[0] <= sum_s3[0] + sum_s3[1];
            sum_s4[1] <= sum_s3[2];
        end
    end

    // --- Stage 5: Final Sum (2 -> 1) ---
    reg signed [TOTAL_W-1:0] final_sum;
    reg valid_s5;
    always @(posedge clk) begin
        if (rst) valid_s5 <= 0;
        else begin
            valid_s5 <= valid_s4;
            final_sum <= sum_s4[0] + sum_s4[1];
        end
    end

    assign conv_out = final_sum;
    assign conv_valid_out = valid_s5;
endmodule