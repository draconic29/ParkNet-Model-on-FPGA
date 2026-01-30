`timescale 1ns/1ps

module cnn_layer1_top #(
    parameter IMG_W      = 64,
    parameter N_FILTERS  = 32,
    parameter PIXEL_W    = 8,
    parameter WEIGHT_W   = 4,
    parameter ACT_W      = 4,
    parameter CONV_OUT_W = 64 // With padding=1: same as input
) (
    input  wire clk,
    input  wire rst,
    input  wire [23:0] pixel_in_rgb, 
    input  wire        pixel_valid_in,
    input  wire        pixel_tlast_in, 
    output wire [ACT_W*N_FILTERS-1:0] pixel_out,
    output wire                         valid_out,
    output wire                         tlast_out
);

    // 1. Window generator (RGB channels) with SAME padding
    wire [PIXEL_W*9-1:0] win_R, win_G, win_B;
    wire win_valid;
    rgb_window_wrapper_padded #(
        .IN_W(PIXEL_W),
        .IMG_W(IMG_W)
    ) u_rgb_window_gen (
        .clk(clk), .rst(rst),
        .pixel_in_rgb(pixel_in_rgb),
        .pixel_valid_in(pixel_valid_in),
        .window_R_flat(win_R),
        .window_G_flat(win_G),
        .window_B_flat(win_B),
        .window_valid_out(win_valid)
    );

    // 2. ROM weights (separate wires for R, G, B)
    wire signed [N_FILTERS * 9 * WEIGHT_W - 1 : 0] w_flat_R;
    wire signed [N_FILTERS * 9 * WEIGHT_W - 1 : 0] w_flat_G;
    wire signed [N_FILTERS * 9 * WEIGHT_W - 1 : 0] w_flat_B;
    wire signed [N_FILTERS * 15 * 19 - 1 : 0]      th_flat_all;
    layer1_rom #(
        .N_FILTERS(N_FILTERS),
        .WEIGHT_W(WEIGHT_W)
    ) u_rom_storage (
        .weights_flat_R(w_flat_R),
        .weights_flat_G(w_flat_G),
        .weights_flat_B(w_flat_B),
        .thresholds_flat_all(th_flat_all)
    );

    // 3. Pipeline TLAST delay (Conv (5) + Adder (1) + ReLU (1) = 7 cycles)
    localparam PIPELINE_DELAY = 7;
    reg [PIPELINE_DELAY-1:0] tlast_pipe;
    always @(posedge clk) begin
        if (rst) 
            tlast_pipe <= 0;
        else 
            tlast_pipe <= {tlast_pipe[PIPELINE_DELAY-2:0], pixel_tlast_in};
    end
    wire tlast_to_pool = tlast_pipe[PIPELINE_DELAY-1];

    // 4. Processing cores (one per filter)
    wire signed [18:0] conv_results [0:N_FILTERS-1];
    wire [ACT_W-1:0]   relu_results [0:N_FILTERS-1];
    wire [ACT_W-1:0]   pool_results [0:N_FILTERS-1];
    wire [N_FILTERS-1:0] conv_valid_all, relu_valid_all;
    wire [N_FILTERS-1:0] pool_valid_all, pool_tlast_all;

    genvar i;
    generate
        for (i = 0; i < N_FILTERS; i = i + 1) begin : FILTER_CORE
            // Slice weights for each filter
            wire signed [9*WEIGHT_W-1:0] w_R_slice = w_flat_R[(i+1)*9*WEIGHT_W-1 : i*9*WEIGHT_W];
            wire signed [9*WEIGHT_W-1:0] w_G_slice = w_flat_G[(i+1)*9*WEIGHT_W-1 : i*9*WEIGHT_W];
            wire signed [9*WEIGHT_W-1:0] w_B_slice = w_flat_B[(i+1)*9*WEIGHT_W-1 : i*9*WEIGHT_W];
            wire signed [15*19-1:0] th_slice   = th_flat_all[(i+1)*15*19-1 : i*15*19];

            // Convolution (3-channel) 
            conv_3_to_1_channel #(
                .PIXEL_W(PIXEL_W),
                .WEIGHT_W(WEIGHT_W)
            ) u_conv_core (
                .clk(clk), .rst(rst),
                .win_R_flat(win_R), .win_G_flat(win_G), .win_B_flat(win_B),
                .valid_in(win_valid),
                .kern_R_flat(w_R_slice), .kern_G_flat(w_G_slice), .kern_B_flat(w_B_slice),
                .conv_out(conv_results[i]),
                .conv_valid_out(conv_valid_all[i])
            );

            // ReLU 
            quant_relu_unit #(
                .IN_W(19), 
                .OUT_W(ACT_W),
                .THRESH_W(19)   // Layer 1 uses 19-bit thresholds
            ) u_relu_core (
                .clk(clk), .rst(rst),
                .data_in(conv_results[i]), .valid_in(conv_valid_all[i]),
                .thresh_flat(th_slice),
                .data_out(relu_results[i]),
                .valid_out(relu_valid_all[i])
            );

            // Max-Pooling 2x2
            max_pool_2x2_streaming #(
                .DATA_W(ACT_W),
                .IMG_W_IN(CONV_OUT_W)
            ) u_pool_core (
                .clk(clk), .rst(rst),
                .end_of_line_in(tlast_to_pool),
                .pixel_in(relu_results[i]),
                .valid_in(relu_valid_all[i]),
                .pixel_out(pool_results[i]),
                .valid_out(pool_valid_all[i]),
                .pixel_tlast_out(pool_tlast_all[i])
            );
        end
    endgenerate

    // 5. Pack output pixels
    genvar k;
    generate
        for (k = 0; k < N_FILTERS; k = k + 1) begin : PACK_OUT
            assign pixel_out[(k+1)*ACT_W-1 : k*ACT_W] = pool_results[k];
        end
    endgenerate

    // 6. Final control signals (take Filter 0 as representative)
    assign valid_out = pool_valid_all[0];
    assign tlast_out = pool_tlast_all[0];

endmodule