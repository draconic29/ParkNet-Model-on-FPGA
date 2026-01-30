`timescale 1ns/1ps

module cnn_layer2_top #(
    parameter IMG_W      = 32,  // With padding=1: 64/2 = 32
    parameter N_INPUTS   = 32,
    parameter N_FILTERS  = 64,
    parameter DATA_W     = 4,
    parameter WEIGHT_W   = 4,
    parameter CONV_OUT_W = 32   // With padding=1: same as input
)(
    input  wire clk,
    input  wire rst,

    input  wire [N_INPUTS*DATA_W-1:0] pixel_in_flat,
    input  wire                       pixel_valid_in,
    input  wire                       pixel_tlast_in,

    output wire [N_FILTERS*DATA_W-1:0] pixel_out,
    output wire                        valid_out,
    output wire                        tlast_out
);

    // ---------------------------------------------------------
    // ROM
    // ---------------------------------------------------------
    wire signed [N_FILTERS*N_INPUTS*9*WEIGHT_W-1:0] w_flat_all;
    
    // [FIX] Tăng lên 24-bit để khớp với Script Python an toàn
    wire signed [N_FILTERS*15*24-1:0]                th_flat_all;

    layer2_rom #(
        .N_FILTERS(N_FILTERS),
        .N_INPUTS(N_INPUTS),
        .WEIGHT_W(WEIGHT_W)
    ) u_rom (
        .weights_flat_all(w_flat_all),
        .thresholds_flat_all(th_flat_all)
    );

    // ---------------------------------------------------------
    // Window Generator with SAME padding
    // ---------------------------------------------------------
    wire [N_INPUTS*9*DATA_W-1:0] win_flat;
    wire win_valid;

    multi_channel_window_wrapper_padded #(
        .N_CHANNELS(N_INPUTS),
        .DATA_W(DATA_W),
        .IMG_W(IMG_W)
    ) u_win (
        .clk(clk),
        .rst(rst),
        .pixel_in_flat(pixel_in_flat),
        .valid_in(pixel_valid_in),
        .pixel_tlast_in(pixel_tlast_in),
        .windows_out_flat(win_flat),
        .valid_out(win_valid)
    );

    // ---------------------------------------------------------
    // TLAST PIPELINE
    // ---------------------------------------------------------
    localparam PIPELINE_DELAY = 11;
    reg [PIPELINE_DELAY-1:0] tlast_pipe;

    always @(posedge clk) begin
        if (rst) tlast_pipe <= 0;
        else     tlast_pipe <= {tlast_pipe[PIPELINE_DELAY-2:0], pixel_tlast_in};
    end

    wire tlast_to_pool = tlast_pipe[PIPELINE_DELAY-1];

    // ---------------------------------------------------------
    // Processing Cores
    // ---------------------------------------------------------
    wire signed [21:0] conv_results [0:N_FILTERS-1];
    wire [DATA_W-1:0]  relu_results [0:N_FILTERS-1];
    wire [DATA_W-1:0]  pool_results [0:N_FILTERS-1];

    wire [N_FILTERS-1:0] valid_pool_all;
    wire [N_FILTERS-1:0] tlast_pool_all;

    genvar i;
    generate
    for (i = 0; i < N_FILTERS; i = i + 1) begin : FILTERS
        localparam W_CHUNK = N_INPUTS*9*WEIGHT_W;
        // [FIX] Sửa thành 15*24
        localparam T_CHUNK = 15*24;

        wire signed [W_CHUNK-1:0] w_slice =
            w_flat_all[(i+1)*W_CHUNK-1 : i*W_CHUNK];
        
        wire signed [T_CHUNK-1:0] th_slice =
            th_flat_all[(i+1)*T_CHUNK-1 : i*T_CHUNK];

        wire valid_conv, valid_relu;

        conv_32_to_1_channel #(
            .N_INPUTS(N_INPUTS),
            .PIXEL_W(DATA_W),
            .WEIGHT_W(WEIGHT_W)
        ) u_conv (
            .clk(clk), .rst(rst),
            .windows_flat(win_flat),
            .kernels_flat(w_slice),
            .valid_in(win_valid),
            .conv_out(conv_results[i]),
            .conv_valid_out(valid_conv)
        );

            quant_relu_unit #(
                .IN_W(22),      // Accumulator width
                .OUT_W(DATA_W),
                .THRESH_W(24)   // Threshold width = 24 bits
            ) u_relu (
                .clk(clk), .rst(rst),
                .data_in(conv_results[i]),
                .valid_in(valid_conv),
                .thresh_flat(th_slice),
                .data_out(relu_results[i]),
                .valid_out(valid_relu)
            );

            max_pool_2x2_streaming #(
                .DATA_W(DATA_W),
                .IMG_W_IN(CONV_OUT_W)
            ) u_pool (
                .clk(clk), .rst(rst),
                .end_of_line_in(tlast_to_pool),
                .pixel_in(relu_results[i]),
                .valid_in(valid_relu),
                .pixel_out(pool_results[i]),
                .valid_out(valid_pool_all[i]),
                .pixel_tlast_out(tlast_pool_all[i])
            );
        end
    endgenerate

    // ---------------------------------------------------------
    // Pack Output
    // ---------------------------------------------------------
    genvar k;
    generate
        for (k = 0; k < N_FILTERS; k = k + 1) begin
            assign pixel_out[(k+1)*DATA_W-1 : k*DATA_W] = pool_results[k];
        end
    endgenerate

    assign valid_out = valid_pool_all[0];
    assign tlast_out = tlast_pool_all[0];

endmodule