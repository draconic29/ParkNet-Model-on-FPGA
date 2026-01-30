`timescale 1ns/1ps

module cnn_layer3_top #(
    parameter IMG_W      = 16,  // With padding=1: 32/2 = 16
    parameter N_INPUTS   = 64,
    parameter N_FILTERS  = 64,
    parameter DATA_W     = 4,  
    parameter WEIGHT_W   = 4,
    parameter CONV_OUT_W = 16   // With padding=1: same as input
)
(
    input  wire clk,
    input  wire rst,
    
    input  wire [N_INPUTS*DATA_W-1:0] pixel_in_flat, 
    input  wire                       pixel_valid_in,
    input  wire                       pixel_tlast_in, 

    output wire [DATA_W*N_FILTERS-1:0] pixel_out,    
    output wire                        valid_out,
    output wire                        tlast_out
);

    // =========================================================
    // 1. WINDOW GENERATOR with SAME padding
    // =========================================================
    wire [N_INPUTS*9*DATA_W-1:0] win_flat;
    wire                         win_valid;

    multi_channel_window_wrapper_padded #(
        .N_CHANNELS(N_INPUTS), .DATA_W(DATA_W), .IMG_W(IMG_W)
    ) u_win_gen (
        .clk(clk), .rst(rst),
        .pixel_in_flat(pixel_in_flat), .valid_in(pixel_valid_in),
        .pixel_tlast_in(pixel_tlast_in),
        .windows_out_flat(win_flat), .valid_out(win_valid)
    );

    // =========================================================
    // 2. TLAST ALIGNMENT
    // =========================================================
    localparam WIN_DELAY = (IMG_W * 2) + 2;
    reg [WIN_DELAY-1:0] tlast_shift_reg;
    wire                tlast_at_win;

    always @(posedge clk) begin
        if (rst) 
            tlast_shift_reg <= 0;
        else if (pixel_valid_in) 
            tlast_shift_reg <= {tlast_shift_reg[WIN_DELAY-2:0], pixel_tlast_in};
    end
    assign tlast_at_win = tlast_shift_reg[WIN_DELAY-1];

    // =========================================================
    // 3. CORE PIPELINE DELAY
    // =========================================================
    localparam CORE_DELAY = 12;
    reg [CORE_DELAY-1:0] tlast_pipe_core;

    always @(posedge clk) begin
        if (rst) tlast_pipe_core <= 0;
        else     tlast_pipe_core <= {tlast_pipe_core[CORE_DELAY-2:0], tlast_at_win};
    end
    wire tlast_to_pool = tlast_pipe_core[CORE_DELAY-1];

    // =========================================================
    // 4. ROM & CORES
    // =========================================================
    wire signed [N_FILTERS * N_INPUTS * 9 * WEIGHT_W - 1 : 0] weights_flat;
    
    // [FIX] SỬA THÀNH 24-BIT ĐỂ KHỚP VỚI PYTHON SCRIPT
    wire signed [N_FILTERS * 15 * 24 - 1 : 0]                thresholds_flat;

    layer3_rom #( .N_FILTERS(N_FILTERS), .N_INPUTS(N_INPUTS) ) u_rom (
        .weights_flat_all(weights_flat),
        .thresholds_flat_all(thresholds_flat)
    );

    wire signed [21:0]   conv_res [0:N_FILTERS-1];
    wire [DATA_W-1:0]    relu_res [0:N_FILTERS-1];
    wire [DATA_W-1:0]    pool_res [0:N_FILTERS-1];
    
    wire [N_FILTERS-1:0] v_conv, v_relu;
    wire [N_FILTERS-1:0] v_pool, t_pool;

    genvar i;
    generate
        for (i = 0; i < N_FILTERS; i = i + 1) begin : LOOP_FILTERS
            
            localparam W_CHUNK = N_INPUTS * 9 * WEIGHT_W;
            // [FIX] SỬA THÀNH 15 * 24
            localparam T_CHUNK = 15 * 24;

            wire signed [W_CHUNK-1:0] w_slice = weights_flat[(i+1)*W_CHUNK-1 : i*W_CHUNK];
            wire signed [T_CHUNK-1:0] th_slice = thresholds_flat[(i+1)*T_CHUNK-1 : i*T_CHUNK];

            // [LƯU Ý] Bạn phải đảm bảo module này đã được định nghĩa
            conv_64_to_1_channel #(
                .N_INPUTS(N_INPUTS), .PIXEL_W(DATA_W), 
                .WEIGHT_W(WEIGHT_W), .IS_INPUT_FEATURE(1) 
            ) u_conv (
                .clk(clk), .rst(rst),
                .windows_flat(win_flat), 
                .kernels_flat(w_slice), 
                .valid_in(win_valid),
                .conv_out(conv_res[i]), 
                .conv_valid_out(v_conv[i])
            );

            quant_relu_unit #(
                .IN_W(22), 
                .OUT_W(DATA_W),
                .THRESH_W(24)   // Layer 3 uses 24-bit thresholds
            ) u_relu (
                .clk(clk), .rst(rst),
                .data_in(conv_res[i]), .valid_in(v_conv[i]),
                .thresh_flat(th_slice),
                .data_out(relu_res[i]), .valid_out(v_relu[i])
            );

            max_pool_2x2_streaming #(
                .DATA_W(DATA_W), 
                .IMG_W_IN(CONV_OUT_W)
            ) u_pool (
                .clk(clk), .rst(rst),
                .end_of_line_in(tlast_to_pool),
                .pixel_in(relu_res[i]), .valid_in(v_relu[i]),
                .pixel_out(pool_res[i]), .valid_out(v_pool[i]), 
                .pixel_tlast_out(t_pool[i])
            );
        end
    endgenerate

    // =========================================================
    // 5. OUTPUT
    // =========================================================
    genvar k;
    generate
        for (k = 0; k < N_FILTERS; k = k + 1) begin : PACK
            assign pixel_out[(k+1)*DATA_W-1 : k*DATA_W] = pool_res[k];
        end
    endgenerate

    assign valid_out = v_pool[0];
    assign tlast_out = t_pool[0];

endmodule