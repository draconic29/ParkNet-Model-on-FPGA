`timescale 1ns/1ps

module cnn_layer1_2_chain #(
    // Global network parameters
    parameter IMG_W_L1   = 64, // Input width to Layer 1
    parameter DATA_W_IN  = 8,  // Input RGB channel width
    parameter DATA_W_L1  = 4,  // Output width of Layer 1 (activations)
    parameter DATA_W_L2  = 4   // Output width of Layer 2
) (
    input  wire clk,
    input  wire rst,
    // --- Input stream to Layer 1 (RGB 64×64 image) ---
    input  wire [3*DATA_W_IN-1:0] pixel_in_rgb,
    input  wire                   pixel_valid_in,
    input  wire                   pixel_tlast_in,
    // --- Output stream from Layer 2 ---
    output wire [64*DATA_W_L2-1:0] pixel_out_L2,
    output wire                    valid_out_L2,
    output wire                    tlast_out_L2
);

    // Automatic dimension calculations (matching the original)
    localparam CONV_W_L1 = IMG_W_L1 - 3 + 1; // 62
    localparam IMG_W_L2  = CONV_W_L1 / 2;    // 31
    localparam CONV_W_L2 = IMG_W_L2 - 3 + 1; // 29
    localparam L1_FILTERS = 32;

    // Wires between layers
    wire [L1_FILTERS*DATA_W_L1-1:0] pixel_data_link;
    wire                            valid_link;
    wire                            tlast_link;

    // Pipeline registers for stream alignment
    reg [L1_FILTERS*DATA_W_L1-1:0] pixel_data_link_d;
    reg                            valid_link_d;
    reg                            tlast_link_d;
    always @(posedge clk) begin
        if (rst) begin
            pixel_data_link_d <= 0;
            valid_link_d <= 0;
            tlast_link_d <= 0;
        end else begin
            pixel_data_link_d <= pixel_data_link;
            valid_link_d <= valid_link;
            tlast_link_d <= tlast_link;
        end
    end

    // Instance: Layer 1 (cnn_layer1_top)
    cnn_layer1_top #(
        .IMG_W(IMG_W_L1),
        .CONV_OUT_W(CONV_W_L1),
        .N_FILTERS(L1_FILTERS),
        .ACT_W(DATA_W_L1)
    ) u_layer1 (
        .clk(clk),
        .rst(rst),
        .pixel_in_rgb(pixel_in_rgb),
        .pixel_valid_in(pixel_valid_in),
        .pixel_tlast_in(pixel_tlast_in),
        .pixel_out(pixel_data_link), 
        .valid_out(valid_link),
        .tlast_out(tlast_link)
    );

    // Instance: Layer 2 (cnn_layer2_top)
    cnn_layer2_top #(
        .IMG_W(IMG_W_L2),
        .CONV_OUT_W(CONV_W_L2),
        .N_INPUTS(L1_FILTERS),
        .DATA_W(DATA_W_L1),  // matches Layer 1's output width
        .N_FILTERS(64)
    ) u_layer2 (
        .clk(clk),
        .rst(rst),
        .pixel_in_flat(pixel_data_link_d),
        .pixel_valid_in(valid_link_d),
        .pixel_tlast_in(tlast_link_d),
        .pixel_out(pixel_out_L2),
        .valid_out(valid_out_L2),
        .tlast_out(tlast_out_L2)
    );

endmodule
