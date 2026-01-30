`timescale 1ns/1ps

module cnn_layers_1_2_3_chain #(
    parameter IMG_W_L1  = 64,
    parameter DATA_W_IN = 8,
    parameter DATA_W    = 4
)(
    input  wire clk,
    input  wire rst,

    // Input RGB image
    input  wire [3*DATA_W_IN-1:0] pixel_in_rgb,
    input  wire                   pixel_valid_in,
    input  wire                   pixel_tlast_in,

    // Output of Layer 3
    output wire [64*DATA_W-1:0]   pixel_out_L3,
    output wire                   valid_out_L3,
    output wire                   tlast_out_L3
);

    // ---------------------------------------------------------
    // Wires L1 → L2
    // ---------------------------------------------------------
    wire [32*DATA_W-1:0] l1_data;
    wire                 l1_valid;
    wire                 l1_tlast;

    // ---------------------------------------------------------
    // Wires L2 → L3
    // ---------------------------------------------------------
    wire [64*DATA_W-1:0] l2_data;
    wire                 l2_valid;
    wire                 l2_tlast;

    // ---------------------------------------------------------
    // Layer 1
    // ---------------------------------------------------------
    cnn_layer1_top u_l1 (
        .clk(clk),
        .rst(rst),
        .pixel_in_rgb(pixel_in_rgb),
        .pixel_valid_in(pixel_valid_in),
        .pixel_tlast_in(pixel_tlast_in),
        .pixel_out(l1_data),
        .valid_out(l1_valid),
        .tlast_out(l1_tlast)
    );

    // ---------------------------------------------------------
    // Layer 2
    // ---------------------------------------------------------
    cnn_layer2_top u_l2 (
        .clk(clk),
        .rst(rst),
        .pixel_in_flat(l1_data),
        .pixel_valid_in(l1_valid),
        .pixel_tlast_in(l1_tlast),
        .pixel_out(l2_data),
        .valid_out(l2_valid),
        .tlast_out(l2_tlast)
    );

    // ---------------------------------------------------------
    // Layer 3
    // ---------------------------------------------------------
    cnn_layer3_top u_l3 (
        .clk(clk),
        .rst(rst),
        .pixel_in_flat(l2_data),
        .pixel_valid_in(l2_valid),
        .pixel_tlast_in(l2_tlast),
        .pixel_out(pixel_out_L3),
        .valid_out(valid_out_L3),
        .tlast_out(tlast_out_L3)
    );

endmodule
