`timescale 1ns/1ps

//=============================================================================
// Module: classifier_top
// Description: Top module for classifier (FC Buffer + FC1 + FC2)
//
// Dataflow:
//   Layer3 Output (8x8x64) -> FC Buffer -> FC1 (4096->128) -> FC2 (128->2) -> Prediction
//
// Với padding=1:
//   64x64 -> pool -> 32x32 -> pool -> 16x16 -> pool -> 8x8
//   FC1 input: 8*8*64 = 4096
//=============================================================================

module classifier_top #(
    parameter IMG_W       = 8,       // Feature map width (after 3 pooling với padding=1)
    parameter IMG_H       = 8,       // Feature map height
    parameter N_CHANNELS  = 64,      // Number of channels
    parameter DATA_W      = 4,       // Data width (4-bit quantized)
    parameter FC1_OUT     = 128,     // FC1 output neurons
    parameter NUM_CLASSES = 2        // Number of classes
)(
    input  wire clk,
    input  wire rst,
    
    // Input interface (from CNN Layer 3)
    input  wire [N_CHANNELS*DATA_W-1:0] pixel_in,    // 256-bit (64 channels x 4-bit)
    input  wire                         valid_in,
    input  wire                         tlast_in,
    
    // Output interface
    output wire                         predicted_class,
    output wire signed [15:0]           score_class0,
    output wire signed [15:0]           score_class1,
    output wire                         valid_out
);

    // =========================================================================
    // LOCAL PARAMETERS
    // =========================================================================
    localparam FLATTEN_SIZE = IMG_W * IMG_H * N_CHANNELS;  // 8*8*64 = 4096
    
    // =========================================================================
    // INTERNAL WIRES
    // =========================================================================
    // FC Buffer -> FC1
    wire [FLATTEN_SIZE*DATA_W-1:0] buffer_features;   // 16384-bit
    wire                           buffer_valid;
    
    // FC1 -> FC2
    wire [FC1_OUT*DATA_W-1:0]      fc1_features;      // 512-bit
    wire                           fc1_valid;
    
    // =========================================================================
    // FC BUFFER
    // =========================================================================
    fc_buffer #(
        .IMG_W(IMG_W),
        .IMG_H(IMG_H),
        .N_CHANNELS(N_CHANNELS),
        .DATA_W(DATA_W),
        .TOTAL_SIZE(FLATTEN_SIZE)
    ) u_fc_buffer (
        .clk(clk),
        .rst(rst),
        
        // Input
        .pixel_in(pixel_in),
        .valid_in(valid_in),
        .tlast_in(tlast_in),
        
        // Output
        .features_out(buffer_features),
        .features_valid(buffer_valid),
        .features_ready()
    );
    
    // =========================================================================
    // FC1 LAYER (4096 -> 128)
    // =========================================================================
    fc1_top #(
        .INPUT_SIZE(FLATTEN_SIZE),
        .OUTPUT_SIZE(FC1_OUT),
        .DATA_W(DATA_W),
        .WEIGHT_W(4),
        .ACC_W(20)
    ) u_fc1 (
        .clk(clk),
        .rst(rst),
        
        // Input
        .features_in(buffer_features),
        .valid_in(buffer_valid),
        
        // Output
        .features_out(fc1_features),
        .valid_out(fc1_valid)
    );
    
    // =========================================================================
    // FC2 LAYER (128 -> 2)
    // =========================================================================
    fc2_top #(
        .INPUT_SIZE(FC1_OUT),
        .OUTPUT_SIZE(NUM_CLASSES),
        .DATA_W(DATA_W),
        .WEIGHT_W(4),
        .ACC_W(16)
    ) u_fc2 (
        .clk(clk),
        .rst(rst),
        
        // Input
        .features_in(fc1_features),
        .valid_in(fc1_valid),
        
        // Output
        .score_class0(score_class0),
        .score_class1(score_class1),
        .predicted_class(predicted_class),
        .valid_out(valid_out)
    );

endmodule
