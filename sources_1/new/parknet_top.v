`timescale 1ns/1ps

//=============================================================================
// Module: parknet_top
// Description: Top-level module cho toàn bộ ParkNet trên FPGA
//
// Kiến trúc:
//   ┌─────────────────────────────────────────────────────────────────┐
//   │                        PARKNET TOP                               │
//   │                                                                  │
//   │  ┌──────┐   ┌──────┐   ┌──────┐   ┌──────────────────┐         │
//   │  │LAYER1│──>│LAYER2│──>│LAYER3│──>│   CLASSIFIER     │         │
//   │  │ CNN  │   │ CNN  │   │ CNN  │   │ Buffer+FC1+FC2   │         │
//   │  └──────┘   └──────┘   └──────┘   └──────────────────┘         │
//   │     ↑                                       │                   │
//   │     │                                       ↓                   │
//   │  RGB Image                          Predicted Class             │
//   │  64×64                              (0=Empty, 1=Occupied)       │
//   └─────────────────────────────────────────────────────────────────┘
//
// Input:  RGB image 64×64 (streaming, 1 pixel/clock)
// Output: Classification result + scores
//=============================================================================

module parknet_top #(
    parameter IMG_W      = 64,      // Input image width
    parameter IMG_H      = 64,      // Input image height
    parameter PIXEL_W    = 8,       // Bits per color channel
    parameter DATA_W     = 4,       // Internal quantized data width
    parameter NUM_CLASSES = 2       // Number of output classes
)(
    input  wire clk,
    input  wire rst,
    
    // =========================================================================
    // INPUT INTERFACE (AXI-Stream-like)
    // =========================================================================
    input  wire [PIXEL_W*3-1:0] pixel_in_rgb,    // 24-bit RGB pixel
    input  wire                 pixel_valid_in,   // Data valid
    input  wire                 pixel_tlast_in,   // End of line
    
    // =========================================================================
    // OUTPUT INTERFACE
    // =========================================================================
    output wire                 predicted_class,  // 0 = Empty, 1 = Occupied
    output wire signed [15:0]   score_class0,     // Raw score for class 0
    output wire signed [15:0]   score_class1,     // Raw score for class 1
    output wire                 result_valid,     // Result ready
    
    // =========================================================================
    // DEBUG INTERFACE (Optional)
    // =========================================================================
    output wire                 cnn_layer3_valid, // Layer 3 output valid
    output wire [255:0]         cnn_layer3_data   // Layer 3 output data (64×4-bit)
);

    // =========================================================================
    // CNN LAYERS CHAIN (Layer 1 -> Layer 2 -> Layer 3)
    // =========================================================================
    wire [64*DATA_W-1:0] l3_pixel_out;  // 256-bit
    wire                 l3_valid_out;
    wire                 l3_tlast_out;
    
    cnn_layers_1_2_3_chain #(
        .IMG_W_L1(IMG_W),
        .DATA_W_IN(PIXEL_W),
        .DATA_W(DATA_W)
    ) u_cnn_chain (
        .clk(clk),
        .rst(rst),
        
        // Input
        .pixel_in_rgb(pixel_in_rgb),
        .pixel_valid_in(pixel_valid_in),
        .pixel_tlast_in(pixel_tlast_in),
        
        // Output to Classifier
        .pixel_out_L3(l3_pixel_out),
        .valid_out_L3(l3_valid_out),
        .tlast_out_L3(l3_tlast_out)
    );
    
    // Debug outputs
    assign cnn_layer3_valid = l3_valid_out;
    assign cnn_layer3_data  = l3_pixel_out;
    
    // =========================================================================
    // CLASSIFIER (FC Buffer + FC1 + FC2)
    // Với padding=1: 64 -> 64 -> pool -> 32 -> 32 -> pool -> 16 -> 16 -> pool -> 8
    // =========================================================================
    classifier_top #(
        .IMG_W(8),           // Feature map size after 3 pooling layers (với padding=1)
        .IMG_H(8),
        .N_CHANNELS(64),
        .DATA_W(DATA_W),
        .FC1_OUT(128),
        .NUM_CLASSES(NUM_CLASSES)
    ) u_classifier (
        .clk(clk),
        .rst(rst),
        
        // Input from CNN Layer 3
        .pixel_in(l3_pixel_out),
        .valid_in(l3_valid_out),
        .tlast_in(l3_tlast_out),
        
        // Output
        .predicted_class(predicted_class),
        .score_class0(score_class0),
        .score_class1(score_class1),
        .valid_out(result_valid)
    );

endmodule
