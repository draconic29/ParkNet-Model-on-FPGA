`timescale 1ns/1ps

//=============================================================================
// Module: fc2_rom - AUTO-GENERATED from Brevitas
//=============================================================================

module fc2_rom #(
    parameter INPUT_SIZE  = 128,
    parameter OUTPUT_SIZE = 2,
    parameter WEIGHT_W    = 4
)(
    output wire signed [OUTPUT_SIZE*INPUT_SIZE*WEIGHT_W-1:0] weights_flat
);
    // Weights from Brevitas (Scale: 0.029141)
    assign weights_flat = 1024'h11EF121F100F1FE0E0FE1B000F0E127E3210FF03C11020F0F1110EFD32010E226E2ECFB2FF4E0DF23002102EE023EE01EEEFF11FF01D1E0FF0F1F0030FFE2E10F16EF12E1FEE10E0FD10112120121D3E1F302E1230FFE1F2510FE0F10B00EE2D012F0F4FFFBF021212F21F10D0021FE22D50E12002F3020F02FFEF1A1EEEFE20;

endmodule
