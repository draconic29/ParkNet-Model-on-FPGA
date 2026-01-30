`timescale 1ns/1ps

// RGB Window Wrapper with Zero-Padding (SAME padding)
// Generates 3x3 windows for R, G, B channels with padding=1

module rgb_window_wrapper_padded #(
    parameter IN_W  = 8,   
    parameter IMG_W = 64   
)(
    input  wire clk,
    input  wire rst,
    input  wire [IN_W*3-1:0]    pixel_in_rgb, 
    input  wire                 pixel_valid_in,
    
    output wire [IN_W*9-1:0]    window_R_flat,
    output wire [IN_W*9-1:0]    window_G_flat,
    output wire [IN_W*9-1:0]    window_B_flat,
    output wire                 window_valid_out 
);

    // Split 24-bit RGB into 3 x 8-bit channels
    wire [IN_W-1:0] pixel_R = pixel_in_rgb[23:16];
    wire [IN_W-1:0] pixel_G = pixel_in_rgb[15:8];
    wire [IN_W-1:0] pixel_B = pixel_in_rgb[7:0];

    wire val_R;

    // Instantiate 3 padded window generators for R, G, B
    window_generator_3x3_padded #(
        .DATA_W(IN_W), 
        .IMG_W(IMG_W)
    ) u_win_R (
        .clk(clk), 
        .rst(rst),
        .pixel_in(pixel_R), 
        .pixel_valid_in(pixel_valid_in),
        .window_out_flat(window_R_flat), 
        .window_valid_out(val_R)
    );

    window_generator_3x3_padded #(
        .DATA_W(IN_W), 
        .IMG_W(IMG_W)
    ) u_win_G (
        .clk(clk), 
        .rst(rst),
        .pixel_in(pixel_G), 
        .pixel_valid_in(pixel_valid_in),
        .window_out_flat(window_G_flat), 
        .window_valid_out()
    );

    window_generator_3x3_padded #(
        .DATA_W(IN_W), 
        .IMG_W(IMG_W)
    ) u_win_B (
        .clk(clk), 
        .rst(rst),
        .pixel_in(pixel_B), 
        .pixel_valid_in(pixel_valid_in),
        .window_out_flat(window_B_flat), 
        .window_valid_out()
    );

    assign window_valid_out = val_R;

endmodule
