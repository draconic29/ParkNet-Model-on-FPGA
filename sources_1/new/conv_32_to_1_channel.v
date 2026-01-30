`timescale 1ns/1ps

module conv_32_to_1_channel #(
    parameter N_INPUTS  = 32,
    parameter PIXEL_W   = 4,
    parameter WEIGHT_W  = 4,
    // [FIX] Thêm 2 tham số này để khớp với lời gọi từ conv_64
    parameter IS_INPUT_FEATURE = 1, 
    parameter FINAL_SUM_W      = 22 
)
(
    input  wire clk,
    input  wire rst,
    
    // Flattened inputs
    input  wire [N_INPUTS*9*PIXEL_W-1:0]        windows_flat,
    input  wire signed [N_INPUTS*9*WEIGHT_W-1:0] kernels_flat,
    input  wire                                 valid_in,
    
    // [FIX] Output width linh hoạt theo tham số truyền vào
    output reg signed [FINAL_SUM_W-1:0]         conv_out,
    output reg                                  conv_valid_out
);

    // ---------------------------------------------------------
    // 1. TÁCH DỮ LIỆU (UNPACK)
    // ---------------------------------------------------------
    reg signed [PIXEL_W:0]    window_pixels [0:N_INPUTS-1][0:8]; // Thêm 1 bit sign
    reg signed [WEIGHT_W-1:0] kernel_weights[0:N_INPUTS-1][0:8];

    integer i, j;
    always @(*) begin
        for (i = 0; i < N_INPUTS; i = i + 1) begin
            for (j = 0; j < 9; j = j + 1) begin
                // Lấy pixel: Nếu là input feature (L2, L3) thì là signed, nếu L1 là unsigned
                // Ở đây ta trick bằng cách thêm bit 0 ở đầu để biến nó thành số dương có dấu
                window_pixels[i][j] = {1'b0, windows_flat[ (i*9+j)*PIXEL_W +: PIXEL_W ]};
                
                // Lấy weight: Luôn là signed
                kernel_weights[i][j] = kernels_flat[ (i*9+j)*WEIGHT_W +: WEIGHT_W ];
            end
        end
    end

    // ---------------------------------------------------------
    // 2. TÍNH TÍCH (MULTIPLIERS)
    // ---------------------------------------------------------
    // Pixel (5-bit) * Weight (4-bit) = 9-bit Product
    reg signed [PIXEL_W+WEIGHT_W:0] products [0:N_INPUTS-1][0:8];
    
    always @(posedge clk) begin
        if (rst) begin
            for (i = 0; i < N_INPUTS; i = i + 1)
                for (j = 0; j < 9; j = j + 1)
                    products[i][j] <= 0;
        end else if (valid_in) begin
            for (i = 0; i < N_INPUTS; i = i + 1)
                for (j = 0; j < 9; j = j + 1)
                    products[i][j] <= window_pixels[i][j] * kernel_weights[i][j];
        end
    end

    // Pipeline Valid signal cho khớp với nhịp tính nhân
    reg valid_mult;
    always @(posedge clk) begin
        if (rst) valid_mult <= 0;
        else     valid_mult <= valid_in;
    end

    // ---------------------------------------------------------
    // 3. TÍNH TỔNG (ACCUMULATOR)
    // ---------------------------------------------------------
    // Cộng dồn 32 kênh * 9 pixel = 288 giá trị
    // Dùng biến tạm (blocking assignment) để Vivado tự tối ưu cây cộng (Adder Tree)
    
    reg signed [FINAL_SUM_W-1:0] sum_total;
    
    always @(posedge clk) begin
        if (rst) begin
            conv_out <= 0;
            conv_valid_out <= 0;
        end else begin
            conv_valid_out <= valid_mult; // Output valid trễ 1 nhịp so với valid_mult
            
            if (valid_mult) begin
                sum_total = 0; // Reset biến tạm
                for (i = 0; i < N_INPUTS; i = i + 1) begin
                    for (j = 0; j < 9; j = j + 1) begin
                        sum_total = sum_total + products[i][j];
                    end
                end
                conv_out <= sum_total;
            end else begin
                conv_out <= 0;
            end
        end
    end

endmodule