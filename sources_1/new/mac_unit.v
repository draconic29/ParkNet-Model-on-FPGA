`timescale 1ns/1ps

module mac_unit #(
    parameter DATA_W  = 8,       
    parameter WEIGHT_W = 4,      
    parameter IS_INPUT_FEATURE = 1 // 1: Input Unsigned (Lớp 1), 0: Input Signed (Lớp sau)
)
(
    input  wire [DATA_W-1:0]        data_in,   
    input  wire signed [WEIGHT_W-1:0] weight_in, 
    output wire signed [DATA_W+WEIGHT_W:0] product_out // Mở rộng bit để chứa dấu
);

    // Logic ép kiểu dữ liệu
    wire signed [DATA_W:0] data_signed;
    
    // Nếu là Lớp 1 (8-bit unsigned): Thêm bit 0 vào MSB để thành số dương có dấu
    // Nếu là Lớp sau (4-bit signed): Giữ nguyên bit dấu
    assign data_signed = (IS_INPUT_FEATURE) ? {1'b0, data_in} : {data_in[DATA_W-1], data_in};

    assign product_out = data_signed * weight_in;

endmodule