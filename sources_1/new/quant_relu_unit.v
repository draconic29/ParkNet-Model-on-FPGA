`timescale 1ns/1ps

//=============================================================================
// Module: quant_relu_unit
// Description: Quantized ReLU với threshold-based quantization
//
// Parameters:
// - IN_W: accumulator/data input width
// - THRESH_W: threshold width stored in ROM
// - OUT_W: output width (4-bit quantized)
//
// Comparison uses max(IN_W, THRESH_W) bits for accuracy
//=============================================================================

module quant_relu_unit #(
    parameter IN_W     = 22,    // Data input width (accumulator)
    parameter OUT_W    = 4,     // Output width (4-bit quantized)
    parameter THRESH_W = 24     // Threshold width from ROM
)(
    input  wire clk,
    input  wire rst,
    input  wire signed [IN_W-1:0]         data_in,
    input  wire                           valid_in,
    input  wire signed [15*THRESH_W-1:0]  thresh_flat, 
    output wire [OUT_W-1:0]               data_out,
    output wire                           valid_out
);

    reg [OUT_W-1:0] data_out_reg;
    reg             valid_out_reg;

    // Use wider of the two widths for comparison
    localparam CMP_W = (IN_W > THRESH_W) ? IN_W : THRESH_W;

    // Sign-extend data_in to CMP_W bits
    wire signed [CMP_W-1:0] data_ext = {{(CMP_W-IN_W){data_in[IN_W-1]}}, data_in};

    // Unpack and sign-extend thresholds to CMP_W bits
    wire signed [CMP_W-1:0] thresh [0:14];
    genvar j;
    generate
        for (j = 0; j < 15; j = j + 1) begin : unpack_thresh
            wire signed [THRESH_W-1:0] thresh_raw = thresh_flat[(j+1)*THRESH_W-1 : j*THRESH_W];
            assign thresh[j] = {{(CMP_W-THRESH_W){thresh_raw[THRESH_W-1]}}, thresh_raw};
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            data_out_reg <= 0;
            valid_out_reg <= 0;
        end else if (valid_in) begin
            valid_out_reg <= 1'b1;
            
            // Threshold comparison (ReLU quantization)
            if (data_ext < thresh[0])       data_out_reg <= 4'd0;
            else if (data_ext < thresh[1])  data_out_reg <= 4'd1;
            else if (data_ext < thresh[2])  data_out_reg <= 4'd2;
            else if (data_ext < thresh[3])  data_out_reg <= 4'd3;
            else if (data_ext < thresh[4])  data_out_reg <= 4'd4;
            else if (data_ext < thresh[5])  data_out_reg <= 4'd5;
            else if (data_ext < thresh[6])  data_out_reg <= 4'd6;
            else if (data_ext < thresh[7])  data_out_reg <= 4'd7;
            else if (data_ext < thresh[8])  data_out_reg <= 4'd8;
            else if (data_ext < thresh[9])  data_out_reg <= 4'd9;
            else if (data_ext < thresh[10]) data_out_reg <= 4'd10;
            else if (data_ext < thresh[11]) data_out_reg <= 4'd11;
            else if (data_ext < thresh[12]) data_out_reg <= 4'd12;
            else if (data_ext < thresh[13]) data_out_reg <= 4'd13;
            else if (data_ext < thresh[14]) data_out_reg <= 4'd14;
            else                            data_out_reg <= 4'd15;
            
        end else begin
            valid_out_reg <= 1'b0;
        end
    end

    assign data_out = data_out_reg;
    assign valid_out = valid_out_reg;

endmodule
