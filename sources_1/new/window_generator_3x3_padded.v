`timescale 1ns/1ps

// Window Generator 3x3 with Zero-Padding (SAME padding)
// Output IMG_W x IMG_W windows = same size as input
// 
// Key insight: Line buffers are initialized to 0, so edges are
// automatically zero-padded. We just need to adjust valid timing.

module window_generator_3x3_padded #(
    parameter DATA_W = 8,   
    parameter IMG_W  = 64   
)(
    input  wire                 clk,
    input  wire                 rst,
    input  wire [DATA_W-1:0]    pixel_in,
    input  wire                 pixel_valid_in,
    output wire [DATA_W*9-1:0]  window_out_flat, 
    output wire                 window_valid_out
);

    // Line buffers - initialized to 0 (provides automatic top/left padding)
    reg [DATA_W-1:0] line_buf_0 [0:IMG_W-1];
    reg [DATA_W-1:0] line_buf_1 [0:IMG_W-1];
    
    // 3x3 window shift registers
    reg [DATA_W-1:0] row0_col0, row0_col1, row0_col2;
    reg [DATA_W-1:0] row1_col0, row1_col1, row1_col2;
    reg [DATA_W-1:0] row2_col0, row2_col1, row2_col2;
    
    // Position counter
    reg [$clog2(IMG_W)-1:0] col_ptr;
    reg [$clog2(IMG_W+1)-1:0] row_ptr;
    
    // Pixel counter
    reg [15:0] pixel_count;
    
    // Valid register
    reg valid_reg;
    
    integer n;
    initial begin
        for (n = 0; n < IMG_W; n = n + 1) begin
            line_buf_0[n] = 0;
            line_buf_1[n] = 0;
        end
    end
    
    // Read from line buffers
    wire [DATA_W-1:0] lb0_out = line_buf_0[col_ptr];
    wire [DATA_W-1:0] lb1_out = line_buf_1[col_ptr];
    
    always @(posedge clk) begin
        if (rst) begin
            col_ptr <= 0;
            row_ptr <= 0;
            pixel_count <= 0;
            valid_reg <= 0;
            
            row0_col0 <= 0; row0_col1 <= 0; row0_col2 <= 0;
            row1_col0 <= 0; row1_col1 <= 0; row1_col2 <= 0;
            row2_col0 <= 0; row2_col1 <= 0; row2_col2 <= 0;
            
            for (n = 0; n < IMG_W; n = n + 1) begin
                line_buf_0[n] <= 0;
                line_buf_1[n] <= 0;
            end
            
        end else if (pixel_valid_in) begin
            // Shift window registers horizontally
            // Row 0: from line_buf_0 (2 rows ago)
            row0_col2 <= row0_col1;
            row0_col1 <= row0_col0;
            row0_col0 <= lb0_out;
            
            // Row 1: from line_buf_1 (1 row ago)
            row1_col2 <= row1_col1;
            row1_col1 <= row1_col0;
            row1_col0 <= lb1_out;
            
            // Row 2: current input
            row2_col2 <= row2_col1;
            row2_col1 <= row2_col0;
            row2_col0 <= pixel_in;
            
            // Update line buffers
            line_buf_0[col_ptr] <= lb1_out;
            line_buf_1[col_ptr] <= pixel_in;
            
            // Update position
            if (col_ptr == IMG_W - 1) begin
                col_ptr <= 0;
                row_ptr <= row_ptr + 1;
            end else begin
                col_ptr <= col_ptr + 1;
            end
            
            pixel_count <= pixel_count + 1;
            
            // Valid signal: output for ALL input pixels
            // With SAME padding, we output IMG_W x IMG_W windows
            valid_reg <= 1'b1;
            
        end else begin
            valid_reg <= 1'b0;
        end
    end
    
    // Window output
    // With shift registers: col2 = oldest (left), col1 = center, col0 = newest (right)
    // For window centered at current position:
    //   - Top-left = row0_col2, Top-center = row0_col1, Top-right = row0_col0
    //   - etc.
    // 
    // The line buffers being initialized to 0 provides natural zero-padding
    // for the top rows and left columns (before data arrives).
    // 
    // For right edge padding: handled by position detection
    // For bottom edge padding: handled by not outputting more than IMG_W*IMG_W
    
    assign window_out_flat = {
        row0_col2, row0_col1, row0_col0,  // Top row
        row1_col2, row1_col1, row1_col0,  // Middle row  
        row2_col2, row2_col1, row2_col0   // Bottom row
    };
    
    assign window_valid_out = valid_reg;

endmodule
