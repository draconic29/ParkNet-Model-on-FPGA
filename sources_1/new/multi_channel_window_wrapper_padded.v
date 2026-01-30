`timescale 1ns/1ps

// Multi-Channel Window Wrapper with Zero-Padding (SAME padding)
// Output IMG_W x IMG_W windows = same size as input for each channel
//
// Line buffers initialized to 0 provide automatic zero-padding at edges

module multi_channel_window_wrapper_padded #(
    parameter N_CHANNELS = 32,
    parameter DATA_W     = 4,
    parameter IMG_W      = 32
)(
    input  wire clk,
    input  wire rst,

    input  wire [N_CHANNELS*DATA_W-1:0] pixel_in_flat,
    input  wire                         valid_in,
    input  wire                         pixel_tlast_in,

    output wire [N_CHANNELS*9*DATA_W-1:0] windows_out_flat,
    output wire                           valid_out
);

    // Line buffers for each channel
    reg [DATA_W-1:0] linebuf0 [0:N_CHANNELS-1][0:IMG_W-1];  // Row r-2
    reg [DATA_W-1:0] linebuf1 [0:N_CHANNELS-1][0:IMG_W-1];  // Row r-1
    
    // Shift registers for each channel (3 columns each)
    reg [DATA_W-1:0] sr0 [0:N_CHANNELS-1][0:2];  // Row r-2: [col-2, col-1, col]
    reg [DATA_W-1:0] sr1 [0:N_CHANNELS-1][0:2];  // Row r-1
    reg [DATA_W-1:0] sr2 [0:N_CHANNELS-1][0:2];  // Row r (current)
    
    // Position counter
    reg [$clog2(IMG_W):0] col_cnt;
    reg [$clog2(IMG_W+1):0] row_cnt;
    
    // Valid register
    reg valid_reg;
    
    integer c, i;
    
    // Initialize all to zero
    initial begin
        for (c = 0; c < N_CHANNELS; c = c + 1) begin
            for (i = 0; i < IMG_W; i = i + 1) begin
                linebuf0[c][i] = 0;
                linebuf1[c][i] = 0;
            end
            for (i = 0; i < 3; i = i + 1) begin
                sr0[c][i] = 0;
                sr1[c][i] = 0;
                sr2[c][i] = 0;
            end
        end
    end
    
    // Main logic
    always @(posedge clk) begin
        if (rst) begin
            col_cnt <= 0;
            row_cnt <= 0;
            valid_reg <= 0;
            
            for (c = 0; c < N_CHANNELS; c = c + 1) begin
                for (i = 0; i < IMG_W; i = i + 1) begin
                    linebuf0[c][i] <= 0;
                    linebuf1[c][i] <= 0;
                end
                for (i = 0; i < 3; i = i + 1) begin
                    sr0[c][i] <= 0;
                    sr1[c][i] <= 0;
                    sr2[c][i] <= 0;
                end
            end
            
        end else if (valid_in) begin
            // Process each channel
            for (c = 0; c < N_CHANNELS; c = c + 1) begin
                // Shift registers horizontally
                sr0[c][2] <= sr0[c][1];
                sr0[c][1] <= sr0[c][0];
                sr0[c][0] <= linebuf0[c][col_cnt];
                
                sr1[c][2] <= sr1[c][1];
                sr1[c][1] <= sr1[c][0];
                sr1[c][0] <= linebuf1[c][col_cnt];
                
                sr2[c][2] <= sr2[c][1];
                sr2[c][1] <= sr2[c][0];
                sr2[c][0] <= pixel_in_flat[(c+1)*DATA_W-1 -: DATA_W];
                
                // Update line buffers
                linebuf0[c][col_cnt] <= linebuf1[c][col_cnt];
                linebuf1[c][col_cnt] <= pixel_in_flat[(c+1)*DATA_W-1 -: DATA_W];
            end
            
            // Update position using TLAST or counter
            if (pixel_tlast_in || col_cnt == IMG_W - 1) begin
                col_cnt <= 0;
                row_cnt <= row_cnt + 1;
            end else begin
                col_cnt <= col_cnt + 1;
            end
            
            // Output valid for ALL input pixels (SAME padding)
            valid_reg <= 1'b1;
            
        end else begin
            valid_reg <= 1'b0;
        end
    end
    
    // Generate window outputs for all channels
    genvar ch;
    generate
        for (ch = 0; ch < N_CHANNELS; ch = ch + 1) begin : GEN_WIN
            // Window order: [2]=oldest/left, [1]=center, [0]=newest/right
            // Output format: top-left to bottom-right, row by row
            assign windows_out_flat[(ch*9+0)*DATA_W +: DATA_W] = sr0[ch][2];  // Row0, Col0 (top-left)
            assign windows_out_flat[(ch*9+1)*DATA_W +: DATA_W] = sr0[ch][1];  // Row0, Col1 (top-center)
            assign windows_out_flat[(ch*9+2)*DATA_W +: DATA_W] = sr0[ch][0];  // Row0, Col2 (top-right)
            assign windows_out_flat[(ch*9+3)*DATA_W +: DATA_W] = sr1[ch][2];  // Row1, Col0 (mid-left)
            assign windows_out_flat[(ch*9+4)*DATA_W +: DATA_W] = sr1[ch][1];  // Row1, Col1 (center)
            assign windows_out_flat[(ch*9+5)*DATA_W +: DATA_W] = sr1[ch][0];  // Row1, Col2 (mid-right)
            assign windows_out_flat[(ch*9+6)*DATA_W +: DATA_W] = sr2[ch][2];  // Row2, Col0 (bot-left)
            assign windows_out_flat[(ch*9+7)*DATA_W +: DATA_W] = sr2[ch][1];  // Row2, Col1 (bot-center)
            assign windows_out_flat[(ch*9+8)*DATA_W +: DATA_W] = sr2[ch][0];  // Row2, Col2 (bot-right)
        end
    endgenerate
    
    assign valid_out = valid_reg;

endmodule
