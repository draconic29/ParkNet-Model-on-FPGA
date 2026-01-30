`timescale 1ns/1ps

//=============================================================================
// Module: fc_buffer
// Description: Buffer để tích lũy toàn bộ features từ CNN layer cuối
//              trước khi đưa vào Fully Connected layer
//
// Input:  Streaming data từ Layer 3 (8x8 = 64 pixels, mỗi pixel 64 channels x 4-bit)
// Output: Flattened vector 4096 x 4-bit khi hoàn tất thu thập
//=============================================================================

module fc_buffer #(
    parameter IMG_W       = 8,      // Chiều rộng feature map (sau 3 lần pooling với padding=1)
    parameter IMG_H       = 8,      // Chiều cao feature map
    parameter N_CHANNELS  = 64,     // Số kênh
    parameter DATA_W      = 4,      // Độ rộng mỗi giá trị (4-bit quantized)
    parameter TOTAL_SIZE  = IMG_W * IMG_H * N_CHANNELS  // 8*8*64 = 4096
)(
    input  wire clk,
    input  wire rst,
    
    // Input streaming interface (từ Layer 3)
    input  wire [N_CHANNELS*DATA_W-1:0] pixel_in,    // 256-bit (64 channels x 4-bit)
    input  wire                         valid_in,
    input  wire                         tlast_in,     // End of frame (không dùng nhưng giữ để tương thích)
    
    // Output interface (đến FC layer)
    output reg  [TOTAL_SIZE*DATA_W-1:0] features_out, // 16384-bit (4096 x 4-bit)
    output reg                          features_valid,
    output reg                          features_ready  // Buffer sẵn sàng nhận data mới
);

    // =========================================================================
    // LOCAL PARAMETERS
    // =========================================================================
    localparam PIXELS_PER_FRAME = IMG_W * IMG_H;  // 36 pixels
    localparam PIXEL_WIDTH = N_CHANNELS * DATA_W; // 256 bits per pixel
    
    // =========================================================================
    // INTERNAL SIGNALS
    // =========================================================================
    reg [PIXEL_WIDTH-1:0] buffer [0:PIXELS_PER_FRAME-1];  // 36 x 256-bit
    reg [$clog2(PIXELS_PER_FRAME):0] pixel_cnt;
    reg buffer_full;
    
    // State machine
    localparam IDLE      = 2'b00;
    localparam COLLECT   = 2'b01;
    localparam OUTPUT    = 2'b10;
    
    reg [1:0] state;
    
    integer i;
    
    // =========================================================================
    // MAIN STATE MACHINE
    // =========================================================================
    always @(posedge clk) begin
        if (rst) begin
            state          <= IDLE;
            pixel_cnt      <= 0;
            buffer_full    <= 0;
            features_valid <= 0;
            features_ready <= 1;
            features_out   <= 0;
            
            for (i = 0; i < PIXELS_PER_FRAME; i = i + 1) begin
                buffer[i] <= 0;
            end
            
        end else begin
            case (state)
                // ---------------------------------------------------------
                // IDLE: Chờ data đầu tiên
                // ---------------------------------------------------------
                IDLE: begin
                    features_valid <= 0;
                    features_ready <= 1;
                    pixel_cnt      <= 0;
                    
                    if (valid_in) begin
                        buffer[0] <= pixel_in;
                        pixel_cnt <= 1;
                        state     <= COLLECT;
                    end
                end
                
                // ---------------------------------------------------------
                // COLLECT: Thu thập 64 pixels (8x8)
                // ---------------------------------------------------------
                COLLECT: begin
                    features_valid <= 0;
                    
                    if (valid_in) begin
                        buffer[pixel_cnt] <= pixel_in;
                        
                        if (pixel_cnt == PIXELS_PER_FRAME - 1) begin
                            // Đã nhận đủ 64 pixels (8x8)
                            pixel_cnt <= 0;
                            state     <= OUTPUT;
                        end else begin
                            pixel_cnt <= pixel_cnt + 1;
                        end
                    end
                end
                
                // ---------------------------------------------------------
                // OUTPUT: Xuất toàn bộ features
                // ---------------------------------------------------------
                OUTPUT: begin
                    // Pack buffer vào output vector
                    // Thứ tự: buffer[0] ở LSB, buffer[63] ở MSB
                    for (i = 0; i < PIXELS_PER_FRAME; i = i + 1) begin
                        features_out[i*PIXEL_WIDTH +: PIXEL_WIDTH] <= buffer[i];
                    end
                    
                    features_valid <= 1;
                    features_ready <= 0;  // Không nhận data mới khi đang output
                    
                    // Chuyển về IDLE sau 1 cycle
                    state <= IDLE;
                end
                
                default: state <= IDLE;
            endcase
        end
    end

endmodule
