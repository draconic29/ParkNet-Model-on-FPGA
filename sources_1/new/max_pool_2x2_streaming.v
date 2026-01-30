`timescale 1ns/1ps

module max_pool_2x2_streaming #(
    parameter DATA_W   = 4, 
    parameter IMG_W_IN = 62 
)
(
    input  wire clk,
    input  wire rst,
    input  wire end_of_line_in, // Cổng này để không, KHÔNG DÙNG ĐẾN
    input  wire [DATA_W-1:0] pixel_in,
    input  wire valid_in,
    output wire [DATA_W-1:0] pixel_out,
    output wire valid_out,
    output wire pixel_tlast_out
);

    localparam IMG_W_OUT = IMG_W_IN / 2; 

    // Bộ nhớ đệm và thanh ghi
    reg [DATA_W-1:0] line_buf [0:IMG_W_OUT-1];
    reg [DATA_W-1:0] temp_max_col; 
    
    // Bộ đếm vị trí
    reg [$clog2(IMG_W_IN):0]  x_cnt; 
    reg                       row_is_odd;
    reg [$clog2(IMG_W_OUT):0] out_ptr;
    
    reg [DATA_W-1:0] out_reg;
    reg valid_reg;
    reg tlast_reg;

    // Biến tạm cho logic tổ hợp
    reg [DATA_W-1:0] current_h_max;
    reg [DATA_W-1:0] prev_val;
    
    // Reset bộ nhớ
    integer i;
    initial begin
        for (i = 0; i < IMG_W_OUT; i = i + 1) line_buf[i] = 0;
    end

    always @(posedge clk) begin
        if (rst) begin
            x_cnt        <= 0;
            row_is_odd   <= 0;
            out_ptr      <= 0;
            valid_reg    <= 0;
            tlast_reg    <= 0;
            out_reg      <= 0;
            temp_max_col <= 0;
            for (i = 0; i < IMG_W_OUT; i = i + 1) line_buf[i] <= 0;
        end else begin
            valid_reg <= 0;
            tlast_reg <= 0;

            if (valid_in) begin
                // --- LOGIC MAX POOL ---
                if (x_cnt[0] == 1'b0) begin 
                    // Cột Chẵn
                    temp_max_col <= pixel_in;
                end else begin 
                    // Cột Lẻ
                    if (pixel_in > temp_max_col) current_h_max = pixel_in;
                    else                         current_h_max = temp_max_col;

                    if (row_is_odd == 1'b0) begin 
                        // Hàng Chẵn: Ghi buffer
                        line_buf[out_ptr] <= current_h_max;
                    end else begin 
                        // Hàng Lẻ: So sánh và xuất
                        prev_val = line_buf[out_ptr];
                        
                        if (current_h_max > prev_val) out_reg <= current_h_max;
                        else                          out_reg <= prev_val;
                        
                        valid_reg <= 1'b1;
                        
                        // Sinh TLAST mới
                        if (out_ptr == IMG_W_OUT - 1) tlast_reg <= 1'b1;
                    end
                    
                    if (out_ptr == IMG_W_OUT - 1) out_ptr <= 0;
                    else out_ptr <= out_ptr + 1;
                end

                // --- TỰ QUẢN LÝ COUNTER ---
                if (x_cnt == IMG_W_IN - 1) begin
                    x_cnt <= 0;
                    row_is_odd <= ~row_is_odd;
                    // Reset out_ptr đặc biệt cho trường hợp width lẻ (như Layer 2)
                    if (x_cnt[0] == 1'b0) out_ptr <= 0; 
                end else begin
                    x_cnt <= x_cnt + 1;
                end
            end 
            
            // [ĐÃ XOÁ]: Đoạn code if (end_of_line_in) gây lỗi timing đã bị loại bỏ hoàn toàn.
        end
    end

    assign pixel_out       = out_reg;
    assign valid_out       = valid_reg;
    assign pixel_tlast_out = tlast_reg;

endmodule