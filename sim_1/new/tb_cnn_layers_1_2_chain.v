`timescale 1ns/1ps

module tb_cnn_layers_1_2_chain;

    // --- 1. CẤU HÌNH ---
    parameter IMG_W = 64;           
    parameter TOTAL_INPUT_PIXELS = IMG_W * IMG_W; // 4096 pixel
    parameter L2_OUT_WIDTH = 256; 

    // --- 2. TÍN HIỆU ---
    reg clk;
    reg rst;
    reg [23:0] pixel_in_rgb;
    reg        pixel_valid_in;
    reg        pixel_tlast_in;

    wire [L2_OUT_WIDTH-1:0] pixel_out_L2; 
    wire                    valid_out_L2;
    wire                    tlast_out_L2;

    reg [23:0] img_mem [0:TOTAL_INPUT_PIXELS-1]; 
    integer outfile;
    integer i;

    // --- 3. DUT ---
    cnn_layer1_2_chain DUT (
        .clk(clk),
        .rst(rst),
        .pixel_in_rgb(pixel_in_rgb),
        .pixel_valid_in(pixel_valid_in),
        .pixel_tlast_in(pixel_tlast_in),
        .pixel_out_L2(pixel_out_L2),
        .valid_out_L2(valid_out_L2),
        .tlast_out_L2(tlast_out_L2)
    );

    // --- 4. CLOCK ---
    always #1 clk = ~clk;

    // --- 5. MAIN ---
    initial begin
        clk = 0;
        rst = 1;  // giữ reset ban đầu
        pixel_in_rgb   = 0;
        pixel_valid_in = 0;
        pixel_tlast_in = 0;

        outfile = $fopen("output_L1_L2.txt", "w");

        // Đọc file ảnh 64x64 (hex)
        $readmemh("input_image.txt", img_mem);

        // Giải phóng reset sau vài chu kỳ
        #5;        // đợi vài chu kỳ giả lập
        rst = 0;   // de-assert reset

        // Đồng bộ xung clock trước khi bắt đầu gửi
        @(posedge clk);

        $display("🚀 BẮT ĐẦU MÔ PHỎNG VỚI ẢNH THỰC TẾ (image_64x64.mem)...");

        // Gửi 4096 pixel liên tục vào DUT
        for (i = 0; i < TOTAL_INPUT_PIXELS; i = i + 1) begin
            pixel_in_rgb   <= img_mem[i];
            pixel_valid_in <= 1'b1;
            
            // Đánh dấu TLAST ở cuối mỗi hàng
            if ((i % IMG_W) == (IMG_W - 1)) 
                pixel_tlast_in <= 1'b1;
            else 
                pixel_tlast_in <= 1'b0;

            @(posedge clk); 
        end

        // Kết thúc gửi: tắt tín hiệu valid
        pixel_valid_in <= 0;
        pixel_tlast_in <= 0;
        pixel_in_rgb   <= 0;

        // Chờ kết quả: Layer 2 có độ trễ lớn nên chờ đủ lâu
        #2000000; 
        
        $display("🏁 HOÀN TẤT.");
        $fclose(outfile);
        $finish;
    end

    // Monitor: ghi kết quả ra file mỗi khi valid_out_L2 = 1
    always @(posedge clk) begin
        if (valid_out_L2) begin
            $fwrite(outfile, "%h\n", pixel_out_L2);
        end
    end

endmodule
