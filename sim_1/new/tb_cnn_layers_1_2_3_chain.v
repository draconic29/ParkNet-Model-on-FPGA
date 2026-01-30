`timescale 1ns/1ps

module tb_cnn_layers_1_2_3_chain;

    // --- 1. CẤU HÌNH ---
    parameter IMG_W = 64;            
    parameter TOTAL_INPUT_PIXELS = IMG_W * IMG_W; // 4096 pixel
    // Output L3: 64 filters * 4 bit = 256 bit
    parameter L3_OUT_WIDTH = 256; 

    // --- 2. TÍN HIỆU ---
    reg clk;
    reg rst;
    reg [23:0] pixel_in_rgb;
    reg        pixel_valid_in;
    reg        pixel_tlast_in;

    wire [L3_OUT_WIDTH-1:0] pixel_out_L3; 
    wire                    valid_out_L3;
    wire                    tlast_out_L3;

    reg [23:0] img_mem [0:TOTAL_INPUT_PIXELS-1]; 
    integer outfile;
    integer i;

    // --- 3. DUT (Device Under Test) ---
    // Gọi module chain vừa tạo ở trên
    cnn_layers_1_2_3_chain DUT (
        .clk(clk),
        .rst(rst),
        .pixel_in_rgb(pixel_in_rgb),
        .pixel_valid_in(pixel_valid_in),
        .pixel_tlast_in(pixel_tlast_in),
        .pixel_out_L3(pixel_out_L3),
        .valid_out_L3(valid_out_L3),
        .tlast_out_L3(tlast_out_L3)
    );

    // --- 4. CLOCK ---
    always #1 clk = ~clk;

    // --- 5. MAIN ---
    initial begin
        clk = 0;
        rst = 1;  
        pixel_in_rgb   = 0;
        pixel_valid_in = 0;
        pixel_tlast_in = 0;

        // File output cuối cùng để so sánh với Classifier
        outfile = $fopen("output_chain_L123.txt", "w");

        // Load image từ batch_test.py
        $readmemh("input_image.txt", img_mem); 

        // Reset sequence
        #100;        
        rst = 0;   
        #20;

        $display("🚀 BẮT ĐẦU MÔ PHỎNG CHUỖI LAYER 1-2-3...");
        $display("   - Input: 64x64 RGB");
        $display("   - Output Expected: 6x6 x 64 channels");

        // Gửi 4096 pixel liên tục
        for (i = 0; i < TOTAL_INPUT_PIXELS; i = i + 1) begin
            pixel_in_rgb   <= img_mem[i];
            pixel_valid_in <= 1'b1;
            
            // TLAST ở cuối mỗi hàng (cột 63)
            if ((i % IMG_W) == (IMG_W - 1)) 
                pixel_tlast_in <= 1'b1;
            else 
                pixel_tlast_in <= 1'b0;

            @(posedge clk); 
        end

        // Kết thúc gửi
        pixel_valid_in <= 0;
        pixel_tlast_in <= 0;
        pixel_in_rgb   <= 0;

        // Chờ kết quả
        // Chuỗi 3 lớp có độ trễ (latency) tích lũy khá lớn
        // L1 (~2 dòng) + L2 (~2 dòng) + L3 (~2 dòng) + Pipeline delays
        $display("⏳ Đang chờ xử lý pipeline...");
        #50000; 
        
        $display("🏁 HOÀN TẤT. Kiểm tra file 'output_chain_L123.txt'");
        $fclose(outfile);
        $finish;
    end

    // Monitor: Ghi kết quả ra file
    always @(posedge clk) begin
        if (valid_out_L3) begin
            $fwrite(outfile, "%h\n", pixel_out_L3);
        end
    end

endmodule