`timescale 1ns/1ps

module tb_cnn_layer2;

    // --- 1. CẤU HÌNH INPUT CHO LAYER 2 ---
    // Input của Layer 2 là Output của Layer 1 (Sau Pool 2x2)
    // Với SAME padding: 64/2 = 32x32
    parameter IMG_W = 32;          
    parameter TOTAL_PIXELS = IMG_W * IMG_W; // 1024 pixel
    parameter N_INPUTS = 32;       // 32 kênh vào
    parameter N_FILTERS = 64;      // 64 kênh ra
    parameter DATA_W = 4;

    // --- 2. TÍN HIỆU ---
    reg clk;
    reg rst;
    
    // Input bus (128-bit: 32 kênh * 4 bit)
    reg [N_INPUTS*DATA_W-1:0] pixel_in_flat;
    reg                       pixel_valid_in;
    reg                       pixel_tlast_in;

    // Output bus (256-bit: 64 kênh * 4 bit)
    wire [N_FILTERS*DATA_W-1:0] pixel_out;
    wire                        valid_out;
    wire                        tlast_out;

    // Bộ nhớ chứa dữ liệu từ Layer 1
    // Mỗi dòng trong file log là 32 ký tự Hex = 128 bit
    reg [127:0] layer1_data [0:TOTAL_PIXELS-1];
    
    integer outfile;
    integer i;

    // --- 3. GỌI MODULE LAYER 2 (DUT) ---
    cnn_layer2_top #(
        .IMG_W(32),       // SAME padding: 64/2 = 32
        .CONV_OUT_W(32),  // SAME padding: giữ nguyên kích thước
        .N_INPUTS(32),
        .N_FILTERS(64),
        .DATA_W(4),
        .WEIGHT_W(4)
    ) DUT (
        .clk(clk),
        .rst(rst),
        .pixel_in_flat(pixel_in_flat),
        .pixel_valid_in(pixel_valid_in),
        .pixel_tlast_in(pixel_tlast_in),
        .pixel_out(pixel_out),
        .valid_out(valid_out),
        .tlast_out(tlast_out)
    );

    // --- 4. CLOCK ---
    always #1 clk = ~clk;

    // --- 5. QUÁ TRÌNH TEST ---
    initial begin
        clk = 0;
        rst = 1;
        pixel_in_flat = 0;
        pixel_valid_in = 0;
        pixel_tlast_in = 0;
        
        outfile = $fopen("output_layer2.txt", "w");

        // ĐỌC FILE KẾT QUẢ CỦA LỚP 1
        // Đảm bảo file này nằm đúng chỗ trong thư mục simulation
        // Nếu file trước thiếu 1 dòng (960), Verilog sẽ tự điền 0 hoặc x vào dòng 961
        $readmemh("output_layer1.txt", layer1_data);
        
        #100;
        rst = 0;
        #20;

        $display("🚀 BẮT ĐẦU TEST RIÊNG LAYER 2...");
        $display("📥 Đọc dữ liệu từ output_layer1.txt (128-bit/dòng)");

        // Gửi 961 pixel
        for (i = 0; i < TOTAL_PIXELS; i = i + 1) begin
            // Lấy dữ liệu từ mảng memory đưa lên dây
            pixel_in_flat  <= layer1_data[i];
            pixel_valid_in <= 1'b1;
            
            // TLAST bật ở cuối hàng (cột 30) vì ảnh rộng 31
            if ((i % IMG_W) == (IMG_W - 1))
                pixel_tlast_in <= 1'b1;
            else
                pixel_tlast_in <= 1'b0;

            @(posedge clk);
        end

        // Kết thúc gửi
        pixel_valid_in <= 0;
        pixel_tlast_in <= 0;
        pixel_in_flat  <= 0;

        // Chờ kết quả
        // Layer 2 chạy nhanh hơn nhiều vì ảnh nhỏ (31x31)
        // Chỉ cần khoảng 20-30 us là xong
        #30000; 
        
        $display("🏁 HOÀN TẤT. Kiểm tra file 'output_layer2.txt'");
        $fclose(outfile);
        $finish;
    end

    // Monitor Output
    always @(posedge clk) begin
        if (valid_out) begin
            $fwrite(outfile, "%h\n", pixel_out);
        end
    end

endmodule