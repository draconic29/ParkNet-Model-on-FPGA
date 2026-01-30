`timescale 1ns/1ps

module tb_cnn_layer3;

    // --- 1. CẤU HÌNH INPUT CHO LAYER 3 ---
    // Input của Layer 3 là Output của Layer 2 (Sau Pool 2x2)
    // Với SAME padding: 32/2 = 16x16
    parameter IMG_W        = 16;           
    parameter TOTAL_PIXELS = IMG_W * IMG_W; // 16*16 = 256 pixel
    parameter N_INPUTS     = 64;           // 64 kênh vào (từ Layer 2)
    parameter N_FILTERS    = 64;           // 64 kênh ra (Layer 3)
    parameter DATA_W       = 4;

    // --- 2. TÍN HIỆU ---
    reg clk;
    reg rst;
    
    // Input bus (256-bit: 64 kênh * 4 bit)
    // [LƯU Ý] Bus này rộng gấp đôi so với Layer 2
    reg [N_INPUTS*DATA_W-1:0] pixel_in_flat;
    reg                       pixel_valid_in;
    reg                       pixel_tlast_in;

    // Output bus (256-bit: 64 kênh * 4 bit)
    wire [N_FILTERS*DATA_W-1:0] pixel_out;
    wire                        valid_out;
    wire                        tlast_out;

    // Bộ nhớ chứa dữ liệu từ Layer 2
    // Mỗi dòng trong file log Layer 2 là 64 ký tự Hex = 256 bit
    reg [255:0] layer2_data [0:TOTAL_PIXELS-1];
    
    integer outfile;
    integer i;

    // --- 3. GỌI MODULE LAYER 3 (DUT) ---
    // Hãy đảm bảo bạn đã tạo file cnn_layer3_top.v với tham số tương ứng
    cnn_layer3_top #(
        .IMG_W(16),       // SAME padding: 32/2 = 16
        .CONV_OUT_W(16),  // SAME padding: giữ nguyên kích thước
        .N_INPUTS(64),    // 64 kênh vào
        .N_FILTERS(64),   // 64 kênh ra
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
        
        outfile = $fopen("output_layer3.txt", "w");

        // ĐỌC FILE KẾT QUẢ CỦA LỚP 2
        // File này phải chứa 196 dòng, mỗi dòng 64 ký tự Hex
        $readmemh("output_layer2.txt", layer2_data);
        
        #100;
        rst = 0;
        #20;

        $display("🚀 BẮT ĐẦU TEST RIÊNG LAYER 3...");
        $display("📥 Đọc dữ liệu từ output_layer2.txt (256-bit/dòng, 196 dòng)");

        // Gửi 196 pixel
        for (i = 0; i < TOTAL_PIXELS; i = i + 1) begin
            // Lấy dữ liệu 256-bit đưa lên dây
            pixel_in_flat  <= layer2_data[i];
            pixel_valid_in <= 1'b1;
            
            // TLAST bật ở cuối hàng (cột 13) vì ảnh rộng 14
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
        // Layer 3 xử lý ảnh rất nhỏ (14x14) nên chạy rất nhanh
        #10000; 
        
        $display("🏁 HOÀN TẤT LAYER 3. Kiểm tra file 'output_layer3.txt'");
        $fclose(outfile);
        $finish;
    end

    // Monitor Output
    always @(posedge clk) begin
        if (valid_out) begin
            // Ghi ra file để dùng cho Classifier
            $fwrite(outfile, "%h\n", pixel_out);
        end
    end

endmodule