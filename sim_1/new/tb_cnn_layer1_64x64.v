`timescale 1ns/1ps

module tb_cnn_layer1;

    // --- 1. CẤU HÌNH KÍCH THƯỚC 64x64 ---
    parameter IMG_W = 64;           // Ảnh đầu vào 64x64
    parameter CONV_OUT_W = 64;      // Kích thước sau Conv (SAME Padding với padding=1)
    parameter TOTAL_PIXELS = IMG_W * IMG_W; // 4096
    
    // --- 2. KHAI BÁO TÍN HIỆU ---
    reg clk;
    reg rst;
    
    reg [23:0] pixel_in_rgb;
    reg        pixel_valid_in;
    reg        pixel_tlast_in;

    wire [127:0] pixel_out; 
    wire         valid_out;
    wire         tlast_out;

    // Bộ nhớ chứa ảnh (64x64 = 4096 dòng)
    reg [23:0] img_mem [0:TOTAL_PIXELS-1]; 
    
    integer outfile;
    integer i;

    // --- 3. KHỞI TẠO DUT VỚI THAM SỐ MỚI ---
    cnn_layer1_top #(
        .IMG_W(IMG_W),            // Truyền 64 vào module con
        .CONV_OUT_W(CONV_OUT_W)   // Truyền 62 vào module con
    ) DUT (
        .clk(clk),
        .rst(rst),
        .pixel_in_rgb(pixel_in_rgb),
        .pixel_valid_in(pixel_valid_in),
        .pixel_tlast_in(pixel_tlast_in),
        .pixel_out(pixel_out),
        .valid_out(valid_out),
        .tlast_out(tlast_out)
    );

    // --- 4. TẠO CLOCK ---
    always #1 clk = ~clk;

    // --- 5. QUÁ TRÌNH MÔ PHỎNG ---
    initial begin
        clk = 0;
        rst = 1;
        pixel_in_rgb = 0;
        pixel_valid_in = 0;
        pixel_tlast_in = 0;

        outfile = $fopen("output_layer1.txt", "w");

        // Đọc file ảnh 64x64
        // File này phải nằm trong thư mục: .sim/sim_1/behav/xsim/
        $readmemh("input_image.txt", img_mem);
        
        #100;
        rst = 0;
        #20;

        $display("🚀 BẮT ĐẦU MÔ PHỎNG VỚI ẢNH 64x64...");

        // Vòng lặp gửi 4096 pixel
        for (i = 0; i < TOTAL_PIXELS; i = i + 1) begin
            pixel_in_rgb   <= img_mem[i];
            pixel_valid_in <= 1'b1;
            
            // TLAST bật khi hết hàng (cột 63)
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

        // Chờ dữ liệu ra hết
        #2000; 
        
        $display("🏁 HOÀN TẤT. Kiểm tra output_layer1.txt");
        $fclose(outfile);
        $finish;
    end

    // Monitor kết quả
    always @(posedge clk) begin
        if (valid_out) begin
            $fwrite(outfile, "%h\n", pixel_out); // Ghi Hex thuần túy để dễ check sau này
        end
    end

endmodule