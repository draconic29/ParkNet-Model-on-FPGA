`timescale 1ns/1ps

//=============================================================================
// Testbench: tb_parknet_top
// Description: Testbench cho toàn bộ ParkNet (CNN + Classifier)
//=============================================================================

module tb_parknet_top;

    // =========================================================================
    // PARAMETERS
    // =========================================================================
    parameter IMG_W = 64;
    parameter IMG_H = 64;
    parameter TOTAL_PIXELS = IMG_W * IMG_H;  // 4096
    parameter CLK_PERIOD = 2;  // 2ns -> 500MHz
    
    // =========================================================================
    // SIGNALS
    // =========================================================================
    reg clk;
    reg rst;
    
    // Input
    reg [23:0] pixel_in_rgb;
    reg        pixel_valid_in;
    reg        pixel_tlast_in;
    
    // Output
    wire        predicted_class;
    wire signed [15:0] score_class0;
    wire signed [15:0] score_class1;
    wire        result_valid;
    
    // Debug
    wire        cnn_layer3_valid;
    wire [255:0] cnn_layer3_data;
    
    // Test memory
    reg [23:0] img_mem [0:TOTAL_PIXELS-1];
    
    // File handles
    integer outfile;
    integer i;
    
    // =========================================================================
    // DUT INSTANTIATION
    // =========================================================================
    parknet_top DUT (
        .clk(clk),
        .rst(rst),
        .pixel_in_rgb(pixel_in_rgb),
        .pixel_valid_in(pixel_valid_in),
        .pixel_tlast_in(pixel_tlast_in),
        .predicted_class(predicted_class),
        .score_class0(score_class0),
        .score_class1(score_class1),
        .result_valid(result_valid),
        .cnn_layer3_valid(cnn_layer3_valid),
        .cnn_layer3_data(cnn_layer3_data)
    );
    
    // =========================================================================
    // CLOCK GENERATION
    // =========================================================================
    always #(CLK_PERIOD/2) clk = ~clk;
    
    // =========================================================================
    // TEST SEQUENCE
    // =========================================================================
    initial begin
        // Initialize
        clk = 0;
        rst = 1;
        pixel_in_rgb = 0;
        pixel_valid_in = 0;
        pixel_tlast_in = 0;
        
        // Open output file
        outfile = $fopen("parknet_results.txt", "w");
        
        // Load test image
        // File format: 1 line = 1 pixel (24-bit hex RGB)
        // Tên file phải khớp với output từ batch_test.py
        $readmemh("input_image.txt", img_mem);
        
        // Reset sequence
        $display("========================================");
        $display("  ParkNet FPGA Testbench");
        $display("========================================");
        $display("⏳ Resetting system...");
        #100;
        rst = 0;
        #20;
        
        // Start test
        $display("Starting inference with 64x64 RGB image...");
        $display("   Total pixels: %0d", TOTAL_PIXELS);
        
        // Debug: show first few pixels
        $display("   First 5 input pixels:");
        for (i = 0; i < 5; i = i + 1) begin
            $display("   Pixel[%0d] = %h", i, img_mem[i]);
        end
        $display("");
        
        // Feed image pixels
        for (i = 0; i < TOTAL_PIXELS; i = i + 1) begin
            pixel_in_rgb   <= img_mem[i];
            pixel_valid_in <= 1'b1;
            
            // TLAST at end of each row
            if ((i % IMG_W) == (IMG_W - 1))
                pixel_tlast_in <= 1'b1;
            else
                pixel_tlast_in <= 1'b0;
            
            @(posedge clk);
        end
        
        // Stop input
        pixel_valid_in <= 0;
        pixel_tlast_in <= 0;
        pixel_in_rgb   <= 0;
        
        $display("✅ All pixels sent. Waiting for result...");
        
        // Wait for result
        // Estimated latency: 
        // - CNN layers: ~5000 cycles
        // - FC layers: ~300 cycles
        #100000;
        
        $display("");
        $display("========================================");
        $display("  INFERENCE COMPLETE");
        $display("========================================");
        
        $fclose(outfile);
        $finish;
    end
    
    // =========================================================================
    // MONITOR CNN LAYER 3 OUTPUT
    // =========================================================================
    integer l3_pixel_count = 0;
    
    always @(posedge clk) begin
        if (cnn_layer3_valid) begin
            l3_pixel_count <= l3_pixel_count + 1;
            
            // Log every 10th pixel to avoid flooding
            if (l3_pixel_count % 10 == 0) begin
                $display("  [L3] Pixel %0d: %h", l3_pixel_count, cnn_layer3_data[31:0]);
            end
        end
    end
    
    // =========================================================================
    // MONITOR FINAL RESULT
    // =========================================================================
    always @(posedge clk) begin
        if (result_valid) begin
            $display("");
            $display("🎯 CLASSIFICATION RESULT:");
            $display("   Score Class 0 (Empty):    %0d", score_class0);
            $display("   Score Class 1 (Occupied): %0d", score_class1);
            $display("");
            
            if (predicted_class == 1'b0)
                $display("   >>> PREDICTED: CLASS 0 (EMPTY) <<<");
            else
                $display("   >>> PREDICTED: CLASS 1 (OCCUPIED) <<<");
            
            $display("");
            
            // Write to file
            $fwrite(outfile, "Score Class 0: %0d\n", score_class0);
            $fwrite(outfile, "Score Class 1: %0d\n", score_class1);
            $fwrite(outfile, "Predicted Class: %0d\n", predicted_class);
        end
    end
    
    // =========================================================================
    // TIMEOUT WATCHDOG
    // =========================================================================
    initial begin
        #500000;  // 500us timeout
        $display("");
        $display("⚠️  TIMEOUT: No result received within expected time!");
        $display("    Check pipeline delays and state machines.");
        $fclose(outfile);
        $finish;
    end

endmodule
