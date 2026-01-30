`timescale 1ns/1ps

//=============================================================================
// Testbench: tb_classifier
// Description: Test riêng Classifier (FC Buffer + FC1 + FC2)
//              Sử dụng output từ CNN Layer 3 đã save
//=============================================================================

module tb_classifier;

    // =========================================================================
    // PARAMETERS (với padding=1: 64->32->16->8)
    // =========================================================================
    parameter IMG_W = 8;
    parameter IMG_H = 8;
    parameter N_CHANNELS = 64;
    parameter TOTAL_PIXELS = IMG_W * IMG_H;  // 64
    parameter DATA_W = 4;
    
    // =========================================================================
    // SIGNALS
    // =========================================================================
    reg clk;
    reg rst;
    
    // Input (from CNN Layer 3)
    reg [N_CHANNELS*DATA_W-1:0] pixel_in;  // 256-bit
    reg                         valid_in;
    reg                         tlast_in;
    
    // Output
    wire                         predicted_class;
    wire signed [15:0]           score_class0;
    wire signed [15:0]           score_class1;
    wire                         valid_out;
    
    // Test data
    reg [255:0] layer3_data [0:TOTAL_PIXELS-1];
    
    integer i;
    integer result_file;
    
    // =========================================================================
    // DUT
    // =========================================================================
    classifier_top #(
        .IMG_W(IMG_W),
        .IMG_H(IMG_H),
        .N_CHANNELS(N_CHANNELS),
        .DATA_W(DATA_W),
        .FC1_OUT(128),
        .NUM_CLASSES(2)
    ) DUT (
        .clk(clk),
        .rst(rst),
        .pixel_in(pixel_in),
        .valid_in(valid_in),
        .tlast_in(tlast_in),
        .predicted_class(predicted_class),
        .score_class0(score_class0),
        .score_class1(score_class1),
        .valid_out(valid_out)
    );
    
    // =========================================================================
    // CLOCK
    // =========================================================================
    always #1 clk = ~clk;
    
    // =========================================================================
    // TEST SEQUENCE
    // =========================================================================
    initial begin
        clk = 0;
        rst = 1;
        pixel_in = 0;
        valid_in = 0;
        tlast_in = 0;
        
        // Load Layer 3 output (nếu có)
        // File format: 36 lines, mỗi line 64 hex chars (256-bit)
        // $readmemh("output_chain_L123.txt", layer3_data);
        
        // Load từ file layer3 output (golden reference)
        $readmemh("golden_layer3.txt", layer3_data);
        
        // Open result file
        result_file = $fopen("parknet_results.txt", "w");
        
        #100;
        rst = 0;
        #20;
        
        $display("========================================");
        $display("  Classifier Testbench");
        $display("========================================");
        $display("Sending %0d pixels (8x8 feature map)...", TOTAL_PIXELS);
        
        // Send 36 pixels
        for (i = 0; i < TOTAL_PIXELS; i = i + 1) begin
            pixel_in  <= layer3_data[i];
            valid_in  <= 1'b1;
            
            // TLAST at end of each row
            if ((i % IMG_W) == (IMG_W - 1))
                tlast_in <= 1'b1;
            else
                tlast_in <= 1'b0;
            
            @(posedge clk);
        end
        
        valid_in <= 0;
        tlast_in <= 0;
        
        $display("✅ All pixels sent. Waiting for result...");
        
        // Wait for FC computation
        // FC1: 128 cycles (1 neuron per cycle)
        // FC2: 2 cycles
        // Total: ~200 cycles
        #1000;
        
        $display("");
        $display("========================================");
        $finish;
    end
    
    // =========================================================================
    // MONITOR
    // =========================================================================
    always @(posedge clk) begin
        if (valid_out) begin
            $display("");
            $display("CLASSIFICATION RESULT:");
            $display("   Score Class 0: %0d", score_class0);
            $display("   Score Class 1: %0d", score_class1);
            $display("   Predicted: CLASS %0d", predicted_class);
            $display("");
            
            // Ghi ra file để compare_single_test.py đọc được
            $fwrite(result_file, "Score Class 0: %0d\n", score_class0);
            $fwrite(result_file, "Score Class 1: %0d\n", score_class1);
            $fwrite(result_file, "Predicted Class: %0d\n", predicted_class);
            $fclose(result_file);
        end
    end

endmodule
