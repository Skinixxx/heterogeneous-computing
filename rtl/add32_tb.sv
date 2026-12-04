`timescale 1ns/1ps

module add32_tb;
    reg clock = 0;
    reg [31:0] a, b;
    wire [31:0] result;
    integer read_count;

    add32 dut(clock, a, b, result);

    initial begin
        // Icarus Verilog использует этот дескриптор для stdin.
        read_count = $fscanf(32'h8000_0000, "%h %h", a, b);
        while (read_count == 2) begin
            #1 clock = 1;
            #1 $display("%08h", result);
            clock = 0;
            read_count = $fscanf(32'h8000_0000, "%h %h", a, b);
        end
        if (!$feof(32'h8000_0000)) $fatal(1, "Invalid input pair");
    end
endmodule
