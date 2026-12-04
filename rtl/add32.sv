module add32 (
    input wire clock,
    input wire [31:0] a,
    input wire [31:0] b,
    output reg [31:0] result
);
    always @(posedge clock)
        result <= a + b;
endmodule
