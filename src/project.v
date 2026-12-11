`default_nettype none

module tt_um_vector_sfu (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);

  localparam [2:0] OP_RELU       = 3'd0;
  localparam [2:0] OP_LEAKY_RELU = 3'd1;
  localparam [2:0] OP_SILU       = 3'd2;
  localparam [2:0] OP_MAXPOOL    = 3'd3;
  localparam [2:0] OP_AVGPOOL    = 3'd4;
  localparam [2:0] OP_EW_ADD     = 3'd5;
  localparam [2:0] OP_EW_MUL     = 3'd6;
  localparam [2:0] OP_OZAKI_ACC  = 3'd7;

  wire [2:0] sfu_op     = ui_in[2:0];
  wire [1:0] shift_cfg  = ui_in[4:3];
  wire       bus_dir    = ui_in[5];
  wire       bus_strobe = ui_in[6];
  wire       sfu_start  = ui_in[7];

  reg signed [15:0] op_a;
  reg signed [15:0] op_b;
  reg signed [23:0] acc24;
  reg signed [31:0] mul_acc;
  reg [15:0]        mul_b;
  reg [7:0]         y_int8;
  reg [3:0]         argmax_idx;
  reg [3:0]         pool_cnt;
  reg [3:0]         mul_cnt;
  reg [1:0]         wr_idx;
  reg [1:0]         rd_idx;
  reg               pool_init;
  reg               sfu_busy;
  reg               silu_mode;
  reg               sfu_valid;
  reg               sfu_sat;
  reg               bus_strobe_d;
  reg               sfu_start_d;

  wire bus_strobe_rise = bus_strobe && !bus_strobe_d;
  wire sfu_start_rise  = sfu_start && !sfu_start_d;

  wire [3:0] rsh = (shift_cfg == 2'd0) ? 4'd4 :
                   (shift_cfg == 2'd1) ? 4'd6 :
                   (shift_cfg == 2'd2) ? 4'd8 : 4'd10;

  wire signed [15:0] sig_raw = 16'sd128 + {{3{op_a[15]}}, op_a[15:3]};
  wire [7:0]         sig_8   = (sig_raw < 16'sd0) ? 8'd0 :
                               (sig_raw > 16'sd255) ? 8'd255 : sig_raw[7:0];

  wire signed [31:0] mul_shifted = mul_acc >>> (silu_mode ? (5'd8 + {1'b0, rsh}) : {1'b0, rsh});
  wire               mul_sat_c   = (mul_shifted > 32'sd127) || (mul_shifted < -32'sd128);
  wire [7:0]         mul_int8_c  = (mul_shifted > 32'sd127) ? 8'h7F :
                                   (mul_shifted < -32'sd128) ? 8'h80 : mul_shifted[7:0];

  wire signed [23:0] oz_term = (shift_cfg == 2'd0) ? {{8{op_a[15]}}, op_a} :
                               (shift_cfg == 2'd1) ? {{4{op_a[15]}}, op_a, 4'd0} :
                                                     {op_a, 8'd0};
  wire signed [24:0] oz_sum  = {acc24[23], acc24} + {oz_term[23], oz_term};
  wire               oz_ovf  = (oz_sum > 25'sd8388607) || (oz_sum < -25'sd8388608);
  wire signed [23:0] oz_sat  = (oz_sum > 25'sd8388607) ? 24'sh7FFFFF :
                               (oz_sum < -25'sd8388608) ? -24'sh800000 : oz_sum[23:0];

  wire signed [23:0] avg_next = acc24 + {{8{op_a[15]}}, op_a};
  wire signed [23:0] avg_sh   = avg_next >>> rsh;
  wire signed [15:0] max_next = (!pool_init || (op_a > $signed(acc24[15:0]))) ? op_a : $signed(acc24[15:0]);
  wire signed [15:0] max_sh   = max_next >>> rsh;
  wire signed [16:0] add_sum  = {op_a[15], op_a} + {op_b[15], op_b};
  wire signed [16:0] add_sh   = add_sum >>> rsh;
  wire signed [15:0] relu_in  = (op_a < 16'sd0) ? 16'sd0 : op_a;
  wire signed [15:0] relu_sh  = relu_in >>> rsh;
  wire signed [15:0] lrelu_in = (op_a < 16'sd0) ? (op_a >>> 3) : op_a;
  wire signed [15:0] lrelu_sh = lrelu_in >>> rsh;

  wire signed [23:0] comb_val = (sfu_op == OP_RELU)       ? {{8{relu_sh[15]}}, relu_sh} :
                                (sfu_op == OP_LEAKY_RELU) ? {{8{lrelu_sh[15]}}, lrelu_sh} :
                                (sfu_op == OP_MAXPOOL)    ? {{8{max_sh[15]}}, max_sh} :
                                (sfu_op == OP_AVGPOOL)    ? avg_sh :
                                                            {{7{add_sh[16]}}, add_sh};

  wire       comb_sat_c  = (comb_val > 24'sd127) || (comb_val < -24'sd128);
  wire [7:0] comb_int8_c = (comb_val > 24'sd127) ? 8'h7F :
                           (comb_val < -24'sd128) ? 8'h80 : comb_val[7:0];

  wire signed [31:0] mul_step_add = mul_b[0] ? (mul_acc + ({{16{op_a[15]}}, op_a} <<< mul_cnt)) : mul_acc;
  wire signed [31:0] mul_step_fin = (!silu_mode && (mul_cnt == 4'd15) && mul_b[0]) ?
                                    (mul_acc - ({{16{op_a[15]}}, op_a} <<< 4'd15)) : mul_step_add;

  always @(posedge clk) begin
    if (!rst_n) begin
      op_a         <= 16'sd0;
      op_b         <= 16'sd0;
      acc24        <= 24'sd0;
      mul_acc      <= 32'sd0;
      mul_b        <= 16'd0;
      y_int8       <= 8'd0;
      argmax_idx   <= 4'd0;
      pool_cnt     <= 4'd0;
      mul_cnt      <= 4'd0;
      wr_idx       <= 2'd0;
      rd_idx       <= 2'd0;
      pool_init    <= 1'b0;
      sfu_busy     <= 1'b0;
      silu_mode    <= 1'b0;
      sfu_valid    <= 1'b0;
      sfu_sat      <= 1'b0;
      bus_strobe_d <= 1'b0;
      sfu_start_d  <= 1'b0;
    end else begin
      bus_strobe_d <= bus_strobe;
      sfu_start_d  <= sfu_start;

      if (!bus_dir)
        rd_idx <= 2'd0;
      else if (bus_strobe_rise)
        rd_idx <= (rd_idx == 2'd2) ? 2'd0 : (rd_idx + 2'd1);

      if (sfu_busy) begin
        mul_acc <= mul_step_fin;
        mul_b   <= {1'b0, mul_b[15:1]};
        if ((silu_mode && (mul_cnt == 4'd7)) || (!silu_mode && (mul_cnt == 4'd15))) begin
          sfu_busy  <= 1'b0;
          sfu_valid <= 1'b1;
          y_int8    <= (mul_step_fin >>> (silu_mode ? (5'd8 + {1'b0, rsh}) : {1'b0, rsh})) > 32'sd127 ? 8'h7F :
                       ((mul_step_fin >>> (silu_mode ? (5'd8 + {1'b0, rsh}) : {1'b0, rsh})) < -32'sd128 ? 8'h80 :
                        mul_step_fin[(silu_mode ? (5'd8 + {1'b0, rsh}) : {1'b0, rsh}) +: 8]);
          sfu_sat   <= ((mul_step_fin >>> (silu_mode ? (5'd8 + {1'b0, rsh}) : {1'b0, rsh})) > 32'sd127) ||
                       ((mul_step_fin >>> (silu_mode ? (5'd8 + {1'b0, rsh}) : {1'b0, rsh})) < -32'sd128);
        end else begin
          mul_cnt <= mul_cnt + 4'd1;
        end
      end else if (sfu_start_rise) begin
        wr_idx <= 2'd0;
        rd_idx <= 2'd0;
        if (sfu_op == OP_SILU) begin
          sfu_busy  <= 1'b1;
          silu_mode <= 1'b1;
          mul_cnt   <= 4'd0;
          mul_acc   <= 32'sd0;
          mul_b     <= {8'd0, sig_8};
          sfu_valid <= 1'b0;
        end else if (sfu_op == OP_EW_MUL) begin
          sfu_busy  <= 1'b1;
          silu_mode <= 1'b0;
          mul_cnt   <= 4'd0;
          mul_acc   <= 32'sd0;
          mul_b     <= op_b;
          sfu_valid <= 1'b0;
        end else if (sfu_op == OP_OZAKI_ACC) begin
          if (shift_cfg == 2'd3) begin
            acc24      <= 24'sd0;
            pool_init  <= 1'b0;
            pool_cnt   <= 4'd0;
            argmax_idx <= 4'd0;
            sfu_sat    <= 1'b0;
            sfu_valid  <= 1'b0;
          end else begin
            acc24     <= oz_sat;
            sfu_sat   <= sfu_sat || oz_ovf;
            sfu_valid <= 1'b1;
          end
        end else begin
          y_int8    <= comb_int8_c;
          sfu_sat   <= comb_sat_c;
          sfu_valid <= 1'b1;
          if (sfu_op == OP_MAXPOOL) begin
            acc24[15:0] <= max_next;
            if (!pool_init || (op_a > $signed(acc24[15:0])))
              argmax_idx <= pool_cnt;
            pool_init <= 1'b1;
            pool_cnt  <= pool_cnt + 4'd1;
          end else if (sfu_op == OP_AVGPOOL) begin
            acc24 <= avg_next;
          end
        end
      end else if (bus_strobe_rise && !bus_dir) begin
        case (wr_idx)
          2'd0: op_a[7:0]  <= uio_in;
          2'd1: op_a[15:8] <= uio_in;
          2'd2: op_b[7:0]  <= uio_in;
          2'd3: op_b[15:8] <= uio_in;
        endcase
        wr_idx <= wr_idx + 2'd1;
      end
    end
  end

  assign uo_out[3:0] = sfu_busy ? mul_cnt : argmax_idx;
  assign uo_out[4]   = sfu_busy;
  assign uo_out[5]   = sfu_valid;
  assign uo_out[6]   = sfu_sat;
  assign uo_out[7]   = 1'b0;

  assign uio_out = (sfu_op != OP_OZAKI_ACC) ? y_int8 :
                   (rd_idx == 2'd0) ? acc24[7:0] :
                   (rd_idx == 2'd1) ? acc24[15:8] :
                                      acc24[23:16];
  assign uio_oe  = {8{bus_dir}};

  wire _unused = &{ena, mul_shifted, mul_sat_c, mul_int8_c, 1'b0};

endmodule
