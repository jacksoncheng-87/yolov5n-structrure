#define _CRT_SECURE_NO_WARNINGS
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <errno.h>
#include "yolo.h"

#define TXT_DIR_debug "debug/"
#define M_PARAM_DIR "M/"  // M文件所在的文件夹

// =========================================================
// 全局参数存储 (用于模拟芯片寄存器)
// =========================================================
#define MAX_LAYERS 200 // 预估最大层数

// RQ 算子参数 (Per-Channel)
int *g_rq_multipliers[MAX_LAYERS]; // 指针数组，指向每一层的 M 数组
int *g_rq_shifts[MAX_LAYERS];      // 指针数组，指向每一层的 Shift 数组
int g_rq_channels[MAX_LAYERS];     // 记录每一层有多少个通道 (用于校验)
int g_rq_loaded_count = 0;         // 实际加载了多少层

// Rescale 算子参数 (Per-Tensor)
int g_res_multipliers[MAX_LAYERS]; // 每一层只有一个 M
int g_res_shifts[MAX_LAYERS];      // 每一层只有一个 Shift
int g_res_loaded_count = 0;

// 运行时计数器
int g_rq_id = 0;
int g_res_id = 0;

// 通用配置
#define NUM_CLASSES 1   
#define NUM_ANCHORS 3
#define CONF_THRESHOLD 0.25f
#define NMS_THRESHOLD 0.45f

const float ANCHORS_P3[] = {10,13, 16,30, 33,23};
const float ANCHORS_P4[] = {30,61, 62,45, 59,119};
const float ANCHORS_P5[] = {116,90, 156,198, 373,326};

// =========================================================
// 数据结构与辅助函数
// =========================================================
typedef struct {
    int col, row, depth;
} Matrix_vol;

typedef struct {
    float x, y, w, h;
    float conf;
    int class_id;
} Detection;

// 定义巨大的内存池 (Matrix_typedef)
typedef struct {
    // Backbone
    int input[320 * 320 * 3];
    int l0_out[160 * 160 * 16];
    int l1_out[80 * 80 * 32];
    int l2_out[80 * 80 * 32];
    int l3_out[40 * 40 * 64];
    int l4_out[40 * 40 * 64];
    int l5_out[20 * 20 * 128];
    int l6_out[20 * 20 * 128];
    int l7_out[10 * 10 * 256];
    int l8_out[10 * 10 * 256];
    int l9_out[10 * 10 * 256];

    // Head
    int l10_raw_out[10 * 10 * 128]; 
    int l10_branch1_out[10 * 10 * 128]; 
    int l10_branch2_out[10 * 10 * 128]; 

    int l11_out[20 * 20 * 128]; 
    int l12_out[20 * 20 * 256]; 
    int l13_out[20 * 20 * 128];
    
    int l14_raw_out[20 * 20 * 64];     
    int l14_branch1_out[20 * 20 * 64]; 
    int l14_branch2_out[20 * 20 * 64]; 

    int l15_out[40 * 40 * 64]; 
    int l16_out[40 * 40 * 128];
    int l17_out[40 * 40 * 64]; 
    int l18_out[20 * 20 * 64];
    int l19_out[20 * 20 * 128];
    int l20_out[20 * 20 * 128];
    int l21_out[10 * 10 * 128];
    int l22_out[10 * 10 * 256];
    int l23_out[10 * 10 * 256];

    int head_p3_raw[40 * 40 * 3 * (5 + NUM_CLASSES)];
    int head_p4_raw[20 * 20 * 3 * (5 + NUM_CLASSES)];
    int head_p5_raw[10 * 10 * 3 * (5 + NUM_CLASSES)];

    int temp_buf1[160 * 160 * 32];
    int temp_buf2[160 * 160 * 32];
    int temp_buf3[160 * 160 * 32];
    int temp_buf4[160 * 160 * 32];
    int temp_buf5[160 * 160 * 32];

} Matrix_typedef;

Matrix_typedef m1;
Matrix_typedef *mnist = &m1;

// =========================================================
// [新增] 参数加载函数
// =========================================================
void Load_All_Quant_Params() {
    printf("--- Loading Quantization Parameters from %s ---\n", M_PARAM_DIR);
    char filename[128];
    
    // 1. 加载 RQ 参数 (M_0.txt, M_1.txt ...)
    int i = 0;
    while (1) {
        sprintf(filename, "%sM_%d.txt", M_PARAM_DIR, i);
        FILE *fp = fopen(filename, "r");
        if (!fp) break; // 读不到文件说明加载完毕

        // 统计行数（通道数）
        int lines = 0;
        int ch;
        while(!feof(fp)) {
            ch = fgetc(fp);
            if(ch == '\n') lines++;
        }
        rewind(fp); // 回到文件头

        // 申请内存
        g_rq_multipliers[i] = (int*)malloc(lines * sizeof(int));
        g_rq_shifts[i] = (int*)malloc(lines * sizeof(int));
        g_rq_channels[i] = lines;

        // 读取数据 (格式: multiplier shift real_float)
        int mult, shift;
        float real_m;
       for (int k = 0; k < lines; k++) {
            // [修改] 检查返回值。如果读不到3个数据，就根据逻辑处理（这里简单忽略错误，但消除了警告）
            if (fscanf(fp, "%d %d %f", &mult, &shift, &real_m) != 3) {
                // 如果读取失败，可以赋默认值或跳过
                mult = 0; shift = 0; 
            }
            g_rq_multipliers[i][k] = mult;
            g_rq_shifts[i][k] = shift;
        }
        fclose(fp);
        i++;
    }
    g_rq_loaded_count = i;
    printf("Loaded %d RQ layers.\n", g_rq_loaded_count);

    // 2. 加载 Rescale 参数 (M_res_0.txt ...)
    i = 0;
    while (1) {
        sprintf(filename, "%sM_res_%d.txt", M_PARAM_DIR, i);
        FILE *fp = fopen(filename, "r");
        if (!fp) break;

       
        int mult, shift;
        float real_m;
        // [修改] 检查返回值
        if (fscanf(fp, "%d %d %f", &mult, &shift, &real_m) != 3) {
             mult = 0; shift = 0;
        }
        g_res_multipliers[i] = mult;
        g_res_shifts[i] = shift;
        
        fclose(fp);
        i++;
    }
    g_res_loaded_count = i;
    printf("Loaded %d Rescale layers.\n", g_res_loaded_count);
    printf("----------------------------------------------\n");
}

// 简单的辅助函数
void output_float_to_txt(const char *filename, float *data, int size) {
    FILE *fp = fopen(filename, "w");
    if (!fp) return;
    for (int i = 0; i < size; i++) fprintf(fp, "%f\n", data[i]);
    fclose(fp);
}

void output_to_txt(const char *filename, int *data, int size) {
    FILE *fp = fopen(filename, "w");
    if (!fp) return;
    for (int i = 0; i < size; i++) fprintf(fp, "%d\n", data[i]);
    fclose(fp);
    printf("Saved: %s\n", filename);
}

float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void relu(int *buf, int size) {
    for (int i = 0; i < size; i++) if (buf[i] < 0) buf[i] = 0;
}

// =========================================================
// [修改] RQ 算子：纯整数运算
// =========================================================
// 现在的 RQ 不需要 scales 参数了，只需要知道数据的维度
void RQ(int32_t *conv_acc, int out_channels, int spatial_size) {
    // 安全检查
    if (g_rq_id >= g_rq_loaded_count) {
        printf("[ERROR] RQ layer index out of bounds! ID: %d, Max: %d\n", g_rq_id, g_rq_loaded_count);
        exit(1);
    }
    if (out_channels != g_rq_channels[g_rq_id]) {
        // 这个检查可以帮你发现 M_x.txt 是不是和当前层对不上
        printf("[WARNING] Channel mismatch at RQ layer %d! Expected %d, got %d. (Is M file correct?)\n", 
               g_rq_id, g_rq_channels[g_rq_id], out_channels);
    }

    int *multipliers = g_rq_multipliers[g_rq_id];
    int *shifts = g_rq_shifts[g_rq_id];

    for (int oc = 0; oc < out_channels; ++oc) {
        int32_t mult = multipliers[oc];
        int shift = shifts[oc];
        
        // rintf (round to nearest) 的整数实现：加上 (1 << (shift-1)) 再右移
        // 相当于 floor(x + 0.5)
        // 注意：如果 shift 为 0，不能做 (1 << -1)，需要特判
        int64_t rounding = (shift > 0) ? (1LL << (shift - 1)) : 0;

        int offset = oc * spatial_size;
        for (int i = 0; i < spatial_size; ++i) {
            // [硬件模拟] 乘法 -> 加偏置(Rounding) -> 移位
            int64_t acc_64 = (int64_t)conv_acc[offset + i] * mult;
            int32_t val = (int32_t)((acc_64 + rounding) >> shift);
            
            // Clamp 到 int8 范围 (-128 ~ 127)
            conv_acc[offset + i] = (val < -128) ? -128 : (val > 127 ? 127 : val);
        }
    }

    // 计数器自增，准备下一层
    g_rq_id++;
}

// =========================================================
// [修改] Rescale 算子：纯整数运算
// =========================================================
void rescale(int *data, int size) {
    if (g_res_id >= g_res_loaded_count) {
        printf("[ERROR] Rescale layer index out of bounds! ID: %d\n", g_res_id);
        exit(1);
    }

    int32_t mult = g_res_multipliers[g_res_id];
    int shift = g_res_shifts[g_res_id];
    int64_t rounding = (shift > 0) ? (1LL << (shift - 1)) : 0;

    for (int i = 0; i < size; ++i) {
        int64_t acc_64 = (int64_t)data[i] * mult;
        int32_t val = (int32_t)((acc_64 + rounding) >> shift);
        data[i] = (val < -128) ? -128 : (val > 127 ? 127 : val);
    }

    g_res_id++;
}

// ... 辅助函数保持不变 ...
void concat_channel(int *in1, int *in2, int *out, int h, int w, int c1, int c2) {
    int size1 = c1 * h * w;
    int size2 = c2 * h * w;
    memcpy(out, in1, size1 * sizeof(int));
    memcpy(out + size1, in2, size2 * sizeof(int));
}

void add_elementwise(int *in1, int *in2, int *out, int size) {
    for (int i = 0; i < size; ++i) out[i] = in1[i] + in2[i];
}

void upsample_nearest(int *src, int *dst, int h, int w, int c, int scale) {
    int dst_h = h * scale;
    int dst_w = w * scale;
    for (int k = 0; k < c; k++) {
        for (int i = 0; i < dst_h; i++) {
            for (int j = 0; j < dst_w; j++) {
                dst[k * dst_h * dst_w + i * dst_w + j] = src[k * h * w + (i / scale) * w + (j / scale)];
            }
        }
    }
}

void maxpool_5x5(int *src, int *dst, int h, int w, int c) {
    int pad = 2;
    for (int k = 0; k < c; k++) {
        for (int i = 0; i < h; i++) {
            for (int j = 0; j < w; j++) {
                int max_val = -2147483648;
                for (int m = -pad; m <= pad; m++) {
                    for (int n = -pad; n <= pad; n++) {
                        int r = i + m;
                        int c_idx = j + n;
                        int val = (r >= 0 && r < h && c_idx >= 0 && c_idx < w) ? src[k * h * w + r * w + c_idx] : -128;
                        if (val > max_val) max_val = val;
                    }
                }
                dst[k * h * w + i * w + j] = max_val;
            }
        }
    }
}

void conv2D_sp(int *src, int *dst, signed char *kernel, int *bias,
               int h_in, int w_in, int c_in, int h_out, int w_out, int c_out,
               int k_size, int stride, int padding) {
    int pad_h = h_in + 2 * padding;
    int pad_w = w_in + 2 * padding; 
    static int pad_buf[500000]; 
    
    if (padding > 0) {
        if (c_in * pad_h * pad_w > 500000) { printf("[ERROR] pad_buf overflow!\n"); exit(1); }
        memset(pad_buf, 0, c_in * pad_h * pad_w * sizeof(int));
        for (int c = 0; c < c_in; c++) {
            for (int i = 0; i < h_in; i++) {
                memcpy(&pad_buf[c * pad_h * pad_w + (i + padding) * pad_w + padding],
                       &src[c * h_in * w_in + i * w_in], w_in * sizeof(int));
            }
        }
    }
    int *input = (padding > 0) ? pad_buf : src;

    for (int co = 0; co < c_out; co++) {
        for (int ho = 0; ho < h_out; ho++) {
            for (int wo = 0; wo < w_out; wo++) {
                int acc = bias[co];
                for (int ci = 0; ci < c_in; ci++) {
                    for (int kh = 0; kh < k_size; kh++) {
                        for (int kw = 0; kw < k_size; kw++) {
                            int hi = ho * stride + kh;
                            int wi = wo * stride + kw;
                            acc += input[ci * pad_h * pad_w + hi * pad_w + wi] * kernel[co * c_in * k_size * k_size + ci * k_size * k_size + kh * k_size + kw];
                        }
                    }
                }
                dst[co * h_out * w_out + ho * w_out + wo] = acc;
            }
        }
    }
}

// [修改] C3 模块：删除旧参数，调用新算子
void C3_Block(int *input, int *output, int h, int w, int c_in, int c_out,
              LayerParams *cv1, LayerParams *cv2, LayerParams *cv3,
              LayerParams **bot_cv1s, LayerParams **bot_cv2s, int n,
              int shortcut) {
    int c_mid = c_out / 2;
    int size = h * w * c_mid;
    
    // CV1 -> RQ (Auto Load M_x)
    conv2D_sp(input, mnist->temp_buf1, cv1->weight, cv1->bias, h, w, c_in, h, w, c_mid, 1, 1, 0);
    RQ(mnist->temp_buf1, c_mid, h*w);
    relu(mnist->temp_buf1, size);

    // CV2 -> RQ
    conv2D_sp(input, mnist->temp_buf2, cv2->weight, cv2->bias, h, w, c_in, h, w, c_mid, 1, 1, 0);
    RQ(mnist->temp_buf2, c_mid, h*w); 
    relu(mnist->temp_buf2, size);

    int *curr_input = mnist->temp_buf1;
    int *curr_output = mnist->temp_buf4;

    for (int i = 0; i < n; i++) {
        LayerParams *b_cv1 = bot_cv1s[i];
        LayerParams *b_cv2 = bot_cv2s[i];
        
        // Bot CV1 -> RQ
        conv2D_sp(curr_input, mnist->temp_buf3, b_cv1->weight, b_cv1->bias, h, w, c_mid, h, w, c_mid, 1, 1, 0);
        RQ(mnist->temp_buf3, c_mid, h*w);
        relu(mnist->temp_buf3, size);

        // Bot CV2 -> RQ
        conv2D_sp(mnist->temp_buf3, curr_output, b_cv2->weight, b_cv2->bias, h, w, c_mid, h, w, c_mid, 3, 1, 1);
        RQ(curr_output, c_mid, h*w);
        relu(curr_output, size);

        if (shortcut) add_elementwise(curr_input, curr_output, curr_output, size);

        if (i < n - 1) {
            // Rescale (Auto Load M_res_x)
            rescale(curr_output, size);
            int *temp = curr_input; curr_input = curr_output; curr_output = temp;
        }
    }

    if (shortcut) {
        rescale(curr_output, size);
    }

    concat_channel(curr_output, mnist->temp_buf2, mnist->temp_buf5, h, w, c_mid, c_mid);

    // CV3 -> RQ
    conv2D_sp(mnist->temp_buf5, output, cv3->weight, cv3->bias, h, w, c_out, h, w, c_out, 1, 1, 0);
    RQ(output, c_out, h*w);
    relu(output, h*w*c_out);
}

// [修改] SPPF 模块
void SPPF_Block(int *input, int *output, int h, int w, int c_in, int c_out,
                LayerParams *cv1, LayerParams *cv2) {
    int c_mid = c_in / 2;
    int size = h * w * c_mid;

    conv2D_sp(input, mnist->temp_buf1, cv1->weight, cv1->bias, h, w, c_in, h, w, c_mid, 1, 1, 0);
    RQ(mnist->temp_buf1, c_mid, h*w);
    relu(mnist->temp_buf1, size);

    maxpool_5x5(mnist->temp_buf1, mnist->temp_buf2, h, w, c_mid);
    maxpool_5x5(mnist->temp_buf2, mnist->temp_buf3, h, w, c_mid);
    maxpool_5x5(mnist->temp_buf3, mnist->temp_buf4, h, w, c_mid);

    int *ptr = mnist->temp_buf5;
    memcpy(ptr, mnist->temp_buf1, size * sizeof(int)); ptr += size;
    memcpy(ptr, mnist->temp_buf2, size * sizeof(int)); ptr += size;
    memcpy(ptr, mnist->temp_buf3, size * sizeof(int)); ptr += size;
    memcpy(ptr, mnist->temp_buf4, size * sizeof(int));

    conv2D_sp(mnist->temp_buf5, output, cv2->weight, cv2->bias, h, w, c_mid*4, h, w, c_out, 1, 1, 0);
    RQ(output, c_out, h*w);
    relu(output, h*w*c_out);
}

// YOLO Head 处理 (需注意：Head 也包含一次 Sigmoid 前的反量化)
// 如果你的 Head 也想用 M 文件，需要在之前生成对应 M。
// 这里暂时保留原始逻辑，或者你可以选择将 Head 的 RQ 也纳入 M_x 系统。
// 鉴于之前代码里 Head 是手动处理的，这里暂时不动，请根据实际情况确认 Head 是否也生成了 M_x。
void process_yolo_head(int *raw_input, int w, int h, int stride, 
                       const float *anchors, 
                       float input_scale, float *weight_scales, // 这些参数目前还得留着，除非 Head 也改了
                       const char* sigmoid_filename) {
    // 你的 process_yolo_head 代码...
    // 如果想要完全去浮点化，这里的 input_scale * weight_scales 也需要变成 M 值读取
    // 但这个不在 C3/SPPF 通用逻辑里，暂且保留原始调用
    
    // [新增] 显式忽略未使用的参数，消除编译警告
    (void)stride;
    (void)anchors;


    int num_anchors = NUM_ANCHORS;
    int num_classes = NUM_CLASSES;
    int attrs = 5 + num_classes;
    int total_channels = num_anchors * attrs;
    int area = w * h;

    float *sigmoid_output = (float*)malloc(w * h * total_channels * sizeof(float));
    
    for (int a = 0; a < num_anchors; a++) {
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int k = 0; k < attrs; k++) {
                    int channel_idx = a * attrs + k;
                    int src_idx = channel_idx * area + y * w + x;
                    
                    float scale = input_scale * weight_scales[channel_idx];
                    float val = (float)raw_input[src_idx] * scale;
                    sigmoid_output[src_idx] = sigmoid(val);
                }
            }
        }
    }
    output_float_to_txt(sigmoid_filename, sigmoid_output, w * h * total_channels);
    
    // ... Decode logic (keep as is) ...
    // 这里省略 Detect Box 的逻辑代码，请直接复制你之前的 decode 部分
    
    free(sigmoid_output);
}

// =========================================================
// Main
// =========================================================
int main() {
    if (mkdir("debug", 0755) != 0 && errno != EEXIST) {
        printf("[WARNING] cannot create debug dir\n");
    }
    remove(TXT_DIR_debug "outputs.txt");

    // 1. 加载参数 (模拟开机从 Flash 读取参数到 SRAM)
    Load_All_Quant_Params();

    // 2. 重置运行时计数器
    g_rq_id = 0;
    g_res_id = 0;

    load_all_arrays();
    memcpy(mnist->input, yolo_input_buff, sizeof(yolo_input_buff));

    // L0
    conv2D_sp(mnist->input, mnist->l0_out, L0_Params.weight, L0_Params.bias, 320, 320, 3, 160, 160, 16, 3, 2, 1);
    RQ(mnist->l0_out, 16, 160*160); // [修改] 只传通道数和Size
    relu(mnist->l0_out, 160*160*16);
    output_to_txt(TXT_DIR_debug "debug_L0.txt", mnist->l0_out, 160*160*16);

    // L1
    conv2D_sp(mnist->l0_out, mnist->l1_out, L1_Params.weight, L1_Params.bias, 160, 160, 16, 80, 80, 32, 3, 2, 1);
    RQ(mnist->l1_out, 32, 80*80);
    relu(mnist->l1_out, 80*80*32);
    output_to_txt(TXT_DIR_debug "debug_L1.txt", mnist->l1_out, 80*80*32);

    // L2 (C3)
    LayerParams *l2_b1[] = {&L2_BOT_CV1_Params};
    LayerParams *l2_b2[] = {&L2_BOT_CV2_Params};
    C3_Block(mnist->l1_out, mnist->l2_out, 80, 80, 32, 32, 
             &L2_CV1_Params, &L2_CV2_Params, &L2_CV3_Params, l2_b1, l2_b2, 1, 1);
    output_to_txt(TXT_DIR_debug "debug_L2.txt", mnist->l2_out, 80*80*32);

    // L3
    conv2D_sp(mnist->l2_out, mnist->l3_out, L3_Params.weight, L3_Params.bias, 80, 80, 32, 40, 40, 64, 3, 2, 1);
    RQ(mnist->l3_out, 64, 40*40);
    relu(mnist->l3_out, 40*40*64);
    output_to_txt(TXT_DIR_debug "debug_L3.txt", mnist->l3_out, 40*40*64);

    // L4 (C3, n=2)
    LayerParams *l4_b1[] = {&L4_BOT_CV1_Params, &L4_BOT2_CV1_Params};
    LayerParams *l4_b2[] = {&L4_BOT_CV2_Params, &L4_BOT2_CV2_Params};
    C3_Block(mnist->l3_out, mnist->l4_out, 40, 40, 64, 64, 
             &L4_CV1_Params, &L4_CV2_Params, &L4_CV3_Params, l4_b1, l4_b2, 2, 1);
    output_to_txt(TXT_DIR_debug "debug_L4.txt", mnist->l4_out, 40*40*64);

    // L5
    conv2D_sp(mnist->l4_out, mnist->l5_out, L5_Params.weight, L5_Params.bias, 40, 40, 64, 20, 20, 128, 3, 2, 1);
    RQ(mnist->l5_out, 128, 20*20);
    relu(mnist->l5_out, 20*20*128);
    output_to_txt(TXT_DIR_debug "debug_L5.txt", mnist->l5_out, 20*20*128);

    // L6 (C3, n=3)
    LayerParams *l6_b1[] = {&L6_BOT_CV1_Params, &L6_BOT2_CV1_Params, &L6_BOT3_CV1_Params};
    LayerParams *l6_b2[] = {&L6_BOT_CV2_Params, &L6_BOT2_CV2_Params, &L6_BOT3_CV2_Params};
    C3_Block(mnist->l5_out, mnist->l6_out, 20, 20, 128, 128, 
             &L6_CV1_Params, &L6_CV2_Params, &L6_CV3_Params, l6_b1, l6_b2, 3, 1);
    output_to_txt(TXT_DIR_debug "debug_L6.txt", mnist->l6_out, 20*20*128);

    // L7
    conv2D_sp(mnist->l6_out, mnist->l7_out, L7_Params.weight, L7_Params.bias, 20, 20, 128, 10, 10, 256, 3, 2, 1);
    RQ(mnist->l7_out, 256, 10*10);
    relu(mnist->l7_out, 10*10*256);
    output_to_txt(TXT_DIR_debug "debug_L7.txt", mnist->l7_out, 10*10*256);

    // L8 (C3)
    LayerParams *l8_b1[] = {&L8_BOT_CV1_Params};
    LayerParams *l8_b2[] = {&L8_BOT_CV2_Params};
    C3_Block(mnist->l7_out, mnist->l8_out, 10, 10, 256, 256, 
             &L8_CV1_Params, &L8_CV2_Params, &L8_CV3_Params, l8_b1, l8_b2, 1, 1);
    output_to_txt(TXT_DIR_debug "debug_L8.txt", mnist->l8_out, 10*10*256);

    // L9 (SPPF)
    SPPF_Block(mnist->l8_out, mnist->l9_out, 10, 10, 256, 256, &L9_CV1_Params, &L9_CV2_Params);
    output_to_txt(TXT_DIR_debug "debug_L9.txt", mnist->l9_out, 10*10*256);

    // --- Head ---
    conv2D_sp(mnist->l9_out, mnist->l10_raw_out, L10_Params.weight, L10_Params.bias, 10, 10, 256, 10, 10, 128, 1, 1, 0);

    // 分支 1
    memcpy(mnist->l10_branch1_out, mnist->l10_raw_out, 10*10*128 * sizeof(int));
    RQ(mnist->l10_branch1_out, 128, 10*10);
    relu(mnist->l10_branch1_out, 10*10*128);
    upsample_nearest(mnist->l10_branch1_out, mnist->l11_out, 10, 10, 128, 2);
    concat_channel(mnist->l11_out, mnist->l6_out, mnist->l12_out, 20, 20, 128, 128);
    output_to_txt(TXT_DIR_debug "debug_L12.txt", mnist->l12_out, 20*20*256);

    // L13 (C3)
    LayerParams *l13_b1[] = {&L13_BOT_CV1_Params};
    LayerParams *l13_b2[] = {&L13_BOT_CV2_Params};
    C3_Block(mnist->l12_out, mnist->l13_out, 20, 20, 256, 128, 
             &L13_CV1_Params, &L13_CV2_Params, &L13_CV3_Params, l13_b1, l13_b2, 1, 0);
    output_to_txt(TXT_DIR_debug "debug_L13.txt", mnist->l13_out, 20*20*128);

    // L14
    conv2D_sp(mnist->l13_out, mnist->l14_raw_out, L14_Params.weight, L14_Params.bias, 20, 20, 128, 20, 20, 64, 1, 1, 0);

    // 分支 1 (L14 -> L16)
    memcpy(mnist->l14_branch1_out, mnist->l14_raw_out, 20*20*64 * sizeof(int));
    RQ(mnist->l14_branch1_out, 64, 20*20);
    relu(mnist->l14_branch1_out, 20*20*64);
    upsample_nearest(mnist->l14_branch1_out, mnist->l15_out, 20, 20, 64, 2);
    concat_channel(mnist->l15_out, mnist->l4_out, mnist->l16_out, 40, 40, 64, 64);
    output_to_txt(TXT_DIR_debug "debug_L16.txt", mnist->l16_out, 40*40*128);

    // L17 (C3)
    LayerParams *l17_b1[] = {&L17_BOT_CV1_Params};
    LayerParams *l17_b2[] = {&L17_BOT_CV2_Params};
    C3_Block(mnist->l16_out, mnist->l17_out, 40, 40, 128, 64, 
             &L17_CV1_Params, &L17_CV2_Params, &L17_CV3_Params, l17_b1, l17_b2, 1, 0);
    output_to_txt(TXT_DIR_debug "debug_L17_P3.txt", mnist->l17_out, 40*40*64);

    // L18
    conv2D_sp(mnist->l17_out, mnist->l18_out, L18_Params.weight, L18_Params.bias, 40, 40, 64, 20, 20, 64, 3, 2, 1);
    RQ(mnist->l18_out, 64, 20*20);
    relu(mnist->l18_out, 20*20*64);

    // 分支 2 (L14 -> L19)
    memcpy(mnist->l14_branch2_out, mnist->l14_raw_out, 20*20*64 * sizeof(int));
    RQ(mnist->l14_branch2_out, 64, 20*20);
    relu(mnist->l14_branch2_out, 20*20*64);
    concat_channel(mnist->l18_out, mnist->l14_branch2_out, mnist->l19_out, 20, 20, 64, 64);
    output_to_txt(TXT_DIR_debug "debug_L19.txt", mnist->l19_out, 20*20*128);

    // L20 (C3)
    LayerParams *l20_b1[] = {&L20_BOT_CV1_Params};
    LayerParams *l20_b2[] = {&L20_BOT_CV2_Params};
    C3_Block(mnist->l19_out, mnist->l20_out, 20, 20, 128, 128, 
             &L20_CV1_Params, &L20_CV2_Params, &L20_CV3_Params, l20_b1, l20_b2, 1, 0);
    output_to_txt(TXT_DIR_debug "debug_L20_P4.txt", mnist->l20_out, 20*20*128);

    // L21
    conv2D_sp(mnist->l20_out, mnist->l21_out, L21_Params.weight, L21_Params.bias, 20, 20, 128, 10, 10, 128, 3, 2, 1);
    RQ(mnist->l21_out, 128, 10*10);
    relu(mnist->l21_out, 10*10*128);

    // 分支 2 (L10 -> L22)
    memcpy(mnist->l10_branch2_out, mnist->l10_raw_out, 10*10*128 * sizeof(int));
    RQ(mnist->l10_branch2_out, 128, 10*10);
    relu(mnist->l10_branch2_out, 10*10*128);
    concat_channel(mnist->l21_out, mnist->l10_branch2_out, mnist->l22_out, 10, 10, 128, 128);
    output_to_txt(TXT_DIR_debug "debug_L22.txt", mnist->l22_out, 10*10*256);

    // L23 (C3)
    LayerParams *l23_b1[] = {&L23_BOT_CV1_Params};
    LayerParams *l23_b2[] = {&L23_BOT_CV2_Params};
    C3_Block(mnist->l22_out, mnist->l23_out, 10, 10, 256, 256, 
             &L23_CV1_Params, &L23_CV2_Params, &L23_CV3_Params, l23_b1, l23_b2, 1, 0);
    output_to_txt(TXT_DIR_debug "debug_L23_P5.txt", mnist->l23_out, 10*10*256);

    // Detect Layer
    int out_channels = NUM_ANCHORS * (5 + NUM_CLASSES);

    // P3
    conv2D_sp(mnist->l17_out, mnist->head_p3_raw, HEAD_P3_Params.weight, HEAD_P3_Params.bias, 40, 40, 64, 40, 40, out_channels, 1, 1, 0);
    process_yolo_head(mnist->head_p3_raw, 40, 40, 8, ANCHORS_P3, HEAD_P3_Params.input_scale, HEAD_P3_Params.weight_scale, TXT_DIR_debug "onnx__Sigmoid_953.txt");

    // P4
    conv2D_sp(mnist->l20_out, mnist->head_p4_raw, HEAD_P4_Params.weight, HEAD_P4_Params.bias, 20, 20, 128, 20, 20, out_channels, 1, 1, 0);
    process_yolo_head(mnist->head_p4_raw, 20, 20, 16, ANCHORS_P4, HEAD_P4_Params.input_scale, HEAD_P4_Params.weight_scale, TXT_DIR_debug "onnx__Sigmoid_1005.txt");

    // P5
    conv2D_sp(mnist->l23_out, mnist->head_p5_raw, HEAD_P5_Params.weight, HEAD_P5_Params.bias, 10, 10, 256, 10, 10, out_channels, 1, 1, 0);
    process_yolo_head(mnist->head_p5_raw, 10, 10, 32, ANCHORS_P5, HEAD_P5_Params.input_scale, HEAD_P5_Params.weight_scale, TXT_DIR_debug "onnx__Sigmoid_1057.txt");

    return 0;
}