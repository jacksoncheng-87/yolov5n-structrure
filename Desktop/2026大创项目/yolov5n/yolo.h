#ifndef YOLO_ARRAYS_H
#define YOLO_ARRAYS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TXT_DIR "quantized_int8_data/"

typedef enum {
    DATA_TYPE_INT,
    DATA_TYPE_FLOAT,
    DATA_TYPE_INT8
} DataType;

// [修改] 精简后的 LayerParams 结构体
// 移除了中间层不再需要的 scale 参数
typedef struct {
    signed char *weight;
    int *bias;
    
    // [注意] 仅 Detect Head 层需要以下 Scale 参数用于最终解码
    // 中间层这些值为 NULL 或 0
    float *weight_scale; 
    float input_scale;
    float output_scale;

    int weight_size;
    int bias_size;
    // int w_scale_size; // [删除] 不再需要记录 scale 数组大小
} LayerParams;

// 全局输入 Buffer
int yolo_input_buff[307200]; 

// ======================================================================================
// 内存分配宏 (大幅简化)
// ======================================================================================
// [修改] 宏定义中不再分配 _W_SCALE 数组
#define DEFINE_LAYER(name, w_size, b_size) \
    signed char MEM_##name##_WEIGHT[w_size]; \
    int         MEM_##name##_BIAS[b_size]; \
    LayerParams name##_Params;

// [新增] 专门为 Detect Head 定义的宏 (保留 Scale)
#define DEFINE_HEAD_LAYER(name, w_size, b_size, s_size) \
    signed char MEM_##name##_WEIGHT[w_size]; \
    int         MEM_##name##_BIAS[b_size]; \
    float       MEM_##name##_W_SCALE[s_size]; \
    LayerParams name##_Params;

// --- Backbone ---
// L0: Conv
DEFINE_LAYER(L0, 432, 16)
// L1: Conv
DEFINE_LAYER(L1, 4608, 32)
// L2: C3 (80x80)
DEFINE_LAYER(L2_CV1, 512, 16)
DEFINE_LAYER(L2_CV2, 512, 16)
DEFINE_LAYER(L2_CV3, 1024, 32)
DEFINE_LAYER(L2_BOT_CV1, 256, 16)
DEFINE_LAYER(L2_BOT_CV2, 2304, 16)
// L3: Conv
DEFINE_LAYER(L3, 18432, 64)
// L4: C3 (40x40)
DEFINE_LAYER(L4_CV1, 2048, 32)
DEFINE_LAYER(L4_CV2, 2048, 32)
DEFINE_LAYER(L4_CV3, 4096, 64)
DEFINE_LAYER(L4_BOT_CV1, 1024, 32)
DEFINE_LAYER(L4_BOT_CV2, 9216, 32)
DEFINE_LAYER(L4_BOT2_CV1, 1024, 32)
DEFINE_LAYER(L4_BOT2_CV2, 9216, 32)

// L5: Conv
DEFINE_LAYER(L5, 73728, 128)

// L6: C3 (20x20)
DEFINE_LAYER(L6_CV1, 8192, 64)
DEFINE_LAYER(L6_CV2, 8192, 64)
DEFINE_LAYER(L6_CV3, 16384, 128)
DEFINE_LAYER(L6_BOT_CV1, 4096, 64)
DEFINE_LAYER(L6_BOT_CV2, 36864, 64)
DEFINE_LAYER(L6_BOT2_CV1, 4096, 64)
DEFINE_LAYER(L6_BOT2_CV2, 36864, 64)
DEFINE_LAYER(L6_BOT3_CV1, 4096, 64)
DEFINE_LAYER(L6_BOT3_CV2, 36864, 64)

// L7: Conv
DEFINE_LAYER(L7, 294912, 256)
// L8: C3 (10x10)
DEFINE_LAYER(L8_CV1, 32768, 128)
DEFINE_LAYER(L8_CV2, 32768, 128)
DEFINE_LAYER(L8_CV3, 65536, 256)
DEFINE_LAYER(L8_BOT_CV1, 16384, 128)
DEFINE_LAYER(L8_BOT_CV2, 147456, 128)
// L9: SPPF (10x10)
DEFINE_LAYER(L9_CV1, 32768, 128)
DEFINE_LAYER(L9_CV2, 131072, 256)

// --- Head ---
// L10: Conv (10x10)
DEFINE_LAYER(L10, 32768, 128)
// L13: C3 (20x20)
DEFINE_LAYER(L13_CV1, 16384, 64)
DEFINE_LAYER(L13_CV2, 16384, 64)
DEFINE_LAYER(L13_CV3, 32768, 128)
DEFINE_LAYER(L13_BOT_CV1, 4096, 64)
DEFINE_LAYER(L13_BOT_CV2, 36864, 64)
// L14: Conv (20x20)
DEFINE_LAYER(L14, 8192, 64)
// L17: C3 (40x40)
DEFINE_LAYER(L17_CV1, 4096, 32)
DEFINE_LAYER(L17_CV2, 4096, 32)
DEFINE_LAYER(L17_CV3, 8192, 64)
DEFINE_LAYER(L17_BOT_CV1, 1024, 32)
DEFINE_LAYER(L17_BOT_CV2, 9216, 32)
// L18: Conv
DEFINE_LAYER(L18, 36864, 64)
// L20: C3 (20x20)
DEFINE_LAYER(L20_CV1, 16384, 64)
DEFINE_LAYER(L20_CV2, 16384, 64)
DEFINE_LAYER(L20_CV3, 32768, 128)
DEFINE_LAYER(L20_BOT_CV1, 4096, 64)
DEFINE_LAYER(L20_BOT_CV2, 36864, 64)
// L21: Conv
DEFINE_LAYER(L21, 147456, 128)
// L23: C3 (10x10)
DEFINE_LAYER(L23_CV1, 65536, 128)
DEFINE_LAYER(L23_CV2, 65536, 128)
DEFINE_LAYER(L23_CV3, 131072, 256)
DEFINE_LAYER(L23_BOT_CV1, 16384, 128)
DEFINE_LAYER(L23_BOT_CV2, 147456, 128)

// --- Detect Heads (Model 24) ---
// [修改] Head 层需要保留 Scale 数组，使用 DEFINE_HEAD_LAYER
DEFINE_HEAD_LAYER(HEAD_P3, 1152, 18, 18)
DEFINE_HEAD_LAYER(HEAD_P4, 2304, 18, 18)
DEFINE_HEAD_LAYER(HEAD_P5, 4608, 18, 18)

// ======================================================================================
// 加载函数 (精简版)
// ======================================================================================

static inline void load_file_to_array(const char* filepath, void* array, int size, DataType dtype) {
    FILE* fp = fopen(filepath, "r");
    if (!fp) {
        printf("[ERROR] Failed to open: %s\n", filepath);
        return;
    }
    char line[256];
    int count = 0;
    while (count < size && fgets(line, sizeof(line), fp) != NULL) {
        line[strcspn(line, "\n")] = 0;
        if (strlen(line) == 0) continue;
        if (dtype == DATA_TYPE_INT) ((int*)array)[count] = (int)strtol(line, NULL, 10);
        else if (dtype == DATA_TYPE_FLOAT) ((float*)array)[count] = (float)strtod(line, NULL);
        else if (dtype == DATA_TYPE_INT8) ((signed char*)array)[count] = (signed char)strtol(line, NULL, 10);
        count++;
    }
    fclose(fp);
}

// [修改] 只有 Head 层需要加载 Scalar
static inline float load_scalar(const char* filepath) {
    FILE* fp = fopen(filepath, "r");
    float val = 1.0f;
    if (fp) {
        // [修改] 检查 fscanf 返回值
        if (fscanf(fp, "%f", &val) != 1) {
            val = 1.0f; // 读取失败则使用默认值
        }
        fclose(fp);
    }
    return val;
}

// [修改] 通用层加载函数：不再加载 Scale
static inline void load_layer_generic(LayerParams *layer, const char* prefix, 
                                      signed char* w, int w_sz, int* b, int b_sz) {
    char path[256];
    layer->weight = w; layer->bias = b;
    layer->weight_size = w_sz; layer->bias_size = b_sz;
    
    // Scale 相关的指针设为 NULL
    layer->weight_scale = NULL;
    layer->input_scale = 0;
    layer->output_scale = 0;
    
    sprintf(path, "%s%s_weight_int8.txt", TXT_DIR, prefix);
    load_file_to_array(path, layer->weight, w_sz, DATA_TYPE_INT8);
    sprintf(path, "%s%s_bias_int32.txt", TXT_DIR, prefix);
    load_file_to_array(path, layer->bias, b_sz, DATA_TYPE_INT);
    
    // [删除] 不再加载 weight_scale.txt, input_scale.txt, output_scale.txt
}

// [新增] 专门用于 Head 层的加载函数：保留加载 Scale
static inline void load_head_layer(LayerParams *layer, const char* prefix, 
                                   signed char* w, int w_sz, int* b, int b_sz, float* s, int s_sz) {
    char path[256];
    layer->weight = w; layer->bias = b; layer->weight_scale = s;
    layer->weight_size = w_sz; layer->bias_size = b_sz;
    
    sprintf(path, "%s%s_weight_int8.txt", TXT_DIR, prefix);
    load_file_to_array(path, layer->weight, w_sz, DATA_TYPE_INT8);
    sprintf(path, "%s%s_bias_int32.txt", TXT_DIR, prefix);
    load_file_to_array(path, layer->bias, b_sz, DATA_TYPE_INT);
    
    // Head 层仍需要 Scale 用于最后的解码
    sprintf(path, "%s%s_weight_scale.txt", TXT_DIR, prefix);
    load_file_to_array(path, layer->weight_scale, s_sz, DATA_TYPE_FLOAT);
    sprintf(path, "%s%s_input_scale.txt", TXT_DIR, prefix);
    layer->input_scale = load_scalar(path);
    // Head 不需要 output_scale (因为后面是 Sigmoid)
}

static inline void load_all_arrays() {
    printf("=== Start Loading All Layers (Pure Int8 Mode) ===\n");
    load_file_to_array(TXT_DIR "_model.0_conv__input_quantizer_int8.txt", yolo_input_buff, 307200, DATA_TYPE_INT);

    // [修改] 调用简化后的 load_layer_generic，去掉 scale 参数
    // L0
    load_layer_generic(&L0_Params, "_model.0_conv_Conv", MEM_L0_WEIGHT, 432, MEM_L0_BIAS, 16);
    // L1
    load_layer_generic(&L1_Params, "_model.1_conv_Conv", MEM_L1_WEIGHT, 4608, MEM_L1_BIAS, 32);
    
    // L2
    load_layer_generic(&L2_CV1_Params, "_model.2_cv1_conv_Conv", MEM_L2_CV1_WEIGHT, 512, MEM_L2_CV1_BIAS, 16);
    load_layer_generic(&L2_CV2_Params, "_model.2_cv2_conv_Conv", MEM_L2_CV2_WEIGHT, 512, MEM_L2_CV2_BIAS, 16);
    load_layer_generic(&L2_CV3_Params, "_model.2_cv3_conv_Conv", MEM_L2_CV3_WEIGHT, 1024, MEM_L2_CV3_BIAS, 32);
    load_layer_generic(&L2_BOT_CV1_Params, "_model.2_m_m.0_cv1_conv_Conv", MEM_L2_BOT_CV1_WEIGHT, 256, MEM_L2_BOT_CV1_BIAS, 16);
    load_layer_generic(&L2_BOT_CV2_Params, "_model.2_m_m.0_cv2_conv_Conv", MEM_L2_BOT_CV2_WEIGHT, 2304, MEM_L2_BOT_CV2_BIAS, 16); 
    // L3
    load_layer_generic(&L3_Params, "_model.3_conv_Conv", MEM_L3_WEIGHT, 18432, MEM_L3_BIAS, 64);

    // L4
    load_layer_generic(&L4_CV1_Params, "_model.4_cv1_conv_Conv", MEM_L4_CV1_WEIGHT, 2048, MEM_L4_CV1_BIAS, 32);
    load_layer_generic(&L4_CV2_Params, "_model.4_cv2_conv_Conv", MEM_L4_CV2_WEIGHT, 2048, MEM_L4_CV2_BIAS, 32);
    load_layer_generic(&L4_CV3_Params, "_model.4_cv3_conv_Conv", MEM_L4_CV3_WEIGHT, 4096, MEM_L4_CV3_BIAS, 64);
    load_layer_generic(&L4_BOT_CV1_Params, "_model.4_m_m.0_cv1_conv_Conv", MEM_L4_BOT_CV1_WEIGHT, 1024, MEM_L4_BOT_CV1_BIAS, 32);
    load_layer_generic(&L4_BOT_CV2_Params, "_model.4_m_m.0_cv2_conv_Conv", MEM_L4_BOT_CV2_WEIGHT, 9216, MEM_L4_BOT_CV2_BIAS, 32);
    load_layer_generic(&L4_BOT2_CV1_Params, "_model.4_m_m.1_cv1_conv_Conv", MEM_L4_BOT2_CV1_WEIGHT, 1024, MEM_L4_BOT2_CV1_BIAS, 32);
    load_layer_generic(&L4_BOT2_CV2_Params, "_model.4_m_m.1_cv2_conv_Conv", MEM_L4_BOT2_CV2_WEIGHT, 9216, MEM_L4_BOT2_CV2_BIAS, 32);

    // L5
    load_layer_generic(&L5_Params, "_model.5_conv_Conv", MEM_L5_WEIGHT, 73728, MEM_L5_BIAS, 128);

    // L6
    load_layer_generic(&L6_CV1_Params, "_model.6_cv1_conv_Conv", MEM_L6_CV1_WEIGHT, 8192, MEM_L6_CV1_BIAS, 64);
    load_layer_generic(&L6_CV2_Params, "_model.6_cv2_conv_Conv", MEM_L6_CV2_WEIGHT, 8192, MEM_L6_CV2_BIAS, 64);
    load_layer_generic(&L6_CV3_Params, "_model.6_cv3_conv_Conv", MEM_L6_CV3_WEIGHT, 16384, MEM_L6_CV3_BIAS, 128);
    load_layer_generic(&L6_BOT_CV1_Params, "_model.6_m_m.0_cv1_conv_Conv", MEM_L6_BOT_CV1_WEIGHT, 4096, MEM_L6_BOT_CV1_BIAS, 64);
    load_layer_generic(&L6_BOT_CV2_Params, "_model.6_m_m.0_cv2_conv_Conv", MEM_L6_BOT_CV2_WEIGHT, 36864, MEM_L6_BOT_CV2_BIAS, 64);
    load_layer_generic(&L6_BOT2_CV1_Params, "_model.6_m_m.1_cv1_conv_Conv", MEM_L6_BOT2_CV1_WEIGHT, 4096, MEM_L6_BOT2_CV1_BIAS, 64);
    load_layer_generic(&L6_BOT2_CV2_Params, "_model.6_m_m.1_cv2_conv_Conv", MEM_L6_BOT2_CV2_WEIGHT, 36864, MEM_L6_BOT2_CV2_BIAS, 64);
    load_layer_generic(&L6_BOT3_CV1_Params, "_model.6_m_m.2_cv1_conv_Conv", MEM_L6_BOT3_CV1_WEIGHT, 4096, MEM_L6_BOT3_CV1_BIAS, 64);
    load_layer_generic(&L6_BOT3_CV2_Params, "_model.6_m_m.2_cv2_conv_Conv", MEM_L6_BOT3_CV2_WEIGHT, 36864, MEM_L6_BOT3_CV2_BIAS, 64);

    // L7
    load_layer_generic(&L7_Params, "_model.7_conv_Conv", MEM_L7_WEIGHT, 294912, MEM_L7_BIAS, 256);

    // L8
    load_layer_generic(&L8_CV1_Params, "_model.8_cv1_conv_Conv", MEM_L8_CV1_WEIGHT, 32768, MEM_L8_CV1_BIAS, 128);
    load_layer_generic(&L8_CV2_Params, "_model.8_cv2_conv_Conv", MEM_L8_CV2_WEIGHT, 32768, MEM_L8_CV2_BIAS, 128);
    load_layer_generic(&L8_CV3_Params, "_model.8_cv3_conv_Conv", MEM_L8_CV3_WEIGHT, 65536, MEM_L8_CV3_BIAS, 256);
    load_layer_generic(&L8_BOT_CV1_Params, "_model.8_m_m.0_cv1_conv_Conv", MEM_L8_BOT_CV1_WEIGHT, 16384, MEM_L8_BOT_CV1_BIAS, 128);
    load_layer_generic(&L8_BOT_CV2_Params, "_model.8_m_m.0_cv2_conv_Conv", MEM_L8_BOT_CV2_WEIGHT, 147456, MEM_L8_BOT_CV2_BIAS, 128);

    // L9
    load_layer_generic(&L9_CV1_Params, "_model.9_cv1_conv_Conv", MEM_L9_CV1_WEIGHT, 32768, MEM_L9_CV1_BIAS, 128);
    load_layer_generic(&L9_CV2_Params, "_model.9_cv2_conv_Conv", MEM_L9_CV2_WEIGHT, 131072, MEM_L9_CV2_BIAS, 256);

    // L10
    load_layer_generic(&L10_Params, "_model.10_conv_Conv", MEM_L10_WEIGHT, 32768, MEM_L10_BIAS, 128);

    // L13
    load_layer_generic(&L13_CV1_Params, "_model.13_cv1_conv_Conv", MEM_L13_CV1_WEIGHT, 16384, MEM_L13_CV1_BIAS, 64);
    load_layer_generic(&L13_CV2_Params, "_model.13_cv2_conv_Conv", MEM_L13_CV2_WEIGHT, 16384, MEM_L13_CV2_BIAS, 64);
    load_layer_generic(&L13_CV3_Params, "_model.13_cv3_conv_Conv", MEM_L13_CV3_WEIGHT, 32768, MEM_L13_CV3_BIAS, 128);
    load_layer_generic(&L13_BOT_CV1_Params, "_model.13_m_m.0_cv1_conv_Conv", MEM_L13_BOT_CV1_WEIGHT, 4096, MEM_L13_BOT_CV1_BIAS, 64);
    load_layer_generic(&L13_BOT_CV2_Params, "_model.13_m_m.0_cv2_conv_Conv", MEM_L13_BOT_CV2_WEIGHT, 36864, MEM_L13_BOT_CV2_BIAS, 64);

    // L14
    load_layer_generic(&L14_Params, "_model.14_conv_Conv", MEM_L14_WEIGHT, 8192, MEM_L14_BIAS, 64);

    // L17
    load_layer_generic(&L17_CV1_Params, "_model.17_cv1_conv_Conv", MEM_L17_CV1_WEIGHT, 4096, MEM_L17_CV1_BIAS, 32);
    load_layer_generic(&L17_CV2_Params, "_model.17_cv2_conv_Conv", MEM_L17_CV2_WEIGHT, 4096, MEM_L17_CV2_BIAS, 32);
    load_layer_generic(&L17_CV3_Params, "_model.17_cv3_conv_Conv", MEM_L17_CV3_WEIGHT, 8192, MEM_L17_CV3_BIAS, 64);
    load_layer_generic(&L17_BOT_CV1_Params, "_model.17_m_m.0_cv1_conv_Conv", MEM_L17_BOT_CV1_WEIGHT, 1024, MEM_L17_BOT_CV1_BIAS, 32);
    load_layer_generic(&L17_BOT_CV2_Params, "_model.17_m_m.0_cv2_conv_Conv", MEM_L17_BOT_CV2_WEIGHT, 9216, MEM_L17_BOT_CV2_BIAS, 32);

    // L18
    load_layer_generic(&L18_Params, "_model.18_conv_Conv", MEM_L18_WEIGHT, 36864, MEM_L18_BIAS, 64);

    // L20
    load_layer_generic(&L20_CV1_Params, "_model.20_cv1_conv_Conv", MEM_L20_CV1_WEIGHT, 16384, MEM_L20_CV1_BIAS, 64);
    load_layer_generic(&L20_CV2_Params, "_model.20_cv2_conv_Conv", MEM_L20_CV2_WEIGHT, 16384, MEM_L20_CV2_BIAS, 64);
    load_layer_generic(&L20_CV3_Params, "_model.20_cv3_conv_Conv", MEM_L20_CV3_WEIGHT, 32768, MEM_L20_CV3_BIAS, 128);
    load_layer_generic(&L20_BOT_CV1_Params, "_model.20_m_m.0_cv1_conv_Conv", MEM_L20_BOT_CV1_WEIGHT, 4096, MEM_L20_BOT_CV1_BIAS, 64);
    load_layer_generic(&L20_BOT_CV2_Params, "_model.20_m_m.0_cv2_conv_Conv", MEM_L20_BOT_CV2_WEIGHT, 36864, MEM_L20_BOT_CV2_BIAS, 64);

    // L21
    load_layer_generic(&L21_Params, "_model.21_conv_Conv", MEM_L21_WEIGHT, 147456, MEM_L21_BIAS, 128);

    // L23
    load_layer_generic(&L23_CV1_Params, "_model.23_cv1_conv_Conv", MEM_L23_CV1_WEIGHT, 65536, MEM_L23_CV1_BIAS, 128);
    load_layer_generic(&L23_CV2_Params, "_model.23_cv2_conv_Conv", MEM_L23_CV2_WEIGHT, 65536, MEM_L23_CV2_BIAS, 128);
    load_layer_generic(&L23_CV3_Params, "_model.23_cv3_conv_Conv", MEM_L23_CV3_WEIGHT, 131072, MEM_L23_CV3_BIAS, 256);
    load_layer_generic(&L23_BOT_CV1_Params, "_model.23_m_m.0_cv1_conv_Conv", MEM_L23_BOT_CV1_WEIGHT, 16384, MEM_L23_BOT_CV1_BIAS, 128);
    load_layer_generic(&L23_BOT_CV2_Params, "_model.23_m_m.0_cv2_conv_Conv", MEM_L23_BOT_CV2_WEIGHT, 147456, MEM_L23_BOT_CV2_BIAS, 128);

    // --- Detect Heads ---
    // [修改] Head 层需要使用 load_head_layer 来加载 Scale
    load_head_layer(&HEAD_P3_Params, "_model.24_m.0_Conv", MEM_HEAD_P3_WEIGHT, 1152, MEM_HEAD_P3_BIAS, 18, MEM_HEAD_P3_W_SCALE, 18);
    load_head_layer(&HEAD_P4_Params, "_model.24_m.1_Conv", MEM_HEAD_P4_WEIGHT, 2304, MEM_HEAD_P4_BIAS, 18, MEM_HEAD_P4_W_SCALE, 18);
    load_head_layer(&HEAD_P5_Params, "_model.24_m.2_Conv", MEM_HEAD_P5_WEIGHT, 4608, MEM_HEAD_P5_BIAS, 18, MEM_HEAD_P5_W_SCALE, 18);

    printf("=== All Layers Loaded ===\n");
}

#endif // YOLO_ARRAYS_H