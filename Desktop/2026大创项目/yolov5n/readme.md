gcc -std=c11 -O2 -Wall -Wextra main.c -o main -lm
python compare.py weight_quant_tensorrt/Conv_0_weight_quant.txt TXT/Conv_0_weight_quant.txt
gcc -std=c11 -O2 -Wall -Wextra m.c -o main -lm

    // 动态构建文件名，包含 i
    char filename_cv1[256];  // 假设路径长度不超过 256 字符，根据实际情况调整
    sprintf(filename_cv1, TXT_DIR_debug "debug_c3_bot_cv1_%d", i);
    
    // Bot CV1: curr_input -> temp_buf3
    conv2D_sp(curr_input, mnist->temp_buf3, b_cv1->weight, b_cv1->bias, h, w, c_mid, h, w, c_mid, 1, 1, 0);
    RQ(mnist->temp_buf3, b_cv1->weight_scale, b_cv1->input_scale, b_cv1->output_scale, c_mid, h*w);
    relu(mnist->temp_buf3, size);
    output_to_txt(filename_cv1, mnist->temp_buf3, size);
    
    // 动态构建第二个文件名，包含 i
    char filename_cv2[256];  // 同上
    sprintf(filename_cv2, TXT_DIR_debug "debug_c3_bot_cv2_%d", i);
    
    // Bot CV2: temp_buf3 -> curr_output
    conv2D_sp(mnist->temp_buf3, curr_output, b_cv2->weight, b_cv2->bias, h, w, c_mid, h, w, c_mid, 3, 1, 1);
    RQ(curr_output, b_cv2->weight_scale, b_cv2->input_scale, b_cv2->output_scale, c_mid, h*w);  // 修复：操作 curr_output
    relu(curr_output, size);  // 修复：操作 curr_output
    output_to_txt(filename_cv2, curr_output, size);