    if (fy_four_enabled && ne11 == 4 && ir1_start == 0 && ir1_end == 4 && ne02 == 1 && ne03 == 1 &&
        ne12 == 1 && ne13 == 1 && dst->type == GGML_TYPE_F32 && nb0 == sizeof(float) &&
        num_rows_per_vec_dot == 1 && vec_dot_type == GGML_TYPE_Q8_K && ne00 % QK_K == 0 &&
        ne00 / QK_K <= INT_MAX && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K)) {
        if (ir0_start == 0) _InterlockedIncrement64(&fy_four_count);
        for (int64_t row=ir0_start;row<ir0_end;++row) {
            const char *x = (const char *)src0->data + row*nb01;
            char *out = (char *)dst->data + row*nb0;
            if (type == GGML_TYPE_Q4_K) {
                fy_q4_four((const block_q4_K *)x,(const char *)wdata,src1_col_stride,out,nb1,(int)(ne00/QK_K));
            } else {
                fy_q6_four((const block_q6_K *)x,(const char *)wdata,src1_col_stride,out,nb1,(int)(ne00/QK_K));
            }
        }
        return;
    }
