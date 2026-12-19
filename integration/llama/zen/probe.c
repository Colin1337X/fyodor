/* Synthetic GGML MUL_MAT. No model, tokenizer, or CUDA device used. */
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <windows.h>
typedef uint64_t (*four_calls_t)(void);
static four_calls_t four_calls;
static uint32_t u=9371;
static float random_float(void) {
    u ^= u << 13; u ^= u >> 17; u ^= u << 5;
    return ((int)(u&65535)-32768)/131072.0f;
}
static double now(void) {
    LARGE_INTEGER n,f;
    QueryPerformanceCounter(&n);
    QueryPerformanceFrequency(&f);
    return (double)n.QuadPart/(double)f.QuadPart;
}
static void test(enum ggml_type ty,int cols,int k,int m,int nth,int reps,FILE *out) {
    size_t bytes=ggml_row_size(ty,k)*m;
    struct ggml_init_params pp={bytes+96*1024*1024,NULL,false};
    struct ggml_context *ctx=ggml_init(pp);
    struct ggml_tensor *a=ggml_new_tensor_2d(ctx,ty,k,m);
    struct ggml_tensor *b=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,cols);
    struct ggml_tensor *c=ggml_mul_mat(ctx,a,b);
    struct ggml_cgraph *g=ggml_new_graph(ctx);
    ggml_build_forward_expand(g,c);
    int seedrows=m<64?m:64;
    float *tmp=malloc((size_t)k*seedrows*sizeof(float));
    for(int i=0;i<seedrows*k;i++) tmp[i]=random_float();
    size_t filled=ggml_quantize_chunk(ty,tmp,a->data,0,seedrows,k,NULL);
    if(filled!=ggml_row_size(ty,k)*seedrows) exit(6);
    free(tmp);
    while(filled<bytes) {
       size_t length=filled>bytes-filled?bytes-filled:filled;
       memcpy((char*)a->data+filled,a->data,length);
       filled+=length;
    }
    for(int i=0;i<cols*k;i++) ((float *)b->data)[i]=random_float();
    struct ggml_cplan plan=ggml_graph_plan(g,nth,NULL);
    if (plan.work_size) plan.work_data=malloc(plan.work_size);
    uint64_t before=four_calls?four_calls():0;
    if (ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) exit(4);
    const float *values=(const float *)c->data;
    for(int i=0;i<cols*m;i++) if(!isfinite(values[i])) exit(5);
    fwrite(c->data,sizeof(float),cols*m,out);
    printf("%s,%d,%d,%d,%d,%zu",ggml_type_name(ty),k,m,cols,nth,bytes);
    for(int r=0;r<reps;r++) {
       double start=now();
       if(ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) exit(3);
       printf(",%.7f",now()-start);
    }
    puts(""); fflush(stdout);
    if (four_calls && four_calls()-before!=(cols==4?(uint64_t)(reps+1):0)) {
        fprintf(stderr,"Unexpected dispatch count at %s, %d columns\n",ggml_type_name(ty),cols);
        exit(8);
    }
    free(plan.work_data);
    ggml_free(ctx);
}
int main(int argc,char **argv) {
    if(argc!=4) return 1;
    ggml_cpu_init();
    four_calls=(four_calls_t)GetProcAddress(GetModuleHandleA("ggml-cpu.dll"),"fyodor_cpu_four_calls");
    FILE *f=fopen(argv[1],"wb");
    if(!f) return 2;
    int nth=atoi(argv[2]),reps=atoi(argv[3]);
    for (int t=0;t<2;t++) {
       enum ggml_type ty=t?GGML_TYPE_Q6_K:GGML_TYPE_Q4_K;
       for(int col=1;col<=5;col++) test(ty,col,5376,213,nth,0,f);
       for(int col=1;col<=4;col+=3) {
          test(ty,col,5376,21504,nth,reps,f);
          test(ty,col,21504,5376,nth,reps,f);
       }
    }
    if (four_calls) fprintf(stderr,"fyodor_cpu_four_calls: %llu\n",(unsigned long long)four_calls());
    fclose(f);
    return 0;
}
