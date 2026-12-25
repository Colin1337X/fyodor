#include "compute.h"
#include "cuda_source.h"

#include <cuda.h>
#include <nvrtc.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <limits.h>
#include "blas.h"
#ifdef NYA_ENABLE_CUTLASS
#include "cutlass/host.h"
#endif

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define NYA_CUDA_WEIGHT_LIMIT 2048

typedef struct nya_cuda_weight {
    const void *source;
    size_t rows, columns, bytes;
    unsigned int type;
    CUdeviceptr memory;
} nya_cuda_weight;

/* API function pointers, headers, modules and device allocations are all owned
   by this removable directory. The rest of the backend only sees C handles. */
typedef struct nya_cuda_context {
    void *driver_library, *compiler_library, *builtins_library;
    CUdevice device;
    CUcontext context;
    CUmodule module;
    CUfunction function;
    CUfunction assisted_vector;
    unsigned long long assisted_ffn_calls;
    CUfunction dot[31], gate_up_q4, gate_up_2048;
    CUfunction integer_add, integer_qkv[2], integer_q6_add, byte_gate, gemma_gate;
    CUfunction byte_dot, byte_add, byte_qkv[2];
    CUfunction gemm[31];
    CUfunction gemm_large[31];
    CUfunction small_batch[31], small_reuse[31][2];
    CUfunction interleave_four, interleaved_reuse[31], interleaved_integer_q4;
    CUfunction interleave_two, interleaved_two_q6;
    CUfunction wide_batch_split[2];
    CUfunction expand[31];
    CUfunction expand_transposed[31];
    nya_cuda_blas blas;
#ifdef NYA_ENABLE_CUTLASS
    nya_cuda_cutlass cutlass;
#endif
    CUdeviceptr blas_storage;
    size_t blas_bytes;
    unsigned gemm_tile;
    int reference;
    CUstream stream;
    CUdeviceptr input, output;
    size_t input_bytes, output_bytes, cached_bytes, cache_limit, weight_count;
    int grid_limit, failed;
    nya_cuda_weight weights[NYA_CUDA_WEIGHT_LIMIT];
    CUresult (CUDAAPI *init)(unsigned int);
    CUresult (CUDAAPI *device_get)(CUdevice *, int);
    CUresult (CUDAAPI *attribute)(int *, CUdevice_attribute, CUdevice);
    CUresult (CUDAAPI *retain)(CUcontext *, CUdevice);
    CUresult (CUDAAPI *release)(CUdevice);
    CUresult (CUDAAPI *push)(CUcontext);
    CUresult (CUDAAPI *pop)(CUcontext *);
    CUresult (CUDAAPI *memory_info)(size_t *, size_t *);
    CUresult (CUDAAPI *allocate)(CUdeviceptr *, size_t);
    CUresult (CUDAAPI *deallocate)(CUdeviceptr);
    CUresult (CUDAAPI *upload)(CUdeviceptr, const void *, size_t);
    CUresult (CUDAAPI *download)(void *, CUdeviceptr, size_t);
    CUresult (CUDAAPI *module_load)(CUmodule *, const void *);
    CUresult (CUDAAPI *module_unload)(CUmodule);
    CUresult (CUDAAPI *function_get)(CUfunction *, CUmodule, const char *);
    CUresult (CUDAAPI *stream_create)(CUstream *, unsigned int);
    CUresult (CUDAAPI *stream_destroy)(CUstream);
    CUresult (CUDAAPI *stream_sync)(CUstream);
    CUresult (CUDAAPI *launch)(CUfunction, unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void **, void **);
    CUresult (CUDAAPI *capture_begin)(CUstream, CUstreamCaptureMode);
    CUresult (CUDAAPI *capture_end)(CUstream, CUgraph *);
    CUresult (CUDAAPI *graph_instantiate)(CUgraphExec *, CUgraph, unsigned long long);
    CUresult (CUDAAPI *graph_launch)(CUgraphExec, CUstream);
    CUresult (CUDAAPI *graph_free)(CUgraph);
    CUresult (CUDAAPI *graph_exec_free)(CUgraphExec);
    CUresult (CUDAAPI *event_create)(CUevent *, unsigned);
    CUresult (CUDAAPI *event_record)(CUevent, CUstream);
    CUresult (CUDAAPI *event_elapsed)(float *, CUevent, CUevent);
    CUresult (CUDAAPI *event_free)(CUevent);
    nvrtcResult (*program_create)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
    nvrtcResult (*program_compile)(nvrtcProgram, int, const char *const *);
    nvrtcResult (*program_destroy)(nvrtcProgram *);
    nvrtcResult (*ptx_size)(nvrtcProgram, size_t *);
    nvrtcResult (*ptx_get)(nvrtcProgram, char *);
    nvrtcResult (*log_size)(nvrtcProgram, size_t *);
    nvrtcResult (*log_get)(nvrtcProgram, char *);
    nvrtcResult (*arch_count)(int *);
    nvrtcResult (*arch_get)(int *);
    nvrtcResult (*version)(int *, int *);
} nya_cuda_context;

/* Only measured batch 2/4 Q4/Q6 cases use weight reuse. Missing symbols,
   other formats/counts and reference mode retain existing dispatch. */
static CUfunction nya_cuda_narrow_kernel(const nya_cuda_context *c,unsigned type,
    unsigned batch,unsigned *grid_y)
{
    *grid_y=batch;
    if(c->reference || type>=31 || batch<2 || batch>8)return NULL;
    if(batch==2 || batch==4) {
        CUfunction reuse=c->small_reuse[type][batch==4];
        if(reuse) {*grid_y=1;return reuse;}
    }
    return c->small_batch[type];
}


static void *nya_cuda_open(const char *path, int driver)
{
#ifdef _WIN32
    if (driver) return (void *)LoadLibraryExW(L"nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (n <= 0 || (size_t)n > SIZE_MAX / sizeof(wchar_t)) return NULL;
    wchar_t *wide = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
    if (wide == NULL) return NULL;
    void *library = NULL;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, n) == n)
        library = (void *)LoadLibraryExW(wide, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    free(wide);
    return library;
#else
    return dlopen(driver ? "libcuda.so.1" : path, RTLD_NOW | RTLD_LOCAL);
#endif
}

static void nya_cuda_close(void *library)
{
    if (library == NULL) return;
#ifdef _WIN32
    FreeLibrary((HMODULE)library);
#else
    dlclose(library);
#endif
}

static int nya_cuda_symbol(void *library, const char *name, void *destination, size_t size)
{
#ifdef _WIN32
    FARPROC address = GetProcAddress((HMODULE)library, name);
#else
    void *address = dlsym(library, name);
#endif
    /* These OS APIs define conversion to callable symbols. memcpy avoids
       ISO-C object/function pointer casts and verifies the platform ABI size. */
    if (address == NULL || sizeof(address) != size) return -1;
    memcpy(destination, &address, size);
    return 0;
}

/* Query the display device without compiling kernels or creating a context.
   A remapped CUDA ordinal may not match NVML, so leave that case unknown. */
int nya_cuda_memory_snapshot(uint64_t *available, uint64_t *total)
{
    if (getenv("CUDA_VISIBLE_DEVICES") != NULL) return -1;
#ifdef _WIN32
    void *lib = (void *)LoadLibraryExW(L"nvml.dll",NULL,LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
    void *lib = dlopen("libnvidia-ml.so.1",RTLD_NOW|RTLD_LOCAL);
#endif
    if (!lib) return -1;
    int (*init)(void), (*shutdown_nvml)(void), (*get_device)(unsigned,void **), (*count)(unsigned *);
    struct nv_memory { unsigned long long total, free, used; } memory;
    int (*info)(void *,struct nv_memory *);
    int result = -1;
    if (!nya_cuda_symbol(lib,"nvmlInit_v2",&init,sizeof(init)) &&
        !nya_cuda_symbol(lib,"nvmlShutdown",&shutdown_nvml,sizeof(shutdown_nvml)) &&
        !nya_cuda_symbol(lib,"nvmlDeviceGetCount_v2",&count,sizeof(count)) &&
        !nya_cuda_symbol(lib,"nvmlDeviceGetHandleByIndex_v2",&get_device,sizeof(get_device)) &&
        !nya_cuda_symbol(lib,"nvmlDeviceGetMemoryInfo",&info,sizeof(info)) && !init()) {
        void *device;
        unsigned n;
        if (!count(&n) && n == 1 && !get_device(0,&device) && !info(device,&memory) && memory.free <= memory.total) {
            *available = memory.free;
            *total = memory.total;
            result = 0;
        }
        shutdown_nvml();
    }
    nya_cuda_close(lib);
    return result;
}

#ifdef NYA_ENABLE_CUTLASS
#include "cutlass/loader.inc"
#endif
#include "blas.inc"

#ifdef _WIN32
/* Setup places NVRTC beside the tools, one level below the desktop.
   Resolve the installed copy independently of PATH and the working directory. */
static void *nya_cuda_bundled_compiler(void)
{
    wchar_t path[32768];
    DWORD length = GetModuleFileNameW(NULL, path, 32768);
    if (!length || length >= 32768) return NULL;
    wchar_t *leaf = wcsrchr(path, L'\\');
    if (!leaf) return NULL;
    ++leaf;
    const wchar_t *relative = !_wcsicmp(leaf, L"fyodor-desktop.exe") ?
        L"backend\\nvrtc64_130_0.dll" : L"nvrtc64_130_0.dll";
    size_t count = wcslen(relative) + 1;
    if ((size_t)(leaf - path) + count > 32768) return NULL;
    memcpy(leaf, relative, count * sizeof(wchar_t));
    return (void *)LoadLibraryExW(path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
}
#endif

static void *nya_cuda_compiler(void)
{
    const char *explicit_path = getenv("NYA_CUDA_NVRTC");
    if (explicit_path != NULL && explicit_path[0] != '\0') return nya_cuda_open(explicit_path, 0);
    /* A packaged executable may move away from the build machine. A missing
       configured default must not prevent discovery in the installed toolkit. */
    if (nya_nvrtc_default[0] != '\0') {
        void *configured = nya_cuda_open(nya_nvrtc_default, 0);
        if (configured != NULL) return configured;
    }
#ifdef _WIN32
    void *bundled = nya_cuda_bundled_compiler();
    if (bundled) return bundled;
    const char *toolkit = getenv("CUDA_PATH");
    if (toolkit != NULL) {
        const char *names[] = {"bin/x64/nvrtc64_130_0.dll", "bin/nvrtc64_130_0.dll", "bin/nvrtc64_120_0.dll"};
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
            char path[32768];
            int n = snprintf(path, sizeof(path), "%s/%s", toolkit, names[i]);
            if (n > 0 && (size_t)n < sizeof(path)) {
                void *library = nya_cuda_open(path, 0);
                if (library != NULL) return library;
            }
        }
    }
    return NULL;
#else
    void *library = nya_cuda_open("libnvrtc.so", 0);
    if (library == NULL) library = nya_cuda_open("libnvrtc.so.13", 0);
    if (library == NULL) library = nya_cuda_open("libnvrtc.so.12", 0);
    return library;
#endif
}

void nya_cuda_free(nya_cuda_context *c)
{
    if (c == NULL) return;
    const char *mtp_trace=getenv("NYA_MTP_TRACE");
    if(c->assisted_ffn_calls && mtp_trace && !strcmp(mtp_trace,"1"))
        fprintf(stderr,"CUDA assisted feed-forward calls: %llu\n",c->assisted_ffn_calls);
    if (c->context != NULL) {
        /* Restore the caller's current context after cleanup. A retained
           primary context is released, never reset or destroyed globally. */
        if (c->push(c->context) == CUDA_SUCCESS) {
            CUcontext previous;
            if (c->stream != NULL) c->stream_sync(c->stream);
            nya_blas_close(c);
#ifdef NYA_ENABLE_CUTLASS
            nya_cutlass_close(c);
#endif
            if (c->blas_storage) c->deallocate(c->blas_storage);
            for (size_t i = 0; i < c->weight_count; ++i) c->deallocate(c->weights[i].memory);
            if (c->input != 0) c->deallocate(c->input);
            if (c->output != 0) c->deallocate(c->output);
            if (c->module != NULL) c->module_unload(c->module);
            if (c->stream != NULL) c->stream_destroy(c->stream);
            c->pop(&previous);
        }
        c->release(c->device);
    }
    nya_cuda_close(c->compiler_library); nya_cuda_close(c->builtins_library);
    nya_cuda_close(c->driver_library); free(c);
}

/* Each context compiles only its execution domain. Inference does not compile
   training kernels, and training neither compiles inference attention/graphs
   nor loads optional inference matrix libraries. */
static nya_cuda_context *nya_cuda_create_for(int training)
{
    nya_cuda_context *c = (nya_cuda_context *)calloc(1, sizeof(*c));
    nvrtcProgram program = NULL;
    char *ptx = NULL;
    int pushed = 0, major, minor, count, architectures[256], selected = 0;
    CUcontext previous;
    size_t free_bytes, total_bytes, ptx_bytes;
    if (c == NULL) return NULL;
    c->driver_library = nya_cuda_open(NULL, 1);
    c->compiler_library = nya_cuda_compiler();
    if (c->driver_library == NULL || c->compiler_library == NULL) goto failure;
#define DRIVER(field, symbol) do { if (nya_cuda_symbol(c->driver_library, symbol, &c->field, sizeof(c->field)) != 0) goto failure; } while (0)
#define COMPILER(field, symbol) do { if (nya_cuda_symbol(c->compiler_library, symbol, &c->field, sizeof(c->field)) != 0) goto failure; } while (0)
    DRIVER(init, "cuInit"); DRIVER(device_get, "cuDeviceGet"); DRIVER(attribute, "cuDeviceGetAttribute");
    DRIVER(retain, "cuDevicePrimaryCtxRetain"); DRIVER(release, "cuDevicePrimaryCtxRelease_v2");
    DRIVER(push, "cuCtxPushCurrent_v2"); DRIVER(pop, "cuCtxPopCurrent_v2");
    DRIVER(memory_info, "cuMemGetInfo_v2"); DRIVER(allocate, "cuMemAlloc_v2"); DRIVER(deallocate, "cuMemFree_v2");
    DRIVER(upload, "cuMemcpyHtoD_v2"); DRIVER(download, "cuMemcpyDtoH_v2");
    DRIVER(module_load, "cuModuleLoadData"); DRIVER(module_unload, "cuModuleUnload"); DRIVER(function_get, "cuModuleGetFunction");
    DRIVER(stream_create, "cuStreamCreate"); DRIVER(stream_destroy, "cuStreamDestroy_v2"); DRIVER(stream_sync, "cuStreamSynchronize");
    DRIVER(launch, "cuLaunchKernel");
    DRIVER(capture_begin, "cuStreamBeginCapture_v2"); DRIVER(capture_end, "cuStreamEndCapture");
    DRIVER(graph_instantiate, "cuGraphInstantiateWithFlags");
    DRIVER(graph_launch, "cuGraphLaunch"); DRIVER(graph_free, "cuGraphDestroy"); DRIVER(graph_exec_free, "cuGraphExecDestroy");
    DRIVER(event_create, "cuEventCreate"); DRIVER(event_record, "cuEventRecord");
    DRIVER(event_elapsed, "cuEventElapsedTime"); DRIVER(event_free, "cuEventDestroy_v2");
    COMPILER(program_create, "nvrtcCreateProgram"); COMPILER(program_compile, "nvrtcCompileProgram"); COMPILER(program_destroy, "nvrtcDestroyProgram");
    COMPILER(ptx_size, "nvrtcGetPTXSize"); COMPILER(ptx_get, "nvrtcGetPTX");
    COMPILER(log_size, "nvrtcGetProgramLogSize"); COMPILER(log_get, "nvrtcGetProgramLog");
    COMPILER(arch_count, "nvrtcGetNumSupportedArchs"); COMPILER(arch_get, "nvrtcGetSupportedArchs");
    COMPILER(version, "nvrtcVersion");
#undef DRIVER
#undef COMPILER
#ifdef _WIN32
    /* NVRTC loads its builtins lazily during compilation. The temporary DLL
       search scope of LoadLibraryEx has ended by then. Preload the exact sibling
       DLL by absolute path without changing the process-wide DLL search path. */
    if (c->version(&major, &minor) != NVRTC_SUCCESS || major < 1 || major > 100 || minor < 0 || minor > 99) goto failure;
    wchar_t compiler_path[32768];
    DWORD path_length = GetModuleFileNameW((HMODULE)c->compiler_library, compiler_path, 32768);
    if (path_length == 0 || path_length >= 32768) goto failure;
    wchar_t *separator = wcsrchr(compiler_path, L'\\');
    if (separator == NULL) goto failure;
    size_t prefix_length = (size_t)(separator + 1 - compiler_path);
    if (swprintf(compiler_path + prefix_length, 32768 - prefix_length, L"nvrtc-builtins64_%d%d.dll", major, minor) < 0) goto failure;
    c->builtins_library = (void *)LoadLibraryExW(compiler_path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (c->builtins_library == NULL) goto failure;
#endif
    if (c->init(0) != CUDA_SUCCESS || c->device_get(&c->device, 0) != CUDA_SUCCESS ||
        c->attribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, c->device) != CUDA_SUCCESS ||
        c->attribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, c->device) != CUDA_SUCCESS ||
        major < 1 || major > 100 || minor < 0 || minor > 9 ||
        c->attribute(&c->grid_limit, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, c->device) != CUDA_SUCCESS || c->grid_limit <= 0 ||
        c->arch_count(&count) != NVRTC_SUCCESS || count <= 0 || count > 256 || c->arch_get(architectures) != NVRTC_SUCCESS) goto failure;
    for (int i = 0; i < count; ++i) if (architectures[i] <= major * 10 + minor && architectures[i] > selected) selected = architectures[i];
    if (selected == 0) goto failure;
    char architecture[64];
    snprintf(architecture, sizeof(architecture), "--gpu-architecture=compute_%d", selected);
    const char *reference = getenv("NYA_CUDA_REFERENCE");
    c->reference = reference != NULL && strcmp(reference, "1") == 0;
    /* Training follows separate CPU products/additions. FMA contraction in a
       cancelling gradient can become a material AdamW trajectory difference.
       Inference retains its existing independently selected compilation. */
    const char *options[] = {architecture, "--std=c++11", (training || c->reference) ? "--fmad=false" : "--fmad=true", c->reference ? "-DNYA_CUDA_REFERENCE_MATH=1" : "-DNYA_CUDA_FAST_MATH=1"};
    const unsigned char *source = training ? nya_cuda_training_source : nya_cuda_source;
    const char *source_name = training ? "fyodor_training.cu" : "fyodor_inference.cu";
    if (c->program_create(&program, (const char *)source, source_name, 0, NULL, NULL) != NVRTC_SUCCESS) goto failure;
    if (c->program_compile(program, 4, options) != NVRTC_SUCCESS) {
        if (getenv("NYA_CUDA_DEBUG") != NULL) {
            size_t log_bytes;
            if (c->log_size(program, &log_bytes) == NVRTC_SUCCESS && log_bytes > 0 && log_bytes < 65536) {
                char *log = (char *)calloc(log_bytes + 1, 1);
                if (log != NULL) { if (c->log_get(program, log) == NVRTC_SUCCESS) fprintf(stderr, "CUDA compile: %s\n", log); free(log); }
            }
        }
        goto failure;
    }
    if (c->ptx_size(program, &ptx_bytes) != NVRTC_SUCCESS || ptx_bytes == 0 || ptx_bytes > 16U * 1024U * 1024U) goto failure;
    ptx = (char *)malloc(ptx_bytes);
    if (ptx == NULL || c->ptx_get(program, ptx) != NVRTC_SUCCESS) goto failure;
    c->program_destroy(&program); program = NULL;
    if (c->retain(&c->context, c->device) != CUDA_SUCCESS) goto failure;
    if (c->push(c->context) != CUDA_SUCCESS) goto failure;
    pushed = 1;
    if (c->module_load(&c->module, ptx) != CUDA_SUCCESS || c->function_get(&c->function, c->module, "nya_matvec") != CUDA_SUCCESS ||
        c->stream_create(&c->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS || c->memory_info(&free_bytes, &total_bytes) != CUDA_SUCCESS) goto failure;
    if (c->function_get(&c->gate_up_q4, c->module, "nya_gate_up_q4") != CUDA_SUCCESS) goto failure;
#ifdef NYA_FIXED_GATE
    const char *fixed_gate = getenv("NYA_CUDA_FIXED_GATE");
    if (fixed_gate && !strcmp(fixed_gate,"1")) {
        CUfunction candidate = NULL;
        if (c->function_get(&candidate,c->module,"nya_gate_up_q4_w2_2048") == CUDA_SUCCESS)
            c->gate_up_2048 = candidate;
    }
#endif
#ifdef NYA_INTEGER_GATE
    const char *integer_gate = getenv("NYA_CUDA_INTEGER_GATE");
    if (integer_gate && !strcmp(integer_gate,"1")) {
        CUfunction candidate = NULL;
        if (c->function_get(&candidate,c->module,"nya_gate_up_integer_2048") == CUDA_SUCCESS)
            c->gate_up_2048 = candidate;
    }
#endif
#ifdef NYA_WIDE_BATCH_SPLIT
    if(!c->reference) {
        static const char *names[]={"nya_attention_batch_split16_split","nya_attention_batch_split16_ring_split"};
        for(unsigned i=0;i<2;++i) {
            CUfunction candidate=NULL;
            if(c->function_get(&candidate,c->module,names[i])==CUDA_SUCCESS)c->wide_batch_split[i]=candidate;
        }
    }
#endif
    const unsigned types[] = {0, 1, 2, 8, 12, 14, 30};
    for (size_t i = 0; i < sizeof(types)/sizeof(types[0]); ++i) {
        char name[32]; snprintf(name, sizeof(name), "nya_dot_%u", types[i]);
        if (c->function_get(&c->dot[types[i]], c->module, name) != CUDA_SUCCESS) goto failure;
        const char *tile_mode = getenv("NYA_CUDA_GEMM_TILE");
        c->gemm_tile = c->reference || (tile_mode && !strcmp(tile_mode,"32")) ? 32 : 64;
#ifdef NYA_SMALL_BATCH
        const char *small=getenv("NYA_CUDA_SMALL_BATCH");
        if(!c->reference && small && !strcmp(small,"1")) {
            snprintf(name,sizeof(name),"nya_small_batch_%u",types[i]);
            CUfunction candidate=NULL;
            if(c->function_get(&candidate,c->module,name)==CUDA_SUCCESS) c->small_batch[types[i]]=candidate;
        }
#endif
#ifdef NYA_SMALL_BATCH_REUSE
        const char *reuse=getenv("NYA_CUDA_SMALL_BATCH_REUSE");
        if(!c->reference && reuse && !strcmp(reuse,"1") && (types[i]==12 || types[i]==14)) {
            for(unsigned j=0;j<2;++j) {
                snprintf(name,sizeof(name),"nya_small_reuse_%u_%u",types[i],j?4U:2U);
                CUfunction candidate=NULL;
                if(c->function_get(&candidate,c->module,name)==CUDA_SUCCESS)c->small_reuse[types[i]][j]=candidate;
            }
        }
#endif
#ifdef NYA_INTERLEAVED_TWO
        if(!c->reference && types[i]==14) {
            CUfunction candidate=NULL;
            if(c->function_get(&candidate,c->module,"nya_interleave_two")==CUDA_SUCCESS)c->interleave_two=candidate;
            candidate=NULL;
            if(c->function_get(&candidate,c->module,"nya_interleaved_two_14_2")==CUDA_SUCCESS)c->interleaved_two_q6=candidate;
        }
#endif
#ifdef NYA_INTERLEAVED_REUSE
        if(!c->reference && (types[i]==12 || types[i]==14)) {
            if(!c->interleave_four) {
                CUfunction candidate=NULL;
                if(c->function_get(&candidate,c->module,"nya_interleave_four")==CUDA_SUCCESS)c->interleave_four=candidate;
            }
            snprintf(name,sizeof(name),"nya_interleaved_reuse_%u_4",types[i]);
            CUfunction candidate=NULL;
            if(c->function_get(&candidate,c->module,name)==CUDA_SUCCESS)c->interleaved_reuse[types[i]]=candidate;
#ifdef NYA_INTERLEAVED_INTEGER
            if(!training && types[i]==12 && c->interleave_four && c->interleaved_reuse[12]) {
                candidate=NULL;
                if(c->function_get(&candidate,c->module,"nya_interleaved_integer_12_4")==CUDA_SUCCESS)
                    c->interleaved_integer_q4=candidate;
            }
#endif
        }
#endif
        snprintf(name, sizeof(name), "nya_gemm_%u", types[i]);
        if (c->function_get(&c->gemm[types[i]], c->module, name) != CUDA_SUCCESS) goto failure;
        snprintf(name, sizeof(name), "nya_gemm64_%u", types[i]);
        if (c->function_get(&c->gemm_large[types[i]], c->module, name) != CUDA_SUCCESS) goto failure;
        snprintf(name, sizeof(name), "nya_expand_%u", types[i]);
        if (c->function_get(&c->expand[types[i]], c->module, name) != CUDA_SUCCESS) goto failure;
        snprintf(name, sizeof(name), "nya_expand_t_%u", types[i]);
        if (c->function_get(&c->expand_transposed[types[i]], c->module, name) != CUDA_SUCCESS) goto failure;
    }
#ifdef NYA_INTEGER_DOT
    const char *integer_dot = getenv("NYA_CUDA_INTEGER_DOT");
    if (!training && !c->reference && integer_dot && !strcmp(integer_dot,"1")) {
        CUfunction dot = NULL, add = NULL, qkv12 = NULL, qkv14 = NULL;
        /* Publish only a complete optional kernel group; otherwise keep native. */
        if (c->function_get(&dot,c->module,"nya_dot_integer_12") == CUDA_SUCCESS &&
            c->function_get(&add,c->module,"nya_add_integer_12") == CUDA_SUCCESS &&
            c->function_get(&qkv12,c->module,"nya_qkv_integer_12") == CUDA_SUCCESS &&
            c->function_get(&qkv14,c->module,"nya_qkv_integer_14") == CUDA_SUCCESS) {
            c->dot[12] = dot;
            c->integer_add = add;
            c->integer_qkv[0] = qkv12;
            c->integer_qkv[1] = qkv14;
        }
    }
#endif
#ifdef NYA_INTEGER_Q6
    const char *integer_q6 = getenv("NYA_CUDA_INTEGER_Q6");
    if (!training && !c->reference && integer_q6 && !strcmp(integer_q6,"1")) {
        CUfunction dot = NULL, add = NULL;
        if (c->function_get(&dot,c->module,"nya_dot_q6_large") == CUDA_SUCCESS &&
            c->function_get(&add,c->module,"nya_add_q6_large") == CUDA_SUCCESS) {
            c->dot[14] = dot;
            c->integer_q6_add = add;
        }
    }
#endif
#ifdef NYA_BYTE_GATE
    const char *byte_gate = getenv("NYA_CUDA_BYTE_GATE");
    if (!training && !c->reference && byte_gate && !strcmp(byte_gate,"1")) {
        CUfunction candidate = NULL;
        if (c->function_get(&candidate,c->module,"nya_gate_up_byte_scales_2048") == CUDA_SUCCESS)
            c->byte_gate = candidate;
    }
#endif
#ifdef NYA_GEMMA_GATE
    if (!training && !c->reference) {
        CUfunction candidate = NULL;
        if (c->function_get(&candidate,c->module,"nya_gate_up_gemma_byte_3840") == CUDA_SUCCESS)
            c->gemma_gate = candidate;
    }
#endif
#ifdef NYA_BYTE_DOT
    const char *byte_dot = getenv("NYA_CUDA_BYTE_DOT");
    if (!training && !c->reference && byte_dot && !strcmp(byte_dot,"1")) {
        CUfunction dot=NULL, add=NULL, qkv12=NULL, qkv14=NULL;
        if (c->function_get(&dot,c->module,"nya_dot_byte_12")==CUDA_SUCCESS &&
            c->function_get(&add,c->module,"nya_add_byte_12")==CUDA_SUCCESS &&
            c->function_get(&qkv12,c->module,"nya_qkv_byte_12")==CUDA_SUCCESS &&
            c->function_get(&qkv14,c->module,"nya_qkv_byte_14")==CUDA_SUCCESS) {
            c->byte_dot=dot; c->byte_add=add;
            c->byte_qkv[0]=qkv12; c->byte_qkv[1]=qkv14;
        }
    }
#endif
    if (!training) {
    nya_blas_open(c);
#ifdef NYA_ENABLE_CUTLASS
    nya_cutlass_open(c);
#endif
    }
    /* Leave at least a quarter of currently free device memory for other work.
       This is a per-context upper bound, not a reservation or eviction policy. */
    size_t reserve = free_bytes / 10;
    if (reserve < 256U * 1024U * 1024U) reserve = 256U * 1024U * 1024U;
    c->cache_limit = free_bytes > reserve ? free_bytes - reserve : 0;
    /* Optional upper bound for reproducible admission/OOM testing and sharing
       a GPU. The resident planner also reserves its complete KV/scratch budget. */
    const char *budget = getenv("NYA_CUDA_MEMORY_MIB");
    if (budget != NULL) {
        char *end;
        unsigned long long mib = strtoull(budget, &end, 10);
        if (budget[0] < '0' || budget[0] > '9' || *end || mib > SIZE_MAX / (1024U * 1024U)) goto failure;
        size_t limit = (size_t)mib * 1024U * 1024U;
        if (limit < c->cache_limit) c->cache_limit = limit;
    }
    if (c->pop(&previous) != CUDA_SUCCESS) { pushed = 0; goto failure; }
    free(ptx);
    return c;
failure:
    if (pushed) c->pop(&previous);
    if (program != NULL && c->program_destroy != NULL) c->program_destroy(&program);
    if (getenv("NYA_CUDA_DEBUG") != NULL) fprintf(stderr, "%s\n", training ?
        "CUDA training device unavailable" : "CUDA provider unavailable; CPU fallback selected");
    free(ptx); nya_cuda_free(c);
    return NULL;
}

nya_cuda_context *nya_cuda_create(void) { return nya_cuda_create_for(0); }

int nya_cuda_active(const nya_cuda_context *c) { return c != NULL && !c->failed; }

/* Grow vector buffers only when necessary; callers serialize this context.
   Free the previous buffer after successful allocation, preserving cleanup
   state if the driver reports out-of-memory. */
static int nya_cuda_grow(nya_cuda_context *c, CUdeviceptr *memory, size_t *capacity, size_t bytes)
{
    if (*capacity >= bytes) return 0;
    CUdeviceptr replacement = 0;
    if (c->allocate(&replacement, bytes) != CUDA_SUCCESS) return -1;
    if (*memory != 0 && c->deallocate(*memory) != CUDA_SUCCESS) { c->deallocate(replacement); return -1; }
    *memory = replacement; *capacity = bytes;
    return 0;
}

/* Standalone host-buffer dispatch is also useful for numerical kernel tests.
   Normal dense inference uses resident plans and never passes through here. */
static int nya_cuda_matmul_typed(nya_cuda_context *c, const void *weights, size_t rows, size_t columns,
    unsigned int type, const float *input, float *output, size_t batch)
{
    size_t block = 1, block_bytes = 4, row_bytes, bytes, index;
    CUcontext previous;
    int result = -1;
    if (!nya_cuda_active(c) || weights == NULL || input == NULL || output == NULL || rows == 0 || columns == 0 ||
        batch == 0 || batch > 512 || rows > (size_t)c->grid_limit ||
        columns > SIZE_MAX / sizeof(float) / batch || rows > SIZE_MAX / sizeof(float) / batch) return -1;
    switch (type) {
        case 0: break;
        case 1: case 30: block_bytes = 2; break;
        case 2: block = 32; block_bytes = 18; break;
        case 8: block = 32; block_bytes = 34; break;
        case 12: block = 256; block_bytes = 144; break;
        case 14: block = 256; block_bytes = 210; break;
        default: return -1;
    }
    if (columns % block != 0 || columns / block > SIZE_MAX / block_bytes) return -1;
    row_bytes = columns / block * block_bytes;
    if (rows > SIZE_MAX / row_bytes) return -1;
    bytes = rows * row_bytes;
    for (index = 0; index < c->weight_count; ++index) {
        const nya_cuda_weight *w = &c->weights[index];
        if (w->source == weights && w->rows == rows && w->columns == columns && w->type == type) break;
    }
    if (index == c->weight_count && (index == NYA_CUDA_WEIGHT_LIMIT || bytes > c->cache_limit - c->cached_bytes)) return -1;
    if (c->push(c->context) != CUDA_SUCCESS) { c->failed = 1; return -1; }
    if (index == c->weight_count) {
        nya_cuda_weight *w = &c->weights[index];
        if (c->allocate(&w->memory, bytes) != CUDA_SUCCESS) goto done;
        /* Register ownership before any fallible copy so teardown frees it. */
        w->source = weights; w->rows = rows; w->columns = columns; w->type = type; w->bytes = bytes;
        ++c->weight_count; c->cached_bytes += bytes;
        if (c->upload(w->memory, weights, bytes) != CUDA_SUCCESS) goto done;
    }
    if (nya_cuda_grow(c, &c->input, &c->input_bytes, columns * batch * sizeof(float)) != 0 ||
        nya_cuda_grow(c, &c->output, &c->output_bytes, rows * batch * sizeof(float)) != 0 ||
        c->upload(c->input, input, columns * batch * sizeof(float)) != CUDA_SUCCESS) goto done;
    /* Pageable HtoD may return after staging, before DMA completes. Kernels
       use a nonblocking stream, which does not implicitly wait on the legacy
       copy stream. Finish that stream before consuming the uploaded buffers.
       Resident inference performs this dependency once at plan creation. */
    if (c->stream_sync(NULL) != CUDA_SUCCESS) goto done;
    unsigned long long cols = (unsigned long long)columns, stride = (unsigned long long)row_bytes;
    CUdeviceptr matrix = c->weights[index].memory;
    void *arguments[] = {&matrix, &c->input, &c->output, &cols, &stride, &type};
    unsigned long long row_count = rows;
    CUfunction function = c->reference ? c->function : c->dot[type];
    unsigned blocks = (unsigned)(c->reference ? rows : (rows + 7) / 8);
    if (!c->reference) arguments[5] = &row_count;
    if (batch > 1) {
        size_t expansion = nya_blas_bytes(c, rows, columns, batch);
        if (expansion && expansion + NYA_BLAS_WORKSPACE <= c->cache_limit - c->cached_bytes &&
            nya_cuda_grow(c, &c->blas_storage, &c->blas_bytes, expansion + NYA_BLAS_WORKSPACE) == 0) {
            if (nya_blas_multiply(c, matrix, c->input, c->output, rows, columns, type, row_bytes,
                batch, c->blas_storage + NYA_BLAS_WORKSPACE, expansion, c->blas_storage, NULL)) goto done;
        } else {
        unsigned r = (unsigned)rows, b = (unsigned)batch;
        void *matrix_arguments[] = {&matrix, &c->input, &c->output, &cols, &stride, &r, &b};
        unsigned tile = b >= 32 && r >= 32 ? c->gemm_tile : 32, bx = tile == 64 ? 16 : 32;
        CUfunction kernel = tile == 64 ? c->gemm_large[type] : c->gemm[type];
        unsigned grid_y;
        CUfunction narrow=nya_cuda_narrow_kernel(c,type,b,&grid_y);
        if(narrow) {
            if(c->launch(narrow,(r+7)/8,grid_y,1,256,1,1,0,c->stream,matrix_arguments,NULL)!=CUDA_SUCCESS) goto done;
        } else if (c->launch(kernel, (r+tile-1)/tile, (b+tile-1)/tile, 1, bx, 256/bx, 1, 0, c->stream, matrix_arguments, NULL) != CUDA_SUCCESS) goto done;
        }
    } else if (c->launch(function, blocks, 1, 1, 256, 1, 1, 0, c->stream, arguments, NULL) != CUDA_SUCCESS) goto done;
    if (c->stream_sync(c->stream) != CUDA_SUCCESS ||
        c->download(output, c->output, rows * batch * sizeof(float)) != CUDA_SUCCESS) goto done;
    result = 0;
done:
    if (c->pop(&previous) != CUDA_SUCCESS) result = -1;
    /* Driver failures poison dispatch, but all allocations remain owned until
       unload. The caller can safely recompute the complete output on CPU. */
    if (result != 0) c->failed = 1;
    return result;
}

int nya_cuda_matvec_typed(nya_cuda_context *c, const void *weights, size_t rows, size_t columns,
    unsigned int type, const float *input, float *output)
{ return nya_cuda_matmul_typed(c, weights, rows, columns, type, input, output, 1); }

int nya_cuda_matvec(nya_cuda_context *c, const void *weights, size_t rows, size_t columns,
    const float *input, float *output)
{
    return nya_cuda_matvec_typed(c, weights, rows, columns, 0, input, output);
}

#include "compute_backend.h"
#include "resident.inc"
#include "assisted_ffn.inc"
static void *cuda_backend_create(void) { return nya_cuda_create(); }
static void cuda_backend_free(void *p) { nya_cuda_free(p); }
static int cuda_backend_active(const void *p) { return nya_cuda_active(p); }
static int cuda_backend_matvec(void *p, const void *w, size_t r, size_t c,
    unsigned t, const float *x, float *y)
{ return nya_cuda_matvec_typed(p, w, r, c, t, x, y); }
static int cuda_backend_matmul(void *p, const void *w, size_t r, size_t c,
    unsigned t, const float *x, float *y, size_t batch)
{ return nya_cuda_matmul_typed(p, w, r, c, t, x, y, batch); }
const nya_backend_interface *nya_cuda_backend(void)
{
    static const nya_backend_interface api = {NYA_BACKEND_CUDA, "cuda", NYA_COMPUTE_MATVEC | NYA_COMPUTE_QUANTIZED | NYA_COMPUTE_RESIDENT | NYA_COMPUTE_MATMUL,
        cuda_backend_create, cuda_backend_free, cuda_backend_active, cuda_backend_matvec, cuda_plan_create, cuda_plan_free, cuda_plan_token, cuda_plan_prefill, cuda_plan_stats, cuda_backend_matmul, NULL, cuda_plan_read_kv, NULL, cuda_plan_verify, cuda_plan_rewind, cuda_plan_hidden, cuda_plan_borrow_attention, cuda_assisted_ffn};
    return &api;
}
#include "training.inc"
