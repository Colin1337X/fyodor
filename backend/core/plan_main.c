#include "placement.h"
#include "companion.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

static int run(int argc, char **argv)
{
    char result[6144], error[512];
    if (argc < 2 || argc > 4 || (argc == 4 && !nya_companion_engine(argv[3]) && !nya_compute_backend_known(argv[3]))) {
        fputs("Usage: fyodor-plan MODEL.gguf [POSITIONS [cpu|cuda|vulkan|rocm|mlx|taffy]]\n",stderr);
        return 2;
    }
    unsigned long capacity = 0;
    if (argc >= 3) {
        char *end;
        capacity = strtoul(argv[2],&end,10);
        if (*argv[2] < '0' || *argv[2] > '9' || *end || capacity > 1048576) return 2;
    }
    if (nya_plan_json(argv[1],(uint32_t)capacity,argc == 4 ? argv[3] : NULL,
            result,sizeof(result),error,sizeof(error))) {
        fprintf(stderr,"%s\n",error);
        return 1;
    }
    puts(result);
    return 0;
}

#ifdef _WIN32
int wmain(int argc, wchar_t **args)
{
    char *argv[4] = {NULL};
    if (argc > 4) return 2;
    int result = 2;
    for (int i=1; i<argc; i++) {
        int n = WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,args[i],-1,NULL,0,NULL,NULL);
        if (!n || !(argv[i] = malloc((size_t)n)) ||
            !WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,args[i],-1,argv[i],n,NULL,NULL)) goto done;
    }
    result = run(argc,argv);
done:
    for (int i=1; i<argc; i++) free(argv[i]);
    return result;
}
#else
int main(int argc, char **argv) { return run(argc,argv); }
#endif
