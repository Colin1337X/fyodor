#ifndef NYA_TRAIN_ENTRY_H
#define NYA_TRAIN_ENTRY_H

/* Include after defining the tool's UTF-8 train_main. */
#ifdef _WIN32
#include <windows.h>
/* Preserve the OS command line before any active-code-page conversion. The
   runner and model/file APIs use UTF-8 internally; no global locale change. */
int wmain(int argc, wchar_t **wide_argv)
{
    if (argc < 0 || (size_t)argc > SIZE_MAX/sizeof(char *)-1) return 2;
    char **argv = calloc((size_t)argc+1,sizeof(*argv));
    if (argv == NULL) return 2;
    int result = 2;
    for (int i = 0; i < argc; ++i) {
        int bytes = WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,wide_argv[i],-1,NULL,0,NULL,NULL);
        if (bytes <= 0) goto cleanup_arguments;
        argv[i] = malloc((size_t)bytes);
        if (argv[i] == NULL || WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,
            wide_argv[i],-1,argv[i],bytes,NULL,NULL) != bytes) goto cleanup_arguments;
    }
    result = train_main(argc,argv);
cleanup_arguments:
    for (int i = 0; i < argc; ++i) free(argv[i]);
    free(argv);
    return result;
}
#else
int main(int argc, char **argv)
{
    return train_main(argc,argv);
}
#endif

#endif
