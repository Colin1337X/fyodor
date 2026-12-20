/* A bounded, binary stdin/stdout adapter to the pinned stock vocabulary. */
#include <llama.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main(int argc, char **argv) {
    if (argc != 3) return 2;
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    const int limit = 16 * 1024 * 1024;
    char *bytes = malloc(limit);
    llama_token *ids = malloc((limit + 8) * sizeof(*ids));
    int rc = 1;
    struct llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], params);
    if (!model || !bytes || !ids) goto end;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    if (!vocab) goto end;
    if (strcmp(argv[2], "decode") == 0) {
        size_t n = fread(ids, 1, limit * sizeof(*ids), stdin);
        if (!feof(stdin) || ferror(stdin) || n % sizeof(*ids)) goto end;
        int count = llama_detokenize(vocab, ids, (int)(n/sizeof(*ids)), bytes, limit, false, true);
        if (count >= 0 && fwrite(bytes, 1, count, stdout) == (size_t)count) rc = 0;
    } else {
        int n = (int)fread(bytes, 1, limit, stdin);
        if (!feof(stdin) || ferror(stdin)) goto end;
        int count = llama_tokenize(vocab, bytes, n, ids, limit+8, strcmp(argv[2], "bos") == 0, true);
        if (count >= 0 && fwrite(ids, sizeof(*ids), count, stdout) == (size_t)count) rc = 0;
    }
end:
    if (model) llama_model_free(model);
    free(ids);
    free(bytes);
    return rc;
}
