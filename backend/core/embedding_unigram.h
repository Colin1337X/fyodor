#ifndef NYA_EMBEDDING_UNIGRAM_H
#define NYA_EMBEDDING_UNIGRAM_H

/* XLM uses SentencePiece Unigram, with a GGUF-supplied normalization trie.
   The decoder's greedy pair merging does not apply to these scores. */
#include "embedding_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define ENCODER_BYTE_LIMIT (256U * 1024U)

static uint32_t encoder_u32(const unsigned char *p)
{
    return p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static size_t encoder_scalar_size(unsigned char first)
{
    return first < 128 ? 1 : first < 224 ? 2 : first < 240 ? 3 : 4;
}

/* The first word is the byte length of a double-array trie (Darts).
   Terminal values are byte offsets into its trailing NUL-delimited strings. */
static int encoder_map_piece(const nya_encoder_metadata *m, const unsigned char *s,
    size_t length, size_t *consumed, const unsigned char **piece, size_t *bytes)
{
    const unsigned char *nodes = m->charsmap + 4;
    size_t trie_bytes = encoder_u32(m->charsmap), count = trie_bytes / 4;
    uint32_t unit = encoder_u32(nodes), index = 0;
    *consumed = *bytes = encoder_scalar_size(*s);
    *piece = s;
    if (*consumed > length) return 0;
    for (size_t i = 0; i < length; ++i) {
        index ^= ((unit >> 10) << ((unit & 512U) ? 8 : 0)) ^ s[i];
        if (index >= count) return 0;
        unit = encoder_u32(nodes + 4 * index);
        if ((unit & 0x800000ffU) != s[i]) break;
        if (unit & 256U) {
            uint32_t leaf = index ^ ((unit >> 10) << ((unit & 512U) ? 8 : 0));
            if (leaf >= count) return 0;
            size_t offset = encoder_u32(nodes + 4 * leaf) & 0x7fffffffU;
            size_t room = m->charsmap_size - 4 - trie_bytes;
            if (offset >= room) return 0;
            *piece = nodes + trie_bytes + offset;
            const unsigned char *end = memchr(*piece, 0, room - offset);
            if (!end) return 0;
            *bytes = (size_t)(end - *piece);
            *consumed = i + 1;
        }
    }
    return 1;
}

static int encoder_normalize(const nya_encoder_metadata *m, const char *text, size_t length,
    int prefix, char *output, size_t *size)
{
    size_t out = 0;
    int space = prefix;
    for (size_t pos = 0; pos < length;) {
        const unsigned char *piece;
        size_t bytes, consumed;
        if (!encoder_map_piece(m, (const unsigned char *)text + pos, length - pos,
                               &consumed, &piece, &bytes)) return 0;
        pos += consumed;
        for (size_t j = 0; j < bytes; ++j) {
            if (piece[j] == ' ') {
                space = prefix || out > 0;
                continue;
            }
            if (out + (space ? 4 : 1) > ENCODER_BYTE_LIMIT) return 0;
            if (space) {
                memcpy(output + out, "\xe2\x96\x81", 3);
                out += 3;
                space = 0;
            }
            output[out++] = (char)piece[j];
        }
    }
    output[out] = 0;
    *size = out;
    return nya_llm_text_is_utf8(output, out);
}

typedef struct encoder_step {
    double score;
    uint32_t token;
    size_t previous;
} encoder_step;

static void encoder_offer(encoder_step *steps, size_t start, size_t end, uint32_t id, float score)
{
    double candidate = steps[start].score + score;
    if (candidate > steps[end].score) {
        steps[end].score = candidate;
        steps[end].previous = start;
        steps[end].token = id;
    }
}

/* Search only vocabulary prefixes present at the current UTF-8 boundary.
   An unknown edge competes with longer pieces when no single scalar exists. */
static size_t encoder_unigram(const nya_llm_tokenizer *v, const char *s, size_t len,
    float unknown_score, uint32_t *tokens, size_t capacity)
{
    encoder_step *best = calloc(len + 1, sizeof(*best));
    if (!best) return 0;
    for (size_t j = 1; j <= len; ++j) best[j].score = -INFINITY;
    for (size_t pos = 0; pos < len;) {
        size_t scalar = encoder_scalar_size((unsigned char)s[pos]);
        size_t lo = 0;
        int single = 0;
        for (size_t n = scalar; n <= len - pos && n <= v->maximum_piece_length; ++n) {
            size_t hi = v->vocabulary_size;
            while (lo < hi) {
                size_t mid = lo + (hi - lo) / 2;
                if (strncmp(v->sorted[mid].piece, s + pos, n) < 0) lo = mid + 1;
                else hi = mid;
            }
            if (lo == v->vocabulary_size || strncmp(v->sorted[lo].piece, s + pos, n)) break;
            uint32_t id = v->sorted[lo].token;
            if (v->piece_lengths[id] == n && v->types[id] == 1) {
                if (n == scalar) single = 1;
                encoder_offer(best, pos, pos + n, id, v->scores[id]);
            }
        }
        if (!single) encoder_offer(best, pos, pos + scalar, v->unknown_token, unknown_score);
        pos += scalar;
    }
    size_t count = 0;
    if (v->add_end_token) tokens[count++] = v->end_token;
    for (size_t end = len; end; end = best[end].previous) {
        uint32_t id = best[end].token;
        if (id == v->unknown_token && count && tokens[count - 1] == id) continue;
        if (count == capacity) { free(best); return 0; }
        tokens[count++] = id;
    }
    free(best);
    if (v->add_beginning_token) {
        if (count == capacity) return 0;
        tokens[count++] = v->beginning_token;
    }
    for (size_t i = 0; i < count / 2; ++i) {
        uint32_t tmp = tokens[i];
        tokens[i] = tokens[count - 1 - i];
        tokens[count - 1 - i] = tmp;
    }
    return count;
}

#endif
