#ifndef NYA_TUI_H
#define NYA_TUI_H
#include "format.h"
#include "fyodor_theme.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#define TUI_HISTORY 192
#define TUI_COMMAND_HISTORY 16
#define TUI_WIDTH 240
#define TUI_HEIGHT 80
typedef struct tui_sample {
    uint64_t step;
    double loss, rate, validation, gradient, used, peak, capacity, learning_rate;
    unsigned optional;
    /* Retained only to separate old CSV histories. Never a trainer selection. */
    char legacy_source[16];
    char compute[24];
} tui_sample;
typedef struct tui_state {
    char model_path[1024], metrics_path[1024], status[256], command[1100];
    char commands[TUI_COMMAND_HISTORY][1100], command_draft[1100];
    size_t commands_count, command_cursor;
    int draft_overflow;
    nya_format_info model;
    uint64_t model_bytes;
    int model_valid, view, help, editing, paused, quit, overflow, chart, zoom;
    size_t command_length, samples, malformed;
    tui_sample history[TUI_HISTORY];
    unsigned compiled;
    const fyodor_theme *theme;
} tui_state;
typedef struct tui_cell { uint32_t code; unsigned char style; } tui_cell;
typedef struct tui_frame { const fyodor_theme *theme; int width,height; tui_cell cells[TUI_WIDTH*TUI_HEIGHT]; } tui_frame;
enum { TUI_UP=0x110001,TUI_DOWN,TUI_LEFT,TUI_RIGHT,TUI_ESCAPE,TUI_ENTER,TUI_BACKSPACE,TUI_TAB };
enum { TUI_NONE,TUI_REFRESH,TUI_INSPECT,TUI_METRICS };
int fyodor_monitor_run(int argc,char **argv);
void tui_init(tui_state *state);
int tui_key(tui_state *state,uint32_t key);
int tui_theme(tui_state *state,const char *id);
int tui_chart(tui_state *state,const char *name);
int tui_inspect(tui_state *state);
int tui_metrics(tui_state *state);
void tui_render(const tui_state *state,tui_frame *frame,int width,int height);
void tui_write(FILE *file,const tui_frame *frame,int ansi,fyodor_color_mode color);
/* Returns UTF-8 byte count, or zero for an invalid scalar value. */
size_t tui_utf8(uint32_t code,char out[4]);
/* Decode a console UTF-16 unit or navigation key. Non-pair input cancels a
 * pending high surrogate; zero means no complete scalar is available. */
uint32_t tui_utf16(uint32_t *high,uint32_t code);
/* POSIX byte-stream decoder. Reader returns a byte or -1 on timeout/EOF;
 * initialize pending to -1. Lookahead never discards the next ordinary key. */
uint32_t tui_read_key(int (*reader)(void *),void *context,int *pending);
/* One periodic refresh per second, independent of keyboard event frequency. */
int tui_refresh_due(double *last,double now,int requested);
#endif
