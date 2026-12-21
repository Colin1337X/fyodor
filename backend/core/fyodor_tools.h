#ifndef FYODOR_TOOLS_H
#define FYODOR_TOOLS_H
/* Only the executable entry points route to installed tools. Shared workspace
   commands remain in process and never dispatch shell input. */
int fyodor_tools_run(int argc, char **argv);
/* A negative result delegates to an installed standalone llama.cpp client. */
int fyodor_taffy_chat(int argc, char **argv, int stock_available);
#endif
