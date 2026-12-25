#include "fyodor_cli_internal.h"
#include <string.h>

/* This catalogue supplies both help pages and focused usage errors.
 * Never echo argv here. It can include prompts, content or control bytes. */
typedef struct {
    const char *name, *args, *summary, *detail;
} command_help;

static const command_help tools[] = {
    {"cli", "[COMMAND [ARGUMENTS]]",
     "Use the command prompt or run a single command.",
     "In a terminal, run fyodor cli and type commands without the fyodor prefix.\n"
     "Use quotes around spaces. Backslashes are literal. Type exit to leave.\n"
     "At the prompt, overview, resource and context use the desktop workspace\n"
     "unless you specify --store PATH --namespace NAME before the command.\n"
     "  fyodor cli\n  fyodor cli doctor"},
    {"tui", "[--store PATH] [--namespace NAME] [--theme ID] [--plain]\n"
            "       [--kind KIND] [--filter TEXT] [--preview auto|on|off]",
     "Open the terminal workspace.",
     "  fyodor tui\n  fyodor tui --store workspace.db --namespace local"},
    {"gui", "[--store PATH] [--namespace NAME] [--model PATH] [--device NAME] [--engine nya|taffy] [--page NAME]",
     "Open the native desktop workspace. Choose a device for nya, or use --engine taffy with cpu or cuda.",
     "  fyodor gui\n  fyodor gui --page chat --model model.gguf\n  fyodor gui --device cuda --model model.gguf\n  fyodor gui --page training\n  fyodor gui --store workspace.db --namespace local"},
#ifndef FYODOR_NO_COMPANIONS
    {"agent", "[--endpoint URL] [--model ID] [--workspace DIR] [--desktop]",
     "Connect to a local or cloud model and review proposed tool calls.",
     "Use fyodor agent --help for connection, voice and desktop options.\n"
     "  fyodor agent --workspace . --prompt \"Review my project\""},
    {"neutrino", "doctor|start|status|stop|tui|sim [options]",
     "Connect the Neutrino roleplaying and physics engine to Fyodor.",
     "  fyodor neutrino doctor\n  fyodor neutrino start --story \"First expedition\""},
#endif
    {"train", "[--backend native] --mode pretrain|cpt|sft|dpo\n"
              "       --data FILE --output MODEL.gguf [--steps N] [--lr X]\n"
              "       [--base MODEL.gguf] [--rank N] [--compute cpu|cuda]\n"
              "       [--qlora] [--qlora-gpu-mib N] [--qlora-cpu-mib N]\n"
              "       [--qlora-recompute on|off] [--device-memory-mib N]\n"
              "       [--context N] [--dimension N] [--ff N] [--layers N]\n"
              "       [--heads N] [--kv-heads N] [--seed N] [--threads N]\n"
              "       [--metrics FILE] [--checkpoint FILE] [--resume FILE]",
     "Train a local model and save its checkpoints.",
     "Run fyodor train --capabilities to check available devices. Use --base\n"
     "for CPT, SFT or DPO. Combine --accumulate N with --eval-data FILE to\n"
     "monitor held-out loss. CUDA QLoRA exports a standalone GGUF adapter\n"
     "for the original quantized model. Save a native checkpoint to resume.\n"
     "  fyodor train --mode pretrain --data corpus.txt --output demo.gguf\n"
     "  fyodor train --mode sft --compute cuda --qlora --base model.gguf\n"
     "       --data pairs.tsv --output adapter.gguf --checkpoint run.ckpt"},
    {"chat", "--model MODEL.gguf [--prompt TEXT] [--tokens N]\n"
             "       [--context N] [--threads N] [--engine taffy|llama.cpp]\n"
             "       [--device cpu|cuda|host-ffn] [--raw] [--stats]\n"
             "       [--temperature F] [--top-p F] [--top-k N] [--seed N]\n"
             "       [--presence-penalty F] [--frequency-penalty F]\n"
             "       [--kv-type TYPE] [--gpu-ffn-layers N] [--batch N]\n"
             "       [--draft-model FILE [--speculative-tokens N]]",
     "Chat with a local GGUF using Taffy or standalone llama.cpp.",
     "Omit --prompt for interactive chat. Use --raw for completion.\n"
     "Taffy defaults to greedy sampling, four threads and f16 KV.\n"
     "Use --temperature 0..5, --top-p (0,1], --top-k 0..1000000,\n"
     "penalties -2..2, --threads 1..512 and --batch 1..8192.\n"
     "Taffy KV: f16, f32, q8_0, q4_0, turboquant3 or turboquant4.\n"
     "Use a matching draft or Gemma 4 MTP assistant (1..32 proposals).\n"
     "--stats reports the active engine. --device cuda uses\n"
     "FYODOR_SPLIT or defaults to GPU attention and CPU feed-forward.\n"
     "--device cpu disables the split. The separate llama.cpp client remains\n"
     "the default where installed.\n"
     "  fyodor chat --engine taffy --model model.gguf --prompt \"Explain attention\" --tokens 128"},
    {"serve", "--model MODEL.gguf [--port N] [--context N] [--device cpu|host-ffn]",
     "Start the optional llama.cpp server on loopback.",
     "  fyodor serve --model model.gguf --port 8080"},
    {"inspect", "MODEL.gguf [--theme ID]",
     "Inspect a model in the terminal.",
     "  fyodor inspect model.gguf"},
    {"plan", "MODEL.gguf [POSITIONS [PROVIDER]]",
     "Estimate memory for a context and provider.",
     "Providers include cpu, cuda, vulkan, rocm, mlx and taffy.\n"
     "  fyodor plan model.gguf 65536 taffy"},
    {"bench", "-m MODEL [-b PROVIDER] [-p PREFILL] [-n DECODE]\n"
              "       [-r REPEATS] [--warmup N] [--context N] [--json]",
     "Measure native prefill and decode rates.",
     "Use --context to prefill an untimed prefix. The default provider is CPU.\n"
     "  fyodor bench -m model.gguf -p 512 -n 128 -r 5 --json"},
    {"monitor", "[--model PATH | --metrics CSV] [--snapshot]",
     "View model details or training metrics.",
     "  fyodor monitor --metrics training.csv --snapshot"},
    {"doctor", "",
     "Check which local tools are installed.",
     "  fyodor doctor"},
    {NULL,NULL,NULL,NULL}
};

static const command_help resources[] = {
    {"browse", "[--kind KIND] [--limit N] [--after URI] [--json]",
     "Browse live resources in URI order.",
     "Show 10 rows by default. Set --limit to 1..100 and continue with the last\n"
     "URI as --after. Use --json for JSONL, one object per match.\n"
     "  fyodor --store workspace.db --namespace local resource browse --kind note"},
    {"find", "QUERY [--kind KIND] [--limit N] [--after URI] [--json]",
     "Find a phrase in a title or URI.",
     "Matching folds ASCII letter case and compares other UTF-8 bytes exactly.\n"
     "Use context search to search content with a principal's grants.\n"
     "  fyodor --store workspace.db --namespace local resource find \"field notes\""},
    {"show", "URI [REVISION]",
     "Preview text and revision details.",
     "Omit REVISION for the current live copy. Previews stop at 40 lines or\n"
     "4 KiB of input. Use resource export for the complete package."},
    {"create", "KIND TITLE [TEXT]",
     "Save a new resource with an automatically assigned URI.",
     "Use resource kinds to list valid kinds. The initial revision is 1.\n"
     "  fyodor --store workspace.db --namespace local resource create note Ideas"},
    {"kinds", "",
     "List supported resource kinds without opening a store.",
     "  fyodor resource kinds"},
    {"id", "KIND",
     "Generate a URI without saving a resource.",
     "  fyodor resource id document"},
    {"list", "",
     "Stream every live URI, title and revision as JSONL.",
     "  fyodor --store workspace.db --namespace local resource list"},
    {"history", "URI [BEFORE_REVISION]",
     "Show up to 20 revisions, newest first.",
     "Pass the oldest displayed revision to continue into earlier history."},
    {"export", "URI [REVISION]",
     "Write the current or historical JSON package to stdout.",
     "The package contains content and metadata. Check it before sharing."},
    {"import", "[EXPECTED_REVISION]",
     "Read a JSON package from stdin and save it.",
     "Import accepts up to 8 MiB. Omit EXPECTED_REVISION or use 0 to create.\n"
     "For an update, supply the live revision last observed with resource list."},
    {"folder", "PROJECT_URI_OR_ROOT [AFTER_URI]",
     "List writing resources in a folder.",
     "Use root for unfiled documents, characters, notes and projects."},
    {"move", "URI REVISION PROJECT_URI_OR_ROOT",
     "Move a writing resource to a project or root.",
     "Use the current revision. The destination project must exist."},
    {"lore", "URI REVISION [LORE_URI...]",
     "Replace the ordered lore links of a writing resource.",
     "Supply up to 32 unique lore URIs. Omit them all to clear the links."},
    {"delete", "URI EXPECTED_REVISION",
     "Soft-delete the current revision and retain history.",
     "Check resource show for the live revision before deleting."},
    {NULL,NULL,NULL,NULL}
};

static const command_help contexts[] = {
    {"permissions", "PRINCIPAL URI [MASK]",
     "Read or replace the exact grant for a resource.",
     "Omit MASK to inspect. Add read 1, write 2, search 4, append 8,\n"
     "delete 16 and execute 32 as needed. Setting 0 revokes all permissions."},
    {"inspect", "PRINCIPAL URI", "Read permitted text and its revision.",
     "Requires a read grant for this resource."},
    {"search", "PRINCIPAL QUERY", "Search titles and text with explicit grants.",
     "Requires read and search. Returns up to 100 matching summaries as JSONL."},
    {"explain", "PRINCIPAL BYTE_BUDGET SOURCE...", "Preview the assembled context and offsets.",
     "Supply 1..64 sources. BYTE_BUDGET limits the total assembled text."},
    {"generate", "PRINCIPAL MODEL BYTE_BUDGET MAX_TOKENS PROMPT [SOURCE...]",
     "Generate text and save a request receipt.",
     "Use a native model path. The result includes generated text and a receipt ID."},
    {"write", "PRINCIPAL MODEL TARGET REVISION MODE\n"
              "       BYTE_BUDGET MAX_TOKENS INSTRUCTIONS [SOURCE...]",
     "Preview a writing change without overwriting the target.",
     "MODE is generate, rewrite or continue. Save a reviewed preview with accept."},
    {"accept", "PRINCIPAL URI REVISION RECEIPT_ID TITLE CONTENT",
     "Save reviewed text against a writing receipt.",
     "Use the target revision from the preview."},
    {"receipts", "PRINCIPAL [AFTER_ID]", "List up to 20 accessible receipts.",
     "Continue with the last displayed receipt ID."},
    {"receipt", "PRINCIPAL RECEIPT_ID", "Inspect a saved prompt, output and sources.",
     "Receipt access is rechecked against current grants."},
    {"append", "PRINCIPAL URI EXPECTED_REVISION TEXT", "Append text to a live revision.",
     "Requires append permission for this resource."},
    {"delete", "PRINCIPAL URI EXPECTED_REVISION", "Soft-delete a permitted resource.",
     "Requires delete permission for this resource."},
    {NULL,NULL,NULL,NULL}
};

static const command_help overview = {
    "overview", "[--json]", "Summarize live resources and recent edits.",
    "  fyodor --store workspace.db --namespace local overview"
};

static const char intro[] =
    "Fyodor  /  Local AI workspace\n\n"
    "  fyodor                     Choose CLI, TUI or GUI in a terminal.\n"
    "  fyodor COMMAND [OPTIONS]\n"
    "  fyodor --store PATH --namespace NAME COMMAND [ARGUMENTS]\n\n"
    "Models and tools\n";

static const char workspace[] =
    "Workspace\n"
    "  overview      See live counts and recent edits.\n"
    "  resource      Browse, find, preview and manage local resources.\n"
    "  context       Search, generate and review with explicit grants.\n\n"
    "Start here\n"
    "  fyodor doctor\n"
    "  fyodor chat --model model.gguf\n"
    "  fyodor --store workspace.db --namespace local overview\n\n"
    "Use fyodor help workspace for a walkthrough or fyodor help COMMAND\n"
    "for details. Try fyodor help resource find for one operation.\n";

static const char walkthrough[] =
    "Fyodor  /  Workspace\n\n"
    "  fyodor --store PATH --namespace NAME COMMAND [ARGUMENTS]\n\n"
    "Use an explicit local file and a namespace of 1..64 ASCII letters,\n"
    "digits, underscores or hyphens. The parent directory must exist.\n"
    "Opening a new path creates a workspace. Resource commands run with\n"
    "local administrator access. Namespaces separate sets of resources.\n\n"
    "Save and find a note\n"
    "  fyodor --store notes.db --namespace local resource create note Ideas\n"
    "  fyodor --store notes.db --namespace local resource find ideas\n"
    "  fyodor --store notes.db --namespace local resource show URI\n\n"
    "Copy the URI from the search result. Use overview for counts and recent\n"
    "edits or overview --json for a machine-readable summary.\n\n"
    "  fyodor help resource      Browse and change local resources.\n"
    "  fyodor help context       Work with principal grants and receipts.\n"
    "  fyodor help tools         Run tools outside the workspace dispatcher.\n";

static const command_help *catalogue(const char *group)
{
    if (!group) return NULL;
    if (!strcmp(group,"resource")) return resources;
    if (!strcmp(group,"context")) return contexts;
    if (!strcmp(group,"tools")) return tools;
    return NULL;
}

static const command_help *lookup(const char *group, const char *name)
{
    const command_help *commands = catalogue(group);
    if (!name) return NULL;
    if (!group && !strcmp(name,"overview")) return &overview;
    if (commands)
        for (const command_help *c=commands; c->name; ++c)
            if (!strcmp(c->name,name)) return c;
    return NULL;
}

static void usage(FILE *out, const char *group, const command_help *item)
{
    const int standalone = (group && !strcmp(group,"tools")) ||
        (group && !strcmp(group,"resource") && (!strcmp(item->name,"id") || !strcmp(item->name,"kinds")));
    fputs("  fyodor ",out);
    if (!standalone) fputs("--store PATH --namespace NAME ",out);
    if (group && strcmp(group,"tools")) fprintf(out,"%s ",group);
    fprintf(out,"%s%s%s\n",item->name,item->args[0]?" ":"",item->args);
}

static void rows(FILE *out, const command_help *commands)
{
    for (const command_help *c=commands; c->name; ++c)
        fprintf(out,"  %-12s  %s\n",c->name,c->summary);
}

int fy_cli_usage_error(FILE *error, const char *group, const char *name, const char *reason)
{
    const command_help *item = lookup(group,name);
    fprintf(error,"fyodor: %s\n",reason);
    if (item) usage(error,group,item);
    fputs("  Try fyodor help",error);
    if (catalogue(group)) fprintf(error," %s",group);
    if (item) fprintf(error," %s",item->name);
    fputc('\n',error);
    return 2;
}

int fy_cli_help(int argc, char **argv, FILE *output, FILE *error)
{
    if (argc==0) {
        fputs(intro,output);
        rows(output,tools);
        fputc('\n',output);
        fputs(workspace,output);
    } else if (argc==1 && !strcmp(argv[0],"workspace")) {
        fputs(walkthrough,output);
    } else if (argc==1 && catalogue(argv[0])) {
        const char *group=argv[0];
        fprintf(output,"Fyodor  /  %s\n\n",group);
        if (!strcmp(group,"tools"))
            fputs("  fyodor COMMAND [OPTIONS]\n\n",output);
        else
            fprintf(output,"  fyodor --store PATH --namespace NAME %s COMMAND [ARGUMENTS]\n\n",group);
        rows(output,catalogue(group));
        if (!strcmp(group,"resource"))
            fputs("\nUse fyodor resource kinds or fyodor resource id KIND without a store.\n"
                  "The other operations require trusted local access.\n",output);
        if (!strcmp(group,"context"))
            fputs("\nPRINCIPAL must be a canonical lowercase UUID. Use a URI or prefix a\n"
                  "source with explicit=, workspace=, session=, retrieved= or global=.\n",output);
        fprintf(output,"\nUse fyodor help %s COMMAND for details.\n",group);
    } else {
        const char *group=argc==2?argv[0]:NULL;
        const char *name=argv[argc-1];
        if (argc==1 && lookup("tools",name)) group="tools";
        const command_help *item=argc<=2?lookup(group,name):NULL;
        if (!item) return fy_cli_usage_error(error,group,NULL,"Unknown help topic.");
        fprintf(output,"Fyodor  /  %s\n\n%s\n\n",item->name,item->summary);
        usage(output,group,item);
        fprintf(output,"\n%s\n",item->detail);
    }
    return (ferror(output) || fflush(output)!=0)?1:0;
}
