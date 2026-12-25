#include "../tui/tui.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do {if(!(x)) {fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;}} while(0)
static int send(tui_state *s,const char *command)
{
    tui_key(s,':');while(*command) tui_key(s,(unsigned char)*command++);return tui_key(s,TUI_ENTER);
}
static int write_csv(const char *path,const char *contents)
{
    FILE *f=fopen(path,"wb");if(!f) return -1;int failed=fputs(contents,f)<0;return fclose(f) || failed?-1:0;
}
static int frame_contains(const tui_frame *frame,const char *text)
{
    size_t length=strlen(text);
    for(int y=0;y<frame->height;++y) for(int x=0;x+(int)length<=frame->width;++x) {
        size_t i=0;
        while(i<length && frame->cells[y*frame->width+x+(int)i].code==(unsigned char)text[i]) ++i;
        if(i==length) return 1;
    }
    return 0;
}
typedef struct key_stream {const unsigned char *bytes;size_t length,position;} key_stream;
static int read_key_byte(void *context)
{
    key_stream *s=context;return s->position<s->length?s->bytes[s->position++]:-1;
}
static int input_test(void)
{
    const unsigned char bytes[]={27,':',0xe2,13,0xf0,0x9f,0x98,0x80,
        27,'[','3','~','x',27,'[','1',';','5','A',27,'O','D',
        0xed,0xa0,0x80,0xf4,0x90,0x80,0x80,0xc0,0x80,27};
    const uint32_t expected[]={TUI_ESCAPE,':',0,TUI_ENTER,0x1f600,
        0,'x',TUI_UP,TUI_LEFT,0,0,0,0,TUI_ESCAPE,0};
    key_stream stream={bytes,sizeof(bytes),0};int pending=-1;
    for(size_t i=0;i<sizeof(expected)/sizeof(expected[0]);++i)
        CHECK(tui_read_key(read_key_byte,&stream,&pending)==expected[i]);
    CHECK(stream.position==sizeof(bytes) && pending==-1);
    const unsigned char interrupted[]={0xe2,0xc2,0xa3};
    stream=(key_stream){interrupted,sizeof(interrupted),0};
    CHECK(!tui_read_key(read_key_byte,&stream,&pending));
    CHECK(tui_read_key(read_key_byte,&stream,&pending)==0xa3);
    return 0;
}
int main(int argc,char **argv)
{
    CHECK(argc==2);CHECK(!input_test());tui_state s;tui_init(&s);
    /* Input bursts cannot accelerate file polling; explicit refresh is immediate. */
    double refreshed=10.0;
    for(int i=0;i<1000;++i) CHECK(!tui_refresh_due(&refreshed,10.0+(double)i/10000.0,0));
    CHECK(tui_refresh_due(&refreshed,11.0,0) && refreshed==11.0);
    CHECK(!tui_refresh_due(&refreshed,11.0,0));
    CHECK(tui_refresh_due(&refreshed,11.2,1) && refreshed==11.2);
    CHECK(!tui_refresh_due(&refreshed,12.0,0));
    CHECK(tui_refresh_due(&refreshed,100.0,0));
    CHECK(!tui_refresh_due(&refreshed,100.0,0));
    CHECK(!tui_refresh_due(&refreshed,5.0,0) && refreshed==5.0);
    CHECK(!tui_refresh_due(&refreshed,NAN,0) && refreshed==5.0);
    CHECK(tui_refresh_due(&refreshed,NAN,1) && refreshed==5.0);
    CHECK(!tui_refresh_due(&refreshed,INFINITY,0));
    /* UTF-16 pairs cannot cross cancellation or navigation boundaries. */
    uint32_t high=0;
    CHECK(!tui_utf16(&high,0xd83d));
    CHECK(tui_utf16(&high,0xde00)==0x1f600 && !high);
    CHECK(!tui_utf16(&high,0xde00));
    const uint32_t boundaries[]={TUI_ESCAPE,TUI_ENTER,TUI_BACKSPACE,TUI_TAB,
        TUI_UP,TUI_DOWN,TUI_LEFT,TUI_RIGHT,'a',0};
    for(size_t i=0;i<sizeof(boundaries)/sizeof(boundaries[0]);++i) {
        CHECK(!tui_utf16(&high,0xd83d));
        CHECK(tui_utf16(&high,boundaries[i])==boundaries[i] && !high);
        CHECK(!tui_utf16(&high,0xde00) && !high);
    }
    CHECK(!tui_utf16(&high,0xd800));CHECK(!tui_utf16(&high,0xdbff));
    CHECK(tui_utf16(&high,0xdfff)==0x10ffff && !high);
    tui_key(&s,':');CHECK(!tui_utf16(&high,0xd83d));
    tui_key(&s,tui_utf16(&high,TUI_ESCAPE));tui_key(&s,':');
    tui_key(&s,tui_utf16(&high,0xde00));CHECK(!s.command_length && s.editing);
    tui_init(&s);
    /* Surface parser failures without retaining earlier model information. */
    CHECK(strlen(argv[1])<sizeof(s.model_path));strcpy(s.model_path,argv[1]);
    CHECK(!write_csv(argv[1],"unrecognized container"));
    s.model_valid=1;s.model.tensor_count=99;s.model_bytes=999;
    CHECK(tui_inspect(&s)<0 && strstr(s.status,"not supported"));
    CHECK(!s.model_valid && !s.model.tensor_count && !s.model_bytes);
    CHECK(!write_csv(argv[1],"GGUF"));
    CHECK(tui_inspect(&s)<0 && strstr(s.status,"malformed or truncated"));
    CHECK(!s.model_valid && !s.model.tensor_count && !s.model_bytes);
    CHECK(!remove(argv[1]));
    CHECK(tui_inspect(&s)<0 && strstr(s.status,"Cannot open"));
    CHECK(!s.model_valid && !s.model.tensor_count && !s.model_bytes);
    tui_init(&s);
    /* Editing shortcuts preserve UTF-8 boundaries, recall, and execution state. */
    CHECK(send(&s,"training")==TUI_NONE);tui_key(&s,':');
    tui_key(&s,'x');tui_key(&s,' ');tui_key(&s,0xac00);tui_key(&s,0x1f600);
    tui_key(&s,' ');tui_key(&s,' ');
    CHECK(tui_key(&s,23)==TUI_NONE && !strcmp(s.command,"x ") && s.command_length==2);
    CHECK(s.editing && s.view==2 && s.commands_count==1);
    tui_key(&s,23);CHECK(!s.command_length && !s.command[0]);
    tui_key(&s,23);CHECK(!s.command_length);
    tui_key(&s,0xac00);tui_key(&s,TUI_UP);CHECK(!strcmp(s.command,"training"));
    tui_key(&s,21);CHECK(!s.command_length && s.editing && s.commands_count==1);
    tui_key(&s,TUI_DOWN);CHECK(!strcmp(s.command,"\xea\xb0\x80"));
    tui_key(&s,21);CHECK(!s.command_length);
    for(int i=0;i<1200;++i) tui_key(&s,'x');
    CHECK(s.overflow);tui_key(&s,23);CHECK(!s.overflow && !s.command_length && s.editing);
    for(int i=0;i<1200;++i) tui_key(&s,'x');
    CHECK(s.overflow);tui_key(&s,21);CHECK(!s.overflow && !s.command_length && s.editing);
    tui_key(&s,TUI_ESCAPE);tui_key(&s,21);tui_key(&s,23);CHECK(!s.editing && s.view==2 && !s.quit);
    tui_init(&s);
    /* Completion is discoverable, literal, and never executes a command. */
    tui_key(&s,':');tui_key(&s,TUI_TAB);
    CHECK(!s.command_length && strstr(s.status,"Matches:") && !s.quit);
    tui_key(&s,'q');tui_key(&s,TUI_TAB);
    CHECK(!strcmp(s.command,"quit") && s.editing && !s.quit);
    tui_key(&s,TUI_ESCAPE);
    tui_key(&s,':');tui_key(&s,'m');tui_key(&s,TUI_TAB);
    CHECK(!strcmp(s.command,"m") && strstr(s.status,"model") && strstr(s.status,"metrics"));
    tui_key(&s,'e');tui_key(&s,TUI_TAB);
    CHECK(!strcmp(s.command,"metrics ") && !s.metrics_path[0]);
    tui_key(&s,0xac00);tui_key(&s,TUI_TAB);
    CHECK(!strcmp(s.command,"metrics \xea\xb0\x80") && strstr(s.status,"No built-in"));
    tui_key(&s,TUI_ESCAPE);
    tui_key(&s,':');tui_key(&s,'c');tui_key(&s,TUI_TAB);
    CHECK(!strcmp(s.command,"chart ") && strstr(s.status,"chart gradient"));
    tui_key(&s,'r');tui_key(&s,TUI_TAB);
    CHECK(!strcmp(s.command,"chart rate") && s.chart==0);
    tui_key(&s,TUI_ENTER);CHECK(s.chart==1 && s.view==2);
    tui_key(&s,':');for(int i=0;i<1200;++i) tui_key(&s,'x');
    tui_key(&s,TUI_TAB);CHECK(s.overflow && s.command_length==sizeof(s.command)-1);
    tui_key(&s,TUI_ESCAPE);tui_init(&s);
    /* Recall is bounded, UTF-8 safe, does not execute, and restores drafts. */
    tui_key(&s,':');tui_key(&s,'x');tui_key(&s,TUI_UP);CHECK(!strcmp(s.command,"x"));tui_key(&s,TUI_ESCAPE);
    CHECK(send(&s,"overview")==TUI_NONE);CHECK(send(&s,"overview")==TUI_NONE && s.commands_count==1);
    CHECK(send(&s,"training")==TUI_NONE && s.commands_count==2);
    tui_key(&s,':');tui_key(&s,0xac00);tui_key(&s,TUI_UP);
    CHECK(!strcmp(s.command,"training") && s.view==2);
    tui_key(&s,TUI_UP);CHECK(!strcmp(s.command,"overview") && s.view==2);
    tui_key(&s,TUI_UP);CHECK(!strcmp(s.command,"overview"));
    tui_key(&s,TUI_DOWN);tui_key(&s,'X');CHECK(!strcmp(s.command,"trainingX"));
    tui_key(&s,TUI_DOWN);CHECK(s.command_length==3 && !strcmp(s.command,"\xea\xb0\x80"));
    tui_key(&s,TUI_BACKSPACE);CHECK(!s.command_length);
    for(int i=0;i<1200;++i) tui_key(&s,'x');
    CHECK(s.overflow);tui_key(&s,TUI_UP);CHECK(!s.overflow && !strcmp(s.command,"training"));
    tui_key(&s,TUI_DOWN);CHECK(s.overflow && s.command_length==sizeof(s.command)-1);
    tui_key(&s,TUI_ENTER);CHECK(s.editing && s.commands_count==2);tui_key(&s,TUI_ESCAPE);
    for(int i=0;i<TUI_COMMAND_HISTORY+3;++i) {char line[32];snprintf(line,sizeof(line),"unknown %d",i);send(&s,line);}
    CHECK(s.commands_count==TUI_COMMAND_HISTORY);tui_key(&s,':');
    for(int i=0;i<TUI_COMMAND_HISTORY+3;++i) tui_key(&s,TUI_UP);
    CHECK(!strcmp(s.command,"unknown 3"));tui_key(&s,TUI_ESCAPE);
    send(&s,"overview");send(&s,"training");tui_key(&s,':');tui_key(&s,TUI_UP);tui_key(&s,TUI_UP);
    CHECK(s.view==2);tui_key(&s,TUI_ENTER);CHECK(s.view==0 && !s.editing);
    tui_init(&s); /* History does not persist across sessions. */
    CHECK(!s.commands_count);
    CHECK(s.theme==fyodor_theme_at(0));
    CHECK(!tui_theme(&s,"catppuccin-mocha"));
    const fyodor_theme *chosen=s.theme;
    CHECK(tui_theme(&s,"missing-theme")<0 && s.theme==chosen);
    tui_key(&s,'t');CHECK(s.theme!=chosen);
    CHECK(send(&s,"theme catppuccin-latte")==TUI_NONE);
    CHECK(s.theme==fyodor_theme_find("catppuccin-latte"));
    fyodor_color_mode colors=FYODOR_COLOR_NONE;
    CHECK(!fyodor_theme_parse_color("truecolor",&colors) && colors==FYODOR_COLOR_TRUE);
    CHECK(!fyodor_theme_parse_color("256",&colors) && colors==FYODOR_COLOR_256);
    CHECK(!fyodor_theme_parse_color("16",&colors) && colors==FYODOR_COLOR_16);
    CHECK(!fyodor_theme_parse_color("none",&colors) && colors==FYODOR_COLOR_NONE);
    CHECK(fyodor_theme_parse_color("invalid",&colors)<0 && colors==FYODOR_COLOR_NONE);
    CHECK(s.view==0);tui_key(&s,TUI_LEFT);CHECK(s.view==2);tui_key(&s,TUI_TAB);CHECK(s.view==0);
    tui_key(&s,'?');tui_key(&s,'2');CHECK(s.help && s.view==0);tui_key(&s,TUI_ESCAPE);tui_key(&s,'2');CHECK(!s.help && s.view==1);
    CHECK(send(&s,"open model with spaces.gguf")==TUI_INSPECT);CHECK(!strcmp(s.model_path,"model with spaces.gguf"));
    CHECK(send(&s,"metrics metrics with spaces.csv")==TUI_METRICS);CHECK(s.view==2 && !s.paused);
    tui_key(&s,':');tui_key(&s,0x1f600);CHECK(s.command_length==4);tui_key(&s,TUI_BACKSPACE);CHECK(!s.command_length);
    for(int i=0;i<1200;++i) {tui_key(&s,'x');} CHECK(s.overflow);tui_key(&s,TUI_ENTER);CHECK(s.editing);tui_key(&s,TUI_ESCAPE);CHECK(!s.editing);
    snprintf(s.metrics_path,sizeof(s.metrics_path),"%s",argv[1]);
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second,validation_loss,compute\n1,4,12,,cpu\n2,3,13,2.5,cuda\n3,nan,14,,cpu\n4,2,"));
    CHECK(!tui_metrics(&s));CHECK(s.samples==2 && s.malformed==1 && s.history[1].optional==1 && s.history[1].validation==2.5);
    CHECK(!tui_metrics(&s) && s.samples==2);
    s.paused=1;CHECK(!write_csv(argv[1],"step,loss,tokens_per_second\n7,2,20\n"));CHECK(!tui_metrics(&s) && s.history[1].step==2);
    s.paused=0;CHECK(!tui_metrics(&s) && s.samples==1 && s.history[0].step==7);
    CHECK(!write_csv(argv[1],"step,loss,loss,tokens_per_second\n"));CHECK(tui_metrics(&s)<0 && !s.samples);
    FILE *csv=fopen(argv[1],"wb");CHECK(csv);fputs("step,loss,tokens_per_second\n",csv);
    for(int i=0;i<10000;++i) fprintf(csv,"%d,%.3f,20\n",i,1.0+(double)i/10000.0);
    CHECK(!fclose(csv));CHECK(!tui_metrics(&s) && s.samples==TUI_HISTORY && s.history[TUI_HISTORY-1].step==9999);
    tui_frame *f=malloc(sizeof(*f));CHECK(f);
    CHECK(send(&s,"chart gradient")==TUI_NONE && s.chart==2 && s.view==2);
    CHECK(send(&s,"chart invalid")==TUI_NONE && s.chart==2);
    tui_key(&s,'g');CHECK(s.chart==3);tui_key(&s,'g');CHECK(s.chart==4);tui_key(&s,'g');CHECK(s.chart==5);tui_key(&s,'g');CHECK(s.chart==0);
    s.samples=3;memset(s.history,0,3*sizeof(*s.history));
    s.history[0].optional=2;s.history[0].gradient=1;
    s.history[2].optional=2;s.history[2].gradient=3;
    s.chart=2;tui_render(&s,f,80,30);
    int points=0;for(int y=14;y<24;++y) for(int x=4;x<76;++x)
        if(f->cells[y*80+x].code=='*') {++points;CHECK(x==4 || x==6);}
    CHECK(points==2);
    s.chart=3;tui_render(&s,f,80,30);
    points=0;for(int y=14;y<24;++y) for(int x=4;x<76;++x) points+=f->cells[y*80+x].code=='*';
    CHECK(!points);
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second,validation_loss\n0,100,20,3\n1,200,20,\n2,300,20,1\n"));
    CHECK(!tui_metrics(&s) && s.samples==3);
    tui_key(&s,':');const char *validation_command="chart v";
    while(*validation_command) tui_key(&s,(unsigned char)*validation_command++);
    tui_key(&s,TUI_TAB);CHECK(!strcmp(s.command,"chart validation") && s.chart==3);
    tui_key(&s,TUI_ENTER);CHECK(s.chart==4 && s.view==2);
    tui_render(&s,f,80,30);points=0;
    for(int y=14;y<24;++y) for(int x=4;x<76;++x)
        if(f->cells[y*80+x].code=='*') {++points;CHECK(x==4 || x==6);}
    CHECK(points==2 && f->cells[14*80+4].code=='*' && f->cells[23*80+6].code=='*');
    CHECK(frame_contains(f,"Validation loss 1 (step 2)"));
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second,validation_loss\n0,100,20,3\n1,200,20,\n2,300,20,1\n3,250,20,\n"));
    CHECK(!tui_metrics(&s) && s.samples==4);tui_render(&s,f,80,30);
    CHECK(frame_contains(f,"Step 3") && frame_contains(f,"Validation loss 1 (step 2)"));
    CHECK(f->cells[23*80+6].code=='*');
    for(int y=14;y<24;++y) CHECK(f->cells[y*80+7].code!='*');
    for(size_t i=0;i<s.samples;++i) s.history[i].optional=0;
    tui_render(&s,f,80,30);points=0;
    for(int y=14;y<24;++y) for(int x=4;x<76;++x) points+=f->cells[y*80+x].code=='*';
    CHECK(!points);
    CHECK(!frame_contains(f,"Validation loss 1 (step 2)"));
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second\n0,4,20\n"));
    CHECK(!tui_metrics(&s) && s.samples==1);tui_render(&s,f,80,30);
    CHECK(!frame_contains(f,"(step 2)"));
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second,device_used_bytes,device_peak_bytes,device_capacity_bytes\n1,2,20,1048576,2097152,4194304\n"));
    CHECK(!tui_metrics(&s));tui_render(&s,f,80,30);
    CHECK(frame_contains(f,"Device used 1.0 / 4.0 MiB capacity"));
    CHECK(frame_contains(f,"Device peak 2.0 MiB"));
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second,device_used_bytes,device_peak_bytes,device_capacity_bytes\n2,2,20,,,4194304\n"));
    CHECK(!tui_metrics(&s));tui_render(&s,f,80,30);
    CHECK(frame_contains(f,"Device capacity 4.0 MiB"));
    CHECK(!frame_contains(f,"Device used") && !frame_contains(f,"Device peak"));
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second,device_used_bytes,device_peak_bytes\n3,2,20,0,0\n"));
    CHECK(!tui_metrics(&s));tui_render(&s,f,80,30);
    CHECK(frame_contains(f,"Device used 0.0 MiB") && frame_contains(f,"Device peak 0.0 MiB"));
    CHECK(!frame_contains(f,"capacity"));
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second\n4,2,20\n"));
    CHECK(!tui_metrics(&s));tui_render(&s,f,80,30);
    CHECK(!frame_contains(f,"Device used") && !frame_contains(f,"Device peak") && !frame_contains(f,"Device capacity"));
    CHECK(!frame_contains(f,"Learning rate"));
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second,learning_rate,gradient_norm\n5,2,20,0.002,1.5\n"));
    CHECK(!tui_metrics(&s));tui_render(&s,f,80,30);
    CHECK(frame_contains(f,"Learning rate 0.002    Gradient norm 1.5"));
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second,learning_rate\n6,2,20,0\n7,2,20,-1\n8,2,20,nan\n"));
    CHECK(!tui_metrics(&s) && s.samples==1 && s.malformed==2);tui_render(&s,f,80,30);
    CHECK(frame_contains(f,"Learning rate 0"));
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second,learning_rate\n9,2,20,\n"));
    CHECK(!tui_metrics(&s));tui_render(&s,f,80,30);CHECK(!frame_contains(f,"Learning rate"));
    CHECK(!write_csv(argv[1],"step,loss,tokens_per_second,learning_rate\n0,2,20,0.002\n1,2,20,\n2,2,20,0\n"));
    CHECK(!tui_metrics(&s) && s.samples==3);
    tui_key(&s,':');const char *learning_command="chart lea";
    while(*learning_command) tui_key(&s,(unsigned char)*learning_command++);
    tui_key(&s,TUI_TAB);CHECK(!strcmp(s.command,"chart learning"));
    tui_key(&s,TUI_ENTER);CHECK(s.chart==5 && s.view==2);
    tui_render(&s,f,80,30);points=0;
    for(int y=14;y<24;++y) for(int x=4;x<76;++x)
        if(f->cells[y*80+x].code=='*') {++points;CHECK(x==4 || x==6);}
    CHECK(points==2 && f->cells[14*80+4].code=='*' && f->cells[23*80+6].code=='*');
    CHECK(frame_contains(f,"Learning rate / 0 .. 0.002"));
    /* Compact screens can dedicate their limited height to a graph and
       retain its selected metric across view switches and zoom toggles. */
    tui_key(&s,'1');tui_key(&s,'z');CHECK(s.zoom && s.view==2 && s.chart==5);
    tui_render(&s,f,48,16);
    CHECK(frame_contains(f,"Learning rate / 0 .. 0.002"));
    CHECK(frame_contains(f,"z zoom") && frame_contains(f,"q quit"));
    CHECK(frame_contains(f,"2 of 3 values"));
    tui_key(&s,'z');CHECK(!s.zoom && s.chart==5);tui_render(&s,f,48,16);
    CHECK(!frame_contains(f,"2 of 3 values") && frame_contains(f,"Learning rate 0"));
    strcpy(s.metrics_path,"/a/long/path/to/a/rolling/training/output/file/to/monitor/training.csv");
    s.history[2].optional|=2U;s.history[2].gradient=1.2754;s.history[2].learning_rate=0.00000126;
    tui_render(&s,f,48,16);
    CHECK(frame_contains(f,"training.csv") && frame_contains(f,"Gradient 1.2754"));
    CHECK(frame_contains(f,"LR 1.26e-06"));
    tui_render(&s,f,80,30);
    for(size_t i=0;i<s.samples;++i) s.history[i].optional=0;
    tui_render(&s,f,80,30);
    CHECK(frame_contains(f,"Learning rate / no samples available"));
    s.chart=0;
    tui_key(&s,':');
    for(int i=0;i<70;++i) tui_key(&s,0xac00);
    tui_key(&s,'X');tui_render(&s,f,48,16);
    CHECK(f->cells[14*48+2].code=='<');
    int found_end=0;
    for(int i=3;i<47;++i) if(f->cells[14*48+i].code=='X') found_end=1;
    CHECK(found_end);tui_key(&s,TUI_ESCAPE);
    for(int view=0;view<3;++view) for(int w=0;w<=250;w+=7) for(int h=0;h<=90;h+=3) {
        s.view=view;s.history[0].loss=-DBL_MAX;s.history[1].loss=DBL_MAX;
        tui_render(&s,f,w,h);CHECK(f->width>=1 && f->width<=TUI_WIDTH && f->height>=1 && f->height<=TUI_HEIGHT);
        for(int i=0;i<f->width*f->height;++i) CHECK(f->cells[i].code==0 || f->cells[i].code>=32);
    }
    s.view=1;s.model_valid=1;s.model.format=NYA_FORMAT_GGUF;
    s.model.tensor_count=667;s.model.metadata_count=43;
    strcpy(s.model.producer,"Test producer");tui_render(&s,f,48,16);
    CHECK(frame_contains(f,"667 tensors") && frame_contains(f,"43 metadata entries"));
    CHECK(frame_contains(f,"Test producer"));
    s.model_valid=0;strcpy(s.model_path,"bad\033[2J\n\xc2\x9b\xe2\x80\xae\xff name");tui_render(&s,f,80,24);
    FILE *plain=tmpfile();CHECK(plain);tui_write(plain,f,0,0);rewind(plain);int c;while((c=fgetc(plain))!=EOF) CHECK(c==10 || c>=32);fclose(plain);
    for(size_t theme=0;theme<fyodor_theme_count();++theme) {
        CHECK(!tui_theme(&s,fyodor_theme_at(theme)->id));tui_render(&s,f,80,24);
        for(int mode=FYODOR_COLOR_16;mode<=FYODOR_COLOR_TRUE;++mode) {
            FILE *styled=tmpfile();CHECK(styled);tui_write(styled,f,1,(fyodor_color_mode)mode);rewind(styled);
            char actual[128]={0},expected[80]={0};CHECK(fread(actual,1,sizeof(actual)-1,styled)>0);
            CHECK(fyodor_theme_sgr(s.theme,FYODOR_TEXT,FYODOR_BACKGROUND,(fyodor_color_mode)mode,expected,sizeof(expected)));
            CHECK(!memcmp(actual,"\033[H",3) && !strncmp(actual+3,expected,strlen(expected)));fclose(styled);
        }
    }
    s.help=1;tui_key(&s,'q');CHECK(s.quit);
    free(f);CHECK(!remove(argv[1]));puts("TUI navigation, UTF-8 editing, CSV tail/restart/pause, clipping and control sanitization passed");return 0;
}
