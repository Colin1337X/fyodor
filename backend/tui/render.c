#include "tui.h"
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <string.h>

static void cell(tui_frame *f,int x,int y,uint32_t c,unsigned char style)
{
    if(x>=0 && x<f->width && y>=0 && y<f->height) f->cells[y*f->width+x]=(tui_cell){c,style};
}
/* Decode untrusted metadata without ever emitting terminal control sequences. */
static uint32_t scalar(const unsigned char **cursor)
{
    const unsigned char *p=*cursor;uint32_t c=*p++;unsigned need=0;uint32_t minimum=0;
    if(c>=0xc2 && c<=0xdf) {c&=31;need=1;minimum=128;}
    else if(c>=0xe0 && c<=0xef) {c&=15;need=2;minimum=2048;}
    else if(c>=0xf0 && c<=0xf4) {c&=7;need=3;minimum=65536;}
    else if(c>=128) c='?';
    for(unsigned i=0;i<need;++i) {
        if((*p&0xc0)!=0x80) {*cursor=p;return '?';}
        c=(c<<6)|(*p++&63);
    }
    *cursor=p;
    if(c<minimum || c>0x10ffff || (c>=0xd800 && c<=0xdfff)) return '?';
    if(c<32 || (c>=127 && c<=159) || (c>=0x200b && c<=0x200f) || (c>=0x2028 && c<=0x202e) || (c>=0x2060 && c<=0x206f)) return '?';
    return c;
}
static int wide(uint32_t c)
{
    return (c>=0x1100 && c<=0x115f) || (c>=0x2e80 && c<=0xa4cf) || (c>=0xac00 && c<=0xd7a3) || (c>=0xf900 && c<=0xfaff) || (c>=0xfe10 && c<=0xfe6f) || (c>=0xff01 && c<=0xff60) || (c>=0x1f300 && c<=0x1faff) || (c>=0x20000 && c<=0x3ffff);
}
static void text(tui_frame *f,int x,int y,int limit,unsigned char style,const char *s)
{
    const unsigned char *p=(const unsigned char *)s;int end=x+limit;
    if(end>f->width) end=f->width;
    while(*p && x<end) {
        uint32_t c=scalar(&p);
        /* Combining sequences are rendered visibly, avoiding ambiguous cell ownership. */
        if((c>=0x300 && c<=0x36f) || (c>=0xfe00 && c<=0xfe0f)) c='?';
        int w=wide(c)?2:1;if(x+w>end) break;
        cell(f,x++,y,c,style);if(w==2) cell(f,x++,y,0,style);
    }
}
static void line(tui_frame *f,int x,int y,int limit,unsigned char style,const char *format,...)
{
    char buffer[2048];va_list args;va_start(args,format);vsnprintf(buffer,sizeof(buffer),format,args);va_end(args);text(f,x,y,limit,style,buffer);
}
/* Keep the filename or editing end visible, trimming only whole UTF-8 scalars. */
static void tail_text(tui_frame *f,int x,int y,int width,unsigned char style,const char *value)
{
    const unsigned char *start=(const unsigned char *)value,*p=start;
    int columns=0;
    while(*p) columns+=wide(scalar(&p))?2:1;
    int clipped=columns>width;
    while(*start && columns>width-clipped) columns-=wide(scalar(&start))?2:1;
    if(clipped) text(f,x,y,1,3,"<");
    text(f,x+clipped,y,width-clipped,style,(const char *)start);
}
static void box(tui_frame *f,int x,int y,int w,int h,const char *title)
{
    if(w<2 || h<2) return;
    for(int i=0;i<w;++i) {cell(f,x+i,y,'-',1);cell(f,x+i,y+h-1,'-',1);}
    for(int i=0;i<h;++i) {cell(f,x,y+i,'|',1);cell(f,x+w-1,y+i,'|',1);}
    cell(f,x,y,'+',1);cell(f,x+w-1,y,'+',1);cell(f,x,y+h-1,'+',1);cell(f,x+w-1,y+h-1,'+',1);
    text(f,x+2,y,w-4,2,title);
}
/* Missing optional samples remain gaps; they are never fabricated as zero. */
static int chart_value(const tui_sample *sample,int chart,double *value)
{
    if(chart==1) *value=sample->rate;
    else if(chart==2) {if(!(sample->optional&2U)) return 0;*value=sample->gradient;}
    else if(chart==3) {if(!(sample->optional&4U)) return 0;*value=sample->used/1048576.0;}
    else if(chart==4) {if(!(sample->optional&1U)) return 0;*value=sample->validation;}
    else if(chart==5) {if(!(sample->optional&32U)) return 0;*value=sample->learning_rate;}
    else *value=sample->loss;
    return isfinite(*value);
}
static void rule(tui_frame *f,int x,int y,int width)
{
    for(int i=0;i<width;++i) cell(f,x+i,y,'-',1);
}
static void fill(tui_frame *f,int x,int y,int width,unsigned char style)
{
    for(int i=0;i<width;++i) cell(f,x+i,y,' ',style);
}
static const char *metrics_source(const tui_sample *sample)
{
    return *sample->legacy_source ? "Archived CSV" : "Native Fyodor";
}
static const char *compute(const tui_sample *sample)
{
    return *sample->compute?sample->compute:"unspecified";
}
/* Last ten recorded updates in the active run. A missing sample is never
   inferred from the difference between two step numbers. */
static void trends(const tui_state *s,tui_frame *f,int x,int y,int w,int compact)
{
    const size_t start=s->samples>10?s->samples-10:0;
    const tui_sample *best=&s->history[start],*latest=&s->history[s->samples-1];
    double average=0;
    for(size_t i=start;i<s->samples;++i) {
        const tui_sample *sample=&s->history[i];
        average+=(sample->rate-average)/(double)(i-start+1);
        if(sample->loss<best->loss) best=sample;
    }
    const double first=s->history[start].loss;
    const char *trend=latest->loss>first?"up":latest->loss<first?"down":"flat";
    size_t n=s->samples-start;
    if(compact) {
        if(n>1) line(f,x,y,w,3,"Last %zu  /  loss %s  /  avg %.5g tok/s",n,trend,average);
        else text(f,x,y,w,3,"Trend starts at the second update");
        return;
    }
    line(f,x,y,w,3,"LAST %zu UPDATE%s",n,n>1?"S":"");
    line(f,x,y+1,w,0,"Mean %.6g tokens/s",average);
    line(f,x,y+2,w,0,"Low %.5g at step %" PRIu64,best->loss,best->step);
    if(n>1) line(f,x,y+3,w,2,"Loss %s from %.5g",trend,first);
    else text(f,x,y+3,w,3,"Awaiting next update");
}
static void details(const tui_state *s,tui_frame *f,int x,int y,int w)
{
    const tui_sample *last=&s->history[s->samples-1];
    int row=0;
    for(size_t i=s->samples;i>0;--i) {
        const tui_sample *evaluation=&s->history[i-1];
        if((evaluation->optional&1U) && isfinite(evaluation->validation)) {
            line(f,x,y+row++,w,0,"Validation loss %.6g (step %" PRIu64 ")",evaluation->validation,evaluation->step);
            break;
        }
    }
    if((last->optional&34U)==34U) {
        char both[80];
        int n=snprintf(both,sizeof(both),"Learning rate %.6g    Gradient norm %.6g",last->learning_rate,last->gradient);
        if(n>0 && n<=w) text(f,x,y+row++,w,0,both);
        else line(f,x,y+row++,w,0,"LR %.6g   Gradient %.6g",last->learning_rate,last->gradient);
    }
    else if(last->optional&32U) line(f,x,y+row++,w,0,"Learning rate %.6g",last->learning_rate);
    else if(last->optional&2U) line(f,x,y+row++,w,0,"Gradient norm %.6g",last->gradient);
    if((last->optional&20U)==20U)
        line(f,x,y+row++,w,0,"Device used %.1f / %.1f MiB capacity",last->used/1048576.0,last->capacity/1048576.0);
    else if(last->optional&4U) line(f,x,y+row++,w,0,"Device used %.1f MiB",last->used/1048576.0);
    else if(last->optional&16U) line(f,x,y+row++,w,0,"Device capacity %.1f MiB",last->capacity/1048576.0);
    if(last->optional&8U) line(f,x,y+row++,w,0,"Device peak %.1f MiB",last->peak/1048576.0);
    if(!row) text(f,x,y,w,3,"No additional metrics in this row");
    if(row<4) line(f,x,y+row,w,s->malformed?6:3,"History %zu   Rejected rows %zu",s->samples,s->malformed);
}
static void chart(const tui_state *s,tui_frame *f,int x,int y,int w,int h)
{
    if(h<3) return;
    int gx=x+1,gy=y+1,gw=w-2,gh=h-2;
    size_t start=s->samples>(size_t)gw?s->samples-(size_t)gw:0;
    const char *labels[]={"Loss","Tokens/s","Gradient norm","Device used (MiB)","Validation loss","Learning rate"};
    int active=s->chart>=0 && s->chart<6?s->chart:0,available=0;
    double low=0,high=0;
    for(size_t i=start;i<s->samples;++i) {
        double v;if(!chart_value(&s->history[i],active,&v)) continue;
        if(!available) low=high=v;
        else {if(v<low) low=v;if(v>high) high=v;}
        ++available;
    }
    fill(f,x,y,w,4);
    if(!available) {
        line(f,x+1,y,w-2,4,"%s / no samples available",labels[active]);
        text(f,x+1,y+1,w-2,3,"Choose another graph with g or G");
        return;
    }
    line(f,x+1,y,w-2,4,"%s / %.5g .. %.5g",labels[active],low,high);
    if(w>=70) line(f,x+w-17,y,16,4,"%d/6   g / G",active+1);
    /* Scale before subtraction to avoid overflow for finite extreme input. */
    double scale=fmax(fabs(low),fabs(high));if(scale<1) scale=1;
    double range=high/scale-low/scale;
    size_t total=s->samples-start;
    /* A short run leaves room to review individual updates beside the plot. */
    int table=!s->zoom && gw>=84 && gh>=4 && total<=(size_t)(gw-44);
    for(int j=0;j<gh;++j) {
        cell(f,x,gy+j,'|',1);
        if(gh>=4 && j==gh/2)
            for(int col=1;col<(table?gw-42:gw);col+=4) cell(f,gx+col,gy+j,'.',1);
    }
    for(size_t i=start;i<s->samples;++i) {
        double value;if(!chart_value(&s->history[i],active,&value)) continue;
        double fraction=range>0?(value/scale-low/scale)/range:0.5;
        int row=(int)(fraction*(double)(gh-1)+0.5);
        cell(f,gx+(int)(i-start),gy+gh-1-row,'*',i+1==s->samples?5:2);
    }
    line(f,x+1,y+h-1,w-2,3,"Steps %" PRIu64 " .. %" PRIu64 "    %d of %zu values",
         s->history[start].step,s->history[s->samples-1].step,available,total);
    if(table) {
        int tx=gx+gw-40;
        for(int j=0;j<gh;++j) cell(f,tx-2,gy+j,'|',1);
        line(f,tx,gy,40,3,"%9s   %12s   %11s","STEP","LOSS","TOKENS/S");
        for(int i=0;i<gh-1 && (size_t)i<total;++i) {
            const tui_sample *row=&s->history[s->samples-1-(size_t)i];
            line(f,tx,gy+1+i,40,i?0:2,"%9" PRIu64 "   %12.6g   %11.5g",row->step,row->loss,row->rate);
        }
    }
}
static void training(const tui_state *s,tui_frame *f,int x,int y,int w,int h)
{
    int left=x+2,inner=w-4;
    if(!s->samples) {
        box(f,x,y,w,h,s->paused?" TRAINING / PAUSED ":" TRAINING / CSV ");
        tail_text(f,left,y+1,inner,3,*s->metrics_path?s->metrics_path:"No metrics file selected");
        text(f,left,y+3,inner,2,"Waiting for completed training steps.");
        if(s->malformed) line(f,left,y+4,inner,6,"Rejected rows %zu",s->malformed);
        text(f,left,y+5,inner,0,"[m] Choose CSV    [r] Refresh");
        if(h>=12) {
            text(f,left,y+7,inner,3,"Write metrics from a training command");
            text(f,left,y+8,inner,0,"fyodor train ... --metrics run.csv");
            text(f,left,y+9,inner,0,"fyodor monitor --metrics run.csv");
        }
        return;
    }
    const tui_sample *last=&s->history[s->samples-1];
    char title[96];
    snprintf(title,sizeof(title)," TRAINING / %s / %s ",metrics_source(last),compute(last));
    box(f,x,y,w,h,title);
    if(w>=75) line(f,x+w-26,y,24,s->malformed?6:3," %zu rows   %zu rejected ",s->samples,s->malformed);
    tail_text(f,left,y+1,inner,3,s->metrics_path);
    int full=!s->zoom && h>=14,side=full && inner>=74;
    int summary=full?y+3:y+2;
    if(full) rule(f,left,y+2,inner);
    fill(f,left,summary,inner,4);
    if(inner>=65) {
        int third=inner/3;
        line(f,left+1,summary,third-1,4,"Step %" PRIu64,last->step);
        line(f,left+third,summary,third,4,"Loss %.6g",last->loss);
        line(f,left+2*third,summary,inner-2*third,4,"%.6g tokens/s",last->rate);
    } else line(f,left+1,summary,inner-1,4,"Step %" PRIu64 "  Loss %.5g  %.5g tok/s",last->step,last->loss,last->rate);
    int body=summary+1;
    if(s->zoom) {
        chart(s,f,left,body,inner,y+h-1-body);
        return;
    }
    if(full) {
        if(side) rule(f,left,body,inner);
        else trends(s,f,left,body,inner,1);
        ++body;
    }
    if(side) {
        int split=(inner*3)/5;
        details(s,f,left,body,split-1);
        for(int i=0;i<4;++i) cell(f,left+split,body+i,'|',1);
        trends(s,f,left+split+2,body,inner-split-2,0);
    } else details(s,f,left,body,inner);
    if(h>=11) chart(s,f,left,body+4,inner,(y+h-1)-(body+4));
}
static void overview(const tui_state *s,tui_frame *f,int x,int y,int w,int h)
{
    box(f,x,y,w,h," WORKSPACE ");
    const tui_sample *last=s->samples?&s->history[s->samples-1]:NULL;
    int left=x+2,inner=w-4;
    if(h<13) {
        text(f,left,y+1,inner,2,"[o] Inspect a model");
        tail_text(f,left,y+2,inner,0,*s->model_path?s->model_path:":open PATH");
        text(f,left,y+4,inner,2,"[m] Follow training");
        if(last) line(f,left,y+5,inner,0,"%s    Step %" PRIu64,metrics_source(last),last->step);
        else tail_text(f,left,y+5,inner,0,*s->metrics_path?s->metrics_path:":metrics PATH");
        return;
    }
    int columns=inner>=74,span=columns?inner/2-2:inner;
    int second=columns?left+inner/2+2:left,top=columns?y+2:y+6;
    if(columns) for(int i=1;i<=5;++i) cell(f,left+inner/2,y+i,'|',1);
    text(f,left,y+2,span,2,"[o]  MODEL INSPECTION");
    tail_text(f,left,y+3,span,0,*s->model_path?s->model_path:"Open a local file with :open PATH");
    if(s->model_valid)
        line(f,left,y+4,span,3,"%s  /  %s  /  %.3g GiB",nya_model_format_name(s->model.format),s->model.architecture,(double)s->model_bytes/1073741824.0);
    else text(f,left,y+4,span,3,*s->model_path?"Container unavailable":"GGUF, safetensors or ONNX");
    text(f,second,top,span,2,"[m]  TRAINING METRICS");
    tail_text(f,second,top+1,span,0,*s->metrics_path?s->metrics_path:"Follow a file with :metrics PATH");
    if(last && columns) {
        line(f,second,top+2,span,3,"%s   Step %" PRIu64,metrics_source(last),last->step);
        line(f,second,top+3,span,3,"Loss %.5g   %.5g tok/s",last->loss,last->rate);
    } else if(last) line(f,second,top+2,span,3,"%s  Step %" PRIu64 "  Loss %.5g",metrics_source(last),last->step,last->loss);
    else text(f,second,top+2,span,3,"Native Fyodor");
    int row=columns?y+6:y+9;
    rule(f,left,row,inner);
    line(f,left,row+1,inner,0,"Compiled: CPU%s%s%s%s",s->compiled&1U?" CUDA":"",s->compiled&2U?" Vulkan":"",s->compiled&4U?" ROCm":"",s->compiled&8U?" MLX":"");
    if(row+2<y+h-1) text(f,left,row+2,inner,3,"Devices: fyodor train --capabilities");
    if(row+7<y+h-1) {
        text(f,left,row+4,inner,2,"QUICK START  /  run in a separate terminal");
        text(f,left,row+5,inner,0,inner>=68?"fyodor train --data corpus.txt --output model.gguf --metrics run.csv":"fyodor train --help");
        text(f,left,row+6,inner,0,"fyodor monitor --metrics run.csv");
        text(f,left,row+7,inner,0,"fyodor chat --model model.gguf");
    }
}
static void help_panel(tui_frame *f,int w,int h)
{
    box(f,1,4,w-2,h-8," KEYS & COMMANDS ");
    const char *help[]={
        "1-3, Tab, arrows or hjkl   Switch view",
        "m  Follow training       o  Inspect model",
        "g / G  Cycle graphs      Space  Freeze CSV",
        "r Refresh  t Theme  z Zoom  : Command",
        "Esc  Close help          q  Quit",
        ":open PATH    :metrics PATH    :theme ID",
        ":overview     :training        :model",
        ":chart loss|rate|gradient|memory",
        ":chart validation|learning",
        "Tab completes commands, Up/Down recalls",
        "Enter runs a command, Esc cancels it"
    };
    for(int i=0;i<11 && i<h-10;++i) text(f,3,5+i,w-6,i==5?2:0,help[i]);
}
void tui_render(const tui_state *s,tui_frame *f,int width,int height)
{
    f->theme=s->theme;
    f->width=width<1?1:width>TUI_WIDTH?TUI_WIDTH:width;
    f->height=height<1?1:height>TUI_HEIGHT?TUI_HEIGHT:height;
    for(int i=0;i<f->width*f->height;++i) f->cells[i]=(tui_cell){' ',0};
    int w=f->width,h=f->height;
    if(w<48 || h<16) {text(f,0,0,w,2,"FYODOR / enlarge terminal to 48 x 16");text(f,0,2,w,0,"q quit   ? help");return;}
    text(f,2,0,24,2,"FYODOR   /   RUN MONITOR");
    if(w>=74 && s->theme) line(f,w-43,0,26,3,"%s",s->theme->name);
    if(*s->metrics_path || s->paused)
        text(f,w-15,0,13,s->paused?6:s->samples?5:3,s->paused?"[CSV PAUSED]":s->samples?"[CSV READY]":"[CSV EMPTY]");
    const char *tabs[]={"1 Overview","2 Model","3 Training"};
    for(int i=0;i<3;++i) {
        int selected=s->view==i;
        line(f,2+i*15,2,14,selected?4:3,selected?"[ %s ]":"  %s",tabs[i]);
    }
    if(w>=72) text(f,w-23,2,21,3,": Command    ? Help");
    if(s->help) help_panel(f,w,h);
    else if(s->view==2) training(s,f,1,4,w-2,h-8);
    else if(s->view==1) {
        box(f,1,4,w-2,h-8," MODEL / CONTAINER INSPECTION ");
        tail_text(f,3,5,w-6,3,*s->model_path?s->model_path:"[o] Open a model or use :open PATH");
        if(s->model_valid) {
            line(f,3,7,w-6,2,"%s / %s",nya_model_format_name(s->model.format),s->model.architecture);
            if(w<64) {
                line(f,3,8,w-6,0,"%.3g GiB   %" PRIu64 " tensors",(double)s->model_bytes/1073741824.0,s->model.tensor_count);
                line(f,3,9,w-6,0,"%" PRIu64 " metadata entries",s->model.metadata_count);
            } else line(f,3,8,w-6,0,"%.3g GiB   %" PRIu64 " tensors   %" PRIu64 " metadata entries",(double)s->model_bytes/1073741824.0,s->model.tensor_count,s->model.metadata_count);
            if(*s->model.producer) line(f,3,w<64?10:9,w-6,0,"Producer    %s",s->model.producer);
            if(h>=20) line(f,3,11,w-6,3,"Version %" PRIu64 "   Data offset %" PRIu64 " bytes",s->model.format_version,s->model.data_offset);
        } else text(f,3,7,w-6,0,"No validated model container.");
        if(h>=22) {
            rule(f,3,13,w-6);
            text(f,3,14,w-6,3,"Inspection reads metadata only.");
            text(f,3,15,w-6,0,"[o] Open another file    [r] Recheck");
        }
    } else overview(s,f,1,4,w-2,h-8);
    text(f,2,h-3,w-4,3,s->status);
    if(s->editing) {
        text(f,1,h-2,1,2,":");tail_text(f,2,h-2,w-3,0,s->command);
        text(f,2,h-1,w-4,3,w>=76?"Enter run  Esc cancel  Tab complete  Up/Down history  ^W word  ^U clear":
             "Enter run  Esc cancel  Tab complete");
    } else if(s->help) text(f,2,h-1,w-4,3,"Esc close    q quit");
    else if(w>=84) text(f,2,h-1,w-4,3,"m CSV   o model   g graph   z zoom   Space pause   r refresh   ? help   q quit");
    else text(f,2,h-1,w-4,3,s->view==2?"g graph  z zoom  r refresh  ? help  q quit":
              "m metrics  o model  : cmd  ? help  q quit");
}
void tui_write(FILE *file,const tui_frame *f,int ansi,fyodor_color_mode color)
{
    static const fyodor_theme_role roles[]={FYODOR_TEXT,FYODOR_BORDER,FYODOR_ACCENT,FYODOR_TEXT_MUTED,
                                             FYODOR_ACCENT_TEXT,FYODOR_SUCCESS,FYODOR_WARNING};
    enum { ROLE_COUNT=sizeof(roles)/sizeof(roles[0]) };
    char styles[ROLE_COUNT][80]={{0}};unsigned current=99;
    const fyodor_theme *theme=f->theme?f->theme:fyodor_theme_at(0);
    if(ansi && color) for(unsigned i=0;i<ROLE_COUNT;++i)
        fyodor_theme_sgr(theme,roles[i],i==4?FYODOR_ACCENT:FYODOR_BACKGROUND,color,styles[i],sizeof(styles[i]));
    if(ansi) fputs("\033[H",file);
    for(int y=0;y<f->height;++y) {
        for(int x=0;x<f->width;++x) {
            tui_cell c=f->cells[y*f->width+x];if(!c.code) continue;
            if(ansi && color && c.style!=current) {fputs(styles[c.style<ROLE_COUNT?c.style:0],file);current=c.style;}
            char bytes[4];size_t n=tui_utf8(c.code,bytes);fwrite(bytes,1,n,file);
        }
        if(y+1<f->height) fputs(ansi?"\r\n":"\n",file);
    }
    if(ansi) fputs("\033[0m",file);else fputc('\n',file);
    fflush(file);
}
