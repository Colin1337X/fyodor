#include <stdio.h>
#include <stdint.h>
#include <intrin.h>
#include <immintrin.h>
static int check(int reg,int bit){return (reg>>bit)&1;}
int main(void){
 int r[4],v[4],u[4],cpu[13]={0};
 __cpuid(r,0); if(r[0]<7) return 1;
 __cpuid(r,1); if(!check(r[2],27)) return 1;
 uint64_t xcr0=_xgetbv(0);
 __cpuidex(v,7,0);
 if(v[0]<1)return 1;
 __cpuidex(u,7,1);
 __cpuid(cpu+0,0x80000002);__cpuid(cpu+4,0x80000003);__cpuid(cpu+8,0x80000004);
 printf("CPU %s\nXCR0 %llx\nAVX2 %d\nAVX-VNNI %d\nAVX512F %d\nAVX512CD %d\nAVX512BW %d\nAVX512DQ %d\nAVX512VL %d\nAVX512VBMI %d\nAVX512VNNI %d\nAVX512BF16 %d\n", (char *)cpu,xcr0,check(v[1],5),check(u[0],4),check(v[1],16),check(v[1],28),check(v[1],30),check(v[1],17),check(v[1],31),check(v[2],1),check(v[2],11),check(u[0],5));
 return !(check(r[2],12) && check(r[2],29) && (xcr0&0xe6)==0xe6 && check(v[1],5)&&check(u[0],4)&&check(v[1],16)&&check(v[1],28)&&check(v[1],30)&&check(v[1],17)&&check(v[1],31)&&check(v[2],1)&&check(v[2],11)&&check(u[0],5));
}
