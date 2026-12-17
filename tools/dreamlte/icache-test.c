typedef unsigned long u64; typedef unsigned u32;
static long sc(long n,long a,long b,long c,long d,long e,long f){register long x8 __asm__("x8")=n,x0 __asm__("x0")=a,x1 __asm__("x1")=b,x2 __asm__("x2")=c,x3 __asm__("x3")=d,x4 __asm__("x4")=e,x5 __asm__("x5")=f;__asm__ volatile("svc 0":"+r"(x0):"r"(x8),"r"(x1),"r"(x2),"r"(x3),"r"(x4),"r"(x5):"memory");return x0;}
static void ps(const char*s){long n=0;while(s[n])n++;sc(64,1,(long)s,n,0,0,0);}
static void pn(u64 v,int b){char t[32];int i=31;t[i]=0;do{t[--i]="0123456789abcdef"[v%b];v/=b;}while(v);ps(t+i);}
#define N 64
/* each slot: 64-byte line aligned function: movz w0,#imm ; ret */
static int run(volatile u32*c,int clean){int bad=0;
 for(int r=1;r<=2000;r++){
  for(int i=0;i<N;i++){volatile u32*p=c+i*16;p[0]=0x52800000|((r&0xffff)<<5);p[1]=0xd65f03c0;}
  __asm__ volatile("dsb ish");
  for(int i=0;i<N;i++){volatile u32*p=c+i*16;if(clean)__asm__ volatile("dc cvau,%0\n dsb ish"::"r"(p));__asm__ volatile("ic ivau,%0"::"r"(p));}
  __asm__ volatile("dsb ish\n isb");
  for(int i=0;i<N;i++)if(((int(*)(void))(c+i*16))()!=r)bad++;
 }return bad;}
void _start(void){
 volatile u32*c=(void*)sc(222,0,65536,7,0x22,-1,0);
 if((long)c<0&&(long)c>-4096){ps("mmap failed\n");sc(93,1,0,0,0,0,0);}
 for(int cpu=0;cpu<8;cpu++){u64 m=1UL<<cpu,ctr,midr=0;long r=sc(122,0,8,(long)&m,0,0,0);ps("cpu");pn(cpu,10);if(r<0){ps(" offline\n");continue;}
  __asm__ volatile("mrs %0,ctr_el0":"=r"(ctr));ps(" CTR 0x");pn(ctr,16);
  ps(" IDC ");pn(ctr>>28&1,10);ps(" DIC ");pn(ctr>>29&1,10);
  ps(" | stale without clean: ");pn(run(c,0),10);ps(" with clean: ");pn(run(c,1),10);ps(" of 128000\n");}
 sc(93,0,0,0,0,0,0);}
