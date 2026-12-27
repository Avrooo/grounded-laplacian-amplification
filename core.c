/* Core routines. All eliminations use only additions, products and quotients of
   nonnegative numbers (GTH form), so results stay accurate for extreme weights.
   Worst case for vertex k: Gamma_k = sum_i h_i w_i, where w is the least vector with
   w >= z = A_+^{-1} e_k and A w >= 0 (dual of the linear programme).  */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define X 256
typedef unsigned long long u64;
/* factor network (h,K) of size n in place; d = pivots */
static void fac(int n,double*h,double*K,double*d){
  for(int i=0;i<n;i++){ double s=h[i]; for(int j=i+1;j<n;j++) s+=K[i*n+j]; d[i]=s;
    for(int j=i+1;j<n;j++){ double f=K[i*n+j]/s; if(f==0) continue; h[j]+=f*h[i];
      for(int l=i+1;l<n;l++) if(l!=j) K[j*n+l]+=f*K[i*n+l]; } } }
static void sol(int n,double*K,double*d,double*b){
  for(int i=0;i<n;i++) for(int j=i+1;j<n;j++) b[j]+=K[i*n+j]/d[i]*b[i];
  for(int i=n-1;i>=0;i--){ double s=b[i]; for(int j=i+1;j<n;j++) s+=K[i*n+j]*b[j]; b[i]=s/d[i]; } }
/* least superharmonic majorant; C[i]=1 on the contact set */
double obstacle(int n,const double*h,const double*K,const double*z,double*w,int*C){
  static __thread int id[X]; static __thread double*KK=0,hh[X],dd[X],bb[X]; if(!KK) KK=malloc(sizeof(double)*X*X);
  for(int i=0;i<n;i++){C[i]=1;w[i]=z[i];}
  for(int it=0;it<=n;it++){ int ch=0;
    for(int i=0;i<n;i++) if(C[i]){ double in=0,out=h[i]*w[i]; for(int j=0;j<n;j++){ double k=K[i*n+j]; if(k>0){ if(w[j]>w[i]) in+=k*(w[j]-w[i]); else out+=k*(w[i]-w[j]); } }
      if(in>out*(1+1e-13)){C[i]=-1;ch=1;} }
    if(!ch) break;
    int m=0; for(int i=0;i<n;i++){ if(C[i]<0) C[i]=0; if(!C[i]) id[m++]=i; }
    for(int a=0;a<m;a++){ int i=id[a]; double g=h[i],b=0; for(int j=0;j<n;j++) if(C[j]){ g+=K[i*n+j]; b+=K[i*n+j]*z[j]; } hh[a]=g; bb[a]=b;
      for(int c=0;c<m;c++) KK[a*m+c]= a==c?0:K[i*n+id[c]]; }
    fac(m,hh,KK,dd); sol(m,KK,dd,bb); for(int a=0;a<m;a++) w[id[a]]=bb[a]; }
  double s=0; for(int i=0;i<n;i++) s+=h[i]*w[i]; return s; }
/* out: gamma, argmax k, Green bound, entropy bound; Cbest contact set */
double gamma_all(int n,const double*h,const double*KE,const double*KF,double*out,int*Cb){
  static __thread double*K=0; static __thread double hh[X],d[X],z[X],w[X]; static __thread int C[X]; if(!K) K=malloc(sizeof(double)*X*X);
  for(int i=0;i<n*n;i++) K[i]=KE[i]+KF[i]; memcpy(hh,h,n*sizeof(double)); fac(n,hh,K,d);
  double S=0,best=0,gr=0,en=0; int kb=0; for(int i=0;i<n;i++) S+=h[i];
  for(int k=0;k<n;k++){ memset(z,0,n*sizeof(double)); z[k]=1; sol(n,K,d,z);
    double g=obstacle(n,h,KE,z,w,C); if(g>best){best=g;kb=k; if(Cb) memcpy(Cb,C,n*sizeof(int));}
    if(z[k]*S>gr) gr=z[k]*S; double e=log(z[k]); for(int i=0;i<n;i++) if(z[i]>0) e-=h[i]*z[i]*log(z[i]); if(k==0||e>en) en=e; }
  if(out){out[0]=best;out[1]=kb;out[2]=1+.25*log(gr);out[3]=1+.25*en;} return best; }
/* ---- rng ---- */
static u64 r_(u64*s){ u64 x=*s; x^=x<<13; x^=x>>7; x^=x<<17; return *s=x; }
static double U(u64*s){ return (r_(s)>>11)*0x1p-53; }
static double N(u64*s){ double a=U(s)+1e-300; return sqrt(-2*log(a))*cos(6.283185307179586*U(s)); }
/* ---- (1+1) evolution search. ne,nf edges with free log-weights; kappa<=0: h=1; else h_i=1+(kappa-n)*share ---- */
double search(int n,int ne,const int*e,int nf,const int*f,double kappa,int restarts,int evals,double range,u64 seed,double*xb,const double*x0){
  int p=ne+nf+(kappa>0?n:0); double x[600],y[600],h[X]; static __thread double*A=0,*B=0; if(!A){A=malloc(8*X*X);B=malloc(8*X*X);} double best=0; u64 s=seed*0x9E3779B97F4A7C15ULL+1; for(int i=0;i<9;i++) r_(&s);
  for(int r=0;r<restarts;r++){ double sg=2,cur=-1; for(int i=0;i<p;i++) x[i]= (x0&&r%2==0)?x0[i]:(U(&s)*2-1)*range*.4;
    for(int t=0;t<evals;t++){ memcpy(y,x,p*8); if(t){ double q=U(&s)<.5?1.5/p:.5; int any=0; for(int i=0;i<p;i++) if(U(&s)<q){y[i]+=sg*N(&s);any=1;} if(!any) y[r_(&s)%p]+=sg*N(&s);
        for(int i=0;i<p;i++){ if(y[i]>range) y[i]=range; if(y[i]<-range) y[i]=-range; } }
      memset(A,0,8*n*n); memset(B,0,8*n*n);
      for(int i=0;i<ne;i++) A[e[2*i]*n+e[2*i+1]]=A[e[2*i+1]*n+e[2*i]]=exp(y[i]);
      for(int i=0;i<nf;i++) B[f[2*i]*n+f[2*i+1]]=B[f[2*i+1]*n+f[2*i]]=exp(y[ne+i]);
      if(kappa>0){ double m=0,q=0; for(int i=0;i<n;i++) if(y[ne+nf+i]>m) m=y[ne+nf+i]; q=exp(-m); for(int i=0;i<n;i++) q+=exp(y[ne+nf+i]-m); for(int i=0;i<n;i++) h[i]=1+(kappa-n)*exp(y[ne+nf+i]-m)/q; } else for(int i=0;i<n;i++) h[i]=1;
      double g=gamma_all(n,h,A,B,0,0); if(g>=cur){ if(g>cur*(1+1e-12)) sg*=1.5; cur=g; memcpy(x,y,p*8);} else sg*=.93; if(sg<1e-5) sg= U(&s)<.5?1:.05; if(sg>range) sg=range; }
    if(cur>best){best=cur; if(xb) memcpy(xb,x,p*8);} }
  return best; }
/* ---- tau: longest count of E->F transitions on a simple path ---- */
static int gn; static const unsigned char*gE,*gF; static __thread long cnt,lim; static __thread int tb,ub; static __thread char seen[X]; 
static void dfs(int v,int last,int c){ if(c>tb) tb=c; if(tb>=ub||cnt>lim) return; cnt++; seen[v]=1;
  for(int w=0;w<gn;w++) if(!seen[w]){ if(gF[v*gn+w]) dfs(w,2,c+(last==1)); if(tb>=ub||cnt>lim) break; if(gE[v*gn+w]) dfs(w,1,c); if(tb>=ub||cnt>lim) break; } seen[v]=0; }
int tau(int n,const unsigned char*E,const unsigned char*F,int bound,long limit,int*exact){ gn=n;gE=E;gF=F;tb=0;ub=bound;cnt=0; int ok=1; memset(seen,0,X);
  if(bound>0) for(int s=0;s<n&&tb<ub;s++){ cnt=0; lim=limit/n; dfs(s,0,0); if(cnt>lim) ok=0; memset(seen,0,X);} *exact= ok||tb>=ub; return tb; }
/* ---- orbits of edge colourings: base q per pair; returns count, reps written ---- */
long orbits(int n,int q,long*rep,long*size){ int P=n*(n-1)/2,id[8][8],a[28],b[28],c=0; for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){id[i][j]=id[j][i]=c;a[c]=i;b[c]=j;c++;}
  long tot=1,pw[28]; for(int i=0;i<P;i++){pw[i]=tot;tot*=q;} static int pe[720][28]; int np=0,pr[8]; int f=1; for(int i=2;i<=n;i++) f*=i;
  for(int t=0;t<f;t++){ int x=t,av[8]; for(int i=0;i<n;i++) av[i]=i; int m=n; for(int i=0;i<n;i++){ int r=x%m; x/=m; pr[i]=av[r]; for(int j=r;j<m-1;j++) av[j]=av[j+1]; m--; } for(int e=0;e<P;e++) pe[np][e]=id[pr[a[e]]][pr[b[e]]]; np++; }
  char*vis=calloc(tot,1); long cn=0; for(long x=0;x<tot;x++) if(!vis[x]){ int dg[28]; long y=x; for(int e=0;e<P;e++){dg[e]=y%q;y/=q;} long sz=0; for(int t=0;t<np;t++){ long z=0; for(int e=0;e<P;e++) z+=dg[e]*pw[pe[t][e]]; if(!vis[z]){vis[z]=1;sz++;} } if(rep){rep[cn]=x;size[cn]=sz;} cn++; }
  free(vis); return cn; }
