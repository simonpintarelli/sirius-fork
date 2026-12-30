// degenerate spectra: how large are inversions, how often is info != 0, and does Xsyevd on the same matrix share it
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <complex>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#include <thread>
using z=std::complex<double>;
#define CK(x) do{int e_=(int)(x); if(e_){printf("%s -> %d\n",#x,e_);exit(1);}}while(0)
int main(int,char**av){ int seed=atoi(av[1]);
  cusolverDnHandle_t h; cusolverDnParams_t p; syevjInfo_t jp; CK(cusolverDnCreate(&h)); CK(cusolverDnCreateParams(&p)); CK(cusolverDnCreateSyevjInfo(&jp));
  auto L=CUBLAS_FILL_MODE_LOWER; auto V=CUSOLVER_EIG_MODE_VECTOR;
  int cases[][2]={{16,16},{24,24},{32,32},{40,48},{48,48},{61,64},{64,64},{70,80},{80,80},{100,112},{128,128},{150,160},{160,160}};
  for(auto&c:cases){ int n=c[0],m=c[1],B=n<=80?512:128; size_t mm=(size_t)m*m; std::vector<z> P(mm*B); std::vector<double> nrm(B);
    auto gen=[&](int b0,int st){ for(int b=b0;b<B;b+=st){ std::mt19937_64 r(seed*100003ull+b*131+n*7919); std::normal_distribution<double> g; std::uniform_real_distribution<double> u(-1.5,3);
      std::vector<double> e; while((int)e.size()<n){double x=u(r); int k=1+r()%3; while(k--&&(int)e.size()<n)e.push_back(x);} 
      std::vector<z> A((size_t)n*n); for(int i=0;i<n;i++)A[i+n*i]=e[i];
      for(int k=0;k<n;k++){ std::vector<z> v(n),w(n); double s=0; for(auto&x:v){x=z(g(r),g(r));s+=std::norm(x);} s=1/sqrt(s); for(auto&x:v)x*=s;
        for(int j=0;j<n;j++)for(int i=0;i<n;i++)w[i]+=A[i+n*j]*v[j]; z vw=0; for(int i=0;i<n;i++)vw+=std::conj(v[i])*w[i];
        for(int j=0;j<n;j++)for(int i=0;i<n;i++)A[i+n*j]+=-2.0*(v[i]*std::conj(w[j])+w[i]*std::conj(v[j]))+4.0*vw.real()*v[i]*std::conj(v[j]); }
      double q=0; for(double x:e)q+=x*x; q=sqrt(q); nrm[b]=q; z*o=&P[mm*b];
      for(int j=0;j<m;j++)for(int i=0;i<m;i++)o[i+m*j]= (i<n&&j<n)?(i<j?A[i+n*j]:i>j?std::conj(A[j+n*i]):z(A[i+n*i].real())):z(i==j?2*q:0); } };
    std::vector<std::thread> t; for(int k=0;k<64;k++)t.emplace_back(gen,k,64); for(auto&x:t)x.join();
    void*d;double*w;int*info; CK(cudaMalloc(&d,mm*B*16));CK(cudaMalloc((void**)&w,8*m*B));CK(cudaMalloc((void**)&info,4*B));
    std::vector<int> bad[2];
    for(int mode=0;mode<2;mode++){ size_t ld=0,lh=0; void*wd; CK(cudaMemcpy(d,P.data(),mm*B*16,cudaMemcpyHostToDevice));
      if(mode==0&&m<=32){int lw; CK(cusolverDnZheevjBatched_bufferSize(h,V,L,m,(cuDoubleComplex*)d,m,w,&lw,jp,B)); CK(cudaMalloc(&wd,16ul*lw)); CK(cusolverDnZheevjBatched(h,V,L,m,(cuDoubleComplex*)d,m,w,(cuDoubleComplex*)wd,lw,info,jp,B));}
      else if(mode==0){ CK(cusolverDnXsyevBatched_bufferSize(h,p,V,L,m,CUDA_C_64F,d,m,CUDA_R_64F,w,CUDA_C_64F,&ld,&lh,B)); std::vector<char>H(lh+16); CK(cudaMalloc(&wd,ld+16)); CK(cusolverDnXsyevBatched(h,p,V,L,m,CUDA_C_64F,d,m,CUDA_R_64F,w,CUDA_C_64F,wd,ld,H.data(),lh,info,B)); CK(cudaDeviceSynchronize()); }
      else { CK(cusolverDnXsyevd_bufferSize(h,p,V,L,m,CUDA_C_64F,d,m,CUDA_R_64F,w,CUDA_C_64F,&ld,&lh)); std::vector<char>H(lh+16); CK(cudaMalloc(&wd,ld+16)); for(int b=0;b<B;b++)CK(cusolverDnXsyevd(h,p,V,L,m,CUDA_C_64F,(z*)d+mm*b,m,CUDA_R_64F,w+m*b,CUDA_C_64F,wd,ld,H.data(),lh,info+b)); CK(cudaDeviceSynchronize()); }
      std::vector<double> e(m*B); std::vector<int> f(B); CK(cudaMemcpy(e.data(),w,8*m*B,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(f.data(),info,4*B,cudaMemcpyDeviceToHost));
      int ni=0,nv=0; double worst=0; bad[mode].assign(B,0);
      for(int b=0;b<B;b++){ double x=0; for(int i=1;i<n;i++)x=std::max(x,e[m*b+i-1]-e[m*b+i]); ni+=f[b]!=0; nv+=x>0; worst=std::max(worst,x/(n*2.22e-16*nrm[b])); bad[mode][b]=(x>0)|(f[b]?2:0);} 
      int both=0; if(mode) for(int b=0;b<B;b++) both+=bad[0][b]&&bad[1][b];
      printf("n %3d size %3d %-7s matrices %d  info!=0 %d  with inversion %d  largest inversion / (n eps norm) %.3f%s",n,m,mode?"syevd":m<=32?"jacobi":"batched",B,ni,nv,worst,mode?"":"\n"); if(mode)printf("  rejected by both %d\n",both);
      cudaFree(wd);} cudaFree(d);cudaFree(w);cudaFree(info); fflush(stdout);} }
