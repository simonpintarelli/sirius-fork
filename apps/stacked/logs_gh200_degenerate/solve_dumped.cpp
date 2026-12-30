// solve dumped matrices with XsyevBatched and Xsyevd; print size of the disorder, residual, orthogonality
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <complex>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <algorithm>
using z=std::complex<double>;
#define CK(x) do{int e_=(int)(x); if(e_){printf("%s -> %d\n",#x,e_);exit(1);}}while(0)
int main(int argc,char**argv){
  cusolverDnHandle_t h; cusolverDnParams_t p; CK(cusolverDnCreate(&h)); CK(cusolverDnCreateParams(&p));
  auto L=CUBLAS_FILL_MODE_LOWER; auto V=CUSOLVER_EIG_MODE_VECTOR;
  for(int a=1;a<argc;a++){
    const char*s=strrchr(argv[a],'/')+1; int id,n,lda; if(sscanf(s,"m%d_n%d_lda%d",&id,&n,&lda)!=3)continue;
    std::vector<z> A((size_t)lda*n); FILE*f=fopen(argv[a],"rb"); size_t got=fread(A.data(),16,A.size(),f); fclose(f); (void)got;
    int N0=n<=128?(n+15)/16*16:(n+31)/32*32; double nr=0;
    for(int j=0;j<n;j++)for(int i=0;i<=j;i++)nr+=(i<j?2:1)*std::norm(i==j?z(A[i+lda*j].real()):A[i+lda*j]); nr=sqrt(nr);
    for(int mode=0;mode<3;mode++){ int m=mode==2?n:N0, B=mode==1?38:1;
      std::vector<z> P((size_t)m*m*B);
      for(int b=0;b<B;b++)for(int j=0;j<m;j++)for(int i=0;i<m;i++){ z x=0; if(i<n&&j<n) x=i<j?A[i+lda*j]:i>j?std::conj(A[j+lda*i]):z(A[i+lda*i].real()); else if(i==j)x=2*nr; P[i+(size_t)m*(j+(size_t)m*b)]=x; }
      void*d;double*w;int*info; CK(cudaMalloc(&d,P.size()*16));CK(cudaMalloc((void**)&w,8*m*B));CK(cudaMalloc((void**)&info,4*B)); CK(cudaMemcpy(d,P.data(),P.size()*16,cudaMemcpyHostToDevice));
      size_t ld,lh; void*wd;
      if(mode<2){ CK(cusolverDnXsyevBatched_bufferSize(h,p,V,L,m,CUDA_C_64F,d,m,CUDA_R_64F,w,CUDA_C_64F,&ld,&lh,B)); std::vector<char> H(lh+16); CK(cudaMalloc(&wd,ld+16));
        CK(cusolverDnXsyevBatched(h,p,V,L,m,CUDA_C_64F,d,m,CUDA_R_64F,w,CUDA_C_64F,wd,ld,H.data(),lh,info,B)); CK(cudaDeviceSynchronize()); }
      else { CK(cusolverDnXsyevd_bufferSize(h,p,V,L,m,CUDA_C_64F,d,m,CUDA_R_64F,w,CUDA_C_64F,&ld,&lh)); std::vector<char> H(lh+16); CK(cudaMalloc(&wd,ld+16));
        CK(cusolverDnXsyevd(h,p,V,L,m,CUDA_C_64F,d,m,CUDA_R_64F,w,CUDA_C_64F,wd,ld,H.data(),lh,info)); CK(cudaDeviceSynchronize()); }
      std::vector<z> X(P.size()); std::vector<double> e(m*B); std::vector<int> inf(B);
      CK(cudaMemcpy(X.data(),d,X.size()*16,cudaMemcpyDeviceToHost));CK(cudaMemcpy(e.data(),w,8*m*B,cudaMemcpyDeviceToHost));CK(cudaMemcpy(inf.data(),info,4*B,cudaMemcpyDeviceToHost));
      double drop=0,res=0,ort=0,at=0; int cnt=0,ninfo=0;
      for(int b=0;b<B;b++){ ninfo+=inf[b]!=0; double*eb=&e[m*b]; z*x=&X[(size_t)m*m*b],*p0=&P[(size_t)m*m*b];
        for(int i=1;i<n;i++) if(!(eb[i]>=eb[i-1])){cnt++; if(eb[i-1]-eb[i]>drop){drop=eb[i-1]-eb[i];at=eb[i];}}
        if(b==0||b==B-1) for(int j=0;j<n;j++){ double r=0; for(int i=0;i<m;i++){z t=-eb[j]*x[i+m*j]; for(int k=0;k<m;k++)t+=p0[i+m*k]*x[k+m*j]; r+=std::norm(t);} res=std::max(res,sqrt(r));
          for(int k=0;k<n;k++){z t=0; for(int i=0;i<m;i++)t+=std::conj(x[i+m*k])*x[i+m*j]; ort=std::max(ort,std::abs(t-z(j==k)));} } }
      printf("%-22s %-14s N0 %3d info!=0 %2d  inversions %3d  max drop %.3e at %.6f (%.2f ulp of norm)  residual/norm %.1e  orth %.1e\n",s,mode==0?"batched x1":mode==1?"batched x38":"syevd",m,ninfo,cnt,drop,at,drop/(nr*2.22e-16),res/nr,ort);
      cudaFree(d);cudaFree(w);cudaFree(info);cudaFree(wd);
    } } }
