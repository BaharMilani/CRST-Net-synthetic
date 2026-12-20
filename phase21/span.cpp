#include <algorithm>
#include <vector>
#include <cmath>
#include <numeric>
extern "C" void spanpool(const int* a,int n,int d,int* out){
 int N=n/d,M=d*d;
 std::vector<int> val(M),ord(M),p(M),xl(M),xh(M),yl(M),yh(M);
 std::vector<unsigned char> act(M);
 int target[3]={(d+1)/2,(3*d+3)/4,d};
 for(int Y=0;Y<N;Y++)for(int X=0;X<N;X++){
  int offset=Y*N+X;
  int vmin=32,vmax=-1;
  for(int y=0;y<d;y++)for(int x=0;x<d;x++){int i=y*d+x;val[i]=a[(Y*d+y)*n+X*d+x];vmin=std::min(vmin,val[i]);vmax=std::max(vmax,val[i]);ord[i]=i;p[i]=i;xl[i]=xh[i]=x;yl[i]=yh[i]=y;act[i]=0;}
  if(vmin==vmax){for(int k=0;k<3;k++)out[k*N*N+offset]=vmin;continue;}
  std::sort(ord.begin(),ord.end(),[&](int i,int j){return val[i]==val[j]?i<j:val[i]<val[j];});
  int reached=0;
  auto root=[&](int x){while(p[x]!=x){p[x]=p[p[x]];x=p[x];}return x;};
  for(int i:ord){act[i]=1;int y=i/d,x=i%d;
   for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
    if(!dx&&!dy)continue;int yy=y+dy,xx=x+dx;
    if(yy<0||xx<0||yy>=d||xx>=d)continue;int j=yy*d+xx;if(!act[j])continue;
    int u=root(i),v=root(j);if(u==v)continue;p[v]=u;
    xl[u]=std::min(xl[u],xl[v]);xh[u]=std::max(xh[u],xh[v]);yl[u]=std::min(yl[u],yl[v]);yh[u]=std::max(yh[u],yh[v]);
   }
   int u=root(i),span=std::max(xh[u]-xl[u]+1,yh[u]-yl[u]+1);
   while(reached<3&&span>=target[reached]){out[reached*N*N+offset]=val[i];reached++;}
   if(reached==3)break;
  }
 }
}
