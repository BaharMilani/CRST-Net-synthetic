#include <vector>
#include <algorithm>
#include <numeric>
extern "C" int ph(const int* a,int h,int w,int rev,int* out) {
 int n=h*w, cnt=0;
 std::vector<int> p(n+1),b(n+1),order(n);
 std::vector<unsigned char> active(n+1,0);
 std::iota(p.begin(),p.end(),0);std::iota(order.begin(),order.end(),0);
 for(int i=0;i<n;i++) b[i]=rev?-a[i]:a[i];
 b[n]=-1000000;active[n]=rev;
 std::sort(order.begin(),order.end(),[&](int i,int j){return b[i]==b[j]?i<j:b[i]<b[j];});
 auto root=[&](int x){while(p[x]!=x){p[x]=p[p[x]];x=p[x];}return x;};
 auto merge=[&](int i,int j,int t){int x=root(i),y=root(j);if(x==y)return;if(b[x]>b[y]||(b[x]==b[y]&&x>y))std::swap(x,y);
 if(t>b[y]&&y!=n){out[2*cnt]=rev?-t:b[y];out[2*cnt+1]=rev?-b[y]:t;cnt++;}p[y]=x;};
 for(int i:order){int y=i/w,x=i%w,t=rev?-a[i]:a[i];active[i]=1;
 if(rev&&(y==0||x==0||y==h-1||x==w-1))merge(i,n,t);
 for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){if(!dx&&!dy)continue;if(rev&&dx&&dy)continue;int yy=y+dy,xx=x+dx;if(yy>=0&&yy<h&&xx>=0&&xx<w){int j=yy*w+xx;if(active[j])merge(i,j,t);}}}
 return cnt;
}
