// CPU accelerator for the frozen-set audit. Mirrors baselines.py, float32 resources,
// float64 suffix bounds. One independent call per (trace, policy).
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>
#include <cstdint>
using std::vector;
using std::min;
using std::max;
constexpr double INF = std::numeric_limits<double>::infinity();

struct Arrays {
    int n,d,e,k,h;
    const int *dc,*paths;
    const float *delay,*bw,*cap,*proc,*dem;
    const int *req; // source, destination, length, holding, 5 VNFs
    const float *load; // bandwidth, SLA, small-first score
};

struct Simulation {
    const Arrays& s;
    const int size;
    vector<float> live,tmp,release;
    vector<double> suffix,next,matrix;
    vector<char> ok;
    const int *r;
    float demand,limit;
    int policy;

    explicit Simulation(const Arrays& data,int method) :
        s(data),size(s.e+3*s.d),live(size),tmp(size),release(21*size),
        suffix(s.d),next(s.d),matrix(s.d*s.d),ok(s.e+1,1),policy(method) {}

    bool fits(int dc,int f) const {
        for(int c=0;c<3;c++){
            int i=3*dc+c;
            if(s.cap[i]-live[s.e+i]-tmp[s.e+i]+1e-5f < s.dem[f*3+c]) return false;
        }
        return std::isfinite(s.proc[f*s.d+dc]);
    }

    bool usable(int p) const {
        if(!std::isfinite(s.delay[p])) return false;
        const int* edges=s.paths+p*s.h;
        for(int j=0;j<s.h && edges[j]!=s.e;j++) if(!ok[edges[j]]) return false;
        return true;
    }

    double shortest(int a,int b) const {
        int start=(a*s.n+b)*s.k;
        double best=INF;
        for(int p=start;p<start+s.k;p++)
            if(s.delay[p]<best && usable(p)) best=s.delay[p];
        return best;
    }

    void bounds(int stage) {
        for(int i=0;i<s.d;i++) suffix[i]=shortest(s.dc[i],r[1]);
        if(stage+1>=r[2]) return;
        for(int i=0;i<s.d;i++) for(int j=0;j<s.d;j++)
            matrix[i*s.d+j]=shortest(s.dc[i],s.dc[j]);
        for(int j=r[2]-1;j>stage;j--){
            int f=r[4+j];
            for(int u=0;u<s.d;u++)
                suffix[u]=fits(u,f) ? suffix[u]+s.proc[f*s.d+u] : INF;
            for(int i=0;i<s.d;i++){
                double best=INF;
                for(int u=0;u<s.d;u++) best=min(best,matrix[i*s.d+u]+suffix[u]);
                next[i]=best;
            }
            next.swap(suffix);
        }
    }

    struct Choice {int path,dc; float cost,delay;};
    bool place(int stage,int node,float elapsed) {
        bool last=stage==r[2];
        for(int i=0;i<s.e;i++) ok[i]=s.bw[i]-live[i]-tmp[i]+1e-5f>=demand;
        if(!last) bounds(stage);
        int f=last?0:r[4+stage];
        Choice best={-1,-1,float(INF),0};
        vector<Choice> branches;
        for(int d=0;d<(last?1:s.d);d++){
            if(!last && !fits(d,f)) continue;
            float processing=last?0:s.proc[f*s.d+d];
            int dst=last?r[1]:s.dc[d];
            int start=(node*s.n+dst)*s.k;
            float dc_peak=0;
            if(!last) for(int c=0;c<3;c++){
                int i=3*d+c;
                dc_peak=max(dc_peak,(live[s.e+i]+tmp[s.e+i]+s.dem[f*3+c])/s.cap[i]);
            }
            for(int p=start;p<start+s.k;p++){
                float delay=s.delay[p];
                if(elapsed+delay+processing>limit+1e-6f || !usable(p)) continue;
                if(!last && delay+(double(processing)+suffix[d])>double(limit)-elapsed+1e-5) continue;
                float cost=delay+processing;
                if(policy>=0 && (policy%2)){
                    cost=dc_peak;
                    const int *edges=s.paths+p*s.h;
                    for(int j=0;j<s.h && edges[j]!=s.e;j++){
                        int i=edges[j];
                        cost=max(cost,(live[i]+tmp[i]+demand)/s.bw[i]);
                    }
                }
                Choice a={p,d,cost,delay+processing};
                if(policy<0) branches.push_back(a);
                else if(cost<best.cost) best=a;
            }
        }
        if(policy>=0){
            if(best.path<0) return false;
            branches.push_back(best);
        }
        // For empty-network feasibility, try all feasible continuations if necessary.
        vector<float> saved;
        if(policy<0 && branches.size()>1) saved=tmp;
        for(auto a:branches){
            const int *edges=s.paths+a.path*s.h;
            for(int j=0;j<s.h && edges[j]!=s.e;j++) tmp[edges[j]]+=demand;
            if(last) return true;
            for(int c=0;c<3;c++) tmp[s.e+a.dc*3+c]+=s.dem[f*3+c];
            if(place(stage+1,s.dc[a.dc],elapsed+a.delay)) return true;
            if(!saved.empty()) tmp=saved;
        }
        return false;
    }

    void run(const int *counts,int slots,int *out) {
        int offset=0;
        for(int t=0;t<slots;t++){
            int expiry=(t%21)*size;
            for(int i=0;i<size;i++){
                live[i]=max(0.f,live[i]-release[expiry+i]);
                release[expiry+i]=0;
            }
            vector<int> order(counts[t]);
            std::iota(order.begin(),order.end(),offset);
            if(policy>=2) std::stable_sort(order.begin(),order.end(),[&](int x,int y){
                return s.load[3*x+2]<s.load[3*y+2];
            });
            for(int j:order){
                if(policy>=4 && s.load[3*j+2]>.20f) break;
                r=s.req+j*9;
                demand=s.load[j*3];
                limit=s.load[j*3+1];
                std::fill(tmp.begin(),tmp.end(),0.f);
                if(!place(0,r[0],0.f)) continue;
                out[j]=1;
                if(policy<0) continue;
                int bucket=((t+r[3])%21)*size;
                for(int i=0;i<size;i++){
                    live[i]+=tmp[i];
                    release[bucket+i]+=tmp[i];
                }
            }
            offset+=counts[t];
        }
    }
};

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT void simulate(const Arrays* data,int policy,const int* counts,int slots,int* out){
    Simulation(*data,policy).run(counts,slots,out);
}
