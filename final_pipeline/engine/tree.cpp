// Batched PUCT. The network lives in Python; this side only owns chess positions,
// edges and visits. The Python caller alternates select -> network -> backup.
#include "position.hpp"
#include <memory>
#include <vector>
#include <random>
#include <limits>
namespace az {
int ids[6][64][64];
int action(Move m, int turn){
    const int mask=turn?0:56;
    return ids[int(m.promotion)][m.a^mask][m.b^mask];
}
struct Node;
struct Edge {
    Move move;
    float p;
    int visits=0;
    float total=0;
    std::unique_ptr<Node> child;
};

struct Node {
    Position pos;
    std::vector<Edge> edges;
    int visits=0;
    float value=0;
    bool terminal=false, ready=false;
    Node(Position p) : pos(p) {}
    void init(const float* logits, float v, bool uniform) {
        if(ready) return;
        ready=true;
        value=v;
        Move list[MAX_MOVES];
        int n=pos.legal(list);
        if(n==0 || pos.insufficient() || pos.clock>=100){
            terminal=true;
            value=(n==0 && pos.check()) ? -1.f:0.f;
            return;
        }
        edges.reserve(n);
        float max_logit=-std::numeric_limits<float>::infinity();
        for(int i=0;i<n;i++) {
            float score=uniform ? 0.f : logits[action(list[i],pos.turn)];
            max_logit=std::max(max_logit,score);
            edges.push_back({list[i],score});
        }
        float norm=0;
        for(auto& e:edges) norm+=e.p=std::exp(e.p-max_logit);
        for(auto& e:edges) e.p/=norm;
    }
    Edge* choose(float cpuct){
        float scale=cpuct*std::sqrt(float(visits+1));
        float best=-std::numeric_limits<float>::infinity();
        Edge* move=nullptr;
        for(auto& e:edges){
            float q = e.visits ? e.total/e.visits : value-0.15f;
            float score=q+scale*e.p/(1+e.visits);
            if(score>best){ best=score; move=&e; }
        }
        return move;
    }
};
struct Path {
    std::vector<std::pair<Node*,Edge*>> steps;
    Node *leaf;
    int input;
    void backup(){
        float v=leaf->value;
        for(auto i=steps.rbegin();i!=steps.rend();i++){
            v=-v; // switch sides at every edge
            i->second->total += 1+v;  // undo virtual loss and add parent value
        }
    }
};
struct Game {
    std::vector<Position> history; // excludes root
    std::unique_ptr<Node> root;
    int old=0, sum_depth=0, max_depth=0, cap_hits=0, evals=0, terminals=0;
    bool repeated(const Path& p, const Position& now) const {
        if(now.clock<8) return false;
        int n=0, left=now.clock;
        for(auto i=p.steps.rbegin();i!=p.steps.rend() && left>0;i++,left--)
            if(i->first->pos.same(now) && ++n==2) return true;
        for(auto i=history.rbegin();i!=history.rend() && left>0;i++,left--)
            if(i->same(now) && ++n==2) return true;
        return false;
    }
    void select(Path& path,int cap,float cpuct) {
        auto* node=root.get();
        path.steps.clear();
        while(node->ready && !node->terminal && int(path.steps.size())<cap) {
            Edge *e=node->choose(cpuct);
            path.steps.push_back({node,e});
            node->visits++;
            e->visits++;
            e->total-=1; // one virtual loss, released at backup
            if(!e->child){
                auto next=node->pos.play(e->move);
                e->child=std::make_unique<Node>(next);
                if(repeated(path,next)) e->child->ready=e->child->terminal=true;
            }
            node=e->child.get();
        }
        int depth=path.steps.size();
        sum_depth+=depth;
        max_depth=std::max(max_depth,depth);
        cap_hits+=depth==cap;
        terminals+=node->terminal;
        evals+=!node->ready;
        path.leaf=node;
    }
};
struct Batch {
    std::vector<Game> games;
    std::vector<Path> paths;
    std::mt19937_64 rng;
    bool uniform;
    Batch(int n, bool u, uint64_t seed):games(n),rng(seed),uniform(u){}
    int select(float* x, int parallel, int depth, float cpuct, bool initial){
        paths.resize(games.size()*parallel);
        int n=0, j=0;
        for(auto& g:games){
            for(int i=0;i<parallel;i++){
                auto& path=paths[j++];
                if(initial){
                    path.steps.clear();
                    path.leaf=g.root.get();
                } else g.select(path,depth,cpuct);
                path.input=-1;
                if(!path.leaf->ready){
                    path.input=n++;
                    path.leaf->pos.encode(x+path.input*18*64);
                }
            }
        }
        return n;
    }
};
}
using namespace az;
extern "C" {
void setup(const int* table){ std::memcpy(ids,table,sizeof(ids)); }
Batch* make(int n,int uniform,uint64_t seed){ return new Batch(n,uniform,seed); }
void release(Batch* b){ delete b; }
void reset(Batch* b, int idx, const Position* hist, int n){
    auto& g=b->games[idx];
    g.history.assign(hist,hist+n-1);
    g.root=std::make_unique<Node>(hist[n-1]);
    Path empty;
    if(g.repeated(empty,g.root->pos)) g.root->ready=g.root->terminal=true;
}
int gather(Batch* b,float* x,int width,int cap,float cpuct,int init){
    return b->select(x,width,cap,cpuct,init);
}
void apply(Batch* b,const float* logits,const float* values){
    for(auto& path:b->paths){
        const int i=path.input;
        if(i>=0) path.leaf->init(logits+i*ACTIONS,values[i],b->uniform);
        path.backup();
    }
}
void begin_search(Batch* b,float noise){
    std::gamma_distribution<float> gamma(0.30f,1.f);
    for(auto& g:b->games){
        auto& root=*g.root;
        g.old=root.visits;
        g.sum_depth=g.max_depth=g.evals=g.cap_hits=g.terminals=0;
        if(noise>0 && !root.terminal){
            float z[MAX_MOVES], total=0;
            for(size_t i=0;i<root.edges.size();i++) total+=z[i]=gamma(b->rng);
            if(total>0)
                for(size_t i=0;i<root.edges.size();i++){
                    auto& e=root.edges[i];
                    e.p=(1-noise)*e.p+noise*z[i]/total;
                }
        }
    }
}
void result(Batch* b, float* stats, float* edges) {
    for(auto& g:b->games){
        const auto& r=*g.root;
        *stats++=r.edges.size();
        *stats++=r.value;
        *stats++=g.old;
        *stats++=g.sum_depth;
        *stats++=g.max_depth;
        *stats++=g.cap_hits;
        *stats++=g.evals;
        *stats++=g.terminals;
        for(size_t i=0;i<r.edges.size();i++){
            auto& e=r.edges[i];
            float* data=edges+4*i;
            data[0]=action(e.move,r.pos.turn);
            data[1]=e.visits;
            data[2]=e.p;
            data[3]=e.total;
        }
        edges+=4*MAX_MOVES;
    }
}
int advance(Batch* b,int idx,int move_id){
    auto& g=b->games[idx];
    for(auto& edge:g.root->edges) {
        if(action(edge.move,g.root->pos.turn)==move_id){
            g.history.push_back(g.root->pos);
            auto next=std::move(edge.child);
            if(!next) {
                next=std::make_unique<Node>(g.root->pos.play(edge.move));
                Path empty;
                if(g.repeated(empty,next->pos)) next->ready=next->terminal=true;
            }
            g.root=std::move(next);
            return 1;
        }
    }
    return 0;
}
int inspect(const Position* p, int* actions, float* encoded, Position* children){
    Move moves[MAX_MOVES];
    int n=p->legal(moves);
    p->encode(encoded);
    for(int i=0;i<n;i++){
        actions[i]=action(moves[i],p->turn);
        children[i]=p->play(moves[i]);
    }
    return n;
}
}
// Read-only branch dump. The node may be absent when a candidate was never visited.
extern "C" int branch(Batch* b, int slot, const int* path, int depth,
                      float* state, float* data) {
    Node* n=b->games[slot].root.get();
    for(int i=0;i<depth;i++){
        Node* child=nullptr;
        for(auto& e:n->edges) if(action(e.move,n->pos.turn)==path[i]) child=e.child.get();
        if(!child) return -1;
        n=child;
    }
    state[0]=n->value;
    state[1]=n->visits;
    state[2]=n->terminal;
    for(auto& e:n->edges){
        *data++=action(e.move,n->pos.turn);
        *data++=e.visits;
        *data++=e.p;
        *data++=e.total;
    }
    return n->edges.size();
}
