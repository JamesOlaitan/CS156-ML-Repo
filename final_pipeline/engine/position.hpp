// Orthodox move generation. Ranks ascend as in python-chess. Fixed arrays avoid allocations
// during expansion. Reference tests compare full move sets on random and constructed boards.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace az {
using Byte = int8_t;
constexpr int ACTIONS = 1880, MAX_MOVES = 256;
struct Move { Byte a, b, promotion; };
inline int dir(int turn) { return turn ? 1 : -1; }
constexpr int dx[] = {1,-1,0,0,1,-1,1,-1,2,2,-2,-2,1,1,-1,-1};
constexpr int dy[] = {0,0,1,-1,1,1,-1,-1,1,-1,1,-1,2,-2,2,-2};
inline int step(int s, int d){
    int x=(s&7)+dx[d], y=(s>>3)+dy[d];
    return ((unsigned)x<8 && (unsigned)y<8) ? x+8*y : -1;
}
inline int rights(int s) {
    switch(s) {
        case 4:return 3; case 60:return 12;
        case 0:return 2; case 7:return 1;
        case 56:return 8; case 63:return 4;
        default:return 0;
    }
}
struct Position {
    Byte sq[64], turn, castle, ep, king[2];
    uint8_t clock;
    bool attacked(int s, int by) const {
        const int sign=dir(by);
        for(int d=0;d<8;d++) {
            int t = step(s,d);
            if(t<0) continue;
            int q=sq[t]*sign;
            if(q==6 || (q==1 && d>=4 && dy[d]==-sign)) return true;
            while(!q && (t=step(t,d))>=0) q=sq[t]*sign;
            if(q==5 || q==(d<4 ? 4 : 3)) return true;
        }
        for(int d=8;d<16;d++){
            int t=step(s,d);
            if(t>=0 && sq[t]==2*sign) return true;
        }
        return false;
    }
    bool check() const { return attacked(king[turn], 1-turn); }
    Position play(Move m) const {
        Position c=*this;
        const int a=m.a,b=m.b,p=std::abs(sq[a]),sign=dir(turn);
        c.clock = (sq[b] || p==1) ? 0 : clock+1;
        c.castle &= ~(rights(a)|rights(b));
        c.sq[b] = m.promotion ? sign*m.promotion : sq[a];
        c.sq[a] = 0;
        c.ep=-1;
        if(p==1) {
            if(b==ep) c.sq[b-sign*8]=0;
            if(std::abs(b-a)==16) c.ep=(a+b)/2;
        }
        if(p==6) {
            c.king[turn]=b;
            if(std::abs(b-a)==2) {
                c.sq[(a+b)/2]=sign*4;
                c.sq[b>a ? a+3 : a-4]=0;
            }
        }
        c.turn=1-turn;
        return c;
    }
    int legal(Move* moves) const {
        const int sign=dir(turn);
        int n=0;
        auto emit=[&](int a,int b,int p=0) {
            Move m{Byte(a),Byte(b),Byte(p)};
            if(!play(m).attacked(p==6 ? b : (sq[a]==6*sign ? b : king[turn]),1-turn))
                moves[n++]=m;
        };
        auto pawn=[&](int a,int b) {
            if(b<8 || b>=56) {
                for(int p=5;p>=2;p--) emit(a,b,p);
            } else emit(a,b);
        };
        for(int a=0;a<64;a++){
            const int p=sq[a]*sign;
            if(p<=0) continue;
            if(p==1){
                int b=a+8*sign;
                if((unsigned)b>=64) continue;
                if(!sq[b]){
                    pawn(a,b);
                    if((a>>3)==(turn?1:6) && !sq[b+8*sign]) emit(a,b+8*sign);
                }
                if((a&7)>0 && (sq[b-1]*sign<0 || b-1==ep)) pawn(a,b-1);
                if((a&7)<7 && (sq[b+1]*sign<0 || b+1==ep)) pawn(a,b+1);
            } else {
                int lo=p==2 ? 8 : p==3 ? 4 : 0;
                int hi=p==2 ? 16 : p==4 ? 4 : 8;
                for(int d=lo;d<hi;d++) {
                    for(int b=step(a,d);b>=0;b=step(b,d)){
                        if(sq[b]*sign>0) break;
                        emit(a,b);
                        if(sq[b] || p==2 || p==6) break;
                    }
                }
                if(p==6 && castle && a==(turn ? 4:60) && !check()){
                    for(int s : {-1,1}) {
                        int bit=(s==1 ? 1:2) << (turn ? 0:2);
                        if((castle&bit) && !sq[a+s] && !sq[a+2*s] &&
                           (s==1 || !sq[a-3]) && !attacked(a+s,1-turn)) emit(a,a+2*s);
                    }
                }
            }
        }
        return n;
    }
    bool insufficient() const {
        int minors=0, bishops=0, colors=0;
        for(int s=0;s<64;s++){
            switch(std::abs(sq[s])){
                case 1:case 4:case 5:return false;
                case 2: minors++; break;
                case 3: minors++; bishops++; colors|=1<<((s^(s>>3))&1); break;
            }
        }
        return minors<2 || (minors==bishops && colors!=3);
    }
    bool same(const Position &other) const {
        if(turn!=other.turn || castle!=other.castle || std::memcmp(sq, other.sq,64)) return false;
        if(ep==other.ep) return true;
        const Position &p=ep>=0 ? *this : other;
        Move moves[MAX_MOVES];
        int n=p.legal(moves);
        for(int i=0;i<n;i++)
            if(moves[i].b==p.ep && std::abs(p.sq[moves[i].a])==1) return false;
        return true;
    }
    void encode(float* x) const {
        std::fill_n(x,18*64,0.f);
        int mask=turn?0:56;
        for(int i=0;i<64;i++){
            int p=sq[i]*dir(turn);
            if(p) x[(p>0 ? p-1 : 5-p)*64+(i^mask)]=1;
        }
        std::fill_n(x+12*64,64,1.f);
        for(int i=0;i<4;i++)
            if(castle & (1<<(i^(turn?0:2)))) std::fill_n(x+(13+i)*64,64,1.f);
        if(ep>=0) x[17*64+(ep^mask)]=1;
    }
};
static_assert(sizeof(Position)==70);
}
