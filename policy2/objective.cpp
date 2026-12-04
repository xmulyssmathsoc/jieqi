// SPDX-License-Identifier: GPL-3.0-or-later
#include "context.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
using Features=std::array<uint16_t,12>;
struct Group { size_t offset; uint16_t count,label; };
struct Corpus { std::vector<Features> moves; std::vector<Group> groups; };
}
extern "C" void* open_corpus(const uint8_t* ptr, size_t size) {
    auto* corpus=new Corpus;
    size_t at=0;
    while (at<size) {
        if (at+8>size) {delete corpus;return nullptr;}
        uint16_t header[4];std::memcpy(header,ptr+at,8);at+=8;
        const uint16_t count=header[2], label=header[3];
        if (count<2 || count>160 || label>=count || at+size_t(count)*8>size) {delete corpus;return nullptr;}
        corpus->groups.push_back({corpus->moves.size(),count,label});
        for (int i=0;i<count;++i) {
            jq::policy2::Context c;std::memcpy(&c,ptr+at,8);at+=8;
            const auto ids=jq::policy2::indices(c);
            Features f{};
            for (size_t j=0; j<f.size();++j) {
                if(ids[j]<0 || ids[j]>=jq::policy2::dims) {delete corpus;return nullptr;}
                f[j]=uint16_t(ids[j]);
            }
            corpus->moves.push_back(f);
        }
    }
    return corpus;
}
extern "C" void close_corpus(void* pointer) {delete static_cast<Corpus*>(pointer);}
extern "C" double objective(void* pointer,const double* theta,const double* weights,double* gradient,double* metrics) {
    const auto& c=*static_cast<Corpus*>(pointer);
    double loss=0;
    if (gradient) std::fill(gradient,gradient+jq::policy2::dims,0.);
    for (size_t row=0;row<c.groups.size();++row) {
        const double w=weights[row];
        if (w==0.) continue;
        const Group& group=c.groups[row];
        const Features* moves=c.moves.data()+group.offset;
        double values[160];
        double best=-1.e10;
        for (int i=0;i<group.count;++i) {
            double sum=0.;for(auto idx:moves[i]) sum+=theta[idx];
            best=std::max(sum,best);values[i]=sum;
        }
        const double selected=values[group.label];
        int better=0;double total=0;
        for (int i=0;i<group.count;++i) {
            better+=values[i]>selected;
            values[i]=std::exp(values[i]-best); total+=values[i];
        }
        const double ce=std::log(total)+best-selected;
        loss+=w*ce;
        if (metrics) { metrics[2*row]=ce;metrics[2*row+1]=1./(1+better); }
        if (gradient) {
            const double scale=w/total;
            for (int i=0;i<group.count;++i) {
                const double d=scale*values[i]-(i==group.label?w:0.);
                for (auto idx:moves[i]) gradient[idx]+=d;
            }
        }
    }
    return loss;
}
