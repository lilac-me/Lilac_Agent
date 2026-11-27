// Deterministic plumbing fixture, not a policy-generated training sample.
#include "kernel_operator.h"
class AddFixture {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR out, int64_t n, int64_t span) {
        int64_t offset=static_cast<int64_t>(AscendC::GetBlockIdx())*span;
        length=n-offset < span ? n-offset : span;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x)+offset, length);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y)+offset, length);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out)+offset, length);
        pipe.InitBuffer(qx,2,1024*sizeof(half));
        pipe.InitBuffer(qy,2,1024*sizeof(half));
        pipe.InitBuffer(qout,2,1024*sizeof(half));
    }
    __aicore__ inline void Process() {
        for(int64_t offset=0;offset<length;offset+=1024) {
            uint32_t valid=static_cast<uint32_t>(length-offset<1024?length-offset:1024);
            auto x=qx.AllocTensor<half>();auto y=qy.AllocTensor<half>();
            AscendC::DataCopyExtParams params{1,static_cast<uint32_t>(valid*sizeof(half)),0,0,0};
            AscendC::DataCopyPadExtParams<half> pad{true,0,0,static_cast<half>(0)};
            AscendC::DataCopyPad(x,xGm[offset],params,pad);
            AscendC::DataCopyPad(y,yGm[offset],params,pad);
            qx.EnQue(x);qy.EnQue(y);
            x=qx.DeQue<half>();y=qy.DeQue<half>();
            auto out=qout.AllocTensor<half>();
            AscendC::Add(out,x,y,(valid+15)/16*16);
            qout.EnQue(out);qx.FreeTensor(x);qy.FreeTensor(y);
            out=qout.DeQue<half>();
            AscendC::DataCopyPad(outGm[offset],out,params);
            qout.FreeTensor(out);
        }
    }
private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN,2> qx,qy;
    AscendC::TQue<AscendC::TPosition::VECOUT,2> qout;
    AscendC::GlobalTensor<half> xGm,yGm,outGm;
    int64_t length=0;
};
extern "C" __global__ __aicore__ void AddCustom_kernel(GM_ADDR x,GM_ADDR y,GM_ADDR out,int64_t n,int64_t span) {
    AddFixture op;op.Init(x,y,out,n,span);op.Process();
}
