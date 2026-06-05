import torch,aiter,json,glob,re,os
from aiter import QuantType,dtypes
import safetensors.torch as st
BASE='/workspace/sglang-qwen/models/Qwen3.5-397B-A17B-MXFP4'
FUSE='/workspace/sglang-qwen/models/Qwen3.5-397B-A17B-MXFP4-w4a4-sa-shexpfuse'
SHARD=f'{FUSE}/shexpfuse_mxfp4-00001.safetensors'
baseidx=json.load(open(glob.glob(f'{BASE}/*.index.json')[0]))['weight_map']
tq=aiter.get_torch_quant(QuantType.per_1x32)
cur=st.load_file(SHARD)
wkeys=[k for k in cur if k.endswith('.weight')]   # 183 proj weights
print('re-quantizing',len(wkeys),'shared-expert proj weights with aiter convention')
# cache base shard loads
cache={}
def baseget(n):
    sh=baseidx[n]
    if sh not in cache: cache[sh]=st.load_file(f'{BASE}/{sh}')
    return cache[sh][n]
out=dict(cur)
miss=0; done=0
for k in wkeys:
    if k not in baseidx: miss+=1; print('  MISS base:',k); continue
    bf=baseget(k).cuda()
    if bf.dtype==torch.uint8:   # already mxfp4 in base? shouldn't be for shared
        print('  base already uint8:',k); continue
    q,sc=tq(bf.to(torch.bfloat16),quant_dtype=dtypes.fp4x2)
    out[k]=q.view(torch.uint8).cpu()
    out[k+'_scale']=sc.view(torch.uint8).cpu()
    done+=1
    del bf
print(f'done={done} miss={miss}')
st.save_file(out,SHARD)
print('saved',SHARD, f'{os.path.getsize(SHARD)/1e6:.0f}MB')
