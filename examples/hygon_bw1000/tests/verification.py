"""CPU-only invariants for widening a repeated-token batch to 32 live positions."""
from types import SimpleNamespace as NS
import os,sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from verify8 import verify
os.environ.update(BW_NGRAM8='32',BW_QVERIFY8='1',INFINILM_GRAPH_BATCH_SIZES='1,4,16,32')
class BasicLLMProcessor: pass
class Fake:
 int32=int64=int
 @staticmethod
 def from_list(v,dtype):return v
class Engine:
 def forward(self,**x):
  slots=x['slot_mapping'];p=x['position_ids']
  assert len(set(slots))==len(slots)==len(p) and len(p) in (4,12,16,32)
  assert x['total_kv_lengths']==[a+1 for a in p]
  assert x['past_kv_lengths']==p
  assert all(t[k//256]*256+k%256==slot for t,k,slot in zip(x['block_tables'],p,slots,strict=True))
  assert x['input_offsets']==list(range(len(slots)+1))
  self.inputs=x
  result=[y if i%5 else y+1 for i,y in enumerate(x['input_ids'][0])]
  return NS(to_numpy=lambda:NS(tolist=lambda:result))
run=NS(kv_connector=None,pipeline_control=False,speculative_runner=None,processor=BasicLLMProcessor(),model_engine=Engine(),config=NS(enable_graph=True,cache_type='paged',block_size=256,max_cache_len=8448))
def req(i,p):
 t=list(range(40*i,40*i+p//256+1))
 return NS(generated_token_ids=[i+2]*20,block_table=t,slot_mapping=[t[-1]*256+p%256],is_aborted=lambda:False,
  sampling_params=NS(temperature=0,top_p=1,top_k=1,max_tokens=96,stop=None),get_total_length=lambda:p+1,
  num_local_cached_tokens=p,chunked_prefill_pending=False,_local_notice6=0.)
def check(rows):
 return verify(run,NS(is_prefill=False,scheduled_requests=rows),None,Fake())
for b in (4,16):
 for p in (24,254,255,256,4095,4096,8192,8446,8447):
  requests=[req(i,p) for i in range(b)]
  x=check(requests)
  if p%256==255 or (b==4 and p%256>=253):assert x is None
  else:
   width=4 if b==4 else 2
   assert len(x)==b and len(run.model_engine.inputs['position_ids'])==b*width
   for i,out in enumerate(x):
    gold=[]
    for j in range(width):
     changed=(i*width+j)%5==0
     gold.append(i+2+int(changed))
     if changed:break
    assert out==gold
 for kind in ['shared','few','aborted','stream','nongreedy','stop','pending','full','bad_slot','stale']:
  r=[req(i,80) for i in range(b)]
  a=r[0]
  if kind=='shared':a.block_table=r[1].block_table;a.slot_mapping=r[1].slot_mapping
  if kind=='few':
   for z in r:z.generated_token_ids=list(range(20))
  if kind=='aborted':a.is_aborted=lambda:True
  if kind=='stream':del a._local_notice6
  if kind=='nongreedy':a.sampling_params.temperature=.7
  if kind=='stop':a.sampling_params.stop=['end']
  if kind=='pending':a.chunked_prefill_pending=True
  if kind=='full':
   for z in r:z.sampling_params.max_tokens=21
  if kind=='bad_slot':a.slot_mapping[0]+=1
  if kind=='stale':a.num_local_cached_tokens-=1
  assert check(r) is None,kind
print('VERIFICATION_ROWS_OK')
for count,expected in [(11,False),(12,True),(16,True)]:
 rows=[req(i,40) for i in range(16)]
 for z in rows[count:]:
  z.generated_token_ids=[0,1,2,3,4,5,6,7,8,9,1,2]
 assert (check(rows) is not None)==expected
print("Q11_ROWS_OK")
os.environ.update(BW_PM='1',INFINILM_GRAPH_BATCH_SIZES='1,2,4,8,12,14,15,16,24,32')
rows=[req(i,40) for i in range(4)]
assert len(check(rows))==4 and len(run.model_engine.inputs['position_ids'])==12
rows=[req(i,40) for i in range(16)]
assert len(check(rows))==16
rows[0].generated_token_ids=[2]*12
assert check(rows) is None
print("PACKED_QWEN_ROWS_OK")
