import random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from verify8 import accept,propose
random.seed(682)
# Simulate causal target logits. A collapsed row must equal the serial greedy prefix.
def greedy(h):
 return (sum(h[-5:])*7+len(h)//7)%5
ok=bad=0
for n in range(1,2049):
 h=[random.randrange(5) for _ in range(n%150+1)]
 for depth in range(4):
  draft=propose(h,depth)
  predictions=[greedy(h+draft[:i]) for i in range(1+len(draft))]
  result=accept(draft,predictions)
  assert 1<=len(result)<=depth+1
  ref=h[:]
  for x in result:
   assert x==greedy(ref)
   ref.append(x)
  ok+=len(result)-1
  bad+=len(result)<=len(draft)
assert accept([2,4,7],[2,3,7,9])==[2,3]
assert accept([2,4,7],[2,4,7,9])==[2,4,7,9]
for x in ([],[-1],[2,3]):
 try:accept([],x)
 except RuntimeError:continue
 raise AssertionError(x)
print('8192 greedy prefix checks PASS',ok,bad)
