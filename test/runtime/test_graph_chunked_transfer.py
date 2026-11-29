import importlib.util
import sys
import types
import os
from pathlib import Path
import threading
import weakref
import gc
import pytest

root=Path(__file__).resolve().parents[2] / 'python/infinilm/_core'
package=types.ModuleType('chunk_test_pkg');package.__path__=[str(root)]
sys.modules['chunk_test_pkg']=package
from chunk_test_pkg.graph_chunked_transfer import GraphChunkedTransfer


class Backend:
    def __init__(self):
        self.log=[];self.count=0;self.values=[];self.fail=None
    def call(self, event):
        self.log.append(event)
        if self.fail==event:raise RuntimeError(event)
    def begin(self,n):self.call('begin');self.count=n;self.values=[False]*n
    def handoff(self,i):self.call('handoff')
    def record_completion(self,i):self.call('record')
    def end(self):self.call('end')
    def abort(self):self.call('abort')
    def reset_completion(self):self.call('reset');self.values=[False]*self.count
    def launch(self):self.call('launch')
    def complete(self):self.call('complete');self.values=[True]*self.count
    def ready(self,i):return self.values[i]
    def timestamp(self,i):return 123 if self.values[i] else 0
    def close(self):self.call('close')


@pytest.mark.parametrize('elements,chunks,group',[(0,0,1),(1,1,1),(35,7,3),(1025,32,8),(4096,32,32)])
def test_replay_chunks(elements,chunks,group):
    b=Backend();p=GraphChunkedTransfer(elements,chunks,b,max_group_chunks=group)
    produced=[];consumed=[]
    p.capture(produced.append,consumed.append)
    assert produced==consumed==list(p.ranges)
    assert [i for r in p.ranges for i in range(r.begin,r.end)]==list(range(elements))
    for _ in range(3):
        p.replay();assert p.chunk_ready==(False,)*chunks
        with pytest.raises(RuntimeError):p.replay()
        p.complete();assert p.chunk_ready==(True,)*chunks
        assert p.chunk_completion_timestamps_ns==(123,)*chunks
    assert len(produced)==len(p.ranges)  # Python callbacks captured once.
    p.close();p.close();assert p.state=='closed'


@pytest.mark.parametrize('phase',['begin','handoff','record','end'])
def test_capture_failure_cleanup(phase):
    b=Backend();b.fail=phase;p=GraphChunkedTransfer(8,2,b)
    with pytest.raises(RuntimeError):p.capture(lambda r:None,lambda r:None)
    assert p.state=='closed' and b.log[-2:]==['abort','close']


@pytest.mark.parametrize('callback',['produce','consume'])
def test_partial_callback_failure(callback):
    b=Backend();p=GraphChunkedTransfer(8,2,b)
    def fail(r):raise ValueError('partial enqueue')
    with pytest.raises(ValueError):p.capture(fail if callback=='produce' else lambda r:None,fail if callback=='consume' else lambda r:None)
    assert p.state=='closed' and b.log[-2:]==['abort','close']


@pytest.mark.parametrize('phase',['reset','launch','complete'])
def test_replay_failure_retains_owners(phase):
    b=Backend();p=GraphChunkedTransfer(8,2,b);fn=lambda r:None;p.capture(fn,fn)
    b.fail=phase
    with pytest.raises(RuntimeError):
        p.replay();p.complete()
    assert p.state=='failed' and p._callbacks is not None
    b.fail=None;p.close();assert p._callbacks is None


def test_failed_close_retains_buffers():
    class Buffer:pass
    buffer=Buffer();ref=weakref.ref(buffer)
    fn=lambda r,buffer=buffer:None
    b=Backend();p=GraphChunkedTransfer(4,2,b);p.capture(fn,fn)
    del buffer,fn;gc.collect();assert ref() is not None
    b.fail='close'
    with pytest.raises(RuntimeError):p.close()
    gc.collect();assert ref() is not None
    b.fail=None;p.close();gc.collect();assert ref() is None


def test_owner_thread_and_cancel():
    b=Backend();p=GraphChunkedTransfer(4,2,b);p.capture(lambda r:None,lambda r:None)
    errors=[]
    def other():
        try:p.replay()
        except RuntimeError:errors.append(True)
    t=threading.Thread(target=other);t.start();t.join();assert errors==[True]
    p.replay();p.cancel();assert p.state=='closed'
    with pytest.raises(RuntimeError):p.replay()
    with pytest.raises(RuntimeError):_ = p.chunk_ready


def test_reentrant_close_rejected():
    b=Backend();p=GraphChunkedTransfer(4,2,b)
    with pytest.raises(RuntimeError):p.capture(lambda r:p.close(),lambda r:None)
    assert p.state=='closed'
