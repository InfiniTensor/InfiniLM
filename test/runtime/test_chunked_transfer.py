import gc
import threading
import weakref

import pytest

try:
    from infinilm._core.chunked_transfer import ChunkedTransfer, plan_chunks
except ModuleNotFoundError as error:
    if error.name != "infinilm":
        raise
    from chunked_transfer import ChunkedTransfer, plan_chunks


class Notification:
    def __init__(self, events, number):
        self.events, self.number = events, number
        self.pending = False
        self.closed = False
        self.fail_close = False

    def submit(self):
        assert not self.pending and not self.closed
        self.pending = True
        self.events.append(("notify", self.number))

    def complete(self):
        assert not self.closed
        self.pending = False
        self.events.append(("complete", self.number))

    def close(self):
        if self.fail_close:
            raise RuntimeError("drain failed")
        if not self.closed:
            self.events.append(("close", self.number))
        self.closed = True
        self.pending = False


def transfer(elements=11, chunks=5, group=2):
    events, notes = [], []
    def factory():
        note = Notification(events, len(notes))
        notes.append(note)
        return note
    pipe = ChunkedTransfer(elements, chunks, factory, max_group_chunks=group)
    return pipe, events, notes


def test_uneven_chunks_preserve_every_element():
    regions = plan_chunks(11, 5, max_group_chunks=2)
    assert [(r.first_chunk, r.stop_chunk, r.begin, r.end) for r in regions] == [
        (0, 2, 0, 4), (2, 4, 4, 8), (4, 5, 8, 11)]


@pytest.mark.parametrize("elements,chunks", [(1,1),(17,3),(4097,31),(524289,127),(257,256)])
@pytest.mark.parametrize("group", [1,2,4,8,1000])
def test_partition_and_cap(elements, chunks, group):
    cap = max(1, (elements+chunks-1)//chunks)*3
    ranges = plan_chunks(elements, chunks, max_group_chunks=group,max_group_elements=cap)
    assert ranges[0].begin == ranges[0].first_chunk == 0
    assert ranges[-1].end == elements and ranges[-1].stop_chunk == chunks
    for a,b in zip(ranges,ranges[1:]):
        assert a.end == b.begin and a.stop_chunk == b.first_chunk
    assert all(0<r.end-r.begin<=cap and 0<r.stop_chunk-r.first_chunk<=group for r in ranges)


@pytest.mark.parametrize("args,kwargs", [((-1,1),{}),((1,0),{}),((0,1),{}),((2,3),{}),
    ((4,2),{'max_group_chunks':0}),((4,2),{'max_group_elements':1}),
    ((4,2),{'max_group_elements':0}),((True,1),{}),((4,2.0),{}),
    ((4,2),{'max_group_chunks':True}),((4,2),{'max_group_elements':2.0})])
def test_invalid_geometry(args,kwargs):
    with pytest.raises((TypeError,ValueError)):plan_chunks(*args,**kwargs)


def test_empty_transfer_never_constructs_or_invokes_work():
    def forbidden(*_):raise AssertionError('unexpected work')
    with ChunkedTransfer(0,0,forbidden) as pipe:
        pipe.submit(forbidden,forbidden);pipe.complete()


def test_order_and_repeated_reuse():
    pipe,events,notes=transfer()
    for _ in range(3):
        events.clear()
        pipe.submit(lambda r:events.append(('produce',r.first_chunk)),lambda r:events.append(('consume',r.first_chunk)))
        assert pipe.state=='in_flight'
        assert events==[('produce',0),('notify',0),('consume',0),('produce',2),('notify',1),('consume',2),('produce',4),('notify',2),('consume',4)]
        with pytest.raises(RuntimeError):pipe.submit(lambda _:None,lambda _:None)
        pipe.complete();assert pipe.state=='ready'
    pipe.close();pipe.close();assert all(n.closed for n in notes)
    with pytest.raises(RuntimeError):pipe.submit(lambda _:None,lambda _:None)


@pytest.mark.parametrize('where',['producer','consumer'])
def test_partial_callback_failure_joins_before_release(where):
    pipe,events,notes=transfer()
    def produce(r):
        events.append(('produce',r.first_chunk))
        if where=='producer' and r.first_chunk==2:raise ValueError('callback failed')
    def consume(r):
        events.append(('consume',r.first_chunk))
        if where=='consumer' and r.first_chunk==2:raise ValueError('callback failed')
    with pytest.raises(ValueError,match='callback failed'):pipe.submit(produce,consume)
    assert pipe.state=='closed' and all(n.closed for n in notes)
    assert events.index(('notify',1))<events.index(('close',0))
    assert ('produce',4) not in events


def test_close_failure_retains_buffers_and_disables_reuse():
    pipe,events,notes=transfer()
    class Buffer:pass
    buffer=Buffer();reference=weakref.ref(buffer)
    produce=lambda _, owner=buffer:None
    pipe.submit(produce,lambda _:None)
    del produce,buffer;gc.collect();assert reference() is not None
    notes[1].fail_close=True
    with pytest.raises(RuntimeError,match='drain failed'):pipe.close()
    assert pipe.state=='failed';gc.collect();assert reference() is not None
    with pytest.raises(RuntimeError):pipe.submit(lambda _:None,lambda _:None)
    notes[1].fail_close=False;pipe.close();gc.collect();assert reference() is None


def test_wrong_thread_cannot_submit_complete_or_close():
    pipe,events,notes=transfer();errors=[]
    def other():
        for action in [lambda:pipe.submit(lambda _:None,lambda _:None),pipe.complete,pipe.close]:
            try:action()
            except RuntimeError:errors.append(True)
    t=threading.Thread(target=other);t.start();t.join()
    assert len(errors)==3 and not events and pipe.state=='ready';pipe.close()


def test_factory_failure_closes_prior_notifications():
    events=[];notes=[]
    def factory():
        if len(notes)==2:raise ValueError('allocation failed')
        note=Notification(events,len(notes));notes.append(note);return note
    with pytest.raises(ValueError):ChunkedTransfer(10,5,factory)
    assert all(n.closed for n in notes)


def test_geometry_cannot_be_reassigned_after_notifications_are_created():
    pipe, _, _ = transfer()
    with pytest.raises(AttributeError):
        pipe.ranges = ()
    with pytest.raises(AttributeError):
        pipe.chunk_count = 0
    pipe.close()


def test_native_submit_is_bound_once_and_owned_until_close():
    events, refs = [], []
    class Bound(Notification):
        def bind_submit(self):
            events.append(("bind", self.number))
            return self.submit
    def factory():
        note = Bound(events, len(refs))
        refs.append(weakref.ref(note))
        return note
    pipe = ChunkedTransfer(11, 5, factory, max_group_chunks=2)
    for _ in range(3):
        pipe.submit(lambda _: None, lambda _: None)
        pipe.complete()
    assert sum(e[0] == "bind" for e in events) == 3
    assert sum(e[0] == "notify" for e in events) == 9
    gc.collect()
    assert all(ref() is not None for ref in refs)
    pipe.close()
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("invalid_result", [False, True])
def test_bind_failure_closes_the_newly_created_notification(invalid_result):
    events, notes = [], []
    class BadBind(Notification):
        def bind_submit(self):
            if invalid_result:
                return None
            raise ValueError("bind failed")
    def factory():
        note = BadBind(events, len(notes))
        notes.append(note)
        return note
    with pytest.raises((ValueError, TypeError)):
        ChunkedTransfer(11, 5, factory)
    assert len(notes) == 1 and notes[0].closed
