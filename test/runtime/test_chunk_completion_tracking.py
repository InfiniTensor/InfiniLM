import pytest
from test_chunked_transfer import Notification, ChunkedTransfer

class Tracked(Notification):
    consumer_ready = False
    completion_timestamp_ns = 0

    def reset_completion(self):
        assert not self.pending and not self.closed
        self.consumer_ready = False
        self.completion_timestamp_ns = 0

    def record_completion(self):
        assert self.pending
        self.events.append(('record', self.number))

    def finish_on_cpu(self):
        self.consumer_ready = True
        self.completion_timestamp_ns = self.number + 1

    def complete(self):
        self.finish_on_cpu()
        super().complete()

def make():
    notes=[];events=[]
    def factory():
        note=Tracked(events,len(notes));notes.append(note);return note
    return ChunkedTransfer(17,5,factory,max_group_chunks=2,track_completion=True),notes,events

def test_partial_progress_does_not_authorize_reuse_or_release():
    pipe,notes,events=make()
    pipe.submit(lambda _:None,lambda _:None)
    notes[0].finish_on_cpu()
    assert pipe.group_ready==(True,False,False)
    assert pipe.completion_timestamps_ns==(1,0,0)
    assert pipe.state=='in_flight'
    with pytest.raises(RuntimeError):pipe.submit(lambda _:None,lambda _:None)
    assert pipe._callbacks is not None
    pipe.complete();assert pipe.group_ready==(True,True,True)
    pipe.close()
    with pytest.raises(RuntimeError):pipe.group_ready

def test_new_generation_clears_all_old_completions_before_first_produce():
    pipe,notes,events=make()
    pipe.submit(lambda _:None,lambda _:None);pipe.complete()
    def produce(region):
        if region.first_chunk==0:
            assert pipe.group_ready==(False,False,False)
            assert pipe.completion_timestamps_ns==(0,0,0)
    pipe.submit(produce,lambda _:None);pipe.complete();pipe.close()

def test_failed_completion_registration_drains_and_closes_every_notification():
    pipe,notes,events=make()
    def failure():raise RuntimeError('enqueue failure')
    notes[1].record_completion=failure
    # Methods were bound during construction; replace that entry deliberately
    # to simulate a native enqueue failure after consuming group 1.
    region,submit,_=pipe._entries[1];pipe._entries[1]=(region,submit,failure)
    with pytest.raises(RuntimeError,match='enqueue failure'):
        pipe.submit(lambda _:None,lambda _:None)
    assert pipe.state=='closed' and all(n.closed for n in notes)

def test_tracking_must_be_explicit_for_legacy_factories():
    pipe=ChunkedTransfer(4,2,lambda:Notification([],0))
    with pytest.raises(RuntimeError,match='disabled'):pipe.group_ready
    pipe.submit(lambda _:None,lambda _:None);pipe.complete();pipe.close()
