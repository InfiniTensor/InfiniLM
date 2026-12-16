import ctypes as ct

import espeakng_loader as loader
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

lib = loader.load_library()
sr = lib.espeak_Initialize(2, 0, loader.get_data_path().encode(), 0)
assert sr > 0
audio = []


@ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_short), ct.c_int, ct.c_void_p)
def save(ptr, n, events):
    if n:
        audio.append(np.ctypeslib.as_array(ptr, shape=(n,)).copy())
    return 0


lib.espeak_SetSynthCallback(save)
for lang, text in [
    (
        "en-us",
        "Good morning everyone. The project meeting starts at nine. Please review the budget today.",
    ),
    ("en", "I will send the report on Friday. The next meeting is on Monday."),
    ("cmn", "今天的会议讨论项目进度。请大家星期五提交报告。"),
]:
    print(lang, lib.espeak_SetVoiceByName(lang.encode()))
    data = text.encode()
    assert not lib.espeak_Synth(data, len(data) + 1, 0, 1, 0, 1, None, None)
    lib.espeak_Synchronize()
    audio.append(np.zeros(sr, dtype=np.int16))
a = resample_poly(np.concatenate(audio).astype(np.float32) / 32768, 16000, sr)
print(sr, len(a) / 16000)
sf.write("meeting.wav", a, 16000)
sf.write("meeting_long.wav", np.tile(a, 4), 16000)
