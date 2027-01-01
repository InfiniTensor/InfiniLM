import json, os, time, base64, urllib.request
from pathlib import Path
SERVED, MODE = os.environ['SERVED'], os.environ['TALK_MODE']
OUT = Path(os.environ['LOGDIR']) / 'talk.json'
BASE = os.environ['BW_API']
cases = json.loads(os.environ['TALK_CASES'])
gate = [g for g in os.environ.get('GATE', '').split(',') if g]
def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode('utf-8'), headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r: resp = json.loads(r.read().decode('utf-8'))
    return resp, round(time.perf_counter() - t0, 2)
results = []
for c in cases:
    try:
        if MODE == 'chat':
            content = c['content']
            if c.get('image'):
                b64 = base64.b64encode(open(c['image'], 'rb').read()).decode()
                content = [{'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}'}}, {'type': 'text', 'text': c['content']}]
            resp, dt = post('/chat/completions', {'model': SERVED, 'messages': [{'role': 'user', 'content': content}], 'temperature': 0, 'max_tokens': c.get('max_tokens', 64)})
            text = resp['choices'][0]['message'].get('content') or ''
        else:
            resp, dt = post('/completions', {'model': SERVED, 'prompt': c['content'], 'temperature': 0, 'max_tokens': c.get('max_tokens', 160)})
            text = resp['choices'][0].get('text', '')
        ok = (c['expect'] in text) if c.get('expect') else None
        rec = {'name': c['name'], 'ok': ok, 'expect': c.get('expect'), 'seconds': dt, 'completion_tokens': resp.get('usage', {}).get('completion_tokens'), 'text': text}
    except Exception as e:
        rec = {'name': c['name'], 'ok': False, 'error': f'{type(e).__name__}: {e}'}
    results.append(rec); print(json.dumps(rec, ensure_ascii=False)[:400], flush=True)
gate_fail = [r['name'] for r in results if r['name'] in gate and r['ok'] is not True]
status = 'PASS' if not gate_fail else 'FAIL'
OUT.write_text(json.dumps({'model': SERVED, 'status': status, 'gate': gate, 'gate_fail': gate_fail, 'results': results}, ensure_ascii=False, indent=2))
print(f'TALK_STATUS {status} gate_fail={gate_fail}', flush=True)
