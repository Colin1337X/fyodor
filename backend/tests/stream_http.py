"""Diagnostic native SSE request races on a local text model (e.g. TinyLlama)."""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def main(binary, model, engine='nya'):
    assert engine in ('nya', 'llama-fyodor', 'incompatible')
    env = dict(os.environ, NYA_COMPUTE='cpu')
    env.pop('FYODOR_STORE_PATH', None)
    with tempfile.TemporaryDirectory(prefix='fyodor-stream-') as folder:
        proc = subprocess.Popen([str(binary.resolve()), '--port', '0'], cwd=folder,
                                env=env, stdout=subprocess.PIPE, text=True)
        try:
            ready = proc.stdout.readline().split()
            assert len(ready) == 4 and ready[0] == 'FYODOR_READY'
            base = 'http://127.0.0.1:' + ready[2] + '/api/v1/'
            headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + ready[3],
                       'Origin': 'http://tauri.localhost'}

            def post(route, **body):
                req = urllib.request.Request(base + route, json.dumps(body).encode(), headers)
                return urllib.request.urlopen(req, timeout=20)

            def request(route, **body):
                with post(route, **body) as response:
                    return json.load(response)

            with urllib.request.urlopen(urllib.request.Request(base+'capabilities', headers=headers), timeout=10) as reply:
                capabilities = json.load(reply)
            model_id = request('model/load', path=str(model.resolve()))['model']['id']
            generation = dict(model_id=model_id, prompt='The capital of France is', temperature=0, seed=42)
            if engine == 'incompatible':
                assert not capabilities['llama_fyodor']
                try:
                    request('generate', **generation, engine='llama-fyodor', max_tokens=2)
                    raise AssertionError('incompatible companion silently fell back')
                except urllib.error.HTTPError as error:
                    assert error.code == 409
                print('companion unavailable, checking native recovery')
                engine = 'nya'
            if engine == 'llama-fyodor':
                assert capabilities['llama_fyodor'], capabilities['llama_fyodor_error']
            generation['engine'] = engine
            result = request('generate', **generation, max_tokens=6)
            stream = dict(generation, stream=True, generation_id='test-stream')
            with post('generate', **stream, max_tokens=6) as response:
                assert response.getheader('Access-Control-Allow-Origin') == headers['Origin']
                events = [line[6:] for line in response if line.startswith(b'data: ')]
                assert events.pop() == b'[DONE]\n'
                final = json.loads(events.pop())
                text = ''.join(json.loads(line)['choices'][0]['delta']['content'] for line in events)
                assert result['text'] == text
                assert final['usage']['completion_tokens'] == result['generated_tokens']
                assert final['metrics']['engine'] == result['metrics']['engine'] == engine
                setting = 'NYA_PAGE_SIZE' if engine == 'nya' else 'FYODOR_LLAMA_PAGE_SIZE'
                if int(env.get(setting, '0')):
                    assert final['metrics']['paged_attention_calls'] > 0 and final['metrics']['execution'] == 'cpu-paged'
                print('parity', json.dumps(final['metrics']))

            for operation in ('cancel', 'disconnect', 'unload'):
                with post('generate', **stream, max_tokens=256) as response:
                    first = response.readline()
                    assert first.startswith(b'data: ') and 'delta' in json.loads(first[6:])['choices'][0]
                    started = time.monotonic()
                    if operation == 'cancel':
                        assert request('generate/cancel', generation_id='test-stream')['cancelled']
                    elif operation == 'disconnect':
                        response.close()
                    else:
                        assert request('model/unload', model_id=model_id)['unloaded_model_id'] == model_id
                    if operation != 'disconnect':
                        assert b'"code":"cancelled"' in response.read()
                if operation != 'unload':
                    assert request('generate', **generation, max_tokens=1)['generated_tokens'] == 1
                assert not request('generate/cancel', generation_id='test-stream')['cancelled']
                print(operation, 'and recovery elapsed ms', round(1000*(time.monotonic()-started), 1))
            request('shutdown')
            assert proc.wait(timeout=5) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
