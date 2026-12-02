#!/usr/bin/env python3
"""Tests for thinkgate_shim.py (stdlib unittest, no GPU): turn classification, strip, template kwargs per policy,
final-answer re-run, no-tools agents, streaming (replayed and relayed). A fake upstream records what it receives.
Run: python3 -m unittest -v test_thinkgate_shim.py"""
import json, os, socket, subprocess, sys, threading, time, unittest, urllib.request, http.server, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import thinkgate_shim as T  # noqa: E402

TOOLS = [{'type': 'function', 'function': {'name': n, 'parameters': {'type': 'object', 'properties': {}}}}
         for n in ('read', 'shell')]


def args(**kw):
    d = dict(mode='policy', strip=True, think_after_shell=False, override_client_off=False, agent_notools=False, stream_through=False,
             model=None, log=None, upstream='http://127.0.0.1:1')
    d.update(kw)
    return types.SimpleNamespace(**d)


def call(name, a, cid='c1'):
    return {'id': cid, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(a)}}


def conv(*turns):
    """turns: list of (assistant tool calls, tool result texts)"""
    m = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'do the task'}]
    for calls, results in turns:
        m.append({'role': 'assistant', 'content': '', 'reasoning_content': 'OLD THOUGHTS', 'tool_calls': calls})
        for c, r in zip(calls, results):
            m.append({'role': 'tool', 'tool_call_id': c['id'], 'content': r})
    return m


class Classify(unittest.TestCase):
    def setUp(self):
        T.A = args()

    def test_plan(self):
        self.assertEqual(T.classify(conv()), 'plan')

    def test_routine(self):
        self.assertEqual(T.classify(conv(([call('read', {'path': 'a'})], ['1: x']))), 'routine')

    def test_after_err_opencode_json(self):
        m = conv(([call('read', {'path': 'a'})], ['{"error":{"type":"tool.execution","message":"File not found"},"content":[]}']))
        self.assertEqual(T.classify(m), 'after_err')

    def test_after_err_exit_code(self):
        m = conv(([call('shell', {'command': 'make'})], ['boom\n\nExit code: 2']))
        self.assertEqual(T.classify(m), 'after_err')

    def test_exit_zero_is_not_error(self):
        m = conv(([call('shell', {'command': 'ls'})], ['ok\n\nExit code: 0']))
        self.assertEqual(T.classify(m), 'routine')

    def test_repeat(self):
        c = [call('read', {'path': 'a'})]
        self.assertEqual(T.classify(conv((c, ['x']), (c, ['x']))), 'repeat')

    def test_after_shell_flag(self):
        m = conv(([call('shell', {'command': 'python3 check.py'})], ['UNEXPECTED result\n\nExit code: 0']))
        self.assertEqual(T.classify(m), 'routine')
        T.A = args(think_after_shell=True)
        self.assertEqual(T.classify(m), 'after_shell')

    def test_new_user_message_restarts_task(self):
        m = conv(([call('read', {'path': 'a'})], ['x'])) + [{'role': 'user', 'content': 'next task'}]
        self.assertEqual(T.classify(m), 'plan')


class PlanRequest(unittest.TestCase):
    def test_routine_turn_off_keep_effort_line_and_strip(self):
        T.A = args()
        body = {'model': 'm', 'tools': TOOLS, 'stream': True, 'reasoning_effort': 'xhigh',
                'messages': conv(([call('read', {'path': 'a'})], ['x']))}
        b, cls, think = T.plan_request(body)
        self.assertEqual((cls, think), ('routine', False))
        self.assertEqual(b['chat_template_kwargs'], {'reasoning_effort': 'xhigh', 'enable_thinking': False, 'keep_effort_line': True})
        self.assertFalse(any('reasoning_content' in m for m in b['messages']))
        self.assertFalse(b['stream'])
        self.assertIn('reasoning_content', body['messages'][2])   # the client's body is not modified

    def test_decision_turn_on(self):
        T.A = args()
        body = {'model': 'm', 'tools': TOOLS, 'messages': conv(), 'chat_template_kwargs': {'reasoning_effort': 'xhigh'}}
        b, cls, think = T.plan_request(body)
        self.assertEqual((cls, think), ('plan', True))
        self.assertNotIn('enable_thinking', b['chat_template_kwargs'])

    def test_client_thinking_off_is_respected(self):
        T.A = args()
        body = {'model': 'm', 'tools': TOOLS, 'messages': conv(), 'chat_template_kwargs': {'enable_thinking': False}}
        b, cls, think = T.plan_request(body)
        self.assertEqual((cls, think), ('plan', None))
        self.assertIs(b['chat_template_kwargs']['enable_thinking'], False)
        T.A = args(override_client_off=True)
        b, cls, think = T.plan_request(body)
        self.assertTrue(think); self.assertNotIn('enable_thinking', b['chat_template_kwargs'])

    def test_no_strip(self):
        T.A = args(strip=False, mode='on')
        b, _, think = T.plan_request({'tools': TOOLS, 'messages': conv(([call('read', {'path': 'a'})], ['x']))})
        self.assertTrue(think)
        self.assertEqual(b['messages'][2]['reasoning_content'], 'OLD THOUGHTS')


# ------------------------------------------------------------------ end to end with a fake upstream
class Up(http.server.BaseHTTPRequestHandler):
    seen = []
    def log_message(self, *a): pass
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        Up.seen.append({'body': b, 'auth': self.headers.get('Authorization'), 'sid': self.headers.get('X-Session-Id')})
        think = (b.get('chat_template_kwargs') or {}).get('enable_thinking', True)
        last = b['messages'][-1]
        text_only = 'please answer' in json.dumps(b['messages'])
        msg = {'role': 'assistant', 'content': 'DONE' if (text_only or not b.get('tools')) else '',
               'reasoning_content': 'R' if think else None}
        if b.get('tools') and not text_only:
            msg['tool_calls'] = [call('read', {'path': 'x'}, 'u1')]
        if b.get('stream'):
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
            for ev in ({'choices': [{'index': 0, 'delta': {'reasoning_content': 'R'}}]},
                       {'choices': [{'index': 0, 'delta': {'content': 'C'}, 'finish_reason': 'stop'}]},
                       {'choices': [], 'usage': {'prompt_tokens': 10, 'completion_tokens': 2}}):
                self.wfile.write(b'data: ' + json.dumps(ev).encode() + b'\n\n')
            self.wfile.write(b'data: [DONE]\n\n'); return
        out = json.dumps({'id': 'x', 'model': b['model'], 'choices': [{'index': 0, 'message': msg,
                          'finish_reason': 'tool_calls' if msg.get('tool_calls') else 'stop'}],
                          'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'prompt_tokens_details': {'cached_tokens': 8}}}).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(out)))
        self.end_headers(); self.wfile.write(out)
    def do_GET(self):
        out = b'{"data":[{"id":"served"}]}'
        self.send_response(200); self.send_header('Content-Length', str(len(out))); self.end_headers(); self.wfile.write(out)


def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Up)
        threading.Thread(target=cls.up.serve_forever, daemon=True).start()
        cls.procs = {}

    @classmethod
    def tearDownClass(cls):
        for p in cls.procs.values():
            p.terminate(); p.wait()
        cls.up.shutdown()

    def shim(self, *flags):
        key = flags
        if key not in self.procs:
            port = free_port()
            env = dict(os.environ, THINKGATE_UPSTREAM_KEY='upkey')
            p = subprocess.Popen([sys.executable, os.path.join(HERE, 'thinkgate_shim.py'), '--listen', f'127.0.0.1:{port}',
                                  '--upstream', f'http://127.0.0.1:{self.up.server_address[1]}', *flags],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            for _ in range(50):
                try:
                    socket.create_connection(('127.0.0.1', port), 0.2).close(); break
                except OSError:
                    time.sleep(0.1)
            self.procs[key] = p; self.procs[key].port = port
        return self.procs[key].port

    def post(self, port, body):
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json', 'Authorization': 'Bearer client', 'X-Session-Id': 'sess-1'})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()

    def test_final_answer_rerun_with_thinking(self):
        Up.seen.clear(); port = self.shim('--mode', 'policy')
        m = conv(([call('read', {'path': 'a'})], ['please answer now']))
        r = json.loads(self.post(port, {'model': 'm', 'tools': TOOLS, 'messages': m}))
        kws = [s['body']['chat_template_kwargs'] for s in Up.seen]
        self.assertEqual(len(kws), 2)                     # off first, then re-run on
        self.assertFalse(kws[0]['enable_thinking']); self.assertNotIn('enable_thinking', kws[1])
        self.assertEqual(r['choices'][0]['message']['content'], 'DONE')
        self.assertEqual(Up.seen[0]['auth'], 'Bearer upkey')
        self.assertEqual([x['sid'] for x in Up.seen], ['sess-1', 'sess-1'])

    def test_client_off_no_rerun(self):
        Up.seen.clear(); port = self.shim('--mode', 'policy')
        m = conv(([call('read', {'path': 'a'})], ['please answer now']))
        r = json.loads(self.post(port, {'model': 'm', 'tools': TOOLS, 'stream': True, 'chat_template_kwargs': {'enable_thinking': False}, 'messages': m}) .decode().split('data: ')[2])
        self.assertEqual(len(Up.seen), 1); self.assertFalse(Up.seen[0]['body']['stream'])
        self.assertIs(Up.seen[0]['body']['chat_template_kwargs']['enable_thinking'], False)

    def test_stream_replayed_as_sse(self):
        Up.seen.clear(); port = self.shim('--mode', 'policy')
        raw = self.post(port, {'model': 'm', 'tools': TOOLS, 'stream': True, 'messages': conv()}).decode()
        self.assertIn('"tool_calls"', raw); self.assertTrue(raw.rstrip().endswith('data: [DONE]'))
        self.assertFalse(Up.seen[0]['body']['stream'])

    def test_no_tools_pass_through_untouched(self):
        Up.seen.clear(); port = self.shim('--mode', 'policy')
        m = [{'role': 'user', 'content': 'title'}, {'role': 'assistant', 'content': 'a', 'reasoning_content': 'keep'},
             {'role': 'user', 'content': 'again'}]
        self.post(port, {'model': 'm', 'messages': m})
        self.assertEqual(Up.seen[0]['body']['messages'][1].get('reasoning_content'), 'keep')

    def test_agent_notools_stream_through_strips_and_relays(self):
        Up.seen.clear(); port = self.shim('--mode', 'policy', '--agent-notools', '--stream-through', '--model', 'served')
        m = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'task'},
             {'role': 'assistant', 'content': '{"action":"inspect"}', 'reasoning': 'OLD'}, {'role': 'user', 'content': 'result'}]
        raw = self.post(port, {'model': 'm', 'stream': True, 'messages': m}).decode()
        b = Up.seen[0]['body']
        self.assertTrue(b['stream']); self.assertEqual(b['model'], 'served'); self.assertEqual(Up.seen[0]['sid'], 'sess-1')
        self.assertNotIn('reasoning', b['messages'][2])
        self.assertIn('"reasoning_content": "R"', raw); self.assertIn('[DONE]', raw)


if __name__ == '__main__':
    unittest.main()
