#!/usr/bin/env python3
"""thinkgate shim: an OpenAI-compatible proxy that applies the "think only at decision turns" policy in front of a
Qwen3.8 (sparsekv) lane. Stdlib only, one process per lane.

  thinkgate_shim.py --listen 127.0.0.1:8180 --upstream http://127.0.0.1:8080 [--mode policy|on|off|pass] [--no-strip]
                    [--think-after-shell] [--agent-notools] [--stream-through] [--model NAME] [--log FILE]
  Recommended (the measured configuration): --mode policy --think-after-shell

Per /v1/chat/completions request that offers tools:
  1. strip: every earlier assistant message loses reasoning_content / reasoning (never resend old reasoning).
  2. classify the turn from the message list:
       plan       no assistant message since the last real user message (first turn of a task)
       after_err  a tool result of the last assistant turn is an error (opencode error JSON, 'Exit code: N' N != 0,
                  pi/tool 'is_error' text markers)
       repeat     the last assistant turn repeated the turn before it exactly (same tool calls + arguments)
       after_shell  (--think-after-shell) the last assistant turn ran a shell tool (shell/bash/execute): test and
                  check output can show a bug without an error code, so the next turn thinks
       routine    otherwise
  3. decision turns (plan, after_err, repeat) run thinking on at the client's effort (xhigh);
     routine turns run thinking off with keep_effort_line=true, so the prompt prefix is byte-identical to a
     thinking-on turn (needs the thinkgate chat template; see README). Only the generation suffix differs, so the
     lane's prefix cache keeps hitting across switches.
  4. final answer: if a routine (thinking-off) turn comes back WITHOUT a tool call (= the model wants to stop or
     answer), the shim discards it and re-runs the same request with thinking on, so the final answer is thought
     through. The re-run hits the prefix cache (same prompt up to the suffix).
A request whose client already set enable_thinking=false (thinking-off adapters) keeps it: strip only (unless
--override-client-off).
Requests without tools (titles, classifiers) pass through untouched, unless --agent-notools: then a no-tools request
that already has assistant history (JSON-action agent harnesses) gets the strip and the same classification.
Streaming: by default the shim calls upstream non-streaming and, if the client asked for a stream, replays the answer
as SSE chunks (reasoning, content, tool calls, finish, usage), with ': keepalive' comments while it waits (needed for
the final-answer re-run). --stream-through instead relays the upstream SSE stream unchanged (keeps first-token
timing; no final-answer re-run).
--model NAME rewrites the request's model to the upstream's served name. THINKGATE_UPSTREAM_KEY (env) replaces the
client's API key upstream."""
import os, argparse, json, re, sys, threading, time, urllib.request, urllib.error, http.server, socketserver, itertools

FWD_HEADERS = ('X-Session-Id', 'X-Request-Id', 'X-Lane')   # passed upstream (dashboards key sessions on them)
SHELL_TOOLS = {'shell', 'bash', 'execute'}
ERR_RE = re.compile(r'(^\s*\{"error":)|(Exit code: (?!0\b)\d+\s*$)|(^Error: )|("is_error":\s*true)', re.S | re.M)
A = None
UPKEY = ('Bearer ' + os.environ['THINKGATE_UPSTREAM_KEY']) if os.environ.get('THINKGATE_UPSTREAM_KEY') else None  # replaces the client's key upstream
LOCK = threading.Lock()
SEQ = itertools.count()


def text_of(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return '\n'.join(p.get('text', '') for p in c if isinstance(p, dict) and p.get('type') == 'text')
    return ''


def call_sig(m):
    out = []
    for tc in m.get('tool_calls') or []:
        f = tc.get('function') or {}
        a = f.get('arguments')
        try:
            a = json.dumps(json.loads(a) if isinstance(a, str) else a, sort_keys=True)
        except Exception:
            a = str(a)
        out.append((f.get('name'), a))
    return out


def classify(msgs):
    last_user = max((i for i, m in enumerate(msgs) if m.get('role') == 'user'
                     and not text_of(m.get('content')).lstrip().startswith('<tool_response>')), default=-1)
    asst = [i for i, m in enumerate(msgs) if m.get('role') == 'assistant' and i > last_user]
    if not asst:
        return 'plan'
    la = asst[-1]
    results = [text_of(m.get('content')) for m in msgs[la + 1:] if m.get('role') == 'tool']
    if any(ERR_RE.search(r[-4000:] if len(r) > 4000 else r) or ERR_RE.search(r[:200]) for r in results):
        return 'after_err'
    if len(asst) >= 2 and call_sig(msgs[asst[-1]]) and call_sig(msgs[asst[-1]]) == call_sig(msgs[asst[-2]]):
        return 'repeat'
    if A is not None and A.think_after_shell and any(n in SHELL_TOOLS for n, _ in call_sig(msgs[la])):
        return 'after_shell'
    return 'routine'


def is_agent(body):
    """A no-tools request that is an agent turn (JSON-action agent harnesses): it already has history."""
    return any(m.get('role') == 'assistant' for m in body.get('messages') or [])


def stream_through(body, auth, wfile_writer, fwd=None):
    """Rewrite the request (strip + policy), then relay the upstream SSE stream unchanged (keeps first-token timing)."""
    t0 = time.time()
    if A.model:
        body = dict(body, model=A.model)
    if A.mode == 'pass' or (not body.get('tools') and not (A.agent_notools and is_agent(body))):
        b = body; cls, think = ('notools' if not body.get('tools') else 'pass'), None
    else:
        b, cls, think = plan_request(body)
        b['stream'] = True; b['stream_options'] = body.get('stream_options') or {'include_usage': True}
    h = {'Content-Type': 'application/json', **(fwd or {})}
    if UPKEY or auth:
        h['Authorization'] = UPKEY or auth
    req = urllib.request.Request(A.upstream.rstrip('/') + '/v1/chat/completions', data=json.dumps(b).encode(), headers=h)
    usage = None; tail = b''
    with urllib.request.urlopen(req, timeout=3600) as r:
        while True:
            chunk = r.read1(65536) if hasattr(r, 'read1') else r.read(65536)
            if not chunk:
                break
            wfile_writer(chunk)
            tail = (tail + chunk)[-8192:]
    for line in tail.split(b'\n'):
        if line.startswith(b'data: {') and b'"usage"' in line:
            try:
                u = json.loads(line[6:]).get('usage')
                usage = u or usage
            except Exception:
                pass
    u = usage or {}
    return {'cls': cls, 'think': think, 'stream': True, 'prompt_tokens': u.get('prompt_tokens'), 'completion_tokens': u.get('completion_tokens'),
            'cached': (u.get('prompt_tokens_details') or {}).get('cached_tokens'), 'secs': round(time.time() - t0, 2),
            'n_msgs': len(body.get('messages') or []), 'chars_in': sum(len(json.dumps(m)) for m in body.get('messages') or []),
            'chars_out': sum(len(json.dumps(m)) for m in b.get('messages') or []), 't': time.time()}


def upstream(body, auth, fwd=None):
    h = {'Content-Type': 'application/json', **(fwd or {})}
    auth = UPKEY or auth
    if auth:
        h['Authorization'] = auth
    req = urllib.request.Request(A.upstream.rstrip('/') + '/v1/chat/completions', data=json.dumps(body).encode(), headers=h)
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def log(rec):
    if not A.log:
        return
    with LOCK, open(A.log, 'a') as f:
        f.write(json.dumps(rec) + '\n')


def plan_request(body):
    """Returns (new_body, cls, think) for a tool request."""
    b = json.loads(json.dumps(body))
    msgs = b.get('messages') or []
    if A.strip:
        for m in msgs:
            if m.get('role') == 'assistant':
                m.pop('reasoning_content', None); m.pop('reasoning', None)
    cls = classify(msgs)
    think = {'on': True, 'off': False, 'policy': cls != 'routine'}[A.mode]
    kw = dict(b.get('chat_template_kwargs') or {})
    if kw.get('enable_thinking') is False and not getattr(A, 'override_client_off', False):
        b['stream'] = False; b.pop('stream_options', None)
        return b, cls, None          # the client asked for thinking off (e.g. a thinking-off LoRA): keep it, strip only
    kw.setdefault('reasoning_effort', b.get('reasoning_effort') or 'xhigh')
    if think:
        kw.pop('enable_thinking', None); kw.pop('keep_effort_line', None)
    else:
        kw['enable_thinking'] = False; kw['keep_effort_line'] = True
    b['chat_template_kwargs'] = kw
    b['stream'] = False; b.pop('stream_options', None)
    return b, cls, think


def handle_chat(body, auth, fwd=None):
    t0 = time.time()
    if A.model:
        body = dict(body, model=A.model)
    if A.mode == 'pass' or (not body.get('tools') and not (A.agent_notools and is_agent(body))):
        b = dict(body); b['stream'] = False; b.pop('stream_options', None)
        return upstream(b, auth, fwd), {'cls': 'notools' if not body.get('tools') else 'pass', 'think': None}
    b, cls, think = plan_request(body)
    r = upstream(b, auth, fwd)
    info = {'cls': cls, 'think': think, 'rerun': False}
    msg = (r.get('choices') or [{}])[0].get('message') or {}
    if A.mode == 'policy' and think is False and not msg.get('tool_calls'):
        # final answer / stop turn: think it through
        u0 = r.get('usage') or {}
        b2 = json.loads(json.dumps(b))
        b2['chat_template_kwargs'].pop('enable_thinking', None); b2['chat_template_kwargs'].pop('keep_effort_line', None)
        r = upstream(b2, auth, fwd)
        info.update(rerun=True, think=True, cls='final', wasted_tokens=u0.get('completion_tokens'))
    u = r.get('usage') or {}
    info.update(prompt_tokens=u.get('prompt_tokens'), completion_tokens=u.get('completion_tokens'),
                cached=(u.get('prompt_tokens_details') or {}).get('cached_tokens'), secs=round(time.time() - t0, 2),
                n_msgs=len(body.get('messages') or []), t=time.time())
    return r, info


def sse_chunks(r):
    ch = (r.get('choices') or [{}])[0]; m = ch.get('message') or {}
    base = {'id': r.get('id', 'tg'), 'object': 'chat.completion.chunk', 'created': r.get('created', int(time.time())), 'model': r.get('model')}
    out = [{**base, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]}]
    rs = m.get('reasoning_content') or m.get('reasoning')
    if rs:
        out.append({**base, 'choices': [{'index': 0, 'delta': {'reasoning_content': rs}, 'finish_reason': None}]})
    if m.get('content'):
        out.append({**base, 'choices': [{'index': 0, 'delta': {'content': m['content']}, 'finish_reason': None}]})
    for i, tc in enumerate(m.get('tool_calls') or []):
        out.append({**base, 'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': i, 'id': tc.get('id'), 'type': 'function',
                    'function': {'name': tc['function']['name'], 'arguments': tc['function'].get('arguments') or ''}}]}, 'finish_reason': None}]})
    out.append({**base, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': ch.get('finish_reason')}]})
    out.append({**base, 'choices': [], 'usage': r.get('usage')})
    return out


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _proxy_raw(self, method, data=None):
        h = {k: v for k, v in self.headers.items() if k.lower() in ('authorization', 'content-type')}
        if UPKEY:
            h = {k: v for k, v in h.items() if k.lower() != 'authorization'}; h['Authorization'] = UPKEY
        req = urllib.request.Request(A.upstream.rstrip('/') + self.path, data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                b = r.read(); code = r.status; ct = r.headers.get('Content-Type', 'application/json')
        except urllib.error.HTTPError as e:
            b = e.read(); code = e.code; ct = 'application/json'
        self.send_response(code); self.send_header('Content-Type', ct); self.send_header('Content-Length', str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self._proxy_raw('GET')

    def do_POST(self):
        data = self.rfile.read(int(self.headers.get('Content-Length') or 0))
        if not self.path.rstrip('/').endswith('/chat/completions'):
            return self._proxy_raw('POST', data)
        body = json.loads(data)
        stream = bool(body.get('stream'))
        auth = self.headers.get('Authorization')
        fwd = {k: self.headers[k] for k in FWD_HEADERS if self.headers.get(k)}
        res = {}
        if stream and A.stream_through:
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.send_header('Cache-Control', 'no-cache')
            self.send_header('Transfer-Encoding', 'chunked'); self.end_headers()

            def w(b):
                self.wfile.write(f'{len(b):x}\r\n'.encode() + b + b'\r\n'); self.wfile.flush()
            try:
                info = stream_through(body, auth, w, fwd)
                log({'seq': next(SEQ), 'mode': A.mode, 'strip': A.strip, **info})
            except urllib.error.HTTPError as e:
                w(b'data: ' + json.dumps({'error': {'message': e.read().decode(errors='replace')[:2000], 'code': e.code}}).encode() + b'\n\n')
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as e:
                log({'seq': next(SEQ), 'error': repr(e)[:300], 't': time.time()})
            try:
                self.wfile.write(b'0\r\n\r\n'); self.wfile.flush()
            except Exception:
                pass
            return

        def work():
            try:
                res['r'], res['info'] = handle_chat(body, auth, fwd)
            except urllib.error.HTTPError as e:
                res['err'] = (e.code, e.read())
            except Exception as e:
                res['err'] = (502, json.dumps({'error': {'message': repr(e)}}).encode())
        th = threading.Thread(target=work, daemon=True); th.start()
        if stream:
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.send_header('Cache-Control', 'no-cache')
            self.send_header('Transfer-Encoding', 'chunked'); self.end_headers()

            def w(s):
                b = s.encode(); self.wfile.write(f'{len(b):x}\r\n'.encode() + b + b'\r\n'); self.wfile.flush()
            while th.is_alive():
                th.join(10)
                if th.is_alive():
                    w(': keepalive\n\n')
            if 'err' in res:
                w('data: ' + json.dumps({'error': {'message': res['err'][1].decode(errors='replace')[:2000], 'code': res['err'][0]}}) + '\n\n')
            else:
                for c in sse_chunks(res['r']):
                    w('data: ' + json.dumps(c) + '\n\n')
            w('data: [DONE]\n\n'); self.wfile.write(b'0\r\n\r\n'); self.wfile.flush()
        else:
            th.join()
            if 'err' in res:
                code, b = res['err']
            else:
                code, b = 200, json.dumps(res['r']).encode()
            self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b)))
            self.end_headers(); self.wfile.write(b)
        if 'info' in res:
            log({'seq': next(SEQ), 'mode': A.mode, 'strip': A.strip, **res['info']})


class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--listen', default='127.0.0.1:8180'); ap.add_argument('--upstream', default='http://127.0.0.1:8080')
    ap.add_argument('--mode', default='policy', choices=['policy', 'on', 'off', 'pass'])
    ap.add_argument('--no-strip', dest='strip', action='store_false')
    ap.add_argument('--override-client-off', action='store_true', help='also turn thinking ON at decision turns when the client sent enable_thinking=false (default: respect it, strip only)')
    ap.add_argument('--think-after-shell', action='store_true', help='also think on the turn after any shell tool result')
    ap.add_argument('--agent-notools', action='store_true', help='treat no-tools requests with history as agent turns (strip + policy)')
    ap.add_argument('--stream-through', action='store_true', help='relay upstream SSE for streaming requests (no final re-run); keeps first-token timing')
    ap.add_argument('--model', help='rewrite the request model name (upstream served name)'); ap.add_argument('--log')
    A = ap.parse_args()
    if A.listen.rsplit(':', 1)[-1] == A.upstream.rstrip('/').rsplit(':', 1)[-1] and A.upstream.startswith(('http://127.', 'http://localhost')):
        sys.exit('listen port equals upstream port')
    host, port = A.listen.rsplit(':', 1)
    print(f'[thinkgate] {A.listen} -> {A.upstream} mode={A.mode} strip={A.strip}', flush=True)
    S((host, int(port)), H).serve_forever()


if __name__ == '__main__':
    main()
