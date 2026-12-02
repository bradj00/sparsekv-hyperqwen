# thinkgate: think at decision turns, never resend old reasoning

A small OpenAI-compatible proxy (`thinkgate_shim.py`, Python stdlib only) that sits in front of a Qwen3.8 sparsekv lane and does two things for agent harnesses (opencode, pi, JSON-action agents):

1. **Strip.** It removes `reasoning_content` / `reasoning` from every earlier assistant message, so old reasoning never goes back into the prompt. Clients such as opencode 2.x resend it today, and the Qwen3.8 chat template keeps it when `preserve_thinking` is unset.
2. **Think only where it pays.** It runs thinking at the client's effort (xhigh) on decision turns and turns it off on routine turns:
   - Decision turns are:
     - the first turn of a task;
     - the turn after a tool error;
     - an exact repeat of the previous call;
     - with `--think-after-shell`, the turn after any shell or test run.
   - A thinking-off turn that comes back without a tool call (the model wants to answer or stop) is re-run with thinking on. The final answer is therefore always thought through.

Requests without tools (titles, classifiers) pass through untouched. A client that explicitly sends `enable_thinking=false` (for example a thinking-off LoRA) keeps thinking off: the shim only strips, unless `--override-client-off` is set. With `--agent-notools`, no-tools requests that already carry assistant history (JSON-action agents) also get the strip and the same classification.

## Measured (2x RTX 3090-class cards, Qwen3.8-27B W4A16 + MTP, sparsekv + host tier + NVMe shelf)

**Log study.** From 21.6K real coding-agent turns at xhigh:
- Reasoning was 72 % of all generated tokens.
- Routine turns were 95 % of turns and carried 93 % of that reasoning.
- Old reasoning was 39 % of the generated history the client resent.

**Replay.** 414 frozen real calls, 4 seats, temperature 0.6, seeded. The policy here is without `--think-after-shell`.

| | today (xhigh every turn, reasoning resent) | thinkgate policy |
|---|---|---|
| generated tokens per turn | 670 | 257 (-62 %) |
| seconds per turn | 87.8 | 12.3 |
| next action = recorded (paired) | | -5.1 pt [-11.6, +1.4], not significant |

**End to end.** Six small coding tasks, each checked by hidden unit tests, through opencode 2.3 and the shim. There were 3 reps per config, with all configs running at once on one card.

| config | pass | generated tok/task | wall/task |
|---|---|---|---|
| xhigh every turn | 18/18 (24/24 incl. a 1-rep round) | 15,433 | 211 s |
| policy (errors/repeats/final only) | 16/18 (20/24) | 5,950 | 144 s |
| **policy + `--think-after-shell`** | **18/18** | **6,367 (-59 %, 2.4x work per token)** | **137 s (-35 %)** |

The plain policy's failures share one cause: a thinking-off turn read its own check output, which showed a bug without an error code, and moved on. `--think-after-shell` fixes this and keeps thinking on about half the turns. It is the recommended setting.

**Deep agents and RAM.** This test uses strip only; thinking stays on every turn. Two lanes ran 8 slots each with 16 agents that start at 115-208K tokens of real history, for 40 minutes:

| | turns | output tokens | returning wait p50 / p90 | min available host RAM | crashes |
|---|---|---|---|---|---|
| without the shim | 38 | 216K | 347 / 716 s | 12.3 GB | 1 |
| with the shim (strip) | 177 | 1,133K | 11.5 / 52 s | 27.4 GB | 0 |

The strip removed 63-68 % of each request on that session set. Those sessions are reasoning-heavy, so this is the upper end. On opencode-style sessions, a simulation over real histories gives about -26 % of live context.

## Required: the chat template kwarg `keep_effort_line`

With the stock Qwen3.8 template, `enable_thinking=false` also removes the "Reasoning effort is set to ..." line at the top of the system prompt. Every switch between thinking on and off would then change the prompt at its first tokens, which is a full prefix-cache miss and a full re-read of a long context.

`chat_template.qwen38-keep-effort-line.jinja` adds one kwarg:
- When `keep_effort_line=true`, the effort line stays and only the generation suffix changes (`<think>\n` vs `<think>\n\n</think>\n\n`). The prefix cache then keeps hitting across switches; we measured 93 % vs 95 % cached prompt share.
- When the kwarg is unset, the template renders byte-identically to the stock one.

Serve the lane with `--chat-template <this file>`. Without it, use `--mode on` (strip only).

## Usage

    python3 thinkgate_shim.py --listen 0.0.0.0:8180 --upstream http://127.0.0.1:8080 --mode policy --think-after-shell \
        [--log thinkgate.jsonl] [--model SERVED_NAME] [--agent-notools] [--stream-through]

- **Modes:** `policy` (default), `on` (strip only), `off`, `pass`. `--no-strip` keeps old reasoning.
- **Streaming:** by default the shim calls upstream non-streaming and replays the answer as SSE, sending `: keepalive` comments while it waits. This is needed for the final-answer re-run. `--stream-through` relays the upstream stream unchanged and skips the re-run.
- **Auth:** the client's API key is forwarded. Set `THINKGATE_UPSTREAM_KEY` to replace it upstream.
- **Log:** one JSON line per request, with the class, think on/off, prompt/completion/cached tokens and seconds.

Tests: `python3 -m unittest -v test_thinkgate_shim.py` (fake upstream, no GPU).

## Not recommended: a logit dial on `</think>`

A per-request multiplier on the end-of-thinking logit (x3), applied to both the sampling and the MTP-verify logits, failed on this model:
- Thinking collapsed at the first token.
- 45 of 46 agent turns ran away to the 16K cap.

Qwen3.8's raw `</think>` logit is positive, so multiplying it makes it the argmax. Note also that vLLM's `logit_bias` and custom logits processors are not applied in the speculative-decoding verify step.
