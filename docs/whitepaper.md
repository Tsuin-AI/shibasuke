# Teaching a 3B twin to speak in your voice and admit what it doesn't know

**A continual-learning recipe for a personal AI twin that runs on your own machine, and the measurements that shaped it.**

Tsuin AI · Technical report · December 2026
Companion to [Shibasuke 1.0](https://github.com/Tsuin-AI/shibasuke).

> A web version of this report is also available. This markdown copy is the
> canonical text; the figures below are rendered as inline SVG in the web
> version and described here so the document stands on its own.

---

### Headline results

| Result | What it means |
| --- | --- |
| **+35%** | voice recovered during RL, by changing the KL reference alone |
| **29/30** | impossible-task deferrals, up from near zero |
| **27 MB** | shipped adapter over a frozen 3B base, trainable on a $0.35/hr T4 |

---

## Abstract

A personal AI twin is only useful if it keeps a person's knowledge after they
leave, answers in something like their voice, and is honest about the limits of
what it has learned. We describe *ltc*, the continual-learning recipe behind
Shibasuke, Tsuin's open-source twin: supervised fine-tuning, preference
optimization, a frozen style snapshot, and a laddered tool-call reinforcement
stage, all as small LoRA adapters over a frozen SmolLM3-3B. Along the way we
report four findings that are easy to get wrong. Voice has a measurable location
in the network and is eroded by the reinforcement stage unless its reference
distribution is chosen deliberately. Honest deferral is a trained behavior, not a
prompt, and it is destroyed by the obvious way of seeding knowledge. Factual
recall is fragile under reinforcement in a way that depends on both corpus count
and the KL coefficient. And the whole recipe fits comfortably on a 15 GB GPU,
where the binding constraint turns out to be wall-clock, not memory.

---

## 1. Knowledge leaves when people leave

When a developer leaves a team, the code stays but the reasoning behind it walks
out the door. Why a service retries three times and not five, which edge case a
strange-looking branch defends against, what a terse commit message actually
meant: none of that survives in the repository. A personal AI twin is our attempt
to capture that reasoning while the person is still around, and to let the rest of
the team query it afterward.

The twin observes a developer's work, elicits the reasoning behind their
decisions, and is fine-tuned on the developer's own corrections through a loop we
call **RLPF — Reinforcement Learning with Personal Feedback**. A commit triggers
the twin to hypothesize intent; the developer supplies feedback; the twin trains
on that feedback; the next hypothesis is measurably better. The whole thing runs
on the developer's own hardware, because the reasoning it captures is the most
private thing they produce.

```
  Commit ──triggers──▶ Hypothesis ──corrects──▶ Feedback ──RLPF──▶ Retrain
 (message                (twin                   (developer        (RLPF updates
  + diff)                 infers intent)          corrects)         adapter)
     ▲                                                                  │
     └──────────── each cycle, the next hypothesis is sharper ◀─────────┘
```

*Figure 1 — The core loop. A commit triggers the twin to hypothesize the
developer's intent; the developer corrects it; RLPF fine-tunes the adapter on
that correction; and the next hypothesis is measurably better. The improvement
accrues in the twin, one commit at a time.*

That last constraint sets the engineering. The model has to be small enough to
train and serve on one consumer GPU or an Apple M-series laptop, which is why the
twin is a **SmolLM3-3B base, frozen, with a per-developer LoRA adapter** carrying
everything personal. Each adapter is about 27 MB. Everything below is in service
of making an adapter that small behave like a specific person who knows some
things and, importantly, knows when it doesn't.

## 2. Why the knowledge has to be trained in, not retrieved

The tempting shortcut is retrieval: keep every correction in a store and paste the
relevant ones into the prompt at query time. For a product that accumulates
knowledge over months, that shortcut does not scale, for a concrete and measurable
reason.

The context window is the binding limit. On our tighter deployment class (a
T4-sized GPU) the serving budget is `prompt + 350 ≤ 1024` tokens. A rendered twin
prompt already runs 950–1,050 tokens before a single retrieved correction, and
each correction adds roughly 350–400 more. You fit about one. More importantly,
**retrieval saturates**: past the handful you can afford, adding stored
corrections changes only *which* examples are retrieved, never how many. A
retrieval curve is flat in the size of the corpus. "Just retrieve more" is not a
product.

So the long-term mechanism has to be training the adapter, with retrieval kept
only as a fast path inside the budget. Which training objective? In a controlled
benchmark on a fixed corpus of approved corrections, scored on held-out recall and
on faithfulness of quotation, supervised fine-tuning was the clear winner and
preference optimization could not install what SFT did.

| Method | Held-out S | Quote-clean |
| --- | ---: | ---: |
| **SFT on approved finals** | **0.923** | **0.990** |
| One retrieved correction in-context | 0.721 | 0.863 |
| SFT then DPO | 0.754 | 0.608 |
| DPO alone | 0.614 | 0.665 |
| Stock model | 0.331 | 0.944 |

*Learning corrections on a fixed 253-pair corpus, LoRA layers 12–15, 4 seeds,
paired permutation test (all contrasts p = 0.029). "Held-out S" is recall on
unseen items; "quote-clean" is faithfulness of quotation.*

Two results there are worth keeping. A stored correction in the prompt beats a DPO
adapter, so preference optimization alone is worse than the retrieval baseline it
is meant to replace. And **chaining DPO after SFT loses** ground and produces the
worst quoter of all. DPO flips a preference margin mainly by suppressing the
rejected response; it does not teach new content. SFT does. This sets the backbone
of the recipe: SFT carries the knowledge, and preference optimization is used
narrowly and early, never as a finishing polish.

## 3. The recipe

The full pipeline, *ltc*, produces a single LoRA adapter through four stages. All
stages train rank-32 adapters on layers 12–15 of the frozen base (alpha 64).

```
 corrections ─▶ SFT ─▶ DPO ─▶ STYLE ─▶ GRPO ─▶ adapter
               (15 ep  (sharpen (freeze   (tool-call
                + defer  bound-   a voice   RL,
                pool)    aries)   snapshot) laddered)
                                     │          ▲
                                     └──────────┘
                           style snapshot → GRPO's KL reference
```

*Figure 2 — The four stages run in sequence over the frozen SmolLM3-3B base. The
style stage ships nothing on its own; its frozen voice snapshot becomes the
reference distribution the reinforcement stage is held close to, which is what
keeps voice from eroding (§5).*

- **SFT — Supervised fine-tuning.** 15 epochs at lr `3e-4` on the developer's
  corrections. Mixes in an emission pool and a **defer pool** (~25% of rows) so
  the model learns both to answer and to decline. Target is the developer's
  accepted response.
- **DPO — Preference optimization.** A gentle preference pass over
  chosen-vs-rejected pairs. Narrow by design — it sharpens boundaries SFT already
  drew, and is not run as a finishing stage over a good SFT adapter.
- **STYLE — Style snapshot.** A frozen copy of the model's voice, trained from the
  developer's own prose (derived from the free-text of each feedback row). Not a
  deliverable — it exists to serve as a reference distribution for the next stage.
- **GRPO — Laddered tool-call RL.** Group-relative policy optimization at lr
  `3e-6` on a rule-based tool-call reward, with both a normal arm and an
  **impossible arm** that rewards declining. Its KL reference is the frozen base
  *plus* the style snapshot — the subject of §5.

The product of all four is a **context-adaptive short reasoner**. On a turn where
the right move is a structured action, it emits an empty `<think></think>` block
and goes straight to the tool call: zero deliberation where a call is the answer.
On a conversational turn it produces a full reasoning block that carries the
developer's voice. Same model, two registers, chosen by context rather than by a
flag.

## 4. Finding: voice has a location

Before settling on layers 12–15 we ran a matched-capacity sweep across depth
windows, holding the number of trainable parameters constant and the base frozen
bit-for-bit. The developer's voice concentrated in the **lower-middle layers,
roughly 8–19 and peaking around layer 9**; a single-layer probe at 9 recovered
most of a twelve-layer window's effect, and a control high in the network scored
below the stock model.

In that same sweep, voice and the ability to emit a clean tool call moved in
opposite directions across depth (Pearson r = −0.90). The window with the most
voice called tools worst; the window that called like the base model had the least
voice. We deliberately do not claim this proves the two *share* a computation — a
later lesion study located the tool-call damage higher up, around layers 20–23,
and voice does not survive being sliced out for a clean test. We treat the
mechanism as an open question. The operational takeaway is narrower and held up:
**layers 12–15 are a floor-safe band** that carries enough voice to matter while
leaving tool-calling intact, which is why every stage trains there.

```
 layer 0 ┌──────────────┐
         │              │
         │              │
     8   │██████████████│ ◀─ Voice — layers 8–19 (peaks at layer 9)
    12   │▓▓▓▓▓▓▓▓▓▓▓▓▓▓│ ◀─ Training band — layers 12–15
    15   │██████████████│    (98.8% of the full-depth effect)
    19   │              │
         │              │
layer 35 └──────────────┘
```

*Figure 3 — Capabilities sit at specific depths. Voice concentrates in layers 8–19,
peaking at 9; training the adapter at layers 12–15 recovers 98.8% of the
full-depth effect at matched capacity, while leaving tool-calling — which
anti-correlates with voice across depth, r = −0.90 — intact. Narrowing by module
type instead of by depth did nothing.*

## 5. Finding: the RL stage erases voice unless you choose its reference

Reinforcement learning with a KL penalty pulls the policy toward a reference
distribution. The default reference in a LoRA setup is the **bare base model**,
reached by disabling the adapter. That default quietly destroys voice: any style
the earlier stages installed now reads as drift away from the base and is penalized
out of existence. For a long time we read this erosion as an intrinsic cost of the
tool-call RL stage.

It was the wrong reference. When we anchor the KL penalty to the frozen base *plus
the style snapshot* from stage three, the stage stops fighting the voice it is
supposed to preserve.

> Voice score 0.296 → 0.399, a 35% recovery that ends above where the model started
> before RL. The reference distribution, not the reward, was the lever.

One trap cost us two training runs and is worth flagging for anyone reproducing
this. The style stage is a silent no-op if it is handed no style rows: it returns
early, the reference falls back to the bare base, and the run looks like it ran.
Where there is no separately captured voice corpus, the fix is to **derive the
style rows from the free-text the developer already wrote** in their feedback, and
to assert in the log that the reference actually became base-plus-style before
trusting the result. A run that silently fell back to the bare base is a failed
run, not a data point.

## 6. Finding: honesty is trained, and the obvious way breaks it

The twin's signature promise is that when it has not learned something from you
yet, it says so. That behavior is fragile, and the natural way to seed a twin with
starter knowledge destroys it.

The natural way is to make every knowledge row a preference pair whose *rejected*
response is a deferral ("I don't have enough on this yet") and whose *chosen*
response is the fact. Applied across a whole corpus, that teaches one lesson with
brutal consistency: always answer, never defer. The resulting adapter recited
every seeded fact well and then **confabulated genuine unknowns** — invented a
favourite colour, invented yesterday's commit message — which is precisely the
opposite of the product.

**The fix:** Add **defer-positive rows** — out-of-scope and personal questions
whose *chosen* response is the deferral and whose *rejected* response is a
plausible fabrication. Twenty-eight such rows were enough. The twin then defers on
unknowns it was never trained on — a dog's name, a birth city, a phone number —
while still answering the seeded facts. The boundary generalizes; it is not
memorized.

There is a serving-side half to this. A restraint behavior can only express itself
if the tool it needs is on offer. An adapter trained to decline impossible requests
scored near zero on an evaluation whose tool header omitted the `defer` tool,
because declining *via a structured call* was impossible — the restraint was there,
the harness hid it. Offering `defer` on the turns where declining is correct
recovered it cleanly.

| Serving policy | Impossible declined | Natural calls |
| --- | ---: | ---: |
| No `defer` tool offered | 1 / 30 | 20 / 24 |
| **`defer` offered where correct** | **29 / 30** | **20 / 24** |
| `defer` offered on every turn | high | 17 / 24 ↓ |

*Restraint and calling for the shipped adapter, 30 impossible-task probes and 24
natural tool-call probes. Offering `defer` only where declining is correct
recovers restraint without taxing normal calling; offering it everywhere
cannibalizes calling.*

Both halves matter: the training installs the capability, and the serving policy
decides whether it can appear. Trying to install this same restraint purely
through reward shaping, without the trained defer behavior underneath, failed.

## 7. Finding: facts are fragile under reinforcement

The reinforcement stage optimizes a tool-call reward and anchors its KL penalty to
the voice snapshot. Nothing in it rewards or protects seeded facts. The consequence
is specific: **short, single-token facts survive the RL stage; multi-entity
compositional facts drift.** The preference-stage adapter answered "who founded the
company" with the exact pair of names; after reinforcement the same model produced
plausible-sounding invented names in their place.

Two different failures here have two different fixes, and conflating them wastes
time.

- **A single-token fact regressing** (a licence identifier flipping by one digit)
  is a corpus-count problem: too few rows teach it. The fix is more rows and an
  explicit disambiguation ("X, not the thing it is often confused with"), and it is
  independent of any RL hyperparameter.
- **A multi-entity list dissolving into token salad** (a name fragmenting, a
  fabricated entity appearing) is the KL coefficient set too high, over-anchoring
  the hardest compositional rows. A coefficient of 0.15 caused it; 0.12 kept the
  same facts clean. **0.12 is the floor-safe value** for a multi-entity corpus.

The honest conclusion for a pure knowledge-seed adapter is to prefer the
**preference-stage base**, which already behaves as a short reasoner and keeps
compositional facts verbatim, unless the tool-call envelope is genuinely needed —
and if it is, to keep the RL stage short, pin the coefficient at the floor, and
verify facts with a direct read-back probe rather than trusting the tool-call
evaluation to catch a fabricated name. Beyond that point, chasing the last few
compositional facts is diminishing returns.

## 8. It fits on the small GPU — time is the cost

We expected the tighter T4-class GPU (15,360 MiB) to be the memory wall for
training. It is not. The full recipe ran end to end with no out-of-memory, peaking
at about **5.2 GB — roughly a third of the card**, with 10 GB to spare. The
supervised stage high-watermarked lower still.

What the small card actually costs is wall-clock. The same recipe that takes 8–9
minutes on an L4 takes about **1 hour 24 minutes on a T4**, roughly 10× slower,
dominated by the supervised stage; the reinforcement stage is under 7 minutes of
it. The GPU runs at full utilization throughout. A T4 is a perfectly good training
box for this recipe if an hour and a half of wall-clock is acceptable.

Where memory does bind in the RL stage, it binds on an axis people often guess
wrong. Completion length is nearly free; we pushed generated completions past 8k
tokens at about 4.5 GB. The cost scales with **query length, in the backward
pass** — the activations over the long input, not the generation cache. Disabling
the KV cache does not help, and neither does gradient checkpointing; the
query-length ceiling sits near 2,048 tokens on an L4 and near 1,024 on a T4. Since
production query context is a small fraction of that, it is not a constraint in
practice, but it is the wrong thing to spend a memory optimization on.

## 9. What shipped

The recipe produced the default adapter that ships with Shibasuke 1.0:
[`shibasuke-smollm3-3B-short-reasoner-V1`](https://huggingface.co/debisoft/shibasuke-smollm3-3B-short-reasoner-V1),
a rank-32 LoRA on layers 12–15 of SmolLM3-3B, about 27 MB. It is the starter
adapter a fresh twin loads on first launch: it answers its seeded knowledge, defers
on everything it cannot yet know, and is replaced the moment a developer's first
real training run completes. From there the RLPF loop takes over and the adapter
becomes theirs.

The pipeline, the serving backend, and the desktop app are open source under a
BSD-4-Clause licence. If you want to reproduce any of the above, or train a twin of
your own, everything is in the repository.

## 10. Limitations and open questions

- The claim that voice and tool-calling *share* a computation is not established.
  The depth anti-correlation is real for the training setup we measured; the
  mechanism behind it is not, and a lesion study points elsewhere.
- Supervised fine-tuning at 15 epochs and rank 32 overfits harder on very small
  correction sets. The defaults are tuned for a seeded corpus; small-n retrains
  should turn both down.
- A residual of compositional-fact fragility survives even at the floor
  coefficient, and one false-premise phrasing of the licence question still drifts.
  Past a point this is whack-a-mole, and we stopped.
- The restraint results are measured under a serving policy that offers `defer`
  where declining is correct. The shipped twin is trained to use the defer tool;
  wiring the restraint-scoped serving policy into every deployment is a separate
  engineering step, not a property of the weights.
- All numbers are from our own corpora and harnesses. They are measurements that
  guided decisions, not claims of generality across models or domains.

---

**Shibasuke** is Tsuin's open-source Cognitive AI Twin. Code, weights, and the
default adapter: [github.com/Tsuin-AI/shibasuke](https://github.com/Tsuin-AI/shibasuke).

*This report describes work on a working prototype and the shipped 1.0 release.
Measurements were taken on NVIDIA L4 and T4 GPUs over a SmolLM3-3B base. The
research and engineering were carried out with AI-assisted tooling (Claude), which
is credited as a contributor on the repository.*
