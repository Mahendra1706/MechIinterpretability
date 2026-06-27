# Finding and breaking induction heads in GPT-2 small

This is the first mechanistic interpretability work I've done — the goal wasn't to build something, it was to open something already built and prove, with causal evidence, what one specific piece of it actually does.

---

## Why I started here specifically

Before touching code, I went back to find out where the field itself started. In 2021, Anthropic's interpretability team found the first concrete, comprehensible algorithm inside a transformer — not a vague statistical pattern, an actual mechanism with a name: the **induction head**. A head that, when it sees a token it has seen before, attends back to whatever followed that token last time, and copies it forward as a prediction.

I didn't pick this because it's easy. I picked it because it's the literal first rung of the ladder the field is built on. If I can't find and causally prove something this concrete, I have no business attempting anything harder. This project is me checking whether I can do the thing the field's first real discovery required .

---

## The claim I actually tested

Not "find attention patterns" — that's not a claim, it's a vague direction with nothing to fail. The actual falsifiable claim:

**"Some head in GPT-2 small, when it sees token X for the second time, attends back to whatever token followed X the first time — effectively copying the answer forward."**

This is testable in three concrete ways: behaviorally (does the model's loss drop when the input has a repeat to exploit), structurally (does any specific head's attention pattern match the copying behavior), and causally (does removing that head break the behavior). I ran all three.

---

## Step 1 — does the model even do this at all

I built a sequence of 25 random tokens, then repeated it once — `[A B C ... ] [A B C ...]`. Random tokens matter here: if the model predicts the second half well, it can't be because it memorized this exact sequence during training. It has to be doing something live, in-context.

```
first half avg loss (no repeat to exploit): 11.4166
second half avg loss (CAN exploit the repeat): 0.9206
```

That's not a small effect. The model went from genuinely lost (loss ~11.4, close to random guessing over a large vocabulary) to highly confident (loss ~0.92) the moment a repeat existed for it to copy from. Something inside this model is clearly exploiting repetition. The question that matters now is: which specific piece, and can I prove it's that piece and not just a coincidence.

---

## Step 2 — finding the candidate

Using `run_with_cache`, I pulled the attention pattern for every single head — all 144 of them across 12 layers — and checked one specific thing: at the last token position, how much attention does each head pay to the position right after the first occurrence of that same token. That's the literal signature of induction behavior, not a proxy for it.

```
layer 5, head 5: score = 0.9528
layer 6, head 9: score = 0.9204
layer 7, head 10: score = 0.8569
layer 7, head 2: score = 0.7409
layer 10, head 1: score = 0.7070
```

A head scoring 0.95 means it's putting 95% of its entire attention budget on exactly the position my hypothesis predicted. With 50 tokens in the sequence, random attention would average around 0.02 per position. This isn't subtle.

But one sequence isn't evidence of a pattern. It's evidence of one result.

---

## Step 3 — does it hold across different inputs

I reran the exact same scoring process across five different random seeds — five completely different repeated sequences — and checked two things: does the same head keep winning, and how correlated are the full 144-score grids across seed pairs.

```
seed 42 vs seed 0: correlation = 0.8416
seed 42 vs seed 7: correlation = 0.8749
seed 0 vs seed 2024: correlation = 0.8755
seed 7 vs seed 2024: correlation = 0.7061
```

Correlations sitting between 0.7 and 0.88 across every pair told me this wasn't luck from one sequence — the same structure was showing up regardless of which random tokens I used. Counting how often each layer appeared in any seed's top-5 made the pattern explicit:

```
layer 7: appeared in top-5, 8 times across 5 seeds
layer 5: appeared in top-5, 7 times across 5 seeds
layer 6: appeared in top-5, 4 times across 5 seeds
```

`layer 5, head 5` specifically showed up in the top-5 for every single seed I tried. That's the strongest, most consistent candidate I had. Time to stop measuring correlation and start measuring causation.

---

## Step 4 — proving it, not just observing it

A head scoring high on attention doesn't prove it matters. It proves it's *paying attention* to the right place — which could be incidental, a side effect of something else the head is doing. The only way to know if a head is actually responsible for the behavior is to remove it and watch what breaks.

I used a forward hook to zero out `layer 5, head 5`'s output entirely during the forward pass, then reran the exact same loss comparison.

```
NORMAL (head intact) second-half loss: 0.9206
ABLATED (head 5 zeroed) second-half loss: 1.3342
```

A real, meaningful jump — roughly 45% worse. Removing this one head out of 144 measurably hurt the model's ability to exploit the repeat. That's not correlation anymore. That's causal evidence: this head is doing real work, not just sitting near the right answer by coincidence.

I pushed further and ablated `layer 5, head 5` and `layer 7, head 10` together, across all five seeds plus a new untested one:

```
seed 42:  before 0.92  after 1.33
seed 0:   before 0.76  after 0.90
seed 7:   before 1.22  after 1.34
seed 123: before 2.03  after 2.15
seed 2024: before 2.17  after 2.36
```

Consistent degradation across five seeds. Then I tested a seed I had never looked at before going in — seed 40 — to see if this held up on something I hadn't already shaped my hypothesis around.

```
seed 40: before 0.74  after 0.71
```

Almost no effect at all. My first reaction was that I'd broken something or gotten lucky earlier. I didn't accept that and just move on — I went back and ran the same per-head scoring specifically on seed 40 to find out why.

```
seed 40:
  layer 6, head 9: score = 0.9560
  layer 7, head 10: score = 0.9229
  layer 5, head 1: score = 0.8791
  layer 5, head 5: score = 0.8365
```

`layer 6, head 9` — a head I hadn't touched in my ablation — was the single highest-scoring head for this exact sequence, even higher than the two I'd removed. I'd ablated two real contributors, but left untouched the one head that was actually carrying most of the weight for this specific input. That's why the loss barely moved — the model simply leaned on a different, intact head to do the same job.

---

## What this actually means

The honest finding isn't "I found the induction head." It's more specific and, I think, more interesting: **induction in GPT-2 small is carried by a small, recurring pool of heads — `5,5`, `6,9`, and `7,10` kept reappearing across every seed I tried — but which member of that pool actually does the work on any given input is input-dependent.** Ablate the wrong subset for a particular sequence, and the model simply routes around you using whichever head in the pool wasn't touched. Ablate the head that's actually dominant for that specific input, and the effect is real and measurable.

This is the property the field calls **redundancy**, and it matches what's actually expected of these circuits — they aren't one fixed gear that always turns the same way, they're a small set of interchangeable parts the model can draw from depending on the input. A clean, total collapse every single time I removed any two of them would have actually been a less believable result for something this small in scale.

---

## What I'd build next if I kept going

The natural extension isn't "more seeds." It's a different question entirely: not "which head does this," but "does the head exist from the start of training, or does it emerge at some specific point." Anthropic's own original induction-heads work found this emergence happens suddenly during training, not gradually — that would mean training a tiny transformer myself and logging induction scores at every checkpoint, instead of inspecting a model that's already finished training. That's a different, bigger project, and one I'd want to scope properly rather than rush.

The harder direction — using this same method to look at whether a model's stated output can diverge from what it internally represents as true, the actual safety-relevant question interpretability work is trying to answer — is real, but it's not a small next step from here. It needs probing or sparse-autoencoder-level techniques, not just attention score lookups. I'd rather name that honestly as the real next mountain than pretend this project already climbed it.
