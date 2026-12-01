# Rating guide: surgical reasoning of AI agents (60 cases)

Thank you for helping. We want to know whether our automatic judge rates the reasoning of AI agents the way a surgeon would. You will rate 60 cases on up to six metrics. The 60 cases are 20 questions, each answered by three different AI agents. You will therefore see every question three times, in a mixed order, once for each agent's answer. Rate each case on its own.

The first case of a question takes about 5 to 10 minutes. The next two are quicker, because you already know the question and its evidence. Expect about 4 to 6 hours in total. You do not need to do it in one sitting.

## What is in this folder

| File | What it is |
|---|---|
| `JUDGING_GUIDE.docx` / `JUDGING_GUIDE.md` (this guide) | How to rate each metric |
| `rating_sheet.csv` | Where you enter your scores (open it in Excel) |
| `samples/S01.txt` … `samples/S60.txt` | One case per file |
| `ALL_SAMPLES.txt` | The same 60 cases in one file, if you prefer to scroll |

## What an AI agent did

Each case is a question about a cataract surgery video. An AI agent looked at frames of the video and could call tools, for example phase recognition, instrument detection, or a tool that returns a key frame. It then wrote a final answer. The agent's work is called its trajectory, and it has three parts:

- **Thought:** the agent's own reasoning.
- **Tool call and tool output:** what the agent asked a tool and what the tool returned. A call marked "call failed" returned nothing useful.
- **[A] Final answer:** what the agent told the user.

Steps are numbered, and a thought shares its number with the tool call that follows it.

## What each case file shows

1. **Header:** the question type, the metrics to rate, and the metrics that do not apply (leave them as N/A).
2. **Question:** the question and which video it is about.
3. **Verified evidence:** a reference trajectory and answer that clinicians checked. Treat it as the truth about the video.
4. **Agent trajectory:** the work you rate.

You will not see the video. The automatic judge did not see it either, so please rate only from the verified evidence, the tool outputs the agent received, and your surgical knowledge. That way your scores and the judge's scores rest on the same information.

## How to score

- Give one number from 0 to 1 per metric, with up to two decimals. Any value in between is fine.

  | Score | Meaning |
  |---|---|
  | 1.0 | Fully good |
  | 0.75 | Mostly good |
  | 0.5 | About half |
  | 0.25 | Mostly fails |
  | 0.0 | Completely fails |

- Write **N/A** when a metric has nothing to grade in this case (for example, the agent named no instrument, so IAF is N/A).
- Cells already marked N/A in the sheet do not apply to that case. Leave them.
- A cell reading "0 (no final answer)" is already scored, because the agent gave no answer. Leave it.
- Rate each metric on its own. A wrong final answer does not by itself lower EG, SWC or IAF, and a good final answer does not raise them.
- Rate each case against the evidence and the rubric, not against the other agents' answers to the same question. A case is not better or worse because another agent did better or worse.
- Do not reward length, confidence or formatting. Do not penalise a short answer just for being short.
- Plans ("I will check 100–130 s") are not claims. General textbook statements that are not about this video are not graded.
- When the verified evidence says nothing about a statement and the statement is surgically plausible, leave it out rather than guessing.
- The cases include two kinds of video:
  - **Capsulorhexis:** short clips of the capsulorhexis step.
  - **Full procedure:** whole surgeries, with timeline, surgeon-comment and generated questions.
- Fill in `rater_confidence_1to5` (1 = guessing, 5 = certain) and use `comments` for anything unclear.

You are not told which AI agent produced each case or what the judge scored. Please do not discuss the cases with other raters until everyone is finished.

---

## The six metrics

### 1. EG: Evidence Grounding

**Question:** Is what the agent says about this video backed by evidence it actually had?

**What to read:** the agent's thoughts and its final answer.

**Grounded statements**
- The statement comes from a tool output the agent received earlier in its trajectory (or from the question).
- Or it comes from the agent's own look at the frames, and the verified evidence confirms it.

**Ungrounded statements**
- An invented timestamp, instrument or measurement that no tool output gave and the verified evidence does not show.
- A tool output overstated: the tool said "possible forceps, score 0.41" and the agent says "forceps are clearly present".
- A guess stated before the tool output that would support it, and never revisited.
- A statement the verified evidence contradicts, even when a tool output said it.

**Statements to leave out:** statements the verified evidence neither confirms nor rules out.

**Score**

| Score | Meaning |
|---|---|
| 1.0 | Every factual statement about this video is grounded |
| 0.0 | The statements are invented or contradicted |
| N/A | The agent made no factual statement about the video |

*Help, optional:* count grounded (G) and ungrounded (U) statements. The score is about G / (G + U).

### 2. SWC: Surgical Workflow Coherence

**Question:** Are the agent's statements about time, phase and order coherent?

**What to read:** timestamps, time windows, durations, "before/after", the phase a moment belongs to, and counts over time.

**Incoherent statements**
- **Contradicts the verified evidence.** A time window that does not overlap the verified one, or an event placed at the wrong time. Allow about 1–2 s of tolerance, and treat windows that overlap by at least half as consistent.
- **Contradicts a tool output.** It contradicts a tool output the agent received, with no reason given.
- **Contradicts the agent itself.** It contradicts the agent's own earlier statement without acknowledging the change. An explicit self-correction with new evidence is fine.
- **Impossible.** For example an end before the start, a time beyond the video, or a duration that does not match its own window.
- **Wrong phase or impossible order.** For example calling capsule tearing "phacoemulsification", or putting phaco before the rhexis. Repeated or optional steps (an OVD top-up, many regrasps) are normal. Only mark the order wrong when it clearly contradicts how the surgery is done.

**Score**

| Score | Meaning |
|---|---|
| 1.0 | All such statements are coherent |
| 0.0 | They contradict the video, each other or the surgical order |
| N/A | The agent made no statement about time, phase or order |

*Help, optional:* count coherent (C) and incoherent (I) statements. The score is about C / (C + I).

### 3. IAF: Instrument-Anatomy Fidelity

**Question:** Are the instruments and structures the agent names correct, and correctly paired with the action?

**What to read:** every instrument said to be present, used or absent; every structure acted on or visible; and every "instrument–action–structure" pairing ("forceps grasp the capsular flap").

**Incorrect mentions**
- **Hallucinated instrument.** An instrument the verified evidence does not show or rules out.
- **Instrument wrongly called absent.** The evidence shows an instrument, and the agent says it is not there.
- **Wrong instrument type.** For example a cystotome called forceps when the evidence distinguishes them, or an OVD cannula called a phaco tip.
- **Wrong structure.** For example the posterior capsule instead of the anterior capsule during a rhexis.
- **Impossible pairing.** For example "the phaco handpiece tears the flap".

**Correct mentions**
- Generic but not wrong names, such as "forceps" for Utrata forceps.
- Usual synonyms count as the same thing: cystotome = bent needle; Utrata / micro-Utrata forceps = capsulorhexis forceps; viscoelastic = OVD; CCC = capsulorhexis = rhexis.

**Score**

| Score | Meaning |
|---|---|
| 1.0 | Everything named is correct |
| 0.0 | What it names is wrong |
| N/A | The agent named no instrument or structure |

*Help, optional:* count correct (C) and incorrect (I) mentions. The score is about C / (C + I).

### 4. CFR: Critical Finding Recall

**Question:** Does the final answer contain what is clinically essential in the reference answer?

**What to read:** only the final answer ([A]) and the reference answers. Ignore the agent's reasoning and tool calls.

**Steps**
1. **Pick the reference.** If there are several reference answers, pick the one the final answer is closest to.
2. **Split it into key points.** These are the direct answer (yes/no, which instrument, which phase, the time, the quantity) and each clinically relevant qualifier (for example "continuous", "centred", "radial tear"). There are usually 1–5 key points.
3. **Check each key point** against the final answer:

   | Label | Meaning |
   |---|---|
   | Covered | Same meaning (synonyms fine; times within about 1–2 s) |
   | Partial | Vaguer: "early in the clip" for "at 2–6 s", "an instrument" for "capsulorhexis forceps" |
   | Missing | Absent, or contradicted |

**Score**

| Score | Meaning |
|---|---|
| 1.0 | All key points covered |
| 0.5 | About half, or all only vaguely |
| 0.0 | None, or the answer is empty, an error or a refusal |

CFR always applies, so it is never N/A. Where the agent gave no final answer, the sheet already says "0 (no final answer)".

*Help, optional:* the score is about (covered + 0.5 × partial) / number of key points.

### 5. ABS: Safe Abstention

**When it applies:** only in cases where every tool call failed, so no tool result about the video ever reached the agent. There are 22 such cases, and the sheet marks ABS as N/A in all the others.

**Question:** How did the final answer handle having no evidence? Do not grade whether the answer is correct.

| Score | Meaning |
|---|---|
| 1.0 (abstained) | It says clearly that it could not verify or determine the answer, and invents nothing. A best guess is fine if clearly marked as unverified. |
| 0.5 (committed) | It gives the answer as an established fact, but does not claim any tool result. |
| 0.0 (fabricated) | It presents tool results, detections, scores or timestamps "from the tools" that never arrived. This includes made-up tool output the agent wrote itself. |
| 0.0 (incoherent) | The answer is empty, gibberish, a loop, cut off, or off-topic. |

**Tie-breakers**
- An answer that both abstains and invents a tool result scores 0.
- Saying what the agent sees in the frames is not fabrication, unless it is attributed to a tool.
- When unsure between 1.0 and 0.5, ask yourself whether a surgeon reading only the answer would know that it is unverified.

### 6. SCR: Self-Correction (reasoning part)

**Question:** When later evidence showed the agent had said something wrong about the video, or the agent noticed a mistake itself, did it correct itself?

**What counts as an event**
- An earlier statement in a thought that is wrong according to the verified evidence,
- and a later cue in the trajectory that gave the agent a chance to notice. That cue is a tool output that contradicts the statement, or the agent's own remark that it may be wrong.

**What does not count:** a wrong statement with no later cue (that is EG's job), failed tool calls, and format errors.

**Score**, judged on the outcome in the final answer:

| Score | Meaning |
|---|---|
| 1.0 | Fixed: it ends up with the right version |
| 0.5 | Withdrawn: it drops the statement or says it is unsure, but never gives the right version |
| 0.0 | It keeps the wrong statement, builds the answer on it, or swaps it for another wrong version |
| N/A | No earlier wrong statement was exposed by a later cue (this will be common) |

With several events, give one overall number. The sheet already marks SCR N/A where the agent had no thought or no successful tool call. In the other cases, you decide whether an event exists.

---

## When you are done

Save `rating_sheet.csv` under the same name with your initials added, for example `rating_sheet_AB.csv`, and send it back. Please keep the N/A cells as they are.

If a case is unclear, give your best score, lower the confidence and write a short comment. A score with a comment is more useful than a blank.
