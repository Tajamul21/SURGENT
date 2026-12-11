# SURGENT: detailed guide

This is the code for **SURGENT**, a benchmark for tool-using agents on cataract surgery video. It covers:
- running agents in the two modes of the benchmark;
- the 20 surgical tools;
- the answer scorer and the reasoning judge;
- the zero-tool baselines;
- every analysis reported in the paper.

The benchmark annotations will be released in the Johns Hopkins Research Data Repository (coming soon); the videos come from their three public sources (see section 2.2).

```
            ┌────────────────────────────┐       tool calls        ┌──────────────────────────────────┐
 question ─▶│  agent (any VLM, ReAct)    │ ──────────────────────▶ │  surgical tool server (20 tools) │
 + video    │  OpenCompass + lagent      │ ◀────────────────────── │  AgentLego · tool VLM · DINO ·   │
            └────────────┬───────────────┘       tool outputs      │  SAM · RAFT · EasyOCR · search   │
                         │ trajectory + final answer               └──────────────────────────────────┘
                         ▼
        answer scorer (regex · NLI · timeline / comment rules)   →  Ans / Summ, Inst, Tool, Arg, tool F1
        reasoning judge (EG · SWC · IAF · CFR · ABS · SCR)       →  surgical reasoning scores
```

---

## 1. What is in this folder

The code is an overlay on OpenCompass 0.2.5 and AgentLego 0.2.0: its folders mirror theirs, so it copies straight over source checkouts of both.

```
SURGENT_code/
├── opencompass/
│   ├── configs/
│   │   ├── eval_surgent.py              run config: every agent model, both modes, frames, API settings
│   │   └── datasets/surgent_all.py      dataset + evaluator settings (tool categories, relaxed argument match)
│   │       datasets/surgent_clips.py   the same for the capsulorhexis set alone
│   ├── opencompass/datasets/
│   │   ├── surgent_bench.py                    loader, answer scorer (regex / NLI), relaxed argument matcher, metrics
│   │   └── phase_grading.py                grading rules of the timeline and surgeon-comment questions
│   ├── opencompass/models/
│   │   ├── lagent.py                       ReAct agent wrapper: all 20 tools, video input, tool-error handling
│   │   └── openai_api.py                   OpenAI-compatible / Responses-API client: video as N frames, spend limit
│   └── tools/surgent/                   evaluation and analysis scripts (Section 5)
├── agentlego/
│   ├── surgical_tools.py                   the 20 surgical tools
│   ├── benchmark.py                        general tools (OCR, Calculator, DrawBox, search, ...)
│   ├── surgical_toollist.txt               the tool list the server loads
│   └── start_surgical_tools.sh             starts the tool server
├── dataset_construction/
│   ├── gen_timeline_qa.py                  timeline questions from the step annotations (answers computed, never generated)
│   ├── gen_comment_qa.py                   surgeon-comment questions from the annotators' notes
│   └── prepare_media.py                    rebuilds clips, frames and videos from the public source videos
└── human_study/
    ├── JUDGING_GUIDE.md                    the guide given to the clinicians who rated the judge
    ├── make_clinician_sample.py            draws the 60 rated trajectories
    └── clin_agree.py                       agreement between the clinicians and the judges
```

## 2. Setup

### 2.1 Code

```bash
git clone -b 0.2.5 https://github.com/open-compass/opencompass.git
git clone -b v0.2.0 https://github.com/InternLM/agentlego.git
cp -r SURGENT/opencompass/. opencompass/
cp -r SURGENT/agentlego/.   agentlego/
```

The work runs in three Python environments:

| Environment | Used for | Main packages |
|---|---|---|
| eval | OpenCompass runs, scoring, judge, analyses | OpenCompass 0.2.5, `lagent`, `sentence-transformers`, `transformers` (NLI scorer `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`), `opencv-python`, `requests`, `scipy`, `scikit-learn`, `matplotlib` |
| tools | the tool server | `agentlego` 0.2.0, `torch`, `torchvision` (RAFT), `transformers` (`IDEA-Research/grounding-dino-base`, `facebook/sam-vit-huge`), `easyocr`, `opencv-python` |
| serving | agent models and the tool VLM | `vllm` (open agent models), `lmdeploy` (tool VLM Qwen3-VL-32B) |

`ffmpeg` is needed for `setup_data.py` and `prepare_media.py`.

### 2.2 Data

The annotations are in the data deposit (Johns Hopkins Research Data Repository, DOI 10.7281/T1WHVNFK). The deposit holds no video: the videos stay at their public sources. `video_manifest.csv` in the deposit lists every video with its source and SHA-256.

```bash
python dataset_construction/setup_data.py \
       --deposit /path/to/SURGENT_data --sources /path/to/source_videos --out opencompass/data/surgent
```

`--sources` points at local copies of the three public datasets the videos come from: Cataract-1K, Cataract-101 and Cataract-LMM (any folder layout; files are matched by name). The script
- copies the benchmark JSON files to `--out`;
- checks every video against the SHA-256 in `video_manifest.csv` (`--verify size` is faster, `--verify none` skips it);
- calls `prepare_media.py`, which builds the media the JSON refers to.

The media that `prepare_media.py` rebuilds:
- the capsulorhexis clips (cut with the times in `clip_boundaries.json`);
- their 1 fps frames;
- the key frames of the reference trajectories;
- the 48-frame folders of the generated questions.

### 2.3 API access (optional)

The API models (GPT-6 Astra, Claude Opus 5.5, Gemini 3.1 Pro), the reasoning judge and the question rewording go through any OpenAI-compatible `/v1/responses` endpoint. Keys come from the environment and are never written to disk.

| Variable | Meaning | Default |
|---|---|---|
| `SURGENT_API_URL` | `/v1/responses` endpoint for API models, the judge and the baselines | `https://api.openai.com/v1/responses` |
| `SURGENT_ANTHROPIC_BASE` | base URL when the judge is a Claude model | `https://api.anthropic.com` |
| `OPENAI_API_KEY` | key for the endpoint above | – |
| `GPT_ASTRA_KEY` | key for question generation and for the tool VLM in `gpt` mode | – |

## 3. Running the benchmark

**Servers.** Open a separate terminal for each server, in the folder that holds the three clones, and leave it running. The conda environments are set up in the README (Installation).

Terminal 1: the tool VLM.

```bash
conda activate surgent-lmdeploy
lmdeploy serve api_server $MODEL_DIR/qwen3-vl-32b-instruct --server-port 12585 --model-name qwen3-vl-32b-instruct --tp 2
```

Terminal 2: the tool server.

```bash
conda activate surgent-tools
cd agentlego
TOOL_VLM_BASE=http://localhost:12585/v1 ./start_surgical_tools.sh qwen 16200
```

Terminal 3: an agent model.

```bash
conda activate surgent-vllm
vllm serve $MODEL_DIR/qwen3.8-27b --port 12603 --served-model-name qwen3.8-27b --allowed-local-media-path $PWD/opencompass/data/surgent --max-model-len 131072
```

The agent ports and model names are listed in `AGENT_LLMS` in `configs/eval_surgent.py`.

**The evaluation modes** (in a fourth terminal: `conda activate surgent-eval`, then run from `opencompass/`):

```bash
# process-level: the gold history is given, the next step is predicted; no tool server is needed
SURGENT_MODE=step SURGENT_AGENTS=qwen3.8-27b SURGENT_VIDEO=1 SURGENT_FRAMES=0 \
  python run.py configs/eval_surgent.py -w outputs/surgent_runs/qwen3.8-27b/step

# end-to-end: the agent calls any of the 20 tools, executed by the tool server
SURGENT_MODE=end SURGENT_AGENTS=qwen3.8-27b SURGENT_VIDEO=1 SURGENT_FRAMES=0 \
  python run.py configs/eval_surgent.py -w outputs/surgent_runs/qwen3.8-27b/end

# API models run on the fixed 200-question subset
SURGENT_SET=subset200 SURGENT_MODE=end SURGENT_AGENTS=claude-opus-5.5 SURGENT_VIDEO=1 SURGENT_FRAMES=0 \
  python run.py configs/eval_surgent.py -w outputs/surgent_runs/claude-opus-5.5/end

# re-score a finished run without new inference
SURGENT_MODE=end SURGENT_AGENTS=qwen3.8-27b python run.py configs/eval_surgent.py -m eval -r <run folder>
```

| Switch | Values |
|---|---|
| `SURGENT_MODE` | `step` or `end` |
| `SURGENT_SET` | `all` (1,905 questions, default) or `subset200` |
| `SURGENT_AGENTS` | one or more keys of `AGENT_LLMS`, comma-separated |
| `SURGENT_VIDEO=1 SURGENT_FRAMES=0` | send the video. Models with `video_frames=32` in `AGENT_LLMS` get 32 evenly spaced frames (the middle of each of 32 equal parts, max side 768 px) with a line giving their times. The others get the file and the server samples it. |
| `SURGENT_TOOL_SERVER` | tool server URL (default `http://localhost:16200`) |
| `SURGENT_MAX_SEQ` | client-side context limit (default 32768) |
| `SURGENT_SMOKE=1` | first 4 questions only |
| `SURGENT_BUDGET`, `SURGENT_SPEND_LOG` | spend cap (USD) and spend log for API models |

**The agent** is a standard Lagent ReAct agent (its default protocol and prompt; at most 10 turns), with three changes:
1. The agent sees the video.
2. Tool results go as user turns.
3. Only `<think>` blocks are stripped from replies.

Each setting is explained at the top of `configs/eval_surgent.py`.

## 4. Scoring

All scoring is in `opencompass/datasets/surgent_bench.py`.

**Final answers** are scored according to the form of the gold answer:

| Question | Gold answer | Rule |
|---|---|---|
| Objective (yes/no, one term) | `{whitelist, blacklist}` | keyword-whitelist regex |
| Open | list of reference answers | NLI entailment with any reference |
| Timeline | `{kind, answer, tolerance}` | step name, number within tolerance, time window, count or choice (`phase_grading.py`) |
| Surgeon comment | `{comment, canonical, rules}` | the answer must match every regex rule |

**Process-level mode** also reports instruction alignment, tool accuracy and argument accuracy. The argument match is relaxed:
- frames within 1 s;
- windows with IoU ≥ 0.5;
- boxes with IoU ≥ 0.5;
- instrument names as sets;
- free text compared by NLI.

**End-to-end mode** reports tool-selection F1 for five tool categories: temporal, perception, spatial, measurement and knowledge.

## 5. Evaluation and analysis scripts (`opencompass/tools/surgent/`)

| Paper item | Script |
|---|---|
| Main results table (process-level and end-to-end) | `collect_results.py` |
| Surgical reasoning metrics EG, SWC, IAF, CFR, ABS, SCR | `judge_reasoning.py` (prompts in `reasoning_prompts.py`, behaviour checks in `behaviour.py`) |
| Second judge and judge agreement | `judge_reasoning.py --judge-model <model>` |
| Zero-tool baselines (question only, video only) | `run_baseline.py` |
| Per-question scores used by the analyses | `per_question_scores.py` |
| Grounded accuracy, chain breaks, temporal tolerance, long videos, adverse events, by source, efficiency | `analyses_existing.py` |
| Tool reliability: agents' real tool calls vs the step annotations | `tool_reliability.py` |
| Tool reliability: verified windows shifted by ±5 / ±10 s | `tool_shift_test.py --prep`, then `agentlego/run_tool_jobs.py`, then `tool_shift_test.py --score` |
| InstrumentDetection AP50 on Cataract-LMM instrument boxes | `agentlego/eval_instrument_ap50.py [--per-class]` |
| Stop-sequence control (offline: failed calls cut at a self-written `Response:` and re-parsed) | `stop_offline.py` |
| Agent vs. baseline on the same questions | `paired_compare.py` |
| Clinician rating sample (60 trajectories) | `make_clinician_sample.py` (also in `human_study/`) |
| Agreement between the clinicians and the two judges (quadratic-weighted κ) | `human_study/clin_agree.py` |
| Qualitative examples and prompts | `make_supp_examples.py` |
| 200-question subset (stratified, seed 0) | `make_subset.py` |
| Dataset assembly, frozen manifest, QA check | `build_all.py`, `build_dataset.py`, `pack_expansion.py`, `pack_gpt_generated.py`, `verify_expansion.py`, `freeze_manifest.py`, `qa_sanity_check.py`, `add_video_frames.py` |
| Shared helpers and a progress bar | `make_report.py`, `progress.py` |

Examples:

```bash
# reasoning judge on an end-to-end run (direct mode: one score per metric; cached, resumable)
python tools/surgent/judge_reasoning.py --run outputs/surgent_runs/qwen3.8-27b/end/<run> --workers 4

# zero-tool baselines
python tools/surgent/run_baseline.py --mode blind --model qwen3.8-27b --base-url http://localhost:12603/v1 \
       --out outputs/surgent_runs/qwen3.8-27b/baseline_blind.jsonl
python tools/surgent/run_baseline.py --mode video --model qwen3.8-27b --base-url http://localhost:12603/v1 \
       --out outputs/surgent_runs/qwen3.8-27b/baseline_video.jsonl --frames 32
python tools/surgent/run_baseline.py --api responses --mode video --model openai/gpt-6-astra --set subset200 \
       --price-in 10 --price-out 50 --budget 40 --out outputs/surgent_runs/gpt-6-astra/baseline_video.jsonl

# tables
python tools/surgent/collect_results.py
python tools/surgent/per_question_scores.py && python tools/surgent/analyses_existing.py
```

## 6. The surgical tools (`agentlego/surgical_tools.py`)

| Category | Tool | Backend |
|---|---|---|
| Temporal | PhaseRecognition, TemporalGrounding, EventDetection | tool VLM labels sampled frames |
| Temporal | KeyFrame, VideoClip | OpenCV |
| Perception | VideoDescription, ImageDescription, RegionAttributeDescription | tool VLM |
| Perception | OCR, VideoOCR | EasyOCR |
| Spatial | InstrumentDetection | Grounding DINO |
| Spatial | AnatomySegmentation | Grounding DINO + SAM 2 |
| Spatial | DrawBox | PIL |
| Measurement | Measure | SAM masks, millimetres from the limbus (11.7 mm) |
| Measurement | ToolTracking | Grounding DINO per frame |
| Measurement | MotionAnalysis | RAFT optical flow |
| Measurement | CountGivenObject | Grounding DINO |
| Measurement | Calculator | Python expression |
| Knowledge | PubMedSearch | NCBI E-utilities |
| Knowledge | GoogleSearch | Serper API |

Every model is used zero-shot; nothing is trained. The tool VLM is Qwen3-VL-32B by default (`TOOL_VLM=qwen`) and is the same for every agent.

## 7. Building the questions (`dataset_construction/`)

- **Timeline and surgeon-comment questions** are built from the public Cataract-1K step annotations.
  - The gold answer is always computed from the annotations by the script.
  - A language model only words the question.
  - A blind check, which sees only the annotation timeline, must reach the same answer from the worded question. Otherwise the template wording is kept.
- **Reference trajectories** for every question were reviewed by a clinician. Questions rated wrong were removed; see `excluded_questions.json` in the data folder.

## 8. Notes

- **Determinism.** Open models are served with vLLM; the agent's sampling settings are in `configs/eval_surgent.py` and the baselines use temperature 0. API endpoints may not accept a temperature, so API runs can differ slightly from run to run.
- **Cost guard.** API runs have a spend log and a budget cap (`spend_limit` in the config, `--budget` in the scripts).
- **Code licenses.** Apache 2.0; files derived from OpenCompass and AgentLego keep their Apache 2.0 terms.
