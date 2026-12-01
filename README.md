<div align="center">
  <img src="https://user-images.githubusercontent.com/74038190/212284115-f47cd8ff-2ffb-4b04-b5bf-4d1c14c0247f.gif" width="100%" />
</div>

<br>

<div align="center">

<img src="assets/banner.png" width="72%" />

<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/surgent-mark-white.svg">
  <img src="assets/surgent-mark.svg" alt="" height="44" align="top">
</picture>
SURGENT
</h1>

<h3><i>A Benchmark for Tool-Using Agents on Cataract Surgical Videos</i></h3>

<p>
<a href="https://www.tajamulashraf.com/">Tajamul Ashraf</a><sup>1</sup> &nbsp;·&nbsp;
Tomas A. Cort<sup>2</sup> &nbsp;·&nbsp;
<a href="https://orcid.org/0009-0004-7198-8607">Ibrahim Dehshini Ali</a><sup>2</sup> &nbsp;·&nbsp;
<a href="https://profiles.hopkinsmedicine.org/provider/shameema-sikder/2704317">Shameema Sikder</a><sup>2,3</sup> &nbsp;·&nbsp;
<a href="https://malonecenter.jhu.edu/people/swaroop-vedula/">S. Swaroop Vedula</a><sup>3</sup> &nbsp;·&nbsp;
<a href="https://danielkhashabi.com/">Daniel Khashabi</a><sup>1</sup> &nbsp;·&nbsp;
<a href="https://engineering.jhu.edu/vpatel36/">Vishal M. Patel</a><sup>1,4</sup>
</p>
<p><sub>
<sup>1</sup> Department of Computer Science &nbsp;&nbsp; <sup>2</sup> Wilmer Eye Institute &nbsp;&nbsp;
<sup>3</sup> Malone Center for Engineering in Healthcare &nbsp;&nbsp; <sup>4</sup> Department of Electrical and Computer Engineering
</sub></p>
<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/jhu-logo-horizontal-white.svg">
  <img src="assets/jhu-logo-horizontal-blue.svg" alt="Johns Hopkins University" width="240">
</picture>
</p>

</div>

---

<div align="center">

<a href="https://tajamul21.github.io/SURGENT/">
  <img src="https://img.shields.io/badge/Website-SURGENT-0E6B61?style=for-the-badge&logo=googlechrome&logoColor=white" />
</a>
<a href="#-data">
  <img src="https://img.shields.io/badge/Dataset-Coming%20Soon-yellow?style=for-the-badge&logo=huggingface" />
</a>
<a href="#">
  <img src="https://img.shields.io/badge/ArXiv-Coming%20Soon-red?style=for-the-badge&logo=arxiv" />
</a>
<a href="https://github.com/Tajamul21/SURGENT">
  <img src="https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge&logo=github" />
</a>
<a href="LICENSE">
  <img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=for-the-badge" />
</a>

</div>

---

## ✨ Overview

> **Current agents rarely find the key moment in a surgical video.**

**SURGENT** tests whether tool-using agents can do what a surgeon does when reviewing a recorded operation: search a long procedure for a brief moment, inspect and measure it, and judge it against how the operation should unfold.

| | |
|:--|:--|
| 🎬 **1,905 tasks** | on **537** cataract surgery videos (509 full procedures + 28 capsulorhexis clips, 64.8 h) |
| 🛠️ **20 executable tools** | temporal search · perception · spatial localization · measurement · knowledge retrieval |
| ✅ **9,198 verified steps** | every task has a clinician-verified, executable trajectory (7,293 tool calls + 1,905 answers) |
| 📐 **3 evaluation modes** | process-level · end-to-end · surgical reasoning |
| 🤖 **17 agents** | general, medical and proprietary vision-language models |

---

## 📰 News

- 📅 **[12/01/2026]** 🌐 The [project website](https://tajamul21.github.io/SURGENT/) and the evaluation code are live.
- 📅 **Coming soon** 🤗 The SURGENT dataset (annotations + videos) on Hugging Face, and the paper on arXiv.

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Repository Structure](#-repository-structure)
- [Installation](#-installation)
- [Data](#-data)
- [Evaluation](#-evaluation)
- [Tool Suite](#-tool-suite)
- [Metrics](#-metrics)
- [Citation](#-citation)

---

## 🗂️ Repository Structure

```
SURGENT/
├── opencompass/                       agent harness (overlay on OpenCompass)
│   ├── configs/eval_surgent.py             run config: agents, modes, frames, API settings
│   ├── configs/datasets/                   dataset + evaluator settings
│   ├── opencompass/datasets/               loader, answer scorer, argument matching, timeline rules
│   ├── opencompass/models/                 ReAct agent wrapper (Lagent) and API client
│   └── tools/surgent/                      reasoning judge, baselines, every analysis in the paper
├── agentlego/                         the 20 surgical tools and the tool server
├── dataset_construction/              question generation and media rebuilding
├── human_study/                       clinician rating protocol and agreement scripts
├── requirements/                      eval.txt · tools.txt · serving.txt
└── docs/GUIDE.md                      detailed guide: every switch, metric and script
```

---

## ⚙️ Installation

SURGENT is an overlay on **[OpenCompass](https://github.com/open-compass/opencompass) 0.2.5** and **[AgentLego](https://github.com/InternLM/agentlego) 0.2.0**. Copy our folders over a source checkout of both:

```bash
git clone https://github.com/Tajamul21/SURGENT.git
git clone -b 0.2.5 https://github.com/open-compass/opencompass.git
git clone -b v0.2.0 https://github.com/InternLM/agentlego.git
cp -r SURGENT/opencompass/. opencompass/
cp -r SURGENT/agentlego/.   agentlego/
```

Create four conda environments, one per job (run these from the folder that holds the three clones):

🧪 `surgent-eval`: agent runs, scoring and the reasoning judge.

```bash
conda create -y -n surgent-eval python=3.10
conda activate surgent-eval
pip install -e opencompass -r SURGENT/requirements/eval.txt
```

🛠️ `surgent-tools`: the surgical tool server.

```bash
conda create -y -n surgent-tools python=3.11
conda activate surgent-tools
pip install -e agentlego -r SURGENT/requirements/tools.txt
```

👁️ `surgent-lmdeploy`: the tool VLM.

```bash
conda create -y -n surgent-lmdeploy python=3.11
conda activate surgent-lmdeploy
pip install lmdeploy
```

🚀 `surgent-vllm`: the open-weight agent models.

```bash
conda create -y -n surgent-vllm python=3.11
conda activate surgent-vllm
pip install vllm
```

---

## 🤗 Data

The annotations (Parquet + JSON) and the 537 videos will be released on Hugging Face — **coming soon**.
Place them in `opencompass/data/surgent/`.

---

## 🚀 Evaluation

**1. Start the servers.** Open a separate terminal for each server, in the folder that holds the three clones, and leave it running.

Terminal 1: the tool VLM.

```bash
conda activate surgent-lmdeploy
lmdeploy serve api_server $MODELS/qwen3-vl-32b-instruct --server-port 12585 --model-name qwen3-vl-32b-instruct --tp 2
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
vllm serve $MODELS/qwen3.8-27b --port 12603 --served-model-name qwen3.8-27b --allowed-local-media-path $PWD/opencompass/data/surgent --max-model-len 131072
```

**2. Run the three modes** in a fourth terminal:

```bash
conda activate surgent-eval
cd opencompass

# 🧩 process-level: predict each next step from the verified history (no tool server needed)
SURGENT_MODE=step SURGENT_AGENTS=qwen3.8-27b SURGENT_VIDEO=1 SURGENT_FRAMES=0 \
  python run.py configs/eval_surgent.py -w outputs/qwen3.8-27b/process

# 🎯 end-to-end: solve each task with live tool outputs
SURGENT_MODE=end SURGENT_AGENTS=qwen3.8-27b SURGENT_VIDEO=1 SURGENT_FRAMES=0 \
  python run.py configs/eval_surgent.py -w outputs/qwen3.8-27b/end

# 🧠 surgical reasoning: judge the end-to-end trajectories
python tools/surgent/judge_reasoning.py --run outputs/qwen3.8-27b/end/<run> --workers 4
```

Every agent sees the video as 32 evenly spaced frames and may call any of the 20 tools (up to 10 turns). Proprietary models use `SURGENT_SET=subset200`. See **[docs/GUIDE.md](docs/GUIDE.md)** for every switch, API models, baselines and analyses.

---

## 🛠️ Tool Suite

| Category | Tools |
|:--|:--|
| ⏱️ **Temporal** | PhaseRecognition · TemporalGrounding · EventDetection · KeyFrame · VideoClip |
| 👁️ **Perception** | VideoDescription · ImageDescription · RegionAttributeDescription · OCR · VideoOCR |
| 📍 **Spatial** | InstrumentDetection · AnatomySegmentation · DrawBox |
| 📏 **Measurement** | Measure · ToolTracking · MotionAnalysis · Calculator · CountGivenObject |
| 📚 **Knowledge** | PubMedSearch · GoogleSearch |

Phase, grounding, event and description tools share one tool VLM (Qwen3-VL-32B), so identical calls return identical outputs for every agent; detection, segmentation and optical flow use Grounding DINO, SAM 2 and RAFT.

---

## 📊 Metrics

| Mode | Metric | What it measures |
|:--|:--|:--|
| 🧩 Process-level | **Inst. · Tool. · Arg. · Summ.** | step format · right tool · right frames/windows/targets · answer from the verified evidence |
| 🎯 End-to-end | **Ans Acc · T/P/S/M F1** | correct answer with its own evidence · uses each tool category when needed |
| 🧠 Surgical reasoning | **EG · SWC · IAF · CFR · ABS · SCR** | evidence grounding · workflow consistency · instrument–action fidelity · clinical factor recall · safe abstention · self-correction |

---

## 📝 Citation

```bibtex
@article{ashraf2026surgent,
  title   = {{SURGENT}: A Benchmark for Tool-Using Agents on Cataract Surgical Videos},
  author  = {Ashraf, Tajamul and Cort, Tomas A. and Ali, Ibrahim Dehshini and Sikder, Shameema and
             Vedula, S. Swaroop and Khashabi, Daniel and Patel, Vishal M.},
  journal = {arXiv preprint},
  year    = {2026}
}
```

---

## Acknowledgements

Built on [OpenCompass](https://github.com/open-compass/opencompass), [Lagent](https://github.com/InternLM/lagent) and [AgentLego](https://github.com/InternLM/agentlego). Videos come from [Cataract-1K](https://doi.org/10.1038/s41597-024-03193-4) (CC BY 4.0), [Cataract-101](https://ftp.itec.aau.at/datasets/ovid/cat-101/index.html) (CC BY-NC 4.0) and [Cataract-LMM](https://mjahmadee.github.io/Cataract-LMM/) (CC BY-NC-ND 4.0).

<div align="center">
  <img src="https://user-images.githubusercontent.com/74038190/212284115-f47cd8ff-2ffb-4b04-b5bf-4d1c14c0247f.gif" width="100%" />
</div>
