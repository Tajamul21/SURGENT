<div align="center">

# SURGENT

### A Benchmark for Tool-Using Agents on Cataract Surgical Videos

[![Website](https://img.shields.io/badge/Website-SURGENT-0E6B61?style=for-the-badge)](https://tajamul21.github.io/SURGENT/)
[![Paper](https://img.shields.io/badge/Paper-coming%20soon-lightgrey?style=for-the-badge&logo=arxiv)](#)
[![Data](https://img.shields.io/badge/Data-coming%20soon-lightgrey?style=for-the-badge&logo=huggingface)](#data)
[![License](https://img.shields.io/badge/Code-Apache%202.0-17232A?style=for-the-badge)](LICENSE)

Tajamul Ashraf<sup>1</sup> · Tomas A. Cort<sup>2</sup> · Ibrahim Dehshini Ali<sup>2</sup> · Shameema Sikder<sup>2,3</sup> · S. Swaroop Vedula<sup>3</sup> · Daniel Khashabi<sup>1</sup> · Vishal M. Patel<sup>1,4</sup>

<sup>1</sup>Department of Computer Science · <sup>2</sup>Wilmer Eye Institute · <sup>3</sup>Malone Center for Engineering in Healthcare · <sup>4</sup>Department of Electrical and Computer Engineering — Johns Hopkins University

<img src="assets/banner.png" width="85%" alt="SURGENT">

</div>

---

**Current agents rarely find the key moment in a surgical video.** SURGENT tests whether tool-using agents can do what a surgeon does when reviewing a recorded operation: search a long procedure for a brief moment, inspect and measure it, and judge it against how the operation should unfold.

| | |
|---|---|
| **1,905** tasks | on **537** cataract surgery videos (509 full procedures + 28 capsulorhexis clips, 64.8 h) |
| **20** executable tools | temporal search, perception, spatial localization, measurement, knowledge retrieval |
| **9,198** verified steps | every task has a clinician-verified, executable trajectory (7,293 tool calls + 1,905 answers) |
| **3** evaluation modes | process-level · end-to-end · surgical reasoning |
| **17** agents | general, medical and proprietary vision-language models |

## News

- **2026-12** — Website and evaluation code released. Data on Hugging Face: coming soon.

## Results

End-to-end answer accuracy (**Ans Acc**), accuracy from the clinician-verified evidence (**Summ.**), and two surgical-reasoning scores (evidence grounding **EG**, clinical factor recall **CFR**). \*Proprietary models on the fixed 200-task subset; all others on 1,905 tasks.

| Model | Summ. | EG | CFR | Ans Acc |
|---|:-:|:-:|:-:|:-:|
| ***Open-weight VLMs (<13B parameters)*** | | | | |
| MiniCPM-V-4.5 | 60.8 | 11.2 | 7.2 | **19.5** |
| Gemma-4-E4B | 29.4 | 39.8 | 17.5 | **20.4** |
| Qwen3.5-9B | 69.9 | 32.6 | 19.9 | **23.0** |
| InternVL3.5-8B | 65.6 | 9.9 | 11.4 | **23.6** |
| GLM-4.6V-Flash | 71.4 | 40.1 | 22.7 | **27.0** |
| ***Open-weight VLMs (>13B parameters)*** | | | | |
| Mistral-Small-3.2 | 47.5 | 22.3 | 11.0 | **24.0** |
| Llama-4-Scout | 62.8 | 8.7 | 9.4 | **24.2** |
| InternVL3.5-38B | 70.2 | 12.2 | 13.5 | **26.7** |
| Qwen3.8-27B | 76.0 | 24.1 | 22.3 | **27.9** |
| Gemma-4-31B | 72.0 | 22.4 | 21.0 | **31.4** |
| ***Medical VLMs*** | | | | |
| MedGemma-27B | 55.5 | 25.7 | 14.0 | **19.2** |
| HealthGPT-Pro-27B | 68.4 | 4.0 | 5.9 | **20.8** |
| Lingshu-32B | 49.3 | 9.4 | 9.9 | **23.9** |
| Lingshu-7B | 43.7 | 8.1 | 10.3 | **25.8** |
| ***Proprietary VLMs*** | | | | |
| Gemini-3.1 Pro\* | 49.5 | 53.2 | 35.3 | **24.0** |
| Claude-Opus-5.5\* | 70.0 | 61.7 | 56.5 | **44.5** |
| GPT-6 Astra\* | 47.5 | 32.5 | 40.0 | **46.0** |

Full tables (every metric, the 200-task subset, the second judge, the no-tool baselines) and an interactive explorer of every agent's trajectory are on the **[website](https://tajamul21.github.io/SURGENT/)**.

## Repository layout

```
SURGENT/
├── opencompass/                  overlay on GTA's OpenCompass
│   ├── configs/eval_final_cvpr.py      run config: agents, modes, frames, API settings
│   ├── configs/datasets/               dataset + evaluator settings
│   ├── opencompass/datasets/           loader, answer scorer, relaxed argument matching, timeline rules
│   ├── opencompass/models/             ReAct agent wrapper (lagent) and API client
│   └── tools/final_cvpr/               reasoning judge, baselines, every analysis in the paper
├── agentlego/                    the 20 surgical tools and the tool server
├── dataset_construction/         question generation and media rebuilding
├── human_study/                  clinician rating protocol and agreement scripts
├── requirements/                 eval.txt · tools.txt · serving.txt
└── docs/GUIDE.md                 detailed guide: every switch, metric and script
```

## Quick start

**1. Install** — the code is an overlay on [GTA](https://github.com/open-compass/GTA) (OpenCompass + AgentLego):

```bash
git clone https://github.com/open-compass/GTA.git && cd GTA
git clone https://github.com/Tajamul21/SURGENT.git ../SURGENT
cp -r ../SURGENT/opencompass/. opencompass/ && cp -r ../SURGENT/agentlego/. agentlego/
pip install -r ../SURGENT/requirements/eval.txt      # agent + scoring environment
pip install -r ../SURGENT/requirements/tools.txt     # tool-server environment
```

**2. Data** <a name="data"></a> — the annotations (Parquet + JSON) and the videos will be on Hugging Face (**coming soon**). Place them in `opencompass/data/Final_CVPR_clean/all/`.

**3. Start the servers** — the tool VLM, the tool server and an agent model:

```bash
lmdeploy serve api_server $MODELS/qwen3-vl-32b-instruct --server-port 12585 --model-name qwen3-vl-32b-instruct --tp 2
cd agentlego && TOOL_VLM_BASE=http://localhost:12585/v1 ./start_surgical_tools.sh qwen 16200
vllm serve $MODELS/qwen3.8-27b --port 12603 --served-model-name qwen3.8-27b --max-model-len 131072
```

**4. Evaluate** (from `opencompass/`):

```bash
# process-level: predict each next step from the verified history (no tool server needed)
FINAL_MODE=step FINAL_AGENTS=qwen3.8-27b FINAL_VIDEO=1 FINAL_FRAMES=0 \
  python run.py configs/eval_final_cvpr.py -w outputs/qwen3.8-27b/process

# end-to-end: solve each task with live tool outputs
FINAL_MODE=end FINAL_AGENTS=qwen3.8-27b FINAL_VIDEO=1 FINAL_FRAMES=0 \
  python run.py configs/eval_final_cvpr.py -w outputs/qwen3.8-27b/end

# surgical reasoning: judge the end-to-end trajectories (EG, SWC, IAF, CFR, ABS, SCR)
python tools/final_cvpr/judge_reasoning.py --run outputs/qwen3.8-27b/end/<run> --workers 4
```

Every agent sees the video as 32 evenly spaced frames and may call any of the 20 tools (up to 10 turns). See **[docs/GUIDE.md](docs/GUIDE.md)** for all switches, API models, baselines and analysis scripts.

## The tool suite

| Category | Tools |
|---|---|
| Temporal | PhaseRecognition · TemporalGrounding · EventDetection · KeyFrame · VideoClip |
| Perception | VideoDescription · ImageDescription · RegionAttributeDescription · OCR · VideoOCR |
| Spatial | InstrumentDetection · AnatomySegmentation · DrawBox |
| Measurement | Measure · ToolTracking · MotionAnalysis · Calculator · CountGivenObject |
| Knowledge | PubMedSearch · GoogleSearch |

Phase, grounding, event and description tools share one tool VLM (Qwen3-VL-32B), so identical calls return identical outputs for every agent; detection, segmentation and optical flow use Grounding DINO, SAM 2 and RAFT.

## Citation

```bibtex
@article{ashraf2026surgent,
  title   = {{SURGENT}: A Benchmark for Tool-Using Agents on Cataract Surgical Videos},
  author  = {Ashraf, Tajamul and Cort, Tomas A. and Ali, Ibrahim Dehshini and Sikder, Shameema and
             Vedula, S. Swaroop and Khashabi, Daniel and Patel, Vishal M.},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

Built on [GTA](https://github.com/open-compass/GTA), [OpenCompass](https://github.com/open-compass/opencompass), [Lagent](https://github.com/InternLM/lagent) and [AgentLego](https://github.com/InternLM/agentlego). Videos come from [Cataract-1K](https://doi.org/10.1038/s41597-024-03193-4) (CC BY 4.0), [Cataract-101](https://ftp.itec.aau.at/datasets/ovid/cat-101/index.html) (CC BY-NC 4.0) and [Cataract-LMM](https://mjahmadee.github.io/Cataract-LMM/) (CC BY-NC-ND 4.0).

## License

Code: [Apache 2.0](LICENSE), as the OpenCompass, AgentLego and GTA files it extends.
