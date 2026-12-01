# SURGENT evaluation (both modes, configs/datasets/surgent_all.py) on the whole clinician-reviewed
# dataset (data/surgent: rhexis + phase_comment + phase_timeline; SURGENT_SET=rhexis for the original 576 only). The agent is a standard lagent ReAct, its default protocol and prompt, max_turn 10, no draft /
# verify / verdict merge / fallback / forced answer, default temperature (unset -> wrapper default 0.7).
# Harness choices, all deliberate:
#   multimodal=True    the agent also sees the clip's 1 fps frames (and images that tools return), not just file paths
#   fix_roles=True     tool results go as user turns: Qwen-style chat templates drop non-leading system messages
#   output_cleanup     only <think>...</think> blocks are stripped from replies (no other reply rewriting)
#   API wrapper        images as base64; gateway /responses route for GPT models
# Servers: tool VLM (Qwen3-VL-32B, same for every agent), surgical tool server, and the agent model, e.g.
#   lmdeploy serve api_server $MODEL_DIR/qwen3-vl-32b-instruct --server-port 12585 --model-name qwen3-vl-32b-instruct --tp 2
#   cd ../agentlego && TOOL_VLM_BASE=http://localhost:12585/v1 ./start_surgical_tools.sh qwen 16200
#   lmdeploy serve api_server <agent weights> --server-port <port below> --model-name <path below>
# The evaluation modes run separately (SURGENT_MODE=step | end):
#   step  every_with_gt  tools NOT executed: tool_meta (data/.../toolmeta.json, dumped from the live tool server, so
#                        the agent sees the same tool descriptions) -> no tool server / tool VLM needed
#   end   every          tools executed by the tool server (SURGENT_TOOL_SERVER)
# Run, one agent or a comma-separated list, from opencompass/:
#   SURGENT_MODE=end SURGENT_SMOKE=1 SURGENT_AGENTS=qwen3-vl-8b-instruct python run.py configs/eval_surgent.py --debug -w outputs/smoke_final   # SURGENT_SMOKE=1: first 4 rows
#   SURGENT_MODE=step SURGENT_AGENTS=qwen3-vl-8b-instruct python run.py configs/eval_surgent.py -w outputs/final/<agent>/step
#   SURGENT_MODE=end  SURGENT_AGENTS=qwen3-vl-8b-instruct python run.py configs/eval_surgent.py -w outputs/final/<agent>/end
#   SURGENT_MODE=... SURGENT_AGENTS=... python run.py configs/eval_surgent.py -m eval -r <run dir>   # re-score only
import os

from lagent.agents import ReAct
from mmengine.config import read_base

from opencompass.models import OpenAI
from opencompass.models.lagent import LagentAgent
from opencompass.partitioners import SizePartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLInferTask

with read_base():
    from .datasets.surgent_all import surgent_all_datasets as _all
    from .datasets.surgent_clips import surgent_rhexis_datasets as _rhexis

TOOL_SERVER = os.environ.get('SURGENT_TOOL_SERVER', 'http://localhost:16200')
SET = os.environ.get('SURGENT_SET', 'all')    # all = the whole dataset (default); rhexis = the original 576 only
# subset200 = the fixed 200-question subset of all/ (tools/surgent/make_subset.py), for the API model
# subset200rest = the part of subset200 that an earlier stopped full run had not answered (tools/surgent/make_rest.py)
assert SET in ('all', 'rhexis', 'subset200', 'subset200rest'), 'SURGENT_SET=all (default), rhexis, subset200 or subset200rest'
TOOL_META = f'data/surgent/{"all" if SET in ("subset200", "subset200rest") else SET}/toolmeta.json'
if SET == 'subset200':
    _all = [dict(d, abbr=d['abbr'].replace('surgent_all_', 'surgent_subset200_'), file='dataset_subset200.json') for d in _all]
if SET == 'subset200rest':
    _all = [dict(d, abbr=d['abbr'].replace('surgent_all_', 'surgent_subset200rest_'), file='dataset_subset200rest.json') for d in _all]
MODE = os.environ.get('SURGENT_MODE', '')
AGENT_BASE = os.environ.get('SURGENT_AGENT_BASE', '')
assert MODE in ('step', 'end'), 'set SURGENT_MODE=step (step-by-step, no tool server) or SURGENT_MODE=end (end-to-end)'
datasets = [d for d in (_rhexis if SET == 'rhexis' else _all) if d['abbr'] == f'surgent_{SET}_{MODE}']
_tools = dict(tool_meta=TOOL_META) if MODE == 'step' else dict(tool_server=TOOL_SERVER)

# SURGENT_MAX_SEQ: client-side context limit (default 32768); raise it together with vLLM's --max-model-len for long video input
_local = dict(type=OpenAI, key='EMPTY', query_per_second=1, max_seq_len=int(os.environ.get('SURGENT_MAX_SEQ', '32768')), stop='<|im_end|>')
_no_think_vllm = dict(chat_template_kwargs=dict(enable_thinking=False))  # vLLM (all open models are served with vLLM)
# abbr -> llm settings: every open model is served with vLLM 0.31 (one engine for all), ports as in the v3d runs
AGENT_LLMS = {
    'qwen3-vl-8b-instruct': dict(_local, path='qwen3-vl-8b-instruct', openai_api_base='http://localhost:12596/v1/chat/completions'),
    # Lingshu-7B = medical model on Qwen2.5-VL-7B: native video in vLLM, Qwen chat format (default stop is right)
    # video_frames=32: the full-length videos (4-18 min, some 1080p) overflow vLLM's native video path; the code sends
    # 32 evenly spaced frames (max side 768 px) as images instead, as for Mistral / the API models
    'lingshu-7b': dict(_local, path='lingshu-7b', openai_api_base='http://localhost:12606/v1/chat/completions', video_frames=32),
    'lingshu-32b': dict(_local, path='lingshu-32b', openai_api_base='http://localhost:12610/v1/chat/completions', video_frames=32),
    # HealthGPT-Pro-27B = Qwen3_5ForConditionalGeneration (same family as qwen3.5 / qwen3.8): native video, thinking off
    # MedGemma-27B (Gemma3ForConditionalGeneration): no native video in vLLM -> 32 frames sent as images; Gemma stop token
    'medgemma-27b-it': dict(_local, path='medgemma-27b-it', openai_api_base='http://localhost:12608/v1/chat/completions', stop='<end_of_turn>', video_frames=32),
    # Llama-4-Scout (Llama4ForConditionalGeneration, w4a16): no video input in vLLM -> 32 frames sent as images
    'llama-4-scout-w4a16': dict(_local, path='llama-4-scout-w4a16', openai_api_base='http://localhost:12611/v1/chat/completions', video_frames=32),
    # Molmo2-8B (Molmo2ForConditionalGeneration, native in vLLM, context 36864): 32 frames sent as images (its vLLM video path is untested here)
    'molmo2-8b': dict(_local, path='molmo2-8b', openai_api_base='http://localhost:12612/v1/chat/completions', video_frames=32),
    'healthgpt-pro-27b': dict(_local, path='healthgpt-pro-27b', openai_api_base='http://localhost:12607/v1/chat/completions', **_no_think_vllm),
    'qwen3.5-9b': dict(_local, path='qwen3.5-9b', openai_api_base='http://localhost:12597/v1/chat/completions', **_no_think_vllm),
    # same server and weights, but 32 evenly spaced frames as images (the fixed rule) instead of vLLM's native 1 fps video path
    'qwen3.5-9b-f32': dict(_local, path='qwen3.5-9b', openai_api_base='http://localhost:12597/v1/chat/completions', video_frames=32, **_no_think_vllm),
    # GLM's own video path ignores the server's frame cap (about 45k prompt tokens per request, 24 questions/hour), so its video is
    # sent as 32 evenly spaced frames with their times (images), like the API models: about 13k tokens
    'glm-4.6v-flash': dict(_local, path='glm-4.6v-flash', openai_api_base='http://localhost:12598/v1/chat/completions',
                           video_frames=32, **_no_think_vllm),
    # video_first: InternVL's vLLM template needs the video part before the text of the message
    'internvl3.5-8b': dict(_local, path='internvl3.5-8b', openai_api_base='http://localhost:12599/v1/chat/completions', video_first=True),
    'internvl3.5-38b': dict(_local, path='internvl3.5-38b', openai_api_base='http://localhost:12609/v1/chat/completions', video_first=True),
    'minicpm-v-4.5': dict(_local, path='minicpm-v-4.5', openai_api_base='http://localhost:12600/v1/chat/completions', video_frames=32, **_no_think_vllm),
    'kimi-vl-a3b': dict(_local, path='kimi-vl-a3b', openai_api_base='http://localhost:12613/v1/chat/completions', video_frames=32),
    'gemma-4-e4b-it': dict(_local, path='gemma-4-e4b-it', openai_api_base='http://localhost:12601/v1/chat/completions', **_no_think_vllm),
    # same settings as the E4B run (native video via vLLM, thinking off)
    'gemma-4-31b-it': dict(_local, path='gemma-4-31b-it', openai_api_base='http://localhost:12610/v1/chat/completions', **_no_think_vllm),
    'qwen3.8-27b': dict(_local, path='qwen3.8-27b', openai_api_base='http://localhost:12603/v1/chat/completions', **_no_think_vllm),
    # Mistral-Small-3.2 has no video input: run with SURGENT_VIDEO=0 so frames are sent as images; own stop token (not <|im_end|>)
    # Pixtral-12B-2409: images only (no video), Mistral format; own stop token; 32 frames sent as images
    'pixtral-12b': dict(_local, path='pixtral-12b', openai_api_base='http://localhost:12614/v1/chat/completions', stop='</s>', video_frames=32),
    'mistral-small-3.2-24b': dict(_local, path='mistral-small-3.2-24b', openai_api_base='http://localhost:12604/v1/chat/completions', stop='</s>',
                             video_frames=32),  # vLLM has no video for Mistral3: the code sends 32 evenly spaced frames as images (as for the API models)
    # key from the environment (OPENAI_API_KEY), never written here; reasoning effort as in its direct run
    'gpt-6-astra': dict(type=OpenAI, path='openai/gpt-6-astra', key='ENV', query_per_second=float(os.environ.get('SURGENT_QPS', '0.15')), retry=6, max_seq_len=200000,
                        openai_api_base=os.environ.get('SURGENT_API_URL', 'https://api.openai.com/v1/responses'),
                        reasoning=dict(effort=os.environ.get('SURGENT_EFFORT', 'low')),
                        # the gateway cannot read video files on this machine: each video goes as 32 frames (as the
                        # open models' frame cap) at low image detail; spend is logged and capped (SURGENT_BUDGET, USD)
                        video_frames=32, image_detail=os.environ.get('SURGENT_DETAIL', 'low'),
                        spend_limit=dict(log=os.environ.get('SURGENT_SPEND_LOG', 'outputs/surgent_runs/gpt-6-astra/spend.jsonl'),
                                         budget_usd=float(os.environ.get('SURGENT_BUDGET', '50')), price_in=10, price_out=50)),
    # Claude Opus 5.5 through the same gateway route as Astra (images only: 32 frames per video, low detail); $4 in / $20 out per MTok
    'claude-opus-5.5': dict(type=OpenAI, path=os.environ.get('SURGENT_CLAUDE_ID', 'anthropic/claude-opus-5.5'), key='ENV',
                            query_per_second=float(os.environ.get('SURGENT_QPS', '0.15')), retry=6, max_seq_len=200000,
                            openai_api_base=os.environ.get('SURGENT_CLAUDE_BASE', os.environ.get('SURGENT_API_URL', 'https://api.openai.com/v1/responses')),
                            video_frames=32, image_detail=os.environ.get('SURGENT_DETAIL', 'low'),
                            spend_limit=dict(log=os.environ.get('SURGENT_SPEND_LOG', 'outputs/surgent_runs/claude-opus-5.5/spend.jsonl'),
                                             budget_usd=float(os.environ.get('SURGENT_BUDGET', '50')), price_in=4, price_out=20)),
    # Gemini 3.1 Pro through the same gateway route (images only: 32 frames per video, low detail); $2 in / $12 out per MTok
    'gemini-3.1-pro': dict(type=OpenAI, path=os.environ.get('SURGENT_GEMINI_ID', 'google-vertex-ai/google/gemini-3.1-pro'), key='ENV',
                           query_per_second=float(os.environ.get('SURGENT_QPS', '0.15')), retry=6, max_seq_len=200000,
                           openai_api_base=os.environ.get('SURGENT_API_URL', 'https://api.openai.com/v1/responses'),
                           video_frames=32, image_detail=os.environ.get('SURGENT_DETAIL', 'low'),
                           spend_limit=dict(log=os.environ.get('SURGENT_SPEND_LOG', 'outputs/surgent_runs/gemini-3.1-pro/spend.jsonl'),
                                            budget_usd=float(os.environ.get('SURGENT_BUDGET', '50')),
                                            price_in=float(os.environ.get('SURGENT_PRICE_IN', '2')), price_out=float(os.environ.get('SURGENT_PRICE_OUT', '12')))),
}
_EXTRA = {'gpt-6-astra': dict(llm_max_out_len=12000, batch_size=4),
          'claude-opus-5.5': dict(llm_max_out_len=12000, batch_size=4),
          'gemini-3.1-pro': dict(llm_max_out_len=12000, batch_size=4)}  # reasoning tokens count against the output limit


def _agent(abbr):
    return dict(
        dict(abbr=abbr,
             type=LagentAgent,
             agent_type=ReAct,
             max_turn=10,
             # SURGENT_AGENT_BASE: another server of the same model (e.g. a 2nd replica for the step run)
             llm=dict(AGENT_LLMS[abbr], **({'openai_api_base': AGENT_BASE} if AGENT_BASE else {})),
             **_tools,
             # end-to-end: all 20 tools at every step. step-by-step: the sample's own toolset (its `tools` list)
             all_tools=(MODE == 'end'),
             # SURGENT_FRAMES=0: video / clip path only, no frames attached (default 1 = rhexis frames attached)
             use_frames=os.environ.get('SURGENT_FRAMES', '1') != '0',
             # SURGENT_VIDEO=1: the video / clip itself is sent to the model (video_url); use with SURGENT_FRAMES=0
             use_video=os.environ.get('SURGENT_VIDEO', '0') == '1',
             batch_size=8,
             multimodal=True,
             tool_images=True,
             fix_roles=True,
             # GLM-V wraps its answers in <|begin_of_box|>...<|end_of_box|>: dropped for GLM only so answer lines parse
             output_cleanup=('think', 'glm_box') if abbr.startswith('glm') else ('think',)),
        **_EXTRA.get(abbr, {}))


_selected = [a.strip() for a in os.environ.get('SURGENT_AGENTS', 'qwen3-vl-8b-instruct').split(',') if a.strip()]
_unknown = [a for a in _selected if a not in AGENT_LLMS]
assert not _unknown, f'SURGENT_AGENTS: unknown {_unknown}; known: {list(AGENT_LLMS)}'
models = [_agent(a) for a in _selected]
_SMOKE = {'1': '[0:4]', '20': '[0:20]'}   # the first 4 rows (dataset.json is in a fixed random order, so they mix the sets)
if os.environ.get('SURGENT_SMOKE'):  # SURGENT_SMOKE=1: the first 4 rows, separate abbr
    assert os.environ['SURGENT_SMOKE'] in _SMOKE, f'SURGENT_SMOKE must be one of {list(_SMOKE)}'
    _smoke_range = _SMOKE[os.environ['SURGENT_SMOKE']] if SET in ('all', 'subset200', 'subset200rest') else '[0:4]'
    datasets = [dict(d, abbr=d['abbr'] + '_smoke', reader_cfg=dict(d['reader_cfg'], test_range=_smoke_range))
                for d in datasets]
# SURGENT_EVAL_GPU=1: scoring (the NLI answer / argument matcher) gets 1 GPU instead of the CPU. Run with the GPU named
# by number in PCI order, e.g.  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 SURGENT_EVAL_GPU=1 ...
# (the runner only reads GPU numbers; without a visible GPU the scoring step would stop with an assertion).
if os.environ.get('SURGENT_EVAL_GPU'):
    datasets = [dict(d, eval_cfg=dict(d['eval_cfg'], num_gpus=1)) for d in datasets]
# SURGENT_ROWS=[a:b]: run only those rows of dataset.json (abbr gets the suffix _tail); used to run rows a run missed, merged afterwards
# with tools/surgent/merge_tail.py
_ROWS = os.environ.get('SURGENT_ROWS', '')
if _ROWS:
    datasets = [dict(d, abbr=d['abbr'] + '_tail', reader_cfg=dict(d['reader_cfg'], test_range=_ROWS)) for d in datasets]
# keep only models / datasets / infer in the config: a module, or dict keys like 'qwen3.5-9b', break the config dump
# opencompass writes into the run folder
del os, _agent, AGENT_LLMS, _EXTRA, _local, _no_think_vllm, _selected, _unknown, TOOL_SERVER, TOOL_META, MODE, _tools, AGENT_BASE, SET, _all, _rhexis, _SMOKE, _ROWS

infer = dict(
    partitioner=dict(type=SizePartitioner, max_task_size=50, gen_task_coef=1),
    runner=dict(type=LocalRunner, task=dict(type=OpenICLInferTask)),
)
