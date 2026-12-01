from copy import deepcopy
import os
import re
import types
import json
from typing import List, Tuple

from mmengine.registry import Registry

REGISTRY = Registry('helper')

try:
    import lagent
    import agentlego
except ImportError:
    lagent = None
    agentlego = None


def _patch_lagent_action_executor_split():
    """Patch lagent ActionExecutor parsing to be resilient to tool names containing dots.

    Upstream lagent parses toolkit calls like "<toolkit>.<api>" via `name.split('.')`,
    which crashes when `<toolkit>` itself contains dots (e.g. "Solver.v2.solve").

    Strategy:
      1) If `name` matches an action name exactly, treat it as a normal action (api='run').
      2) Otherwise, if it contains dots, split from the right once: `rsplit('.', 1)`.

    This keeps backward compatibility while preventing `ValueError: too many values to unpack`.
    """
    if lagent is None:
        return

    try:
        from lagent.actions.action_executor import ActionExecutor as _ActionExecutor
        from lagent.schema import ActionReturn, ActionStatusCode, ActionValidCode
    except Exception:
        return

    if getattr(_ActionExecutor, '_opencompass_safe_split_patched', False):
        return

    def _safe_call(self, name: str, command: str):
        if name in getattr(self, 'actions', {}):
            action_name, api_name = name, 'run'
        elif '.' in name:
            action_name, api_name = name.rsplit('.', 1)
        else:
            action_name, api_name = name, 'run'

        if not self.is_valid(action_name):
            if name == self.no_action.name:
                action_return = self.no_action(command)
            elif name == self.finish_action.name:
                action_return = self.finish_action(command)
            else:
                action_return = self.invalid_action(command)
        else:
            try:
                action_return = self.actions[action_name](command, api_name)
            except Exception as exc:  # noqa: BLE001
                # lagent only catches ParseError. A reply such as `Action Input: 3.5` parses as JSON but is not an
                # object, and parse_inputs then raises TypeError, which used to kill the whole shard. Report it as an
                # arguments error, as lagent does for malformed JSON.
                action_return = ActionReturn(
                    {'inputs': command, 'name': api_name}, type=action_name,
                    errmsg=f'invalid arguments: {type(exc).__name__}: {exc}', state=ActionStatusCode.ARGS_ERROR)
            action_return.valid = ActionValidCode.OPEN
        return action_return

    _ActionExecutor.__call__ = _safe_call
    setattr(_ActionExecutor, '_opencompass_safe_split_patched', True)

class DummyTool(agentlego.tools.BaseTool):

    def __init__(self, toolmeta):
        self.toolmeta = agentlego.schema.ToolMeta.from_json_dict(toolmeta)
        self.set_parser(agentlego.parsers.DefaultParser)
        self._is_setup = False

    def apply(self, *args, **kwargs):
        return 'Dummy Result'

def dummy_action_executor(tools):
    return lagent.ActionExecutor(
        actions=[DummyTool(cfg).to_lagent() for cfg in tools])


IMAGE_RESULT_RE = re.compile(r'\[image\]\(([^)\s]+)\)')


OUTPUT_CLEANUPS = ('think', 'glm_box', 'cut_call')


def model_adapter(model, fix_roles=False, tool_images=False, max_out_len=None, output_cleanup=OUTPUT_CLEANUPS):
    """Modify the generate method to accept and return single item.

    output_cleanup: which reply clean-ups to apply (upstream GTA applies none):
        'think' drops a <think>...</think> block, 'glm_box' drops GLM-V's box markers,
        'cut_call' keeps the reply only up to its first complete tool call.
        Default: all three (the rhexis runs); the GTA-style final eval uses ('think',).

    fix_roles: send every system message after the first as a user message.
        Chat templates such as Qwen's render only a leading system message and
        silently drop later ones, which in ReAct are the tool responses, the
        format-error feedback and the force-stop prompt.
    tool_images: attach images that tools return (``[image](path)`` in a tool
        response) so a multimodal model can look at them.
    max_out_len: output-token limit per call (default: the model wrapper's own, 512). Reasoning models need more,
        since their reasoning tokens count against it.
    """
    if getattr(model, '_generate_is_wrapped', False):
        # Avoid wrap twice.
        return model

    from opencompass.utils import PromptList

    def chat(self, inputs, *args, **kwargs):
        prompt = PromptList()
        for i, item in enumerate(inputs):
            msg = {'prompt': item['content']}
            images = list(item.get('images') or [])
            role = item['role']
            if fix_roles and role == 'system' and i > 0:
                role = 'user'
                if tool_images and isinstance(item['content'], str):
                    images += [p for p in IMAGE_RESULT_RE.findall(item['content'])
                               if os.path.isfile(p)]
            if item.get('videos'):
                msg['videos'] = list(item['videos'])
            if images or item.get('videos'):
                # Image / video paths for multimodal models, sent by the API wrapper.
                msg['images'] = images
                if item.get('text_after'):
                    msg['text_after'] = item['text_after']
            if role == 'user':
                msg['role'] = 'HUMAN'
            elif role == 'assistant':
                msg['role'] = 'BOT'
            elif role == 'system':
                msg['role'] = 'SYSTEM'
            prompt.append(msg)
        if max_out_len is not None:
            kwargs.setdefault('max_out_len', max_out_len)
        out = self.generate([prompt], *args, **kwargs)[0]
        # Thinking models (e.g. Qwen3.5 with thinking off) may still emit a <think>...</think> block; drop it, as
        # tools/rhexis/run_direct.py does, so it is not parsed as part of the answer or the ReAct step.
        if 'think' in output_cleanup and isinstance(out, str) and '</think>' in out:
            out = out.split('</think>')[-1].lstrip()
        # GLM-V wraps its answer in <|begin_of_box|>...<|end_of_box|>; drop the markers so answer / verdict lines parse.
        if 'glm_box' in output_cleanup and isinstance(out, str):
            out = out.replace('<|begin_of_box|>', '').replace('<|end_of_box|>', '')
        if 'cut_call' in output_cleanup and isinstance(out, str):
            out = cut_after_first_call(out)
        return out

    model.chat = types.MethodType(chat, model)
    setattr(model, '_generate_is_wrapped', True)
    return model


IMAGE_SUFFIXES = ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp')
VIDEO_INPUT = False   # set by LagentAgent(use_video=True): video files are sent to the model itself as video_url parts


def video_files(files) -> List[str]:
    """Paths of the video resources among `files` (only when VIDEO_INPUT is on)."""
    return [str(f['path']) for f in files if f.get('filetype') == 'video' and os.path.isfile(str(f['path']))] if VIDEO_INPUT else []
MULTIMODAL_NOTE = (' The image files are also attached to this message, in the same '
                   'order, so you can look at them directly. Tools still take the '
                   'file paths above as input.')


def image_files(files) -> List[str]:
    """Paths of the image resources among `files`. An image entry whose path is a folder (e.g. a clip's frames)
    stands for the images inside it, in name order."""
    paths = []
    for file in files:
        path = str(file['path'])
        if os.path.isdir(path) and file.get('filetype') == 'image':
            paths += [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.lower().endswith(IMAGE_SUFFIXES)]
        elif file.get('filetype') == 'image' or path.lower().endswith(IMAGE_SUFFIXES):
            paths.append(path)
    return paths


def file_paths(files) -> List[str]:
    """Every file path, as GTA lists them: a folder of images (a clip's frames) is listed as the images inside it, so
    the agent knows the exact frame file names to pass to tools."""
    paths = []
    for file in files:
        path = str(file['path'])
        if os.path.isdir(path) and file.get('filetype') == 'image':
            paths += image_files([file])
        else:
            paths.append(path)
    return paths


def files_message(files, multimodal, role) -> dict:
    """The "related files" message; attaches images for multimodal models."""
    prompt = 'The related files are at ' + ', '.join(f'`{p}`' for p in file_paths(files))
    images = image_files(files) if multimodal else []
    videos = video_files(files) if multimodal else []
    if images or videos:
        # Images / videos go in a user message: chat APIs don't accept them in system.
        msg = dict(role='user', content=prompt + MULTIMODAL_NOTE, images=images)
        if videos:
            msg['videos'] = videos
            msg['content'] = prompt + ' The video is also attached to this message; tools still take the file path above as input.'
        return msg
    return dict(role=role, content=prompt)


def react_style_history(history, files, protocol,
                        multimodal=False) -> List[dict]:
    from lagent.schema import ActionReturn
    inner_steps = []
    if files:
        inner_steps.append(files_message(files, multimodal, role='system'))
    for step in history:
        if step['role'] == 'user':
            inner_steps.append(dict(role='user', content=step['content']))
        elif step['role'] == 'assistant' and step.get('tool_calls'):
            name = step['tool_calls'][0]['function']['name']
            args = step['tool_calls'][0]['function']['arguments']
            response = "{action}{name}\n{action_input}{args}".format(
                action=protocol.action['begin'],
                name=name,
                action_input=protocol.action_input['begin'],
                args=json.dumps(args),
            )
            inner_steps.append(dict(role='assistant', content=response))
        elif step['role'] == 'tool' and step.get('content'):
            # action= ActionReturn(result=[dict(type='text', content=step['content'])])
            action= ActionReturn(result=[step['content']])
            inner_steps.append(dict(role='system', content=action.format_result()))
        elif step['role'] == 'assistant' and step.get('content'):
            inner_steps.append(dict(role='assistant', content=step['content']))
    return inner_steps


# A line that is only an option-letter answer: "A, C", "None", "Final Answer: B".
ANSWER_LINE = re.compile(
    r'(?i)^\W*(?:final answer:?\s*)?(none|[A-Z](?:\s*,\s*[A-Z])*)\W*$')


JSON_TOOL_NAME_KEYS = ('tool', 'tool_name', 'name', 'action', 'function')
JSON_TOOL_ARGS_KEYS = ('parameters', 'arguments', 'input', 'action_input', 'args', 'params')


def cut_after_first_call(text):
    """Keep `text` only up to the end of its first complete tool call ("Action Input: {json}").

    Some models do not stop after a tool call: they go on to write the tool result and the next Thought / Action rounds
    themselves, which makes the action input invalid JSON and lets them act on made-up results. Replies without a
    complete "Action Input: {json}" are returned unchanged.
    """
    m = re.search(r'Action Input:\s*', text)
    if not m:
        return text
    try:
        _, end = json.JSONDecoder().raw_decode(text[m.end():])
    except ValueError:
        return text
    return text[:m.end() + end]


def infer_tool_from_args(message, actions):
    """(tool name, JSON-string input) when `message` holds a JSON arguments object but no usable tool name.

    Some models write only the arguments on the Action line. If exactly one registered tool accepts exactly those
    argument names (all given names are parameters of the tool and all its required parameters are given), that tool
    is taken. Needs each action's `description['parameters']`; returns None when they are not available or unclear.
    """
    decoder = json.JSONDecoder()
    args, i = None, 0
    while True:
        i = message.find('{', i)
        if i < 0:
            break
        try:
            obj, end = decoder.raw_decode(message[i:])
        except ValueError:
            i += 1
            continue
        if isinstance(obj, dict) and obj:
            args = obj
        i += end
    if not args:
        return None
    args = {k: v for k, v in args.items() if v is not None}
    hits = []
    for name, action in actions.items():
        desc = getattr(action, 'description', None)
        params = desc.get('parameters') if isinstance(desc, dict) else None
        if not isinstance(params, list):
            continue
        pnames = {q.get('name') for q in params if isinstance(q, dict)}
        required = {q.get('name') for q in params if isinstance(q, dict) and q.get('required')}
        if args and set(args) <= pnames and required <= set(args):
            hits.append(name)
    return (hits[0], json.dumps(args)) if len(hits) == 1 else None


def json_tool_call(message, names):
    """(tool name, JSON-string input) from a JSON-style tool call in `message`, or None.

    Models other than the ones the ReAct format was written for often call a tool as
    Action:{"tool": "Name", "parameters": {...}} (also "name"/"arguments", or a separate Action Input line).
    Only a name in `names` counts; null-valued arguments are dropped.
    """
    decoder = json.JSONDecoder()
    objs, i = [], 0
    while True:
        i = message.find('{', i)
        if i < 0:
            break
        try:
            obj, end = decoder.raw_decode(message[i:])
        except ValueError:
            i += 1
            continue
        if isinstance(obj, dict):
            objs.append(obj)
        i += end
    for obj in objs:
        name = next((obj[k] for k in JSON_TOOL_NAME_KEYS if isinstance(obj.get(k), str) and obj[k] in names), None)
        if name is None:
            continue
        args = next((obj[k] for k in JSON_TOOL_ARGS_KEYS if isinstance(obj.get(k), dict)), None)
        if args is None:  # arguments on a separate "Action Input" object, else the remaining keys
            rest = [o for o in objs if o is not obj and not any(k in o for k in JSON_TOOL_NAME_KEYS)]
            args = rest[-1] if rest else {k: v for k, v in obj.items() if k not in JSON_TOOL_NAME_KEYS}
        return name, json.dumps({k: v for k, v in args.items() if v is not None})
    # "Action: Name, {...}" / "Action: Name {...}": the arguments on the Action line itself, no "Action Input" line
    for m in re.finditer(r'Action:\s*`?([A-Za-z_][\w]*)`?\s*[,:(]?\s*(?=\{)', message):
        if m.group(1) not in names:
            continue
        try:
            args, _ = decoder.raw_decode(message[m.end():])
        except ValueError:
            continue
        if isinstance(args, dict):
            return m.group(1), json.dumps({k: v for k, v in args.items() if v is not None})
    return None


def answer_line(text):
    """The last line of `text` that is only an option-letter answer, or None."""
    for line in reversed([l.strip() for l in (text or '').splitlines()]):
        m = ANSWER_LINE.match(line) if line else None
        if m:
            return m.group(1)
    return None


# One per-option verdict line: "A: supported | evidence", "Option B - contradicted: evidence", ...
VERDICT_LINE = re.compile(
    r'(?im)^\W*(?:option\s+)?([A-Z])\**\s*[:.)\]\-\u2013]+\s*\**\s*'
    r'(supported|contradicted|unverifiable)\b\**\s*[|:,;\-\u2013]*\s*(.*)$')
# Evidence that only reports an absence; never enough to reject an option the draft selected.
ABSENCE_EVIDENCE = re.compile(
    r'(?i)\b(not (?:detected|found|visible|seen|shown|mentioned|clear|clearly|confirmed|definitively|explicitly|'
    r'specified|identified|observed|determined)|no (?:mention|clear|visible|evidence|indication|sign)|'
    r'(?:does|did|do|is|was|were|are|could|can)(?: not|n\'t) (?:be )?(?:mention|show|detect|find|see|indicate|'
    r'confirm|specify|describe|identify|reveal|visible|clear)|cannot (?:be )?(?:confirm|determin|verif|see|seen|identif|found|detect|establish|assess)|'
    r'unable to|unclear|could not|no instruments detected|was not detected)')


def parse_verdicts(text):
    """{letter: (verdict, evidence)} from per-option verdict lines (the last verdict per letter wins)."""
    out = {}
    for m in VERDICT_LINE.finditer(text or ''):
        out[m.group(1).upper()] = (m.group(2).lower(), m.group(3).strip())
    return out


def option_letters(query, pattern=r'(?m)^\s*([A-Z])[.)]\s'):
    return sorted(set(re.findall(pattern, query or '')))


def merge_verdicts(verdicts, draft_letters, options):
    """Final letters from per-option verdicts. supported -> selected; contradicted -> not selected, except that a
    draft option is only dropped on positive evidence (absence-only evidence keeps it); unverifiable or no verdict
    -> the draft's choice for that option."""
    chosen, kept = [], []
    for x in options:
        v, ev = verdicts.get(x, ('unverifiable', ''))
        if v == 'supported':
            chosen.append(x)
        elif v == 'contradicted':
            if x in draft_letters and (not ev or ABSENCE_EVIDENCE.search(ev)):
                chosen.append(x); kept.append(x)
        elif x in draft_letters:
            chosen.append(x)
    return (', '.join(chosen) if chosen else 'None'), kept


if lagent is not None:
    from lagent.agents.react import ReActProtocol

    class LenientReActProtocol(ReActProtocol):
        """ReAct parsing that also takes a bare answer line ("A, C", "None")
        as the final answer when the model leaves out the finish tag, instead
        of spending a turn on a format error."""

        def parse(self, message, action_executor):
            thought, action, action_input = super().parse(
                message, action_executor)
            if action not in getattr(action_executor, 'actions', {}) and action not in (
                    action_executor.finish_action.name,):
                call = (json_tool_call(message, set(getattr(action_executor, 'actions', {})))
                        or infer_tool_from_args(message, getattr(action_executor, 'actions', {})))
                if call:  # the model wrote its own JSON tool-call form instead of "Action: name / Action Input: {...}"
                    return (thought,) + call
            if action == action_executor.no_action.name:
                lines = [l.strip() for l in message.splitlines() if l.strip()]
                if lines and ANSWER_LINE.match(lines[-1]):
                    return (thought, action_executor.finish_action.name,
                            lines[-1])
                if len(parse_verdicts(message)) >= 2:  # per-option verdicts without the finish tag
                    return (thought, action_executor.finish_action.name, message)
            return thought, action, action_input


FORCE_ANSWER_PROMPT = (
    'You have no tool calls left. Using the attached frames and the tool '
    'results above, give your final answer now, in exactly this format:\n'
    'Final Answer: <the letters of all fully correct options, comma-separated, '
    'or None>')

# draft_first: the model first answers from the files alone (no tools, no ReAct
# prompt); the agent loop then verifies that answer.
DRAFT_PROMPT = (
    '\n\nFor this first answer no tools are available: answer from the attached '
    'frames alone. Reply with only the letters (or None).')
DRAFT_INTRO = 'The following {n} images are attached, in order.'
VERIFY_PROMPT = (
    '\n\nA first-pass answer, given from the frames alone, is: {draft}\n'
    'Verify it. For each option, check whether the evidence supports it, using '
    'the tools for anything the frames do not show clearly (short events, fine '
    'details, counts, instruments, measurements). Keep the first-pass answer '
    'unless a tool result or the frames give clear evidence that it is wrong, '
    'and then correct it. Give your final answer in the same format.')


class LagentAgent:
    """Agent wrapper for Lagent.

    https://github.com/InternLM/lagent.
    """
    is_api = True

    def __init__(self,
                 agent_type,
                 llm,
                 actions=None,
                 tool_server=None,
                 tool_meta=None,
                 all_tools=False,
                 use_frames=True,
                 use_video=False,
                 protocol=None,
                 multimodal=False,
                 fix_roles=False,
                 tool_images=False,
                 force_answer=False,
                 draft_first=False,
                 draft_prompt=DRAFT_PROMPT,
                 verify_prompt=VERIFY_PROMPT,
                 fallback_to_draft=False,
                 tool_context=None,
                 tool_question_end=None,
                 tool_context_options=False,
                 per_option_verdicts=False,
                 show_draft_to_agent=True,
                 blind_verify_prompt='',
                 force_answer_prompt=None,
                 draft_style='agent',
                 draft_intro=DRAFT_INTRO,
                 draft_query_end=None,
                 llm_max_out_len=None,
                 output_cleanup=OUTPUT_CLEANUPS,
                 **kwargs):
        _patch_lagent_action_executor_split()
        # multimodal=True: send the sample's images to the model itself (for
        # vision-language models), in addition to their paths for the tools.
        self.multimodal = multimodal
        # force_answer=True: if the turn limit is reached without a final
        # answer, ask once more for one instead of returning nothing.
        self.force_answer = force_answer
        # draft_first=True: answer-then-verify. The model first answers from
        # the files alone (no tools); the agent loop then gets that answer
        # (verify_prompt) and checks it with the tools. The draft is kept as a
        # step with meta type 'draft', so draft and final come from one run.
        self.draft_first = draft_first
        self.draft_prompt = draft_prompt
        self.verify_prompt = verify_prompt
        # fallback_to_draft=True (with draft_first): if the agent ends without a usable answer (empty, not an
        # answer line, or None while the draft was not None), its draft becomes the final answer. Kept as a step
        # with meta type 'fallback'.
        self.fallback_to_draft = fallback_to_draft
        # Question-aware tools: every tool that declares a `context` input gets it filled in automatically with
        # `tool_context` (what the task and inputs are) plus the current question, cut at `tool_question_end`
        # and, unless tool_context_options, before its "Options:" list. The agent never sees or writes it.
        self.tool_context = tool_context
        self.tool_question_end = tool_question_end
        self.tool_context_options = tool_context_options
        self._current_tool_context = None
        # per_option_verdicts=True: the agent ends with one verdict line per option (supported / contradicted /
        # unverifiable + evidence) and the final answer is computed by merge_verdicts(), not written by the agent.
        # show_draft_to_agent=False (with draft_first): the agent verifies without seeing its draft
        # (blind_verify_prompt is appended instead of verify_prompt); the draft is used only by merge_verdicts().
        self.per_option_verdicts = per_option_verdicts
        self.show_draft_to_agent = show_draft_to_agent
        self.blind_verify_prompt = blind_verify_prompt
        self.force_answer_prompt = force_answer_prompt or FORCE_ANSWER_PROMPT
        # draft_style='direct' (with draft_first): the draft gets exactly the no-tool baseline's input
        # (tools/rhexis/run_direct.py): one user message with draft_intro, the images, then the question cut at
        # draft_query_end (the tool hints after it are dropped). 'agent': the file-paths message, the full query
        # and draft_prompt.
        self.draft_style = draft_style
        self.draft_intro = draft_intro
        self.draft_query_end = draft_query_end
        llm = model_adapter(REGISTRY.build(llm), fix_roles=fix_roles,
                            tool_images=tool_images and multimodal, max_out_len=llm_max_out_len,
                            output_cleanup=tuple(output_cleanup or ()))
        agent_cfg = {'type': agent_type, 'llm': llm, **kwargs}

        tools = {}
        if actions is not None:
            for action in actions:
                action = REGISTRY.build(action)
                if isinstance(action, agentlego.tools.BaseTool):
                    action = action.to_lagent()
                tools[action.name] = action
        if tool_server is not None:
            from agentlego.tools.remote import RemoteTool
            for tool in RemoteTool.from_server(tool_server):
                tools[tool.name] = tool.to_lagent()
        if tool_meta is not None:
            metas = json.load(open(tool_meta, 'r'))
            for meta in metas.values():
                tool = DummyTool(meta).to_lagent()
                tools.setdefault(tool.name, tool)

        self.tools = tools
        # all_tools=True: the agent can call every tool of the tool server / tool_meta at every step, whatever the
        # sample's own `tools` list says (that list is exactly the gold trajectory's toolset in Final_CVPR_clean)
        self.all_tools = all_tools
        # use_frames=False: image resources (a clip's frame folder) are neither listed nor attached; the agent gets the
        # video / clip path only and picks its own frames with tools (images that tools return are still shown)
        self.use_frames = use_frames
        # use_video=True: the video / clip file itself goes to the model as a video_url part (vLLM samples its frames,
        # see --media-io-kwargs); needs vLLM started with --allowed-local-media-path
        global VIDEO_INPUT
        VIDEO_INPUT = use_video
        for tool in tools.values():
            self._add_context_input(tool)

        if protocol is not None:
            protocol = REGISTRY.build(protocol)
            agent_cfg['protocol'] = protocol

        from lagent import BaseAgent, ActionExecutor
        agent_cfg['action_executor'] = ActionExecutor(tools.values())
        self.agent: BaseAgent = REGISTRY.build(agent_cfg)

    def reset(self):
        pass

    def _add_context_input(self, action):
        """Hide a tool's `context` input from the agent and fill it in on every call."""
        desc = getattr(action, '_description', None)
        if not isinstance(desc, dict) or not any(
                p.get('name') == 'context' for p in desc.get('parameters', [])):
            return
        desc['parameters'] = [p for p in desc['parameters'] if p.get('name') != 'context']
        if 'required' in desc:
            desc['required'] = [r for r in desc['required'] if r != 'context']
        run = action.run

        def run_with_context(**kwargs):
            if self._current_tool_context and not kwargs.get('context'):
                kwargs['context'] = self._current_tool_context
            return run(**kwargs)

        action.run = run_with_context

    def _build_tool_context(self, query):
        if not isinstance(query, str):
            return self.tool_context
        question = query
        if self.tool_question_end and self.tool_question_end in question:
            question = question.split(self.tool_question_end, 1)[0]
        if not self.tool_context_options:
            question = question.split('\nOptions:', 1)[0]
        parts = [self.tool_context, 'The agent is answering: ' + question.strip()]
        return '\n'.join(p for p in parts if p)

    def _fallback(self, steps, draft):
        """Append the draft as the final answer if the agent ended without a usable one."""
        if not (self.fallback_to_draft and draft):
            return steps
        final = [s for s in steps if s.get('role') == 'assistant' and s.get('content')
                 and (s.get('meta') or {}).get('type') not in ('thought', 'draft', 'error')]
        answer = answer_line(final[-1]['content']) if final else None
        if answer is None:
            reason = 'no answer' if not final else 'not an answer line'
        elif answer.lower() == 'none' and (answer_line(draft) or '').lower() != 'none':
            reason = 'None'
        else:
            return steps
        return steps + [{'role': 'assistant', 'content': draft,
                         'meta': {'type': 'fallback', 'reason': reason}}]

    def gt_response(self, prompt):
        if 'CIReAct' in str(self.agent.__class__):
            gold = prompt
            prompt = f"""{self.agent._protocol.action['begin']} IPythonInterpreter
{self.agent._protocol.action_input['begin']} ```python\n{gold}\n```\n"""  # noqa
            action_input = dict(
                command=f"""```python\n{gold}\n```\n""",
                timeout=120,
            )
            response = self.agent._action_executor('IPythonInterpreter',
                                                   action_input)
            gt_response = dict(role='assistant', content=prompt)
            system_response = dict(
                role='system',
                content=self.agent._protocol.format_response(response))
            return [gt_response, system_response]
        else:
            gt_response = dict(role='assistant', content=prompt)
            return [gt_response]

    @property
    def template_parser(self):
        return self.agent._llm.template_parser

    @template_parser.setter
    def template_parser(self, value):
        self.agent._llm.template_parser = value

    def next_step(self, history, resources=None, stop=False):
        from lagent.schema import ActionReturn
        tools = []
        files = []
        if resources is not None:
            tools = list(self.tools.values()) if self.all_tools else [
                self.tools[item['name']] for item in resources
                if item['type'] == 'tool'
            ]
            files = [item for item in resources if item['type'] == 'file'
                     and (self.use_frames or item.get('filetype') != 'image')]

        action_executor = lagent.ActionExecutor(actions=tools)
        if stop:
            history = history + [{'role': 'user', 'content': 'Please summarize the chat history and give a final answer. Do not call any tools.'}]
        history = react_style_history(history, files, self.agent._protocol,
                                      self.multimodal)
        prompt = self.agent._protocol.format(chat_history=[],
                                             inner_step=history,
                                             action_executor=action_executor)
        response = self.agent._llm.chat(prompt)
        thought, action_name, action_input = self.agent._protocol.parse(
            response, action_executor)
        action: ActionReturn = action_executor(action_name, action_input)

        if action.type == action_executor.finish_action.name:
            return dict(role='assistant', content=action.format_result())
        else:
            msg = {'role': 'assistant'}
            args = action.args
            if action.errmsg is not None:
                msg['error'] = dict(type=action.state.name, msg=action.errmsg)
                # Handle fallback args
                args = args.get('inputs', args)
            function = dict(name=action.type, arguments=args)
            msg['tool_calls'] = [dict(type='function', function=function)]
            return msg

    def chat(self, query, memory=None, resources=None):
        tools = []
        files = []
        if resources is not None:
            tools = dict(self.tools) if self.all_tools else {
                item['name']: self.tools[item['name']]
                for item in resources if item['type'] == 'tool'
            }
            files = [item for item in resources if item['type'] == 'file'
                     and (self.use_frames or item.get('filetype') != 'image')]

        action_executor = self.agent._action_executor
        action_executor.actions = tools
        if memory is None:
            memory = []
            if files:
                memory.append(
                    files_message(files, self.multimodal, role='user'))
        self._current_tool_context = (
            self._build_tool_context(query)
            if self.tool_context is not None or self.tool_question_end is not None else None)
        options = option_letters(query)
        draft, draft_steps = None, []
        if self.draft_first:
            if self.draft_style == 'direct':
                images = image_files(files) if self.multimodal else []
                question = query.split(self.draft_query_end)[0] if self.draft_query_end else query
                draft_input = [dict(role='user', content=self.draft_intro.format(n=len(images)),
                                    images=images, text_after=question)]
            else:
                draft_input = memory + [
                    dict(role='user', content=query + self.draft_prompt)]
            try:
                response = self.agent._llm.chat(draft_input)
            except Exception as e:
                response = ''
                draft_steps.append({'role': 'assistant', 'meta': {'type': 'error'},
                                    'error': {'type': type(e).__name__, 'msg': str(e)}})
            draft = answer_line(response) or response.strip()[:300]
            draft_steps.append({'role': 'assistant', 'content': draft,
                                'meta': {'type': 'draft', 'raw': response}})
            if draft and self.show_draft_to_agent:  # no draft (failed call): the agent answers from scratch
                query = query + self.verify_prompt.format(draft=draft)
            elif not self.show_draft_to_agent:
                query = query + self.blind_verify_prompt
        memory.append(dict(role='user', content=query))

        try:
            agent_return = self.agent.chat(memory)
        except Exception as e:
            # Keep evaluation running even if tool execution crashes.
            steps = [
                {
                    'role': 'assistant',
                    'content': f'[LagentAgentError] {type(e).__name__}: {e}',
                    'error': {
                        'type': type(e).__name__,
                        'msg': str(e),
                    },
                    'meta': {'type': 'error'},
                }
            ]
            return self._fallback(draft_steps + steps, draft), memory

        steps = list(draft_steps)
        for action in agent_return.actions:
            # Insert model thought in order before each action/tool call
            thought = getattr(action, 'thought', None)
            if isinstance(thought, str) and thought.strip():
                steps.append({
                    'role': 'assistant',
                    'content': thought,
                    'meta': {'type': 'thought'}
                })
            if action.type == action_executor.finish_action.name:
                step = dict(role='assistant', content=action.format_result())
                steps.append(step)
            else:
                step = {'role': 'assistant'}
                args = action.args
                if action.errmsg is not None:
                    step['error'] = dict(type=action.state.name,
                                         msg=action.errmsg)
                    # Handle fallback args
                    args = args.get('inputs', args)
                function = dict(name=action.type, arguments=args)
                step['tool_calls'] = [dict(type='function', function=function)]
                steps.append(step)
                steps.append(dict(role='tool', content=action.result))

        finished = any(a.type == action_executor.finish_action.name
                       for a in agent_return.actions)
        if self.force_answer and not finished:
            protocol = self.agent._protocol
            history = memory + list(agent_return.inner_steps or []) + [
                dict(role='user', content=self.force_answer_prompt)]
            prompt = protocol.format(chat_history=[], inner_step=history,
                                     action_executor=action_executor)
            try:
                response = self.agent._llm.chat(prompt)
            except Exception as e:
                response = ''
                steps.append({'role': 'assistant', 'meta': {'type': 'error'},
                              'error': {'type': type(e).__name__, 'msg': str(e)}})
            answer = response.split(protocol.finish['begin'])[-1].strip()
            steps.append({'role': 'assistant', 'content': answer,
                          'meta': {'type': 'forced_answer'}})
        return self._fallback(self._verdict_answer(steps, draft, options), draft), memory

    def _verdict_answer(self, steps, draft, options):
        """per_option_verdicts: replace the agent's last message by the answer computed from its verdicts."""
        if not self.per_option_verdicts:
            return steps
        final = [s for s in steps if s.get('role') == 'assistant' and s.get('content')
                 and (s.get('meta') or {}).get('type') not in ('thought', 'draft', 'error')]
        verdicts = parse_verdicts(final[-1]['content']) if final else {}
        if not verdicts:
            return steps  # no verdict lines: the plain answer (or the fallback) is used
        a = answer_line(draft or '') or ''
        draft_letters = set() if a.lower() in ('', 'none') else {x.strip().upper() for x in a.split(',')}
        letters, kept = merge_verdicts(verdicts, draft_letters, options or sorted(verdicts))
        return steps + [{'role': 'assistant', 'content': letters,
                         'meta': {'type': 'verdict_answer',
                                  'verdicts': {k: list(v) for k, v in verdicts.items()},
                                  'kept_on_absence': kept}}]



FORCE_STOP_PROMPT_EN = (
    """You should directly give results based on history information."""  # noqa
)

FEWSHOT_INSTRUCTION = """\
You are a assistant who can utilize external tools.
{tool_description}
To use a tool, please response with the following format:
```
{thought} Think what you need to solve, do you need to use tools?
{action} The tool name, should be one of [{action_names}].
{action_input} The input to the tool that you want to use.
```
The tool will give you response after your response using the following format:
```
{response} the results after call the tool.
```
Therefore DO NOT generate tool response by yourself.

Also please follow the guidelines:
1. Always use code interpreter to solve the problem.
2. The generated codes should always in a markdown code block format.
3. The generated codes will be executed in an ipython manner and the results will be cached.
4. Your responded code should always be simple and only solves the problem in current step.

Begin!
"""  # noqa

PYTHON_INTERPRETER_DESCRIPTION = """\
It can run a Python code. The code must be a valid code that contains only python method, and the method' name must be 'solution' and returns a dict, which key is variable name. The libraries I recommend are sympy and scipy. the format is:
```python
# import packages
import xxx
def solution():
    # initialize some variables
    variable_names_with_real_meaning = xxx
    # middle steps
    mid_variable = func(mid_variable)
    # final answer
    final_answer = func(mid_variable)
    return final_answer
```"""  # noqa


class CodeAgent(LagentAgent):
    """Code Agent wrapper for Lagent."""

    def __init__(self, llm, **kwargs):
        from lagent import PythonInterpreter, ReAct
        from lagent.agents.react import ReActProtocol

        agent_type = kwargs.pop('agent_type', ReAct)
        max_turn = kwargs.pop('max_turn', 3)
        actions = kwargs.pop(
            'actions',
            [
                dict(type=PythonInterpreter,
                     description=PYTHON_INTERPRETER_DESCRIPTION),
            ],
        )
        protocol = kwargs.pop(
            'protocol',
            dict(
                type=ReActProtocol,
                call_protocol=FEWSHOT_INSTRUCTION,
                force_stop=FORCE_STOP_PROMPT_EN,
                finish=dict(role='FINISH', begin='Final Answer:', end='\n'),
            ),
        )
        super().__init__(agent_type=agent_type,
                         llm=llm,
                         actions=actions,
                         protocol=protocol,
                         max_turn=max_turn,
                         **kwargs)
