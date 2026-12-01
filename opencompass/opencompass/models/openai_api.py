import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Dict, List, Optional, Union

import jieba
import requests

from opencompass.registry import MODELS
from opencompass.utils.prompt import PromptList

from .base_api import BaseAPIModel

PromptType = Union[PromptList, str]
OPENAI_API_BASE = 'https://api.openai.com/v1/chat/completions'


def _image_data_url(path: str) -> str:
    """Base64 data URL for a local image file."""
    import base64
    import mimetypes
    mime = mimetypes.guess_type(path)[0] or 'image/jpeg'
    with open(path, 'rb') as f:
        data = base64.b64encode(f.read()).decode('ascii')
    return f'data:{mime};base64,{data}'


_FRAME_CACHE = {}


def _video_frames(path: str, n: int, _tries: int = 0):
    """n frames spread evenly over a video, as (seconds, jpeg data URL); for APIs that cannot read the video file.
    Frame i is taken at the middle of the i-th of n equal parts. Kept in memory per process (same video, same frames)."""
    key = (os.path.abspath(path), n)
    if key not in _FRAME_CACHE:
        import base64
        import cv2
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        out = []
        for i in range(n):
            idx = min(total - 1, int((i + 0.5) * total / n))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            scale = 768 / max(h, w)
            if scale < 1:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            out.append((idx / fps, 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')))
        cap.release()
        if not out and _tries < 4:   # a transient read failure (e.g. the sshfs data mount hiccuping): wait and read again instead of crashing the shard
            import time
            time.sleep(15 * (_tries + 1))
            return _video_frames(path, n, _tries + 1)
        assert out, f'no frames read from {path}'
        _FRAME_CACHE[key] = out
    return _FRAME_CACHE[key]


class BudgetExceeded(BaseException):
    """Not an Exception on purpose: the agent wrapper catches Exception per sample and would go on, one failed sample
    after another; this one stops the run (shard) instead."""


class SpendLimit:
    """API spend across all processes of a run: each reply's token usage is appended to a shared JSONL file, and a
    request is refused once the total reaches budget_usd (cached input counted at the full input price, to be safe)."""

    def __init__(self, log, budget_usd, price_in, price_out):
        self.log, self.budget, self.pin, self.pout = log, budget_usd, price_in, price_out
        os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)

    def spent(self):
        total = 0.0
        if os.path.exists(self.log):
            for line in open(self.log):
                try:
                    u = json.loads(line)
                except ValueError:
                    continue
                total += u['in'] * self.pin / 1e6 + u['out'] * self.pout / 1e6
        return total

    def check(self):
        spent = self.spent()
        if spent >= self.budget:
            raise BudgetExceeded(f'API budget reached: ${spent:.2f} of ${self.budget:.2f} (log {self.log}); stopping')

    def add(self, usage):
        if not isinstance(usage, dict):
            return
        rec = dict(t=round(time.time(), 1), **{
            'in': usage.get('input_tokens', usage.get('prompt_tokens', 0)) or 0,
            'out': usage.get('output_tokens', usage.get('completion_tokens', 0)) or 0,
            'cached': (usage.get('input_tokens_details') or {}).get('cached_tokens', 0) or 0,
            'reasoning': (usage.get('output_tokens_details') or {}).get('reasoning_tokens', 0) or 0})
        with open(self.log, 'a') as f:   # one short line per write: appends from several processes do not interleave
            f.write(json.dumps(rec) + '\n')


def _responses_payload(model, messages, max_out_len, temperature):
    """Chat messages -> OpenAI Responses API request.

    Used when openai_api_base ends with /responses (e.g. the WSE gateway,
    whose chat route rejects image content). Temperature is sent only when
    set explicitly, since some models accept only the default.
    """
    parts = {'text': 'input_text', 'image_url': 'input_image'}
    items = []
    for msg in messages:
        content = msg['content']
        if isinstance(content, list):
            content = [
                dict(type='input_image', image_url=p['image_url']['url'],
                     **({'detail': p['image_url']['detail']} if p['image_url'].get('detail') else {}))
                if p['type'] == 'image_url' else
                dict(type=parts.get(p['type'], p['type']), text=p['text'])
                for p in content
            ]
        items.append(dict(role=msg['role'], content=content))
    data = dict(model=model, input=items, max_output_tokens=max_out_len)
    if temperature is not None:
        data['temperature'] = temperature
    return data


def _responses_text(response):
    """Output text of a Responses API reply, or None if it has none."""
    if not isinstance(response, dict):
        return None
    if isinstance(response.get('output_text'), str):
        return response['output_text']
    output = response.get('output')
    if not isinstance(output, list):
        return None
    texts = [
        c.get('text', '') for o in output if o.get('type') == 'message'
        for c in o.get('content', []) if c.get('type') == 'output_text'
    ]
    return ''.join(texts) if texts else None


@MODELS.register_module()
class OpenAI(BaseAPIModel):
    """Model wrapper around OpenAI's models.

    Args:
        path (str): The name of OpenAI's model.
        max_seq_len (int): The maximum allowed sequence length of a model.
            Note that the length of prompt + generated tokens shall not exceed
            this value. Defaults to 2048.
        query_per_second (int): The maximum queries allowed per second
            between two consecutive calls of the API. Defaults to 1.
        retry (int): Number of retires if the API call fails. Defaults to 2.
        key (str or List[str]): OpenAI key(s). In particular, when it
            is set to "ENV", the key will be fetched from the environment
            variable $OPENAI_API_KEY, as how openai defaults to be. If it's a
            list, the keys will be used in round-robin manner. Defaults to
            'ENV'.
        org (str or List[str], optional): OpenAI organization(s). If not
            specified, OpenAI uses the default organization bound to each API
            key. If specified, the orgs will be posted with each request in
            round-robin manner. Defaults to None.
        meta_template (Dict, optional): The model's meta prompt
            template if needed, in case the requirement of injecting or
            wrapping of any meta instructions.
        openai_api_base (str): The base url of OpenAI's API. Defaults to
            'https://api.openai.com/v1/chat/completions'.
        mode (str, optional): The method of input truncation when input length
            exceeds max_seq_len. 'front','mid' and 'rear' represents the part
            of input to truncate. Defaults to 'none'.
        temperature (float, optional): What sampling temperature to use.
            If not None, will override the temperature in the `generate()`
            call. Defaults to None.
        **gen_params: Other keyword arguments for generation payload.
    """

    is_api: bool = True

    def __init__(self,
                 path: str = 'gpt-3.5-turbo',
                 max_seq_len: int = 4096,
                 query_per_second: int = 1,
                 rpm_verbose: bool = False,
                 retry: int = 2,
                 key: Union[str, List[str]] = 'ENV',
                 org: Optional[Union[str, List[str]]] = None,
                 meta_template: Optional[Dict] = None,
                 openai_api_base: str = OPENAI_API_BASE,
                 mode: str = 'none',
                 temperature: Optional[float] = None,
                 video_first: bool = False,
                 video_frames: int = 0,
                 image_detail: Optional[str] = None,
                 spend_limit: Optional[Dict] = None,
                 **gen_params):

        super().__init__(path=path,
                         max_seq_len=max_seq_len,
                         meta_template=meta_template,
                         query_per_second=query_per_second,
                         rpm_verbose=rpm_verbose,
                         retry=retry)
        import tiktoken
        self.tiktoken = tiktoken
        self.temperature = temperature
        assert mode in ['none', 'front', 'mid', 'rear']
        self.mode = mode
        # video_first=True: a video_url part goes BEFORE the text of its message (InternVL's vLLM template only inserts the
        # video placeholder in that order; with the text first vLLM rejects the request: 0 placeholders for 1 video)
        self.video_first = video_first
        # video_frames=N: send a video as N evenly spaced frames (images, with their times) instead of a file:// URL,
        # for APIs that cannot read files on this machine. image_detail: 'low' / 'high' for every image (OpenAI).
        self.video_frames, self.image_detail = video_frames, image_detail
        # spend_limit=dict(log=..., budget_usd=..., price_in=..., price_out=...) (prices per million tokens)
        self.spend = SpendLimit(**spend_limit) if spend_limit else None
        self.gen_params = gen_params

        if isinstance(key, str):
            key = os.getenv('OPENAI_API_KEY') if key == 'ENV' else key
            self.keys = [os.getenv('ALLES_API_KEY') if key == 'alles' else key]
        else:
            self.keys = key

        # record invalid keys and skip them when requesting API
        # - keys have insufficient_quota
        self.invalid_keys = set()

        self.key_ctr = 0
        if isinstance(org, str):
            self.orgs = [org]
        else:
            self.orgs = org
        self.org_ctr = 0
        self.url = openai_api_base
        self.path = path


    def _cut_at_stop(self, text: str) -> str:
        """Cut text at the first stop word.

        Some servers (lmdeploy) silently ignore stop words that are more
        than one token, e.g. "Response:", so apply them here as well.
        """
        stop = self.gen_params.get('stop') or []
        for word in [stop] if isinstance(stop, str) else stop:
            if word and word in text:
                text = text[:text.index(word)]
        return text

    def generate(
        self,
        inputs: List[str or PromptList],
        max_out_len: int = 512,
        temperature: float = 0.7,
    ) -> List[str]:
        """Generate results given a list of inputs.

        Args:
            inputs (List[str or PromptList]): A list of strings or PromptDicts.
                The PromptDict should be organized in OpenCompass'
                API format.
            max_out_len (int): The maximum length of the output.
            temperature (float): What sampling temperature to use,
                between 0 and 2. Higher values like 0.8 will make the output
                more random, while lower values like 0.2 will make it more
                focused and deterministic. Defaults to 0.7.

        Returns:
            List[str]: A list of generated strings.
        """
        if self.temperature is not None:
            temperature = self.temperature

        with ThreadPoolExecutor() as executor:
            results = list(
                executor.map(self._generate, inputs,
                             [max_out_len] * len(inputs),
                             [temperature] * len(inputs)))
        return results

    def _generate(self, input: str or PromptList, max_out_len: int,
                  temperature: float) -> str:
        """Generate results given a list of inputs.

        Args:
            inputs (str or PromptList): A string or PromptDict.
                The PromptDict should be organized in OpenCompass'
                API format.
            max_out_len (int): The maximum length of the output.
            temperature (float): What sampling temperature to use,
                between 0 and 2. Higher values like 0.8 will make the output
                more random, while lower values like 0.2 will make it more
                focused and deterministic.

        Returns:
            str: The generated string.
        """
        assert isinstance(input, (str, PromptList))

        # Context window selection.
        # Default to user-provided max_seq_len, and fall back to heuristics for
        # well-known OpenAI model name patterns.
        context_window = self.max_seq_len or 4096
        heuristic_window = 4096
        if '32k' in self.path:
            heuristic_window = 32768
        elif '16k' in self.path:
            heuristic_window = 16384
        elif 'gpt-4' in self.path:
            heuristic_window = 8192
        # Use the larger one so custom/OpenAI-compatible backends (e.g. Qwen)
        # don't get incorrectly capped at 4k.
        context_window = max(context_window, heuristic_window)

        # will leave 100 tokens as prompt buffer, triggered if input is str
        if isinstance(input, str) and self.mode != 'none':
            context_window = self.max_seq_len
            input = self.bin_trim(input, context_window - 100 - max_out_len)

        if isinstance(input, str):
            messages = [{'role': 'user', 'content': input}]
        else:
            messages = []
            for item in input:
                msg = {'content': item['prompt']}
                if item.get('images') or item.get('videos'):
                    # Multimodal message: text plus images as data URLs
                    # (OpenAI vision format, also accepted by LMDeploy/vLLM).
                    msg['content'] = [{'type': 'text', 'text': item['prompt']}]
                    detail = {'detail': self.image_detail} if self.image_detail else {}
                    msg['content'] += [{
                        'type': 'image_url',
                        'image_url': {'url': _image_data_url(path), **detail},
                    } for path in item['images']]
                    if self.video_frames:   # each video as N frames, preceded by a line with their times
                        video_parts = []
                        for path in item.get('videos') or []:
                            frames = _video_frames(path, self.video_frames)
                            video_parts.append({'type': 'text', 'text': (
                                f'Video {os.path.basename(path)}: {len(frames)} frames sampled evenly, at '
                                + ', '.join(f'{t:.1f}s' for t, _ in frames) + ' (in this order):')})
                            video_parts += [{'type': 'image_url', 'image_url': {'url': u, **detail}} for _, u in frames]
                    else:
                        # videos by file:// URL (vLLM --allowed-local-media-path), no base64 upload of the whole file
                        video_parts = [{
                            'type': 'video_url',
                            'video_url': {'url': 'file://' + os.path.abspath(path)},
                        } for path in item.get('videos') or []]
                    if self.video_first:
                        msg['content'] = video_parts + msg['content']
                    else:
                        msg['content'] += video_parts
                    if item.get('text_after'):  # text that follows the images
                        msg['content'].append({'type': 'text', 'text': item['text_after']})
                if item['role'] == 'HUMAN':
                    msg['role'] = 'user'
                elif item['role'] == 'BOT':
                    msg['role'] = 'assistant'
                elif item['role'] == 'SYSTEM':
                    msg['role'] = 'system'
                messages.append(msg)

        # Hold out 100 tokens due to potential errors in tiktoken calculation
        max_out_len = min(
            max_out_len, context_window - self.get_token_len(str(input)) - 100)
        if max_out_len <= 0:
            return ''

        max_num_retries = 0
        while max_num_retries < self.retry:
            if self.spend:
                self.spend.check()
            self.wait()

            with Lock():
                if len(self.invalid_keys) == len(self.keys):
                    raise RuntimeError('All keys have insufficient quota.')

                # find the next valid key
                while True:
                    self.key_ctr += 1
                    if self.key_ctr == len(self.keys):
                        self.key_ctr = 0

                    if self.keys[self.key_ctr] not in self.invalid_keys:
                        break

                key = self.keys[self.key_ctr]

            header = {
                'Authorization': f'Bearer {key}',
                'content-type': 'application/json',
                'alles-apin-token': key,
            }

            if self.orgs:
                with Lock():
                    self.org_ctr += 1
                    if self.org_ctr == len(self.orgs):
                        self.org_ctr = 0
                header['OpenAI-Organization'] = self.orgs[self.org_ctr]

            use_responses = self.url.rstrip('/').endswith('/responses')
            try:
                if use_responses:
                    data = _responses_payload(self.path, messages, max_out_len,
                                              self.temperature)
                else:
                    data = dict(
                        model=self.path,
                        messages=messages,
                        max_tokens=max_out_len,
                        n=1,
                        stop=None,
                        temperature=temperature,
                    )
                data = {**data, **self.gen_params}
                raw_response = requests.post(self.url,
                                             headers=header,
                                             data=json.dumps(data))
            except requests.ConnectionError:
                self.logger.error('Got connection error, retrying...')
                continue
            try:
                response = raw_response.json()
            except requests.JSONDecodeError:
                self.logger.error('JsonDecode error, got',
                                  str(raw_response.content))
                continue
            if self.spend and isinstance(response, dict):
                self.spend.add(response.get('usage'))
            if use_responses:
                text = _responses_text(response)
                if os.environ.get('SURGENT_LOG_REPLIES'):   # debug: every raw reply (or its error) appended to this file
                    with open(os.environ['SURGENT_LOG_REPLIES'], 'a') as _f:
                        _f.write(json.dumps(dict(t=time.time(), text=text, resp=None if text is not None else str(response)[:600]),
                                            ensure_ascii=False) + '\n')
                if text is not None:
                    return text.strip()
                self.logger.error('Find error message in response: ' +
                                  str(response)[:1000])
                if 'RPM_LIMITED' in str(response):   # gateway rate limit: wait and try again, it is not a failed attempt
                    time.sleep(30)
                    continue
                max_num_retries += 1
                # SURGENT_SOFT_FAIL=1: the model backend itself keeps failing on this request ("Failed to parse model output"):
                # after the retries are used up the reply counts as empty (a format failure for this step) instead of
                # crashing the whole shard.
                if (os.environ.get('SURGENT_SOFT_FAIL') and 'Failed to parse model output' in str(response)
                        and max_num_retries >= self.retry):
                    self.logger.error('Backend failed on this request after all retries: reply counted as empty')
                    return ''
                continue
            try:
                response = response.get('data', response)
                choice0 = response['choices'][0]
                message = choice0.get('message') or {}
                content = message.get('content')

                if isinstance(content, str):
                    return self._cut_at_stop(content).strip()

                # Some OpenAI-compatible backends return `content=None` for
                # tool calls or provide text in alternative fields.
                if content is None:
                    tool_calls = message.get('tool_calls')
                    if isinstance(tool_calls, list) and tool_calls:
                        tc0 = tool_calls[0]
                        function = tc0.get('function') if isinstance(tc0,
                                                                  dict) else None
                        if isinstance(function, dict):
                            name = function.get('name') or ''
                            arguments = function.get('arguments')
                            if isinstance(arguments, (dict, list)):
                                arguments = json.dumps(arguments,
                                                      ensure_ascii=False)
                            elif arguments is None:
                                arguments = ''
                            else:
                                arguments = str(arguments)
                            return f'Tool: {name}\nTool Input: {arguments}'

                    function_call = message.get('function_call')
                    if isinstance(function_call, dict) and function_call:
                        name = function_call.get('name') or ''
                        arguments = function_call.get('arguments')
                        if isinstance(arguments, (dict, list)):
                            arguments = json.dumps(arguments,
                                                  ensure_ascii=False)
                        elif arguments is None:
                            arguments = ''
                        else:
                            arguments = str(arguments)
                        return f'Tool: {name}\nTool Input: {arguments}'

                    for key in ('reasoning_content', 'reasoning', 'analysis',
                                'text'):
                        alt = message.get(key)
                        if isinstance(alt, str) and alt.strip():
                            return alt.strip()

                    alt_text = choice0.get('text')
                    if isinstance(alt_text, str) and alt_text.strip():
                        return alt_text.strip()
                    return ''

                if isinstance(content, (dict, list)):
                    return json.dumps(content, ensure_ascii=False).strip()
                return str(content).strip()
            except KeyError:
                if 'error' in response:
                    if response['error']['code'] == 'rate_limit_exceeded':
                        time.sleep(1)
                        self.logger.warn('Rate limit exceeded, retrying...')
                        continue
                    elif response['error']['code'] == 'insufficient_quota':
                        self.invalid_keys.add(key)
                        self.logger.warn(f'insufficient_quota key: {key}')
                        continue

                    self.logger.error('Find error message in response: ',
                                      str(response['error']))
            except TypeError:
                self.logger.error('Error response: ', str(response))
            max_num_retries += 1

        raise RuntimeError('Calling OpenAI failed after retrying for '
                           f'{max_num_retries} times. Check the logs for '
                           'details.')

    def get_token_len(self, prompt: str) -> int:
        """Get lengths of the tokenized string. Only English and Chinese
        characters are counted for now. Users are encouraged to override this
        method if more accurate length is needed.

        Args:
            prompt (str): Input string.

        Returns:
            int: Length of the input tokens
        """
        if self.path in self.tiktoken.model.MODEL_TO_ENCODING:
            enc = self.tiktoken.encoding_for_model(self.path)
        else:
            # Defaults to use the tokenizer of GPT-4
            enc = self.tiktoken.encoding_for_model('gpt-4')
        return len(enc.encode(prompt))

    def bin_trim(self, prompt: str, num_token: int) -> str:
        """Get a suffix of prompt which is no longer than num_token tokens.

        Args:
            prompt (str): Input string.
            num_token (int): The upper bound of token numbers.

        Returns:
            str: The trimmed prompt.
        """
        token_len = self.get_token_len(prompt)
        if token_len <= num_token:
            return prompt
        pattern = re.compile(r'[\u4e00-\u9fa5]')
        if pattern.search(prompt):
            words = list(jieba.cut(prompt, cut_all=False))
            sep = ''
        else:
            words = prompt.split(' ')
            sep = ' '

        l, r = 1, len(words)
        while l + 2 < r:
            mid = (l + r) // 2
            if self.mode == 'front':
                cur_prompt = sep.join(words[-mid:])
            elif self.mode == 'mid':
                cur_prompt = sep.join(words[:mid]) + sep.join(words[-mid:])
            elif self.mode == 'rear':
                cur_prompt = sep.join(words[:mid])

            if self.get_token_len(cur_prompt) <= num_token:
                l = mid  # noqa: E741
            else:
                r = mid

        if self.mode == 'front':
            prompt = sep.join(words[-l:])
        elif self.mode == 'mid':
            prompt = sep.join(words[:l]) + sep.join(words[-l:])
        elif self.mode == 'rear':
            prompt = sep.join(words[:l])
        return prompt

