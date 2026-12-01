import json
import os
from pathlib import Path
from typing import List
import copy
import re

import numpy as np
from datasets.arrow_dataset import Dataset
from sentence_transformers import SentenceTransformer, util

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET

from .base import BaseDataset
from .phase_grading import grade_phase


def get_all_file_paths(directory: str) -> list:
    file_paths = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            file_path = os.path.join(root, file)
            file_paths.append(file_path)
    return file_paths


def organize_dialogs(sample: dict, path: str) -> List[dict]:
    dialogs = []
    # The original loader walked the whole dataset folder here once PER SAMPLE (get_all_file_paths) to learn which tool arguments are
    # files; on the 1,739-sample folder over the sshfs mount that took hours. One isfile() per argument is the same test.
    for item in sample['dialogs']:
        if item['role'] == 'tool':
            dialog = dict(
                role='tool',
                name=item['name'],
                content=item['content'],
            )
            dialogs.append(dialog)
        elif item['role'] == 'assistant' and 'tool_calls' in item.keys():
            dialog = copy.deepcopy(item)
            for name, value in dialog['tool_calls'][0]['function']['arguments'].items():
                if isinstance(value, str) and os.path.isfile(os.path.join(path, value)):
                    dialog['tool_calls'][0]['function']['arguments'][name] = os.path.join(path, value)
            dialogs.append(dialog)
        else:
            dialogs.append(item)

    return dialogs


@LOAD_DATASET.register_module()
class SurgentDataset(BaseDataset):
    """SURGENT benchmark."""

    @staticmethod
    def load(path: str, file: str = 'dataset.json'):
        # file: another question file in the same folder (e.g. dataset_subset200.json); media paths stay relative to path
        data_root = Path(path)
        data_file = data_root / file
        assert os.path.exists(data_file), f'Path {path} does not exist.'

        data = json.load(open(data_file))
        data_list = []
        for idx, item in data.items():
            idx = int(idx)
            tools = [
                dict(type='tool', name=tool['name']) for tool in item['tools']
            ]
            files = [
                dict(type='file',
                     filetype=file['type'],
                     path=str((data_root / file['path']).absolute()))
                for file in item['files']
            ]
            gt_answer = item['gt_answer']
            sample = {
                'dialogs': json.dumps(organize_dialogs(item, str(data_root.absolute()))),
                'resources': json.dumps(tools + files),
                'gt_answer': json.dumps(gt_answer)
            }
            data_list.append(sample)
        dataset = Dataset.from_list(data_list)

        return dataset


NLI_MODEL = 'MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'


class NLIAnswerScorer:
    """Subjective-answer scorer: right (1) if the answer matches ANY one reference, else wrong (0).

    Matching one reference: an NLI model (premise -> hypothesis: entailment / neutral / contradiction) finds
    entailment in at least one direction (answer => reference, or reference => answer) with p > threshold, and no
    contradiction with that same reference in either direction. References may hold different valid views, so a
    contradiction with another reference does not count against the answer. Both sides are written as
    "Question: <q> Answer: <text>" so short answers ("Yes.") are read in the context of the question.
    """

    def __init__(self, model=NLI_MODEL, threshold=0.5, device=None, batch_size=16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.threshold, self.batch_size = torch, threshold, batch_size
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.E, self.C = labels['entailment'], labels['contradiction']

    def _probs(self, pairs):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), self.batch_size):
                b = pairs[i:i + self.batch_size]
                enc = self.tok([p for p, _ in b], [h for _, h in b], truncation=True, max_length=512,
                               padding=True, return_tensors='pt').to(self.device)
                out += self.torch.softmax(self.model(**enc).logits, -1).tolist()
        return out

    def score(self, pred: str, refs: list, question: str = None):
        fmt = (lambda a: f'Question: {question} Answer: {a}') if question else (lambda a: a)
        refs = [r for r in refs if isinstance(r, str) and r.strip()]
        if not refs or not pred or not pred.strip():
            return 0
        pairs = [(fmt(pred), fmt(r)) for r in refs] + [(fmt(r), fmt(pred)) for r in refs]
        p = self._probs(pairs)
        n, t = len(refs), self.threshold
        for fw, bw in zip(p[:n], p[n:]):
            if max(fw[self.C], bw[self.C]) <= t and (fw[self.E] > t or bw[self.E] > t):
                return 1
        return 0


class RelaxedArgMatcher:
    """Argument match for one tool call that tolerates what exact matching cannot (surgical-video tools):

      video                      same path
      image (frame_NNN.jpg)      same folder, frame index within `frame_tol` (1 fps: 1 frame = 1 s); other images: same path
      start_time + end_time      the two windows overlap with IoU >= window_iou
      time                       within `time_tol` seconds
      bbox                       the two boxes overlap with IoU >= bbox_iou
      structure                  same word, ignoring case
      instruments / instrument   same set of names (comma-separated), ignoring case, order and `synonyms`
      query / event / attribute / text   NLI: entailment in either direction, no contradiction (`text_match`)
      anything else              equal (numbers compared as numbers)
    The call matches when every argument given on either side passes (`context` is ignored; an argument given on only
    one side is a mismatch, as in an exact match).
    """

    FREE_TEXT = ('query', 'event', 'attribute', 'text')
    INSTRUMENTS = ('instruments', 'instrument')

    def __init__(self, text_match, frame_tol=1, time_tol=1.0, window_iou=0.5, bbox_iou=0.5, synonyms=None):
        self.text_match = text_match          # (pred_text, gold_text) -> bool
        self.frame_tol, self.time_tol = frame_tol, time_tol
        self.window_iou, self.bbox_iou = window_iou, bbox_iou
        # {alias: canonical name}, e.g. {'utrata forceps': 'capsulorhexis forceps'}; to be agreed with the clinician
        self.synonyms = {k.lower().strip(): v.lower().strip() for k, v in (synonyms or {}).items()}

    @staticmethod
    def _num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _iou_1d(a, b):
        (a0, a1), (b0, b1) = sorted(a), sorted(b)
        inter = max(0.0, min(a1, b1) - max(a0, b0))
        union = max(a1, b1) - min(a0, b0)
        return inter / union if union > 0 else float(a0 == b0)   # two zero-length windows: equal or not

    @staticmethod
    def _box(v):
        nums = re.findall(r'-?\d+(?:\.\d+)?', str(v))
        return [float(x) for x in nums[:4]] if len(nums) >= 4 else None

    def _bbox_ok(self, p, g):
        p, g = self._box(p), self._box(g)
        if not p or not g:
            return False
        px0, px1 = sorted(p[0::2]); py0, py1 = sorted(p[1::2])
        gx0, gx1 = sorted(g[0::2]); gy0, gy1 = sorted(g[1::2])
        iw, ih = max(0.0, min(px1, gx1) - max(px0, gx0)), max(0.0, min(py1, gy1) - max(py0, gy0))
        inter = iw * ih
        union = (px1 - px0) * (py1 - py0) + (gx1 - gx0) * (gy1 - gy0) - inter
        return union > 0 and inter / union >= self.bbox_iou

    def _image_ok(self, p, g):
        p, g = os.path.normpath(str(p)), os.path.normpath(str(g))
        if p == g:
            return True
        fp, fg = re.search(r'frame_(\d+)\.\w+$', p), re.search(r'frame_(\d+)\.\w+$', g)
        return bool(fp and fg and os.path.dirname(p) == os.path.dirname(g)
                    and abs(int(fp.group(1)) - int(fg.group(1))) <= self.frame_tol)

    def _names(self, v):
        names = {n.strip().lower() for n in str(v).split(',') if n.strip()}
        return {self.synonyms.get(n, n) for n in names}

    def match(self, pred_args, gold_args) -> bool:
        if not isinstance(pred_args, dict) or not isinstance(gold_args, dict):
            return pred_args == gold_args
        clean = lambda d: {k: v for k, v in d.items() if v is not None and k != 'context'}
        p, g = clean(pred_args), clean(gold_args)
        if set(p) != set(g):
            return False
        if 'start_time' in g and 'end_time' in g:
            pw = [self._num(p['start_time']), self._num(p['end_time'])]
            gw = [self._num(g['start_time']), self._num(g['end_time'])]
            if None in pw or None in gw or self._iou_1d(pw, gw) < self.window_iou:
                return False
        for k, gv in g.items():
            pv = p[k]
            if k in ('start_time', 'end_time') and 'start_time' in g and 'end_time' in g:
                continue                                   # checked as a window above
            if k == 'video':
                ok = os.path.normpath(str(pv)) == os.path.normpath(str(gv))
            elif k == 'image':
                ok = self._image_ok(pv, gv)
            elif k in ('time', 'start_time', 'end_time'):   # a single time point
                a, b = self._num(pv), self._num(gv)
                ok = a is not None and b is not None and abs(a - b) <= self.time_tol
            elif k == 'bbox':
                ok = self._bbox_ok(pv, gv)
            elif k == 'structure':
                ok = str(pv).strip().lower() == str(gv).strip().lower()
            elif k in self.INSTRUMENTS:
                ok = self._names(pv) == self._names(gv)
            elif k in self.FREE_TEXT:
                ok = str(pv).strip().lower() == str(gv).strip().lower() or self.text_match(str(pv), str(gv))
            else:
                a, b = self._num(pv), self._num(gv)
                ok = (a == b) if a is not None and b is not None else pv == gv
            if not ok:
                return False
        return True


@ICL_EVALUATORS.register_module()
class SurgentEvaluator(BaseEvaluator):

    TOOL_TYPES = ('perception', 'operation', 'logic', 'creativity')

    def __init__(self, mode, tool_types=None, subjective='similarity', nli_model=NLI_MODEL,
                 nli_threshold=0.5, report_answer=True, arg_match='exact', arg_match_cfg=None) -> None:
        """tool_types: optional {category: [tool names]} for the per-category tool F1 of the end-to-end mode
        (reported as <category>_f1). None: the original four categories and tool names (p_f1, o_f1, l_f1, c_f1).
        Tools missing from the map are counted in `unmapped_gt_calls` / `unmapped_pred_calls` instead of crashing.

        Answers: objective questions (whitelist/blacklist gold) always use keyword-whitelist regex (0/1). Subjective questions
        (list of reference answers): subjective='similarity' is a sentence-embedding score (0-1);
        subjective='nli' is NLIAnswerScorer (0/1). answer_acc covers both; answer_acc_objective /
        answer_acc_subjective report each part.
        report_answer=False (step-by-step mode only): leave out the answer metrics. The final answer step still counts
        toward inst_align (an answer where the gold step is an answer); its content is not scored.
        arg_match (step-by-step arg_acc): 'exact' means arguments identical; 'relaxed' is RelaxedArgMatcher
        (arg_match_cfg: its frame_tol / time_tol / window_iou / bbox_iou / synonyms), free text compared by NLI."""
        assert mode in ['every', 'every_with_gt']
        assert subjective in ['similarity', 'nli']
        assert arg_match in ['exact', 'relaxed']
        assert report_answer or mode == 'every_with_gt', 'report_answer=False is for the step-by-step mode'
        self.mode = mode
        self.report_answer = report_answer
        self.arg_match = arg_match
        self._arg_matcher = None
        self._arg_match_cfg = dict(arg_match_cfg or {})
        self.tool_types = {c: list(names) for c, names in tool_types.items()} if tool_types else None
        self.subjective = subjective
        self._nli_cfg = dict(model=nli_model, threshold=nli_threshold)
        self._nli = None
        self._sentence_model = None

    @property
    def sentence_model(self):  # loaded on first use (NLI runs only need it for image-generation tool args)
        if self._sentence_model is None:
            self._sentence_model = SentenceTransformer('all-mpnet-base-v2')
        return self._sentence_model

    def _get_nli(self):
        if self._nli is None:
            self._nli = NLIAnswerScorer(**self._nli_cfg)
        return self._nli

    def args_match(self, pred_args, gold_args) -> bool:
        if self.arg_match == 'exact':
            return pred_args == gold_args
        if self._arg_matcher is None:
            self._arg_matcher = RelaxedArgMatcher(
                text_match=lambda p, g: bool(self._get_nli().score(p, [g])), **self._arg_match_cfg)
        return self._arg_matcher.match(pred_args, gold_args)

    def answer_score(self, pred: str, ref, question: str = None):
        """(score, kind) for one final answer; kind is 'objective' | 'subjective' | 'timeline' | 'comment'."""
        kind = self.answer_kind(ref)
        if kind in ('timeline', 'comment'):   # phase questions: the rule they were built with (phase_grading.py)
            return float(grade_phase(ref, pred)), kind
        if isinstance(ref, dict):
            return float(self.iscorrect(pred, ref)), 'objective'
        if self.subjective == 'nli':
            return float(self._get_nli().score(pred, ref, question)), 'subjective'
        return float(self.simscore(pred, ref)), 'subjective'

    @staticmethod
    def answer_kind(ref):
        """Which scorer a gold answer needs: whitelist/blacklist dict -> objective (regex), list of references ->
        subjective (NLI), {kind, ...} -> timeline, {comment, rules, ...} -> comment."""
        if isinstance(ref, dict):
            return 'timeline' if 'kind' in ref else ('comment' if 'rules' in ref else 'objective')
        return 'subjective'

    @staticmethod
    def _questions(test_set, n):
        """The first user turn of every sample (the question), or None when the test set is not given."""
        if test_set is None:
            return [None] * n
        qs = []
        for row in test_set:
            try:
                qs.append(next(d['content'] for d in json.loads(row['dialogs']) if d['role'] == 'user'))
            except Exception:
                qs.append(None)
        return qs

    @staticmethod
    def _answer_parts(counts):
        """answer_acc_<kind> and n_<kind>: objective / subjective always, timeline / comment when the data has them."""
        out = {}
        for kind in ('objective', 'subjective', 'timeline', 'comment'):
            n, s = counts[kind]
            if kind in ('timeline', 'comment') and not n:
                continue
            out[f'answer_acc_{kind}'] = s / n * 100 if n else 0
            out[f'n_{kind}'] = n
        return out

    def _categories(self):
        return tuple(self.tool_types) if self.tool_types else self.TOOL_TYPES

    def _tool_type(self, name: str):
        if self.tool_types:
            return next((c for c, names in self.tool_types.items() if name in names), 'none')
        return self.gettype(name)

    def bert_score(self, pred: str, gt: str) -> float:
        pred_emb = self.sentence_model.encode(pred, convert_to_tensor=True)
        gt_emb = self.sentence_model.encode(gt, convert_to_tensor=True)
        score = np.maximum(util.cos_sim(pred_emb, gt_emb).cpu().numpy(), 0)
        return score[0][0]

    @staticmethod
    def get_response_type(item):
        if 'tool_calls' in item:
            return 'tool', item['tool_calls'][0]['function']
        elif item['role'] == 'assistant':
            return 'answer', item['content']
        else:
            return 'tool_return', item['content']

    @staticmethod
    def iscorrect(pred: str, ref: dict):
        count = 0
        for aliases in ref['whitelist']:
            pattern = r'\b(?:' + '|'.join(re.escape(alias) for alias in aliases) + r')\b'
            if re.search(pattern, pred, re.IGNORECASE):
                count += 1
        if not ref['blacklist']:
            if count == len(ref['whitelist']):
                return True
        else:
            pattern_bk = r'\b(?:' + '|'.join(re.escape(alias) for aliases in ref['blacklist'] for alias in aliases) + r')\b'
            if count == len(ref['whitelist']) and not re.search(pattern_bk, pred, re.IGNORECASE):
                return True
        return False

    def simscore(self, pred: str, ref: list):
        max_score = 0
        for s in ref:
            score = self.bert_score(pred, s)
            if score > max_score:
                max_score = score
        return max_score
    
    @staticmethod
    def gettype(name: str):
        perception = ['OCR', 'ImageDescription', 'RegionAttributeDescription', 'TextToBbox']
        operation = ['DrawBox', 'AddText', 'GoogleSearch']
        logic = ['Calculator', 'Solver', 'Plot', 'MathOCR', 'CountGivenObject']
        creativity = ['TextToImage', 'ImageStylization']
        if name in perception:
            return 'perception'
        elif name in operation:
            return 'operation'
        elif name in logic:
            return 'logic'
        elif name in creativity:
            return 'creativity'
        else:
            return 'none'

    def score(self, predictions: list, references: list, gold: list, test_set=None):
        questions = self._questions(test_set, len(predictions))
        parts = {k: [0, 0.0] for k in ('objective', 'subjective', 'timeline', 'comment')}   # kind -> [questions, summed score]
        if self.mode == 'every_with_gt':
            total = {'tool': 0, 'answer': 0}
            metrics = {
                'inst_align': 0,
                'tool_acc': 0,
                'arg_acc': 0,
                'answer_acc': 0,
                'tool_call': 0,
                'tool_call_error': 0
            }
            for preds, gts, ref, question in zip(predictions, gold, references, questions):
                ref = json.loads(ref)
                if ref:
                    total['answer'] += 1
                    parts[self.answer_kind(ref)][0] += 1
                for pred, gt in zip(preds, gts):
                    pred_type, pred_ = self.get_response_type(pred)
                    gt_type, gt_ = self.get_response_type(gt)
                    if pred_type == gt_type and 'error' not in pred:
                        metrics['inst_align'] += 1
                    if gt_type == 'tool':
                        total['tool'] += 1
                    if pred_type == 'tool':
                        metrics['tool_call'] += 1
                        if 'error' in pred:
                            metrics['tool_call_error'] += 1
                    if pred_type == gt_type == 'tool' and pred_['name'] == gt_[
                            'name']:
                        metrics['tool_acc'] += 1
                        if self.args_match(pred_['arguments'], gt_['arguments']):
                            metrics['arg_acc'] += 1
                    elif pred_type == gt_type == 'answer' and self.report_answer:
                        if isinstance(ref, (dict, list)):
                            s, kind = self.answer_score(pred_, ref, question)
                            metrics['answer_acc'] += s
                            parts[kind][1] += s

            answer = dict(answer_acc=metrics['answer_acc'] / total['answer'] * 100,
                          **self._answer_parts(parts)) if self.report_answer else {}
            return dict(
                inst_align=metrics['inst_align'] / sum(total.values()) * 100,
                tool_acc=metrics['tool_acc'] / total['tool'] * 100,
                arg_acc=metrics['arg_acc'] / total['tool'] * 100,
                **answer,
                tool_call=metrics['tool_call'],
                tool_call_error=metrics['tool_call_error']
            )
        elif self.mode == 'every':
            cats = self._categories()
            total = {'all': 0, 'answer': 0, **{c: 0 for c in cats}}
            total_predict = {c: 0 for c in cats}
            precision = {c: 0 for c in cats}
            recall = {c: 0 for c in cats}
            f1 = {c: 0 for c in cats}
            metrics = {
                'answer_acc': 0, 'answer_acc_w_imggen': 0, 'tool_call': 0, 'tool_call_error': 0,
                **{c: 0 for c in cats}
            }
            unmapped = {'gt': 0, 'pred': 0}
            imagegen_tools = ['DrawBox', 'AddText', 'Plot', 'TextToImage', 'ImageStylization']
            for preds, gts, ref, question in zip(predictions, gold, references, questions):
                # breakpoint()
                ref = json.loads(ref)
                total['all'] += 1
                if ref:
                    total['answer'] += 1
                    parts[self.answer_kind(ref)][0] += 1
                pred_type, pred_answer = self.get_response_type(preds[0][-1])
                if ref and pred_type == 'answer' and pred_answer:
                    if isinstance(ref, (dict, list)):
                        score, kind = self.answer_score(pred_answer, ref, question)
                        metrics['answer_acc'] += score
                        metrics['answer_acc_w_imggen'] += score
                        parts[kind][1] += score
                # add imagegen to ansacc
                if not ref:
                    pred_imagegen = dict()
                    score = 1
                    for pred in preds[0]:
                        if 'tool_calls' in pred and 'error' not in pred:
                            tool_name = pred['tool_calls'][0]['function']['name']
                            tool_arg = pred['tool_calls'][0]['function']['arguments']
                            if tool_name in imagegen_tools:
                                pred_imagegen[tool_name] = tool_arg
                    for gt in gts[0]:
                        if 'tool_calls' in gt:
                            tool_name = gt['tool_calls'][0]['function']['name']
                            tool_arg = gt['tool_calls'][0]['function']['arguments']
                            if tool_name in imagegen_tools:
                                if tool_name not in pred_imagegen:
                                    score = 0
                                    break
                                else:
                                    score = score * self.bert_score(json.dumps(tool_arg), 
                                                        json.dumps(pred_imagegen[tool_name]))
                    metrics['answer_acc_w_imggen'] += score
              

                for pred in preds[0]:
                    if 'tool_calls' in pred:
                        metrics['tool_call'] += 1
                        if 'error' in pred:
                            metrics['tool_call_error'] += 1
                
                pred_tool_calls = []
                for pred in preds[0]:
                    if 'tool_calls' in pred:
                        tool_type = self._tool_type(pred['tool_calls'][0]['function']['name'])
                        if tool_type in total_predict:
                            total_predict[tool_type] += 1
                        else:
                            unmapped['pred'] += 1
                        pred_tool_calls.append(pred['tool_calls'][0]['function']['name'])
                for gt in gts[0]:
                    if 'tool_calls' in gt:
                        tool_type = self._tool_type(gt['tool_calls'][0]['function']['name'])
                        if tool_type not in cats:
                            unmapped['gt'] += 1
                            continue
                        total[tool_type] += 1
                        if gt['tool_calls'][0]['function']['name'] in pred_tool_calls:
                            metrics[tool_type] += 1
            for tool_type in f1.keys():
                precision[tool_type] = metrics[tool_type] / (total_predict[tool_type] + 1e-5)
                # Some subsets may contain 0 GT tool calls for a category.
                # In that case, define recall/f1 as 0 to avoid crashing.
                if total[tool_type] == 0:
                    recall[tool_type] = 0
                    f1[tool_type] = 0
                else:
                    recall[tool_type] = metrics[tool_type] / total[tool_type]
                    f1[tool_type] = 2 * precision[tool_type] * recall[tool_type] / (precision[tool_type] + recall[tool_type] + 1e-5)
            if self.tool_types:
                type_f1 = {f'{c}_f1': f1[c] * 100 for c in cats}
                type_f1.update(unmapped_gt_calls=unmapped['gt'], unmapped_pred_calls=unmapped['pred'])
            else:
                type_f1 = dict(p_f1=f1['perception'] * 100, o_f1=f1['operation'] * 100,
                               l_f1=f1['logic'] * 100, c_f1=f1['creativity'] * 100)
            return dict(
                answer_acc=(metrics['answer_acc'] / total['answer'] * 100) if total['answer'] else 0,
                **self._answer_parts(parts),
                answer_acc_w_imggen=metrics['answer_acc_w_imggen'] / total['all'] * 100,
                tool_call=metrics['tool_call'],
                tool_call_error=metrics['tool_call_error'],
                **type_f1,
                total_ansacc=metrics['answer_acc'],
                total_ansacc_wimggen=metrics['answer_acc_w_imggen']
            )
        else:
            raise NotImplementedError


@ICL_EVALUATORS.register_module()
class MedCTABenchEvaluator(SurgentEvaluator):
    """SurgentEvaluator for MedCTA.

    MedCTA whitelist aliases are often full sentences ending in punctuation
    (e.g. "... vein thrombosis."), where the trailing ``\\b`` of the regex
    can never match, so the reference answer fails to match itself. Use
    lookarounds instead: identical to ``\\b`` for aliases that start and end
    with a word character, and still correct for those that don't.
    """

    @staticmethod
    def iscorrect(pred: str, ref: dict):
        def alias_pattern(aliases):
            return r'(?<!\w)(?:' + '|'.join(re.escape(alias.strip()) for alias in aliases) + r')(?!\w)'

        count = 0
        for aliases in ref['whitelist']:
            if re.search(alias_pattern(aliases), pred, re.IGNORECASE):
                count += 1
        if count != len(ref['whitelist']):
            return False
        if ref['blacklist']:
            blacklist = [alias for aliases in ref['blacklist'] for alias in aliases]
            if re.search(alias_pattern(blacklist), pred, re.IGNORECASE):
                return False
        return True
