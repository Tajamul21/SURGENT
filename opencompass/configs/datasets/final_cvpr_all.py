# Final CVPR eval on the WHOLE dataset: data/Final_CVPR_clean/all (1,739 questions, one dataset.json; built by
# tools/final_cvpr/build_all.py), scored like GTA in both of its modes (same two datasets as final_cvpr_rhexis.py, other path):
#   final_all_step  every_with_gt  step-by-step -> inst_align, tool_acc, arg_acc (relaxed match), answer_acc (Summ.)
#   final_all_end   every          end-to-end   -> answer_acc, tool-selection F1 per category
# Three kinds of questions, keys < 1000 rhexis (593), 1000-1999 phase_comment (349), >= 2000 phase_timeline (797). Final
# answer accuracy (answer_acc) = right / all questions x 100, each question 0 or 1, scored by what its gold answer is:
#   objective  (rhexis {whitelist, blacklist}): GTA's regex          answer_acc_objective
#   subjective (rhexis list of references):      NLI (any reference)  answer_acc_subjective
#   timeline   ({kind, answer, tolerance}):      the rule the question was built with (step name, number, time window,
#                                                count, choice; opencompass/datasets/phase_grading.py)   answer_acc_timeline
#   comment    ({comment, rules}):               answer matches every regex of its rules                  answer_acc_comment
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.openicl.icl_inferencer import AgentInferencer

from opencompass.datasets.gta_bench import GTABenchDataset, GTABenchEvaluator

# Tool categories for the end-to-end per-category F1 (GTA's own four only know GTA's tool names), final (2026-11-03).
# Grouped by the question a tool answers. Changing this needs only a re-score (-m eval -r <run dir>), not new inference.
SURGICAL_TOOL_TYPES = dict(
    temporal=['TemporalGrounding', 'EventDetection', 'PhaseRecognition', 'KeyFrame', 'VideoClip'],          # when
    perception=['VideoDescription', 'RegionAttributeDescription', 'ImageDescription', 'OCR', 'VideoOCR'],   # what
    spatial=['InstrumentDetection', 'AnatomySegmentation', 'DrawBox'],                                     # where
    measurement=['Measure', 'MotionAnalysis', 'ToolTracking', 'CountGivenObject', 'Calculator'],           # how much
    knowledge=['PubMedSearch', 'GoogleSearch'],    # outside knowledge; no gold calls in the final set -> report "-"
)

_reader_cfg = dict(
    input_columns=["dialogs", "resources"],
    output_column="gt_answer",
    train_split='test',
    test_split='test')


def _infer_cfg(mode):
    return dict(
        prompt_template=dict(type=PromptTemplate, template="""{questions}"""),
        retriever=dict(type=ZeroRetriever),
        inferencer=dict(type=AgentInferencer, infer_mode=mode),
    )


final_all_datasets = [
    dict(
        abbr="final_all_step",
        type=GTABenchDataset,
        path="data/Final_CVPR_clean/all",
        reader_cfg=_reader_cfg,
        infer_cfg=_infer_cfg('every_with_gt'),
        # answer_acc here is GTA's SummAcc: the answer written after all the gold tool outputs, scored as in the
        # end-to-end mode (regex for objective, NLI for subjective). arg_acc = relaxed argument match
        # (RelaxedArgMatcher in gta_bench.py): frames within 1 s, time windows / boxes IoU >= 0.5, instrument names
        # as sets, free text by NLI.
        eval_cfg=dict(evaluator=dict(type=GTABenchEvaluator, mode='every_with_gt', report_answer=True,
                                     subjective='nli', arg_match='relaxed',
                                     arg_match_cfg=dict(frame_tol=1, time_tol=1.0, window_iou=0.5, bbox_iou=0.5,
                                                        synonyms={}))),   # instrument synonyms: from the clinician
    ),
    dict(
        abbr="final_all_end",
        type=GTABenchDataset,
        path="data/Final_CVPR_clean/all",
        reader_cfg=_reader_cfg,
        infer_cfg=_infer_cfg('every'),
        eval_cfg=dict(evaluator=dict(type=GTABenchEvaluator, mode='every', tool_types=SURGICAL_TOOL_TYPES,
                                     subjective='nli')),
    ),
]
