# Final CVPR eval data: the clinician-verified rhexis open questions (data/Final_CVPR_clean/rhexis, dataset.json built by
# tools/final_cvpr/build_dataset.py), scored exactly like GTA in both of its modes:
#   final_rhexis_step  every_with_gt  step-by-step: at each gold step the agent gets the gold history and predicts the
#                                     next step -> inst_align, tool_acc, arg_acc (relaxed match; no answer_acc:
#                                     answers are scored end-to-end only)
#   final_rhexis_end   every          end-to-end: the agent runs alone -> answer_acc, tool-selection F1 per category
# Final answer accuracy (answer_acc) = (objective right + subjective right) / all questions x 100, each question 0 or 1:
#   objective  (whitelist/blacklist gold, 124): GTA's regex, unchanged
#   subjective (list of reference answers, 452): NLI (DeBERTa-v3-large NLI) instead of GTA's embedding similarity:
#              right if the answer matches ANY one reference (entailment in either direction, no contradiction
#              with that reference); references can be different valid views.
# answer_acc_objective / answer_acc_subjective give the two parts.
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


final_rhexis_datasets = [
    dict(
        abbr="final_rhexis_step",
        type=GTABenchDataset,
        path="data/Final_CVPR_clean/rhexis",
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
        abbr="final_rhexis_end",
        type=GTABenchDataset,
        path="data/Final_CVPR_clean/rhexis",
        reader_cfg=_reader_cfg,
        infer_cfg=_infer_cfg('every'),
        eval_cfg=dict(evaluator=dict(type=GTABenchEvaluator, mode='every', tool_types=SURGICAL_TOOL_TYPES,
                                     subjective='nli')),
    ),
]
