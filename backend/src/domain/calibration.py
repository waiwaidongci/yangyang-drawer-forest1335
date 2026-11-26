"""测力计待校准场景下的返测交班计算。

背景：测力计校准尚未核定，留出评估段（按整批时间切分后的留出批次）的
推入力测读，每个段（即一个留出批次）存在两种候选偏差，同段总成共用同
一种偏差。已冻结的随机森林和验证阈值保持不变，只对推入力施加候选偏差
后重新评分，按各候选搭配重排返测顺序。
"""

import math
from dataclasses import dataclass, field
from itertools import product

from .chronology import Batch
from .forest import FOREST_SEED, TREE_COUNT, failure_scores, fit_forest
from .policy import parse_costs
from .records import MEASUREMENTS

FORCE_KEY = "push_force_n"
OPTION_A = "a"
OPTION_B = "b"
OPTIONS = (OPTION_A, OPTION_B)
# 运行设置中两种候选偏差的参数边界（等效牛）。
BIAS_LIMIT = 20.0
BIAS_STEP = 0.1
BIAS_DEFAULTS = (-1.0, 1.0)
BIAS_SETTINGS = [
    {"key": "force_bias_option_a", "label": "测力计候选偏差一（N）",
     "default": BIAS_DEFAULTS[0], "min": -BIAS_LIMIT, "max": BIAS_LIMIT, "step": BIAS_STEP},
    {"key": "force_bias_option_b", "label": "测力计候选偏差二（N）",
     "default": BIAS_DEFAULTS[1], "min": -BIAS_LIMIT, "max": BIAS_LIMIT, "step": BIAS_STEP},
]
# 与 policy.SETTINGS 合并后对外暴露的完整运行参数。
RUN_SETTINGS = [
    {"key": "miss_cost", "label": "漏报代价（等效工时分钟）", "default": 12, "min": 1, "max": 100, "step": 1},
    {"key": "retest_cost", "label": "误报代价（等效工时分钟）", "default": 3, "min": 1, "max": 100, "step": 1},
    *BIAS_SETTINGS,
]


@dataclass(frozen=True)
class Segment:
    """一个待校准段，对应留出段中的一个装配批次。"""

    segment_id: str
    batch_id: str
    first_measurement: str
    option_a_bias: float
    option_bias_bias: float
    rows: tuple[dict, ...]

    def bias_of(self, option: str) -> float:
        return self.option_a_bias if option == OPTION_A else self.option_bias_bias


@dataclass(frozen=True)
class CalibrationRecord:
    """晚到或先行到达的校准记录，对某一段的候选偏差作出核定。"""

    segment_id: str
    confirmed_option: str
    note: str
    created_at: str


@dataclass(frozen=True)
class ComboResult:
    """一套候选偏差搭配下的重排结果。"""

    key: str
    choices: tuple[str, ...]
    viable: bool
    ranking: tuple[dict, ...]


@dataclass
class CalibrationState:
    """校准交班的完整可持久化状态。"""

    run_id: int
    threshold: float | None
    segments: list[Segment]
    records: list[CalibrationRecord] = field(default_factory=list)
    dispatches: list[dict] = field(default_factory=list)

    def segment(self, segment_id: str) -> Segment | None:
        return next((item for item in self.segments if item.segment_id == segment_id), None)

    def viable_choices(self) -> list[tuple[str, ...]]:
        """根据已到校准记录筛掉不符的搭配，剩余搭配按段序稳定排列。"""
        confirmed = {record.segment_id: record.confirmed_option for record in self.records}
        choices = []
        for combo in product(OPTIONS, repeat=len(self.segments)):
            chosen = dict(zip((segment.segment_id for segment in self.segments), combo, strict=True))
            if all(chosen[segment_id] == option for segment_id, option in confirmed.items()):
                choices.append(combo)
        return choices

    def dispatched_ids(self) -> list[str]:
        ids: list[str] = []
        for dispatch in self.dispatches:
            ids.extend(item["id"] for item in dispatch["items"])
        return ids


def parse_bias_settings(settings: dict) -> tuple[float, float]:
    """读取运行设置中的两个候选偏差，未提供时使用默认值。"""
    if not isinstance(settings, dict):
        raise ValueError("返测设置须为键值对象")
    values = []
    for spec in BIAS_SETTINGS:
        raw = settings.get(spec["key"], spec["default"])
        if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
            raise ValueError(f'{spec["label"]}须为数字')
        try:
            value = float(raw)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f'{spec["label"]}须为有限数字') from exc
        if not math.isfinite(value) or not spec["min"] <= value <= spec["max"]:
            raise ValueError(f'{spec["label"]}须在 {spec["min"]} 到 {spec["max"]} N 之间')
        if abs(value / spec["step"] - round(value / spec["step"])) > 1e-9:
            raise ValueError(f'{spec["label"]}步进须为 {spec["step"]} N')
        values.append(round(value, 4))
    if values[0] == values[1]:
        raise ValueError("两种测力计候选偏差不能相同，否则无法构成待校准候选")
    return values[0], values[1]


def build_segments(holdout_batches: tuple[Batch, ...], bias_a: float, bias_bias: float) -> list[Segment]:
    return [
        Segment(
            segment_id=f"S{index:02d}",
            batch_id=batch.batch_id,
            first_measurement=batch.first_measurement,
            option_a_bias=bias_a,
            option_bias_bias=bias_bias,
            rows=batch.rows,
        )
        for index, batch in enumerate(holdout_batches, 1)
    ]


def _adjusted_rows(segments: list[Segment], choices: tuple[str, ...]) -> list[dict]:
    """按搭配给同段件统一施加偏差，返回推入力调整后的全部留出件。"""
    adjusted = []
    for segment, option in zip(segments, choices, strict=True):
        bias = segment.bias_of(option)
        for row in segment.rows:
            updated = dict(row)
            updated[FORCE_KEY] = round(row[FORCE_KEY] + bias, 4)
            updated["_segment_id"] = segment.segment_id
            updated["_applied_bias"] = bias
            updated["_applied_option"] = option
            adjusted.append(updated)
    return adjusted


def _rank(rows: list[dict], scores: list[float], threshold: float | None) -> tuple[dict, ...]:
    ordered = sorted(
        zip(rows, scores, strict=True),
        key=lambda pair: (-pair[1], pair[0]["measured_at"], pair[0]["id"]),
    )
    return tuple(
        {
            "rank": position,
            "id": row["id"],
            "batch_id": row["batch_id"],
            "segment_id": row["_segment_id"],
            "measured_at": row["measured_at"],
            "raw_push_force_n": row[FORCE_KEY] - row["_applied_bias"],
            "adjusted_push_force_n": row[FORCE_KEY],
            "applied_option": row["_applied_option"],
            "applied_bias_n": row["_applied_bias"],
            "score": score,
            "action": "优先返测" if threshold is not None and score >= threshold else "常规末检",
        }
        for position, (row, score) in enumerate(ordered, 1)
    )


def combo_key(choices: tuple[str, ...]) -> str:
    return "".join(choices)


def evaluate_combos(
    forest, segments: list[Segment], threshold: float | None,
    viable_choices: list[tuple[str, ...]],
) -> list[ComboResult]:
    """对全部 2^k 种搭配评分排序；被校准记录排除的搭配只保留标记。"""
    viable = {combo_key(choices): choices for choices in viable_choices}
    results = []
    for choices in product(OPTIONS, repeat=len(segments)):
        key = combo_key(choices)
        if key not in viable:
            results.append(ComboResult(key=key, choices=choices, viable=False, ranking=()))
            continue
        rows = _adjusted_rows(segments, choices)
        scores = failure_scores(forest, rows)
        results.append(ComboResult(
            key=key, choices=choices, viable=True, ranking=_rank(rows, scores, threshold),
        ))
    return results


def common_prefix_length(rankings: list[tuple[dict, ...]]) -> int:
    """各搭配顺序完全相同的最长前缀件数。"""
    if not rankings:
        return 0
    prefix = 0
    for positions in zip(*rankings, strict=False):
        identifiers = {item["id"] for item in positions}
        if len(identifiers) != 1:
            break
        prefix += 1
    return prefix


def next_dispatch_candidates(
    results: list[ComboResult], dispatched_ids: list[str],
) -> tuple[list[dict], int]:
    """返回当前可发件（共同前缀中尚未发出的部分）和共同前缀长度。"""
    viable = [result.ranking for result in results if result.viable]
    prefix_length = common_prefix_length(viable)
    if prefix_length == 0:
        return [], 0
    sent = set(dispatched_ids)
    head = viable[0]
    candidates = [dict(item) for item in head[:prefix_length] if item["id"] not in sent]
    return candidates, prefix_length


def rebuild_frozen_basis(training_rows: list[dict], validation_rows: list[dict], settings: dict):
    """用与原运行相同的种子和数据重放冻结森林，并复核验证阈值。

    校准只允许改变推入力测读，模型与阈值必须沿用留出评估时冻结的版本，
    因此这里以同一固定种子重新拟合，保证逐件得分与原运行一致。
    """
    forest = fit_forest(training_rows)
    costs = parse_costs(settings)
    from .policy import select_threshold

    decision = select_threshold(failure_scores(forest, validation_rows),
                                [row["failed"] for row in validation_rows], costs)
    return forest, decision.chosen.threshold


def basis_summary(state: CalibrationState) -> dict:
    """一次发单依据的可核对摘要。"""
    viable = state.viable_choices()
    return {
        "run_id": state.run_id,
        "forest_seed": FOREST_SEED,
        "tree_count": TREE_COUNT,
        "threshold": state.threshold,
        "segment_count": len(state.segments),
        "candidate_combo_total": 2 ** len(state.segments),
        "viable_combo_count": len(viable),
        "viable_combo_keys": [combo_key(choices) for choices in viable],
        "calibration_records": [
            {
                "segment_id": record.segment_id,
                "confirmed_option": record.confirmed_option,
                "note": record.note,
                "created_at": record.created_at,
            }
            for record in state.records
        ],
        "segments": [
            {
                "segment_id": segment.segment_id,
                "batch_id": segment.batch_id,
                "first_measurement": segment.first_measurement,
                "option_a_bias_n": segment.option_a_bias,
                "option_b_bias_n": segment.option_bias_bias,
                "rows": len(segment.rows),
            }
            for segment in state.segments
        ],
        "measurement_feature": MEASUREMENTS[FORCE_KEY][0],
    }
