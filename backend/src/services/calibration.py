"""测力计校准与交班的编排服务：持久化、并发互斥和发单幂等。"""

import json
import threading
from dataclasses import asdict

from fastapi import HTTPException

from src.constants.workflow import RunStatus
from src.domain import calibration as domain
from src.domain.chronology import batch_rows, partition_batches
from src.domain.records import normalize_rows
from src.models.calibration import CalibrationCase
from src.models.run import Run
from src.services.catalog import get_dataset
from src.utils.time import utc_stamp

# 单机 SQLite 部署下，校准与交班并发时用进程锁保证一次发单只取一套校准依据。
# 数据库事务再保证状态写入的原子性与可恢复性。
_CASE_LOCK = threading.RLock()


class CalibrationConflict(RuntimeError):
    """校准记录与已有依据冲突，当前已无可行搭配。"""


def _serialize(state: domain.CalibrationState) -> str:
    payload = asdict(state)
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _deserialize(raw: str) -> domain.CalibrationState:
    payload = json.loads(raw)
    segments = [domain.Segment(**item) for item in payload["segments"]]
    records = [domain.CalibrationRecord(**item) for item in payload["records"]]
    state = domain.CalibrationState(
        run_id=payload["run_id"],
        threshold=payload["threshold"],
        segments=segments,
        records=records,
        dispatches=list(payload["dispatches"]),
    )
    return state


def _load(session, run_id: int) -> domain.CalibrationState | None:
    case = session.get(CalibrationCase, run_id)
    return _deserialize(case.state) if case else None


def _save(session, run_id: int, state: domain.CalibrationState, actor_id: int, created_at: str | None = None):
    case = session.get(CalibrationCase, run_id)
    if case is None:
        case = CalibrationCase(run_id=run_id, created_by=actor_id,
                               created_at=created_at or utc_stamp(), state=_serialize(state))
        session.add(case)
    else:
        case.state = _serialize(state)


def _frozen_basis(session, run: Run):
    """重放该运行的整批切分与冻结森林，返回留出段和原验证阈值。"""
    dataset = get_dataset(session, run.dataset_id)
    partition = partition_batches(normalize_rows(dataset.rows))
    training = batch_rows(partition.training)
    validation = batch_rows(partition.validation)
    forest, threshold = domain.rebuild_frozen_basis(training, validation, run.settings)
    return partition, forest, threshold


def _threshold_from_run(run: Run):
    for table in run.result.get("tables", []):
        if table.get("key") == "threshold_audit":
            for row in table["rows"]:
                if row.get("selected") == "是":
                    return None if row.get("rule") == "全不标记" else row["threshold"]
    raise LookupError("运行结果缺少验证阈值审计，无法建立校准交班")


def ensure_case(session, run_id: int, actor) -> domain.CalibrationState:
    """读取或首次建立校准交班案例。建立后段定义与候选偏差即冻结。"""
    with _CASE_LOCK:
        run = session.get(Run, run_id)
        if run is None or run.status != RunStatus.COMPLETED or run.result is None:
            raise LookupError("找不到已完成的运行，无法建立校准交班")
        state = _load(session, run_id)
        if state is not None:
            return state
        bias_a, bias_b = domain.parse_bias_settings(run.settings)
        partition, _forest, rebuilt_threshold = _frozen_basis(session, run)
        frozen_threshold = _threshold_from_run(run)
        if rebuilt_threshold != frozen_threshold:
            raise HTTPException(500, "冻结阈值重放不一致，已阻止建立校准交班")
        segments = domain.build_segments(partition.holdout, bias_a, bias_b)
        state = domain.CalibrationState(
            run_id=run_id, threshold=frozen_threshold, segments=segments,
        )
        _save(session, run_id, state, actor.id)
        session.commit()
        return state


def _combo_results(forest, state: domain.CalibrationState) -> list[domain.ComboResult]:
    return domain.evaluate_combos(forest, state.segments, state.threshold, state.viable_choices())


def overview(session, run_id: int, actor) -> dict:
    state = ensure_case(session, run_id, actor)
    run = session.get(Run, run_id)
    _partition, forest, _threshold = _frozen_basis(session, run)
    results = _combo_results(forest, state)
    dispatched = state.dispatched_ids()
    candidates, prefix_length = domain.next_dispatch_candidates(results, dispatched)
    return {
        **domain.basis_summary(state),
        "common_prefix_length": prefix_length,
        "dispatched_count": len(dispatched),
        "dispatched_ids": dispatched,
        "next_dispatch_count": len(candidates),
        "next_dispatch_ids": [item["id"] for item in candidates],
        "combos": [
            {
                "key": result.key,
                "choices": dict(zip(
                    (segment.segment_id for segment in state.segments), result.choices, strict=True,
                )),
                "viable": result.viable,
                "ranking": [
                    {key: item[key] for key in (
                        "rank", "id", "segment_id", "applied_option", "applied_bias_n",
                        "adjusted_push_force_n", "score", "action",
                    )}
                    for item in result.ranking
                ],
            }
            for result in results
        ],
        "dispatches": list(state.dispatches),
    }


def add_calibration(session, run_id: int, payload, actor) -> dict:
    """登记一条校准记录：只排除与核定不符的搭配，不改动已发件。"""
    with _CASE_LOCK:
        state = ensure_case(session, run_id, actor)
        segment = state.segment(payload.segment_id)
        if segment is None:
            raise ValueError(f"段 {payload.segment_id} 不在本次校准范围内")
        if payload.confirmed_option not in domain.OPTIONS:
            raise ValueError("核定候选只能是 a 或 b")
        for record in state.records:
            if record.segment_id == payload.segment_id:
                if record.confirmed_option != payload.confirmed_option:
                    raise ValueError(
                        f"段 {payload.segment_id} 已核定为候选 {record.confirmed_option}，"
                        "不能改为另一候选"
                    )
                raise HTTPException(409, f"段 {payload.segment_id} 的校准记录已存在，判定一致，未产生新排除")
        before = {domain.combo_key(choices) for choices in state.viable_choices()}
        record = domain.CalibrationRecord(
            segment_id=payload.segment_id,
            confirmed_option=payload.confirmed_option,
            note=payload.note,
            created_at=utc_stamp(),
        )
        state.records.append(record)
        after = {domain.combo_key(choices) for choices in state.viable_choices()}
        if not after:
            state.records.pop()
            raise CalibrationConflict(
                f"段 {payload.segment_id} 核定为候选 {payload.confirmed_option} 后没有任何搭配成立，"
                "请核对校准记录"
            )
        _save(session, run_id, state, actor.id)
        session.commit()
        return {
            "segment_id": record.segment_id,
            "confirmed_option": record.confirmed_option,
            "excluded_combo_keys": sorted(before - after),
            "viable_combo_keys": sorted(after),
            "created_at": record.created_at,
        }


def dispatch(session, run_id: int, payload, actor) -> dict:
    """按当前一套校准依据发单：共同前缀内未发件一次性发出，重试不重复发单。"""
    idem_key = (payload.idempotency_key or "").strip() or None
    with _CASE_LOCK:
        state = ensure_case(session, run_id, actor)
        if idem_key is not None:
            for prior in state.dispatches:
                if prior["idempotency_key"] == idem_key:
                    return {"replayed": True, "dispatch": prior}
        run = session.get(Run, run_id)
        _partition, forest, _threshold = _frozen_basis(session, run)
        results = _combo_results(forest, state)
        candidates, prefix_length = domain.next_dispatch_candidates(results, state.dispatched_ids())
        basis = domain.basis_summary(state)
        if not candidates:
            return {
                "replayed": False,
                "dispatch": None,
                "reason": "各可行搭配在当前共同前缀之外出现顺序分歧，或共同前缀件已全部发出，停止发单",
                "basis": basis,
            }
        sequence_start = len(state.dispatched_ids()) + 1
        items = []
        for offset, item in enumerate(candidates):
            entry = dict(item)
            entry["dispatch_sequence"] = sequence_start + offset
            items.append(entry)
        record = {
            "dispatch_id": len(state.dispatches) + 1,
            "idempotency_key": idem_key,
            "created_at": utc_stamp(),
            "created_by": actor.id,
            "common_prefix_length": prefix_length,
            "viable_combo_keys": basis["viable_combo_keys"],
            "threshold": state.threshold,
            "basis": basis,
            "items": items,
        }
        state.dispatches.append(record)
        _save(session, run_id, state, actor.id)
        session.commit()
        return {"replayed": False, "dispatch": record}
