"""测力计校准交班的领域纯函数测试。"""

import pytest

from src.domain import calibration as cal
from src.domain.chronology import batch_rows, partition_batches
from src.domain.fixtures import demo_rows
from src.domain.forest import failure_scores, fit_forest
from src.domain.policy import parse_costs, select_threshold
from src.domain.records import normalize_rows


@pytest.fixture(scope="module")
def basis():
    rows = normalize_rows(demo_rows())
    partition = partition_batches(rows)
    training = batch_rows(partition.training)
    validation = batch_rows(partition.validation)
    forest = fit_forest(training)
    costs = parse_costs({"miss_cost": 12, "retest_cost": 3})
    decision = select_threshold(
        failure_scores(forest, validation), [row["failed"] for row in validation], costs
    )
    segments = cal.build_segments(partition.holdout, -1.0, 1.0)
    return forest, decision.chosen.threshold, segments, partition


def test_segment_count_matches_holdout_batches(basis):
    forest, threshold, segments, partition = basis
    assert len(segments) == len(partition.holdout) == 4
    assert [segment.batch_id for segment in segments] == [
        batch.batch_id for batch in partition.holdout
    ]
    assert all(len(segment.rows) == 12 for segment in segments)


def test_all_sixteen_combos_ranked_and_each_shares_one_bias_per_segment(basis):
    forest, threshold, segments, _ = basis
    results = cal.evaluate_combos(forest, segments, threshold, cal.CalibrationState(
        run_id=1, threshold=threshold, segments=segments,
    ).viable_choices())
    assert len(results) == 16
    assert [result.key for result in results] == sorted(result.key for result in results)
    for result in results:
        assert result.viable
        assert len(result.ranking) == 48
        ids = [item["id"] for item in result.ranking]
        assert len(set(ids)) == 48
        for segment, option in zip(segments, result.choices, strict=True):
            bias = segment.bias_of(option)
            for item in result.ranking:
                if item["segment_id"] == segment.segment_id:
                    assert item["applied_bias_n"] == bias
                    assert item["applied_option"] == option


def test_common_prefix_is_unanimous_and_dispatch_stops_at_first_disagreement(basis):
    forest, threshold, segments, _ = basis
    state = cal.CalibrationState(run_id=1, threshold=threshold, segments=segments)
    results = cal.evaluate_combos(forest, segments, threshold, state.viable_choices())
    candidates, prefix_length = cal.next_dispatch_candidates(results, [])
    assert prefix_length == 1  # 默认 ±1 N 下首件一致、第二位即分歧
    rankings = [result.ranking for result in results]
    for position in range(prefix_length):
        assert len({ranking[position]["id"] for ranking in rankings}) == 1
    assert len({ranking[prefix_length]["id"] for ranking in rankings}) > 1
    assert [item["id"] for item in candidates] == [
        rankings[0][position]["id"] for position in range(prefix_length)
    ]


def test_dispatch_resumes_after_sent_prefix_and_never_repeats(basis):
    forest, threshold, segments, _ = basis
    state = cal.CalibrationState(run_id=1, threshold=threshold, segments=segments)
    results = cal.evaluate_combos(forest, segments, threshold, state.viable_choices())
    first, prefix_length = cal.next_dispatch_candidates(results, [])
    sent = [item["id"] for item in first]
    again, _ = cal.next_dispatch_candidates(results, sent)
    assert again == []  # 共同前缀件发完即停，不越过分歧位置


def test_calibration_record_only_excludes_inconsistent_combos(basis):
    forest, threshold, segments, _ = basis
    state = cal.CalibrationState(run_id=1, threshold=threshold, segments=segments)
    initial = {cal.combo_key(choice) for choice in state.viable_choices()}
    state.records.append(cal.CalibrationRecord("S01", "a", "首段核定", "2026-11-05T09:00:00+00:00"))
    after = {cal.combo_key(choice) for choice in state.viable_choices()}
    assert after == {key for key in initial if key.startswith("a")}
    assert initial - after == {key for key in initial if key.startswith("b")}
    state.records.append(cal.CalibrationRecord("S02", "b", "二段核定", "2026-11-05T09:05:00+00:00"))
    final = {cal.combo_key(choice) for choice in state.viable_choices()}
    assert final == {key for key in after if key[1] == "b"}


def test_late_calibration_can_grow_common_prefix_and_resume_dispatch(basis):
    forest, threshold, segments, _ = basis
    state = cal.CalibrationState(run_id=1, threshold=threshold, segments=segments)
    results = cal.evaluate_combos(forest, segments, threshold, state.viable_choices())
    first, initial_prefix = cal.next_dispatch_candidates(results, [])
    sent = [item["id"] for item in first]
    # 逐段核定，直到只剩唯一搭配，此时共同前缀应覆盖全部 48 件。
    for index, segment in enumerate(segments):
        state.records.append(cal.CalibrationRecord(
            segment.segment_id, "a", f"核定 {segment.segment_id}", "2026-11-05T09:00:00+00:00",
        ))
    assert len(state.viable_choices()) == 1
    resolved = cal.evaluate_combos(forest, segments, threshold, state.viable_choices())
    candidates, prefix_length = cal.next_dispatch_candidates(resolved, sent)
    assert prefix_length == 48
    remaining = [item["id"] for item in resolved[0].ranking if item["id"] not in sent]
    assert [item["id"] for item in candidates] == remaining
    # 补发接在已发件之后，不重复、不漏件。
    assert not {item["id"] for item in candidates} & set(sent)
    assert len(sent) + len(candidates) == 48


def test_same_bias_values_rejected():
    with pytest.raises(ValueError):
        cal.parse_bias_settings({"force_bias_option_a": 1.0, "force_bias_option_b": 1.0})


def test_bias_bounds_and_step():
    assert cal.parse_bias_settings({}) == (-1.0, 1.0)
    assert cal.parse_bias_settings({"force_bias_option_a": -0.5, "force_bias_option_b": 0.5}) == (-0.5, 0.5)
    # 0.1 步进下的常见取值不应被浮点误差误拒。
    assert cal.parse_bias_settings({"force_bias_option_a": 0.3, "force_bias_option_b": -0.7}) == (0.3, -0.7)
    for bad in ({"force_bias_option_a": 21.0}, {"force_bias_option_b": -21.0},
                {"force_bias_option_a": 0.12}):
        with pytest.raises(ValueError):
            cal.parse_bias_settings({**{"force_bias_option_a": -1.0,
                                        "force_bias_option_b": 1.0}, **bad})


def test_rebuilt_forest_reproduces_frozen_threshold(basis):
    forest, threshold, segments, partition = basis
    rebuilt_forest, rebuilt_threshold = cal.rebuild_frozen_basis(
        batch_rows(partition.training), batch_rows(partition.validation),
        {"miss_cost": 12, "retest_cost": 3},
    )
    assert rebuilt_threshold == threshold
    holdout = batch_rows(partition.holdout)
    assert failure_scores(rebuilt_forest, holdout) == failure_scores(forest, holdout)


def test_ranking_tiebreak_matches_holdout_convention(basis):
    forest, threshold, segments, _ = basis
    state = cal.CalibrationState(run_id=1, threshold=threshold, segments=segments)
    result = cal.evaluate_combos(forest, segments, threshold, state.viable_choices())[0]
    ranking = result.ranking
    for earlier, later in zip(ranking, ranking[1:], strict=False):
        if earlier["score"] == later["score"]:
            assert (earlier["measured_at"], earlier["id"]) <= (later["measured_at"], later["id"])
        else:
            assert earlier["score"] > later["score"]


def test_basis_summary_lists_segments_and_viable_combos(basis):
    forest, threshold, segments, _ = basis
    state = cal.CalibrationState(run_id=7, threshold=threshold, segments=segments)
    summary = cal.basis_summary(state)
    assert summary["run_id"] == 7
    assert summary["candidate_combo_total"] == 16
    assert summary["viable_combo_count"] == 16
    assert summary["threshold"] == threshold
    assert [item["segment_id"] for item in summary["segments"]] == ["S01", "S02", "S03", "S04"]
