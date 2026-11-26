"""校准交班的服务与 HTTP 集成测试：完整交班、晚到校准、幂等和并发。"""

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest


@pytest.fixture()
def client():
    # 应用模块只导入一次；每个测试用独立的共享内存 SQLite 并重建全部表，
    # 避免重复导入产生第二套 SQLAlchemy 模型类，也避免文件库的跨连接可见性问题。
    from fastapi.testclient import TestClient
    from sqlalchemy.pool import StaticPool

    import src.config.database as database
    import src.main as main

    engine = database.create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    original_engine = database.engine
    original_session = database.Session
    database.engine = engine
    database.Session = database.sessionmaker(bind=engine)
    try:
        with TestClient(main.app) as test_client:
            yield test_client
    finally:
        engine.dispose()
        database.engine = original_engine
        database.Session = original_session


def _login(client, role):
    response = client.post("/api/auth/login", json={
        "email": f"{role}@demo.local", "password": "Demo-2611!",
    })
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


@pytest.fixture()
def tokens(client):
    return {role: _login(client, role) for role in ("analyst", "admin", "viewer")}


def _headers(tokens, role):
    return {"Authorization": f"Bearer {tokens[role]}"}


def _create_run(client, tokens):
    datasets = client.get("/api/datasets", headers=_headers(tokens, "analyst")).json()
    dataset_id = datasets[0]["id"]
    response = client.post("/api/runs", headers=_headers(tokens, "analyst"), json={
        "dataset_id": dataset_id, "label": "校准交班集成运行",
    })
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_full_handoff_late_calibration_and_idempotent_retry(client, tokens):
    run_id = _create_run(client, tokens)

    # 首次查看即建立校准案例：4 个留出段、16 种搭配、共同前缀 1 件。
    overview = client.get(f"/api/runs/{run_id}/calibration", headers=_headers(tokens, "analyst"))
    assert overview.status_code == 200, overview.text
    payload = overview.json()
    assert payload["segment_count"] == 4
    assert payload["candidate_combo_total"] == 16
    assert payload["viable_combo_count"] == 16
    assert payload["common_prefix_length"] == 1
    assert payload["next_dispatch_count"] == 1
    first_id = payload["next_dispatch_ids"][0]
    assert payload["threshold"] is not None
    assert {item["key"] for item in client.get("/api/spec").json()["settings"]} >= {
        "force_bias_option_a", "force_bias_option_b",
    }

    # 发单：共同前缀件一次性发出，响应记录完整依据。
    dispatch = client.post(f"/api/runs/{run_id}/calibration/dispatches",
                           headers=_headers(tokens, "analyst"),
                           json={"idempotency_key": "shift-1"})
    assert dispatch.status_code == 201, dispatch.text
    body = dispatch.json()
    assert body["replayed"] is False
    record = body["dispatch"]
    assert record["dispatch_id"] == 1
    assert [item["id"] for item in record["items"]] == [first_id]
    assert record["basis"]["viable_combo_keys"] == payload["viable_combo_keys"]
    assert record["threshold"] == payload["threshold"]

    # 同一幂等键重试：不重复发单，原样返回。
    retry = client.post(f"/api/runs/{run_id}/calibration/dispatches",
                        headers=_headers(tokens, "analyst"),
                        json={"idempotency_key": "shift-1"})
    assert retry.status_code == 201
    assert retry.json()["replayed"] is True
    assert retry.json()["dispatch"]["dispatch_id"] == 1

    # 无新依据时再次发单：遇到分歧即停，不产生新单。
    blocked = client.post(f"/api/runs/{run_id}/calibration/dispatches",
                          headers=_headers(tokens, "analyst"),
                          json={"idempotency_key": "shift-2"})
    assert blocked.status_code == 201
    assert blocked.json()["dispatch"] is None
    assert "分歧" in blocked.json()["reason"]

    # 晚到的校准记录只排除不符搭配：S01=a 后 16 -> 8，共同前缀增长。
    calibration_record = client.post(
        f"/api/runs/{run_id}/calibration/records",
        headers=_headers(tokens, "analyst"),
        json={"segment_id": "S01", "confirmed_option": "a", "note": "首段校准核定"},
    )
    assert calibration_record.status_code == 201, calibration_record.text
    record_body = calibration_record.json()
    assert len(record_body["excluded_combo_keys"]) == 8
    assert all(key.startswith("b") for key in record_body["excluded_combo_keys"])
    assert len(record_body["viable_combo_keys"]) == 8

    # 补发接在已发件之后，序号连续、不重复。
    resumed = client.post(f"/api/runs/{run_id}/calibration/dispatches",
                          headers=_headers(tokens, "analyst"),
                          json={"idempotency_key": "shift-3"})
    assert resumed.status_code == 201
    second_dispatch = resumed.json()["dispatch"]
    assert second_dispatch["dispatch_id"] == 2
    sequences = [item["dispatch_sequence"] for item in second_dispatch["items"]]
    assert sequences == list(range(2, 2 + len(sequences)))
    assert first_id not in [item["id"] for item in second_dispatch["items"]]

    # 重复提交同一校准段且结论一致：409，不产生新排除。
    duplicate = client.post(
        f"/api/runs/{run_id}/calibration/records",
        headers=_headers(tokens, "analyst"),
        json={"segment_id": "S01", "confirmed_option": "a", "note": "重复核定"},
    )
    assert duplicate.status_code == 409

    # 冲突结论被拒绝（ValueError 口径 422），可行搭配数不变。
    conflicting = client.post(
        f"/api/runs/{run_id}/calibration/records",
        headers=_headers(tokens, "analyst"),
        json={"segment_id": "S01", "confirmed_option": "b", "note": "冲突核定"},
    )
    assert conflicting.status_code == 422

    # 逐段核定到唯一搭配，最后一次补发覆盖全部剩余件，总计 48 件不重不漏。
    for segment_id, option in (("S02", "b"), ("S03", "a"), ("S04", "b")):
        response = client.post(
            f"/api/runs/{run_id}/calibration/records",
            headers=_headers(tokens, "analyst"),
            json={"segment_id": segment_id, "confirmed_option": option, "note": f"{segment_id} 核定"},
        )
        assert response.status_code == 201, response.text
    final_overview = client.get(f"/api/runs/{run_id}/calibration",
                                headers=_headers(tokens, "analyst")).json()
    assert final_overview["viable_combo_count"] == 1
    final_dispatch = client.post(f"/api/runs/{run_id}/calibration/dispatches",
                                 headers=_headers(tokens, "analyst"),
                                 json={"idempotency_key": "shift-final"}).json()
    all_dispatched = client.get(f"/api/runs/{run_id}/calibration",
                                headers=_headers(tokens, "analyst")).json()["dispatched_ids"]
    assert len(all_dispatched) == 48
    assert len(set(all_dispatched)) == 48
    # 最终发单只保留唯一搭配作为依据。
    assert final_dispatch["dispatch"]["basis"]["viable_combo_keys"] == ["abab"]
    assert final_dispatch["dispatch"]["viable_combo_keys"] == ["abab"]


def test_dispatch_uses_single_basis_under_concurrency(client, tokens):
    run_id = _create_run(client, tokens)
    client.get(f"/api/runs/{run_id}/calibration", headers=_headers(tokens, "analyst"))

    def send_dispatch(index):
        return client.post(f"/api/runs/{run_id}/calibration/dispatches",
                           headers=_headers(tokens, "analyst"),
                           json={"idempotency_key": f"concurrent-{index}"})

    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(send_dispatch, range(8)))
    created = [response for response in responses if response.json().get("dispatch")]
    # 初始共同前缀只有 1 件：最多一个请求真正建单，其余遇到分歧停发。
    assert len(created) == 1
    overview = client.get(f"/api/runs/{run_id}/calibration",
                          headers=_headers(tokens, "analyst")).json()
    assert len(overview["dispatches"]) == 1
    assert overview["dispatched_count"] == 1


def test_calibration_and_dispatch_concurrency_keeps_one_basis(client, tokens):
    run_id = _create_run(client, tokens)
    client.get(f"/api/runs/{run_id}/calibration", headers=_headers(tokens, "analyst"))
    barrier = threading.Barrier(2)

    def calibrate():
        barrier.wait()
        return client.post(f"/api/runs/{run_id}/calibration/records",
                           headers=_headers(tokens, "analyst"),
                           json={"segment_id": "S01", "confirmed_option": "a", "note": "并发校准"})

    def dispatch():
        barrier.wait()
        return client.post(f"/api/runs/{run_id}/calibration/dispatches",
                           headers=_headers(tokens, "analyst"),
                           json={"idempotency_key": "race-key"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda fn: fn(), [calibrate, dispatch]))
    assert all(response.status_code in (200, 201) for response in results)
    overview = client.get(f"/api/runs/{run_id}/calibration",
                          headers=_headers(tokens, "analyst")).json()
    # 校准先执行则剩 8 个可行搭配、共同前缀 3 件；发单先执行则 16 个搭配、仅发 1 件。
    # 两种时序都合法，但只能产生一张发单，且已发件与当时依据自洽。
    assert overview["viable_combo_count"] == 8
    assert len(overview["dispatches"]) == 1
    assert overview["dispatched_count"] in (1, 3)
    if overview["dispatched_count"] == 3:
        assert overview["dispatches"][0]["viable_combo_keys"] == overview["viable_combo_keys"]


def test_viewer_access_rules_and_export(client, tokens):
    run_id = _create_run(client, tokens)
    # viewer 看未建立校准案例的运行：404，不会被动创建。
    denied = client.get(f"/api/runs/{run_id}/calibration", headers=_headers(tokens, "viewer"))
    assert denied.status_code == 404
    client.get(f"/api/runs/{run_id}/calibration", headers=_headers(tokens, "analyst"))
    # 未批准运行对 viewer 仍不可见（复用运行可见性口径）。
    assert client.get(f"/api/runs/{run_id}/calibration",
                      headers=_headers(tokens, "viewer")).status_code == 404
    # viewer 无写权限。
    assert client.post(f"/api/runs/{run_id}/calibration/records",
                       headers=_headers(tokens, "viewer"),
                       json={"segment_id": "S01", "confirmed_option": "a",
                             "note": "无权"}).status_code == 403

    # 批准后 viewer 可查看并下载发单依据 CSV。
    review = client.post(f"/api/runs/{run_id}/review", headers=_headers(tokens, "admin"),
                         json={"decision": "approved", "note": "批准交接，校准交班可查"})
    assert review.status_code == 201, review.text
    visible = client.get(f"/api/runs/{run_id}/calibration", headers=_headers(tokens, "viewer"))
    assert visible.status_code == 200
    client.post(f"/api/runs/{run_id}/calibration/dispatches",
                headers=_headers(tokens, "analyst"), json={"idempotency_key": "export-1"})
    exported = client.get(f"/api/runs/{run_id}/calibration/dispatches/export",
                          headers=_headers(tokens, "viewer"))
    assert exported.status_code == 200
    assert "text/csv" in exported.headers["content-type"]
    assert "calibration-dispatches" in exported.headers["content-disposition"]
    assert "dispatch_id" in exported.text
    assert "viable_combo_keys" in exported.text
    # 已发的首件出现在对账 CSV 中。
    overview_after = client.get(f"/api/runs/{run_id}/calibration",
                                headers=_headers(tokens, "viewer")).json()
    assert overview_after["dispatched_ids"][0] in exported.text


def test_invalid_segment_and_option_rejected(client, tokens):
    run_id = _create_run(client, tokens)
    client.get(f"/api/runs/{run_id}/calibration", headers=_headers(tokens, "analyst"))
    bad_segment = client.post(f"/api/runs/{run_id}/calibration/records",
                              headers=_headers(tokens, "analyst"),
                              json={"segment_id": "S99", "confirmed_option": "a", "note": "无此段"})
    assert bad_segment.status_code == 422
    bad_option = client.post(f"/api/runs/{run_id}/calibration/records",
                             headers=_headers(tokens, "analyst"),
                             json={"segment_id": "S01", "confirmed_option": "c", "note": "非法候选"})
    assert bad_option.status_code == 422
