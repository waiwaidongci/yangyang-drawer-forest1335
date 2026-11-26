from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from src.constants.workflow import Role
from src.controllers.dependencies import Actor, Db, Writer
from src.domain.audit import table as audit_table
from src.schemas.calibration import CalibrationCreate, DispatchCreate
from src.services import calibration
from src.services.calibration import CalibrationConflict
from src.services.runs import get_run
from src.utils.csv_files import write_rows

router = APIRouter(prefix='/runs/{run_id}/calibration')


def _ensure_visible(session, run_id, actor):
    # 复用运行的可见性口径：viewer 只能看已批准运行，且只读访问不得创建校准案例。
    get_run(session, run_id, actor)
    if actor.role == Role.VIEWER:
        state = calibration._load(session, run_id)
        if state is None:
            raise LookupError('该运行尚未建立校准交班记录')
        return state
    return calibration.ensure_case(session, run_id, actor)


@router.get('')
def status(run_id: int, session: Db, actor: Actor):
    _ensure_visible(session, run_id, actor)
    return calibration.overview(session, run_id, actor)


@router.post('/records', status_code=201)
def record(run_id: int, payload: CalibrationCreate, session: Db, actor: Writer):
    _ensure_visible(session, run_id, actor)
    try:
        return calibration.add_calibration(session, run_id, payload, actor)
    except CalibrationConflict as error:
        raise HTTPException(409, str(error)) from error


@router.post('/dispatches', status_code=201)
def dispatch(run_id: int, payload: DispatchCreate, session: Db, actor: Writer):
    _ensure_visible(session, run_id, actor)
    return calibration.dispatch(session, run_id, payload, actor)


@router.get('/dispatches/export')
def export_dispatches(run_id: int, session: Db, actor: Actor):
    state = _ensure_visible(session, run_id, actor)
    labels = {
        'dispatch_id': '发单批次', 'dispatch_sequence': '累计发单顺序', 'id': '滑轨总成编号',
        'segment_id': '校准段', 'batch_id': '装配批次', 'applied_option': '该件采用候选',
        'applied_bias_n': '施加偏差（N）', 'adjusted_push_force_n': '调整后推入力（N）',
        'score': '失败得分', 'action': '分诊建议', 'viable_combo_keys': '本单可行搭配',
        'threshold': '冻结阈值', 'idempotency_key': '幂等键', 'created_at': '发单时间（UTC）',
    }
    rows = []
    for dispatch_item in state.dispatches:
        for item in dispatch_item['items']:
            rows.append({
                **item,
                'dispatch_id': dispatch_item['dispatch_id'],
                'idempotency_key': dispatch_item['idempotency_key'] or '',
                'created_at': dispatch_item['created_at'],
                'viable_combo_keys': '|'.join(dispatch_item['viable_combo_keys']),
                'threshold': dispatch_item['threshold'],
            })
    table = audit_table('calibration_dispatches', '校准交班发单依据对账', labels, rows)
    return Response(
        write_rows(table['columns'], table['rows']), media_type='text/csv',
        headers={'Content-Disposition':
                 f'attachment; filename="run-{run_id}-calibration-dispatches.csv"'},
    )
