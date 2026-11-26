from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class CalibrationCase(Base):
    """一次分诊运行对应的测力计待校准交班状态（每运行至多一条）。"""

    __tablename__ = 'calibration_cases'

    run_id: Mapped[int] = mapped_column(ForeignKey('analysis_runs.id'), primary_key=True)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    # 序列化后的 CalibrationState：段定义、校准记录、发单历史。
    state: Mapped[str] = mapped_column(Text)
