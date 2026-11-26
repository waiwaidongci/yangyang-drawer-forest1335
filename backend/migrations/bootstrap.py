from src.config import database
from src.models import account, calibration, dataset, review, run  # noqa: F401


def bootstrap():
    # 通过模块属性引用，避免 from-import 在测试替换引擎后仍指向旧实例。
    database.Base.metadata.create_all(database.engine)
