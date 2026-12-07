"""执行账本底层持久化原语：JSON 编码、租约时钟与取消标记。

服务层编排型运行时管理 ``ResearchRuntimeRepository`` 已上移至
``app.services.durable_runtime``；本模块保持纯数据层，仅依赖 ``sqlalchemy``、
``app.database.models`` 与 ``app.runtime_kernel``，并继续再导出
``RuntimeConflict`` 兼容既有导入路径。
"""

import json
import time

from sqlalchemy import func, update

from app.database.models import ResearchRuntimeModel as Runtime
from app.runtime_kernel.exceptions import RuntimeConflict


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


def lease_clock(db):
    """SQLite 在语句执行时取墙上时间，包含等待写锁消耗的时间。"""
    return (
        (func.julianday("now") - 2440587.5) * 86400.0
        if db.bind.dialect.name == "sqlite"
        else time.time()
    )


def cancel_runtime(db, session_id):
    """与 job 的取消状态在同一事务写入；提交 CAS 必须检查本字段。"""
    db.execute(
        update(Runtime)
        .where(Runtime.session_id == session_id, Runtime.owner.is_not(None))
        .values(cancelled=True)
    )


__all__ = ["RuntimeConflict", "cancel_runtime", "dumps", "lease_clock"]
