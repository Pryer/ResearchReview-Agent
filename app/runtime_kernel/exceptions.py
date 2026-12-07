"""运行内核控制异常与统一停止信号判断。

仅依赖标准库与 ``app.core.exceptions``，供 ``core`` 以上的全部层级共享，
避免底层客户端、存储、仓储和工具反向依赖 ``app.agent`` 或 ``app.services``。
"""

from __future__ import annotations

from app.core.exceptions import LLMProviderUnavailableError


class AgentCancelledError(RuntimeError):
    """任务收到协作式取消请求。"""


class AgentBudgetExceeded(RuntimeError):
    """研究执行超出预算、轮次或截止时间上限。"""


class AgentFinalizationRequired(AgentBudgetExceeded):
    """Soft research stop: return to Main; total budget remains usable for writing."""


class AgentActionTimeout(AgentBudgetExceeded):
    """单次Action尝试超时；不得提交部分候选，费用和计算缓存保留。"""


class AgentExecutionCancelled(AgentCancelledError):
    """运行内核层捕获到的取消信号。"""


class AgentExecutionStale(AgentExecutionCancelled):
    """持久化租约失效（owner 被接管或租约过期未续约）。

    继承 AgentExecutionCancelled 是为了复用所有已有的取消透传边界；但它
    语义上不是"用户取消"，主循环必须把结果状态判为 failed 而非 cancelled。
    一旦抛出，本执行对会话已无所有权，任何节点都不得吞掉它继续跑——
    否则会继续产生外部调用，最终保存仍会被 CAS 拒绝（只留下烧费空转）。
    """


class RuntimeConflict(RuntimeError):
    """持久化执行账本或租约 CAS 冲突。"""


class ToolAuthorizationError(RuntimeConflict):
    """副作用工具调用越出当前动作授权或缺少持久化作用域。"""


class ContextBudgetExceeded(ValueError):
    """主控上下文超出模型窗口预算。"""


def is_control_exception(exc: BaseException) -> bool:
    """判断是否为必须立即向执行边界传播的停止信号。

    WHY: 预算耗尽、用户取消、租约失效、账本 CAS 冲突、上下文超限与余额不可用
    都代表本执行已无权继续。节点若把它们当普通可恢复失败吞掉，会在已停止的
    会话里继续发起 provider 调用、备用切换或覆盖补建（只烧费不产出），并把
    "系统停止"误报成"质量失败"或"N 条判定失败"。
    """
    return isinstance(
        exc,
        (
            AgentBudgetExceeded,
            AgentCancelledError,
            LLMProviderUnavailableError,
            RuntimeConflict,
            ContextBudgetExceeded,
        ),
    )
