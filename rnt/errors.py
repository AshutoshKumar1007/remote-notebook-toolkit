"""Public exception surface for the rnt SDK.

One import site for every error a caller might need to catch, re-exported from
the modules that raise them. Grouped by plane:

    transport/control : RpcError, AuthExpired, CloudflareChallenge, DataSourceSeedError
    data plane        : KernelError, KernelDiedError, KernelConnectionLost, ConnectionError_
    artifacts         : ArtifactError, ArtifactUsageError, ArtifactBudgetError,
                        ArtifactConflictError, ArtifactPortabilityError, ArtifactIntegrityError
    sync              : TransferTooLarge, SyncError, SyncAckError, KernelBusyError,
                        StaleModuleError, ReloadError, InterruptError_, SyncLockError
    provisioning      : KernelProvisionError

Example:
    from rnt.errors import AuthExpired, KernelDiedError, SyncAckError
"""

from __future__ import annotations

from rnt.artifacts.plan import (
    ArtifactBudgetError,
    ArtifactConflictError,
    ArtifactError,
    ArtifactIntegrityError,
    ArtifactPortabilityError,
    ArtifactUsageError,
)
from rnt.auth.launcher import KernelProvisionError
from rnt.kaggle.control import DataSourceSeedError
from rnt.kaggle.rpc import (
    AuthExpired,
    CloudflareChallenge,
    ForbiddenError,
    OutcomeUnknownError,
    ProtocolError,
    RateLimitError,
    RpcError,
)
from rnt.kernel.connection import ConnectionError_
from rnt.kernel.execution import (
    BootstrapError,
    DeliveryError,
    KernelConnectionLost,
    KernelDiedError,
    KernelError,
    KernelTimeoutError,
    OutcomeDetails,
)
from rnt.sync.engine import (
    InterruptError_,
    KernelBusyError,
    ReloadError,
    StaleModuleError,
    SyncAckError,
    SyncError,
)
from rnt.sync.state import SyncLockError
from rnt.sync.transfer import TransferTooLarge

__all__ = [
    "RpcError",
    "AuthExpired",
    "CloudflareChallenge",
    "ForbiddenError",
    "ProtocolError",
    "RateLimitError",
    "OutcomeUnknownError",
    "DataSourceSeedError",
    "BootstrapError",
    "DeliveryError",
    "KernelError",
    "KernelDiedError",
    "KernelConnectionLost",
    "KernelTimeoutError",
    "OutcomeDetails",
    "ConnectionError_",
    "TransferTooLarge",
    "SyncError",
    "SyncAckError",
    "KernelBusyError",
    "StaleModuleError",
    "ReloadError",
    "InterruptError_",
    "SyncLockError",
    "KernelProvisionError",
    "ArtifactError",
    "ArtifactUsageError",
    "ArtifactBudgetError",
    "ArtifactConflictError",
    "ArtifactPortabilityError",
    "ArtifactIntegrityError",
]
