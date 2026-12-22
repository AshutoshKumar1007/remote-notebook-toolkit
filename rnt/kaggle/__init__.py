"""rnt.kaggle — Kaggle control plane (management-plane RPCs + resilient transport).

Public API:
    from rnt.kaggle import ControlPlane
    cp = ControlPlane()
    cp.get_quota(); cp.list_sessions(); cp.cancel_session(run_id); cp.keepalive(run_id)
    cp.attach_dataset(run_id, "owner/slug"); cp.detach_dataset(run_id, "mount-slug")
"""

from rnt.kaggle import registry
from rnt.kaggle.control import (
    ACCELERATORS,
    DATASET_SORTS,
    ControlPlane,
    DataSourceSeedError,
    competition_source,
    kernel_output_source,
    model_source,
)
from rnt.kaggle.models import (
    AcceleratorQuota,
    DatasetHit,
    DatasetInfo,
    DockerImageInfo,
    KernelVersion,
    OutputFile,
    OutputListPage,
    QuotaLimits,
    QuotaStats,
    SearchPage,
    SessionInfo,
    SessionList,
    UserProfile,
)
from rnt.kaggle.rpc import (
    AuthExpired,
    CloudflareChallenge,
    ForbiddenError,
    KaggleRPC,
    OutcomeUnknownError,
    ProtocolError,
    RateLimitError,
    RpcError,
)
from rnt.kaggle.transport import ResilientRPC

__all__ = [
    "ControlPlane", "ResilientRPC", "KaggleRPC", "registry",
    "RpcError", "AuthExpired", "CloudflareChallenge", "ForbiddenError",
    "ProtocolError", "RateLimitError", "OutcomeUnknownError", "DataSourceSeedError",
    "QuotaStats", "AcceleratorQuota", "QuotaLimits", "SearchPage",
    "SessionInfo", "SessionList", "UserProfile", "DatasetInfo",
    "KernelVersion", "DatasetHit", "OutputFile", "OutputListPage", "DockerImageInfo",
    "ACCELERATORS", "DATASET_SORTS",
    "competition_source", "kernel_output_source", "model_source",
]
