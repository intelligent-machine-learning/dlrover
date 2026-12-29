# Copyright 2025 The DLRover Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import io
import pickle
import sys

_COMM_MODULE = "dlrover.python.common.comm"

# Exact (module, name) pairs that may be resolved while unpickling a message:
# every class defined in dlrover.python.common.comm and nothing else. A
# module-level check alone is not enough: the stock Unpickler.find_class
# splits `name` on "." and walks the attributes, so e.g.
# ("dlrover.python.common.comm", "pickle.pickle.loads") resolved to the stdlib
# pickle.loads and allowed arbitrary code execution.
whitelist = frozenset(
    (_COMM_MODULE, name)
    for name in (
        "AtorchEvent",
        "BaseRequest",
        "BaseResponse",
        "CheckHardwareResetRequest",
        "ClusterVersion",
        "ClusterVersionRequest",
        "CommWorldRequest",
        "DataLoaderConfig",
        "DatasetShardParams",
        "DiagnosisAction",
        "DiagnosisReportData",
        "ElasticRunConfig",
        "ElasticRunConfigRequest",
        "Event",
        "GPUStats",
        "GlobalStep",
        "HeartBeat",
        "HeartbeatResponse",
        "JoinRendezvousRequest",
        "KeyValuePair",
        "KeyValuePairs",
        "Message",
        "ModelInfo",
        "NetworkCheckResult",
        "NetworkReadyRequest",
        "NodeAddress",
        "NodeCheckpointState",
        "NodeEvent",
        "NodeFailure",
        "NodeMeta",
        "OpStats",
        "OptimizerConfig",
        "ParallelConfig",
        "ParallelConfigRequest",
        "PreCheckRequest",
        "PreCheckResponse",
        "PsNodes",
        "PsNodesRequest",
        "PsReady",
        "RdzvBlocked",
        "RendezvousParams",
        "RendezvousRequest",
        "RendezvousState",
        "ResourceStats",
        "RunningNodes",
        "RunningNodesRequest",
        "Shard",
        "ShardCheckpoint",
        "ShardCheckpointRequest",
        "StragglerExistRequest",
        "SyncBarrier",
        "SyncFinish",
        "SyncJoin",
        "SyncTrainingPort",
        "Task",
        "TaskRequest",
        "TaskResult",
        "TaskType",
        "TensorStats",
        "TrainingStatus",
        "TrainingStatusRequest",
        "WaitingNodeNumRequest",
    )
)


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Check the (module, name) pair *before* touching any module attribute
        # and never delegate to Unpickler.find_class, which splits `name`
        # on "." and traverses attributes (a dotted name never matches the
        # whitelist, but do not rely on that alone).
        if (module, name) not in whitelist:
            raise pickle.UnpicklingError(
                f"Unpickle illegal module: {module} or class: {name}"
            )
        module_obj = sys.modules.get(module)
        if module_obj is None:
            raise pickle.UnpicklingError(
                f"Unpickle illegal module: {module} or class: {name}"
            )
        return getattr(module_obj, name)


def loads(s):
    if isinstance(s, str):
        raise TypeError("Can't load pickle from unicode string")
    return RestrictedUnpickler(io.BytesIO(s)).load()


dumps = pickle.dumps
