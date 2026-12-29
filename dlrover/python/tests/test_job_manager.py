# Copyright 2022 The DLRover Authors. All rights reserved.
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

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Dict
from unittest import mock
from unittest.mock import MagicMock, patch, call

from kubernetes import client

from dlrover.proto import elastic_training_pb2
from dlrover.python.common.comm import (
    DataLoaderConfig,
    GPUStats,
    OptimizerConfig,
    ParallelConfig,
)
from dlrover.python.common.constants import (
    DistributionStrategy,
    ElasticJobLabel,
    JobConstant,
    JobExitReason,
    JobStage,
    NodeEventType,
    NodeExitReason,
    NodeGroupStrategy,
    NodeStatus,
    NodeType,
    PreCheckStatus,
    TrainingExceptionLevel,
)
from dlrover.python.common.node import (
    NodeEvent,
    NodeGroupResource,
    NodeResource,
)
from dlrover.python.common.urgent_save import (
    ACTION_SAVE,
    KV_CMD_KEY,
    STATUS_ERROR,
    STATUS_SAVED,
    build_result,
    parse_payload,
    register_master_kv_store,
    result_key,
)
from dlrover.python.diagnosis.common.diagnosis_action import (
    EventAction,
    NoAction,
    NodeAction,
)
from dlrover.python.master.dist_master import DistributedJobMaster
from dlrover.python.master.monitor.perf_monitor import PerfMonitor
from dlrover.python.master.node.dist_job_manager import (
    DistributedJobManager,
    create_job_manager,
)
from dlrover.python.master.node.event_callback import (
    ClusterContext,
    TaskRescheduleCallback,
    TFPSNodeHandlingCallback,
)
from dlrover.python.master.node.job_context import get_job_context
from dlrover.python.master.node.local_job_manager import LocalJobManager
from dlrover.python.master.node.status_flow import (
    ALLOWED_TRANSITIONS,
    NODE_STATE_FLOWS,
    NodeStateFlow,
    get_node_state_flow,
)
from dlrover.python.master.node.training_node import (
    _dlrover_context,
    get_critical_worker_index,
    get_pending_timeout,
    set_critical_node,
    update_nodes_priority,
)
from dlrover.python.master.resource.job import JobResource, NodeGroupSchedule
from dlrover.python.master.resource.soft_group import SoftGroupSchedule
from dlrover.python.master.scaler.base_scaler import ScalePlan
from dlrover.python.master.scaler.pod_scaler import PodScaler
from dlrover.python.master.watcher.base_watcher import Node
from dlrover.python.scheduler.job import LocalJobArgs
from dlrover.python.tests.test_utils import (
    MockK8sAllreduceJobArgs,
    MockK8sJobWithoutCPURequestArgs,
    MockK8sPSJobArgs,
    create_pod,
    create_task_manager,
    mock_k8s_client,
    new_dataset_splitter,
)

_MOCK_JOB_UUID = "11111"


def get_service_fn(*args):
    return "test:2222"


def _get_node_name(type, id):
    return "{}-{}".format(type, id)


class NodeStatusFlowTest(unittest.TestCase):
    def test_get_node_state_flow(self):
        flow: NodeStateFlow = get_node_state_flow(
            NodeStatus.PENDING, NodeEventType.MODIFIED, NodeStatus.RUNNING
        )
        self.assertEqual(flow, NODE_STATE_FLOWS[4])

        flow = get_node_state_flow(
            NodeStatus.RUNNING, NodeEventType.MODIFIED, NodeStatus.SUCCEEDED
        )
        self.assertEqual(flow, NODE_STATE_FLOWS[7])

        flow = get_node_state_flow(
            NodeStatus.RUNNING, NodeEventType.DELETED, NodeStatus.DELETED
        )
        self.assertEqual(flow, NODE_STATE_FLOWS[10])
        self.assertTrue(flow.should_relaunch)

        flow = get_node_state_flow(
            NodeStatus.SUCCEEDED, NodeEventType.DELETED, NodeStatus.DELETED
        )
        self.assertEqual(flow, NODE_STATE_FLOWS[-2])
        self.assertFalse(flow.should_relaunch)

        flow = get_node_state_flow(
            NodeStatus.PENDING, NodeEventType.DELETED, NodeStatus.DELETED
        )
        self.assertEqual(flow, NODE_STATE_FLOWS[9])
        self.assertTrue(flow.should_relaunch)

    def test_allowed_transitions(self):
        self.assertTrue(
            NodeStatus.RUNNING in ALLOWED_TRANSITIONS[NodeStatus.RUNNING]
        )
        self.assertFalse(
            NodeStatus.PENDING in ALLOWED_TRANSITIONS[NodeStatus.RUNNING]
        )


class DistributedJobManagerTest(unittest.TestCase):
    def setUp(self) -> None:
        mock_k8s_client()
        self.job_context = get_job_context()

    def tearDown(self):
        self.job_context.clear_job_nodes()
        self.job_context._request_stop = False

    def test_job_resource(self):
        job = JobResource()
        job.node_group_resources[NodeType.PS] = NodeGroupResource(
            3, NodeResource(1, 4096)
        )
        job.node_group_resources[NodeType.WORKER] = NodeGroupResource(
            5, NodeResource(1, 4096)
        )
        group_resource = job.get_node_group_resource(NodeType.WORKER)
        self.assertEqual(group_resource.count, 5)
        self.assertEqual(group_resource.node_resource.cpu, 1)
        self.assertEqual(group_resource.node_resource.memory, 4096)
        group_resource = job.get_node_group_resource(NodeType.PS)
        self.assertEqual(group_resource.count, 3)
        self.assertEqual(group_resource.node_resource.cpu, 1)
        self.assertEqual(group_resource.node_resource.memory, 4096)
        node_types = job.get_node_types()
        self.assertListEqual(node_types, [NodeType.PS, NodeType.WORKER])
        self.assertEqual(job.worker_num, 5)
        self.assertEqual(job.ps_num, 3)

        nodes = job.init_job_node_meta(1, get_service_fn, _get_node_name)
        self.assertEqual(len(nodes[NodeType.WORKER]), 5)
        self.assertEqual(len(nodes[NodeType.PS]), 3)
        self.assertEqual(nodes[NodeType.PS][0].id, 0)
        self.assertEqual(nodes[NodeType.PS][0].type, NodeType.PS)
        self.assertEqual(nodes[NodeType.WORKER][2].id, 2)
        self.assertEqual(nodes[NodeType.WORKER][0].type, NodeType.WORKER)
        self.assertEqual(nodes[NodeType.WORKER][0].config_resource.cpu, 1)
        self.assertEqual(
            nodes[NodeType.WORKER][0].config_resource.memory, 4096
        )

    def test_job_resource_group_affinity(self):
        job = JobResource()
        job.node_group_resources[NodeType.WORKER] = NodeGroupResource(
            25, NodeResource(1, 4096)
        )
        job.group_affinity = {0: 10, 1: 15}

        nodes = job.init_job_node_meta(1, get_service_fn, _get_node_name)
        workers = nodes[NodeType.WORKER]
        self.assertEqual(len(workers), 25)

        # group 0 occupies index 0-9, group 1 occupies index 10-24
        for i in range(10):
            self.assertEqual(workers[i].group, 0, f"worker {i}")
        for i in range(10, 25):
            self.assertEqual(workers[i].group, 1, f"worker {i}")
        # every worker carries the total group count
        for node in workers.values():
            self.assertEqual(node.group_size, 2)
            self.assertTrue(node.has_group())

        # group id ordering follows ascending group id, not dict order
        job.group_affinity = {1: 15, 0: 10}
        nodes = job.init_job_node_meta(1, get_service_fn, _get_node_name)
        workers = nodes[NodeType.WORKER]
        for i in range(10):
            self.assertEqual(workers[i].group, 0)
        for i in range(10, 25):
            self.assertEqual(workers[i].group, 1)

    def test_job_resource_without_group_affinity(self):
        job = JobResource()
        job.node_group_resources[NodeType.WORKER] = NodeGroupResource(
            3, NodeResource(1, 4096)
        )
        nodes = job.init_job_node_meta(1, get_service_fn, _get_node_name)
        for node in nodes[NodeType.WORKER].values():
            self.assertIsNone(node.group)
            self.assertIsNone(node.group_size)
            self.assertFalse(node.has_group())

    def test_job_resource_ep_pp_dp_init_node_meta_stripe(self):
        # Compact topology: N=4, R=8, EP=8, PP=2, G=2 -> group(k)=(k%2)//1.
        # init_job_node_meta must assign groups via _resolve_group_id (stripe),
        # so worker nodes 0,2 -> group 0 and 1,3 -> group 1.
        job = JobResource()
        job.node_group_resources[NodeType.WORKER] = NodeGroupResource(
            4, NodeResource(1, 4096, "a100", 8)
        )
        job.group_affinity = {0: 2, 1: 2}
        job.node_group_schedule = NodeGroupSchedule(
            strategy=NodeGroupStrategy.EP_PP_DP,
            tp=1,
            pp=2,
            ep=8,
            cp=1,
            num_nodes=4,
            ranks_per_node=8,
        )
        with self.assertLogs("dlrover.logger", level="INFO") as logs:
            nodes = job.init_job_node_meta(1, get_service_fn, _get_node_name)
        workers = nodes[NodeType.WORKER]
        self.assertEqual(len(workers), 4)
        self.assertEqual([workers[i].group for i in range(4)], [0, 1, 0, 1])
        for node in workers.values():
            self.assertEqual(node.group_size, 2)
            self.assertEqual(node.group_id, node.group)
        # the per-parallel-group worker ranges are logged once, from the
        # finest (ep) to the coarsest (ep_dp == dense-DP, pp_stage).
        # For N=4, R=8, EP=8, PP=2: EP group = 1 worker, ep_pp group = the
        # same EP slot across both stages, ep_dp/pp = the whole stage.
        joined = " ".join(logs.output)
        self.assertIn("group ep: [", joined)
        self.assertIn(
            "{'group_id': 'ep0', 'world_size': 1, "
            "'members_ranges': '0-0', 'num_members': 1}",
            joined,
        )
        self.assertIn("group ep_pp (groups per segment: 1): [", joined)
        self.assertIn(
            "{'group_id': 'ep_pp0', 'world_size': 2, "
            "'members_ranges': '0-0,2-2', 'num_members': 2}",
            joined,
        )
        self.assertIn("group ep_dp (dense-DP, crosses segments): [", joined)
        self.assertIn(
            "{'group_id': 'ep_dp0', 'world_size': 2, "
            "'members_ranges': '0-1', 'num_members': 2}",
            joined,
        )
        self.assertIn("group pp_stage: [", joined)
        self.assertIn(
            "{'group_id': 'pp1', 'world_size': 2, "
            "'members_ranges': '2-3', 'num_members': 2}",
            joined,
        )

    def _new_manager_with_worker_count(self, count, gpu_num=0):
        """Build a lightweight DistributedJobManager with only the job
        resource populated, bypassing the heavy __init__ so that
        _init_group_affinity can be exercised in isolation."""
        manager = DistributedJobManager.__new__(DistributedJobManager)
        job_resource = JobResource()
        if count is not None:
            job_resource.node_group_resources[NodeType.WORKER] = (
                NodeGroupResource(
                    count, NodeResource(1, 4096, "a100", gpu_num)
                )
            )
        manager._job_resource = job_resource
        return manager

    def test_init_group_affinity_disabled(self):
        # no group_affinity -> no-op, job_resource untouched
        manager = self._new_manager_with_worker_count(3)
        manager._init_group_affinity(SimpleNamespace(group_affinity=None))
        self.assertIsNone(manager._job_resource.group_affinity)
        # an empty mapping is also treated as disabled
        manager._init_group_affinity(SimpleNamespace(group_affinity={}))
        self.assertIsNone(manager._job_resource.group_affinity)

    def test_get_expected_ranks_per_node(self):
        # None without the ep_pp_dp schedule (check disabled), the
        # validated ranks_per_node with it.
        manager = self._new_manager_with_worker_count(4, gpu_num=8)
        self.assertIsNone(manager.get_expected_ranks_per_node())
        manager._job_resource.node_group_schedule = NodeGroupSchedule(
            strategy=NodeGroupStrategy.EP_PP_DP,
            num_nodes=4,
            ranks_per_node=8,
        )
        self.assertEqual(manager.get_expected_ranks_per_node(), 8)
        # an ep_dp_pp schedule is not ep_pp_dp either
        manager._job_resource.node_group_schedule = NodeGroupSchedule(
            strategy=NodeGroupStrategy.EP_DP_PP,
            num_nodes=4,
            ranks_per_node=8,
        )
        self.assertIsNone(manager.get_expected_ranks_per_node())

    def test_init_group_affinity_matched(self):
        # worker replicas == sum(values) -> apply and forward
        manager = self._new_manager_with_worker_count(25)
        manager._init_group_affinity(
            SimpleNamespace(
                group_affinity={0: 10, 1: 15},
                node_group_strategy=NodeGroupStrategy.EP_DP_PP,
            )
        )
        self.assertEqual(manager._job_resource.group_affinity, {0: 10, 1: 15})

    def test_init_group_affinity_mismatched(self):
        # worker replicas != sum(values) -> raise on start
        manager = self._new_manager_with_worker_count(2)
        with self.assertRaisesRegex(ValueError, "requires worker replicas=25"):
            manager._init_group_affinity(
                SimpleNamespace(
                    group_affinity={0: 10, 1: 15},
                    node_group_strategy=NodeGroupStrategy.EP_DP_PP,
                )
            )
        # the mapping must not be applied when validation fails
        self.assertIsNone(manager._job_resource.group_affinity)

    def test_init_group_affinity_without_worker_resource(self):
        # no WORKER resource at all -> worker_count defaults to 0 -> raise
        manager = DistributedJobManager.__new__(DistributedJobManager)
        manager._job_resource = JobResource()
        with self.assertRaisesRegex(ValueError, "requires worker replicas=5"):
            manager._init_group_affinity(
                SimpleNamespace(
                    group_affinity={0: 5},
                    node_group_strategy=NodeGroupStrategy.EP_DP_PP,
                )
            )
        self.assertIsNone(manager._job_resource.group_affinity)

    def test_init_group_affinity_ep_dp_pp_leaves_schedule_unset(self):
        # With the ep_dp_pp (renamed contiguous) strategy no schedule is
        # attached.
        manager = self._new_manager_with_worker_count(25)
        manager._init_group_affinity(
            SimpleNamespace(
                group_affinity={0: 10, 1: 15},
                node_group_strategy=NodeGroupStrategy.EP_DP_PP,
            )
        )
        self.assertEqual(manager._job_resource.group_affinity, {0: 10, 1: 15})
        self.assertIsNone(manager._job_resource.node_group_schedule)

    def test_init_group_affinity_without_strategy_placement_only(self):
        # Since the placement-only decoupling, --group-affinity works
        # standalone (without --node-group-strategy): it only partitions
        # the worker pods into scheduling segments and no schedule is
        # attached.
        manager = self._new_manager_with_worker_count(25)
        manager._init_group_affinity(
            SimpleNamespace(group_affinity={0: 10, 1: 15})
        )
        self.assertEqual(manager._job_resource.group_affinity, {0: 10, 1: 15})
        self.assertIsNone(manager._job_resource.node_group_schedule)

    def test_init_group_affinity_placement_only_with_rerank(self):
        # ep_pp_dp WITH --enable-topology-rerank: the declared affinity
        # steers the initial pod placement only. Parallel sizes that
        # violate the previously mandatory ep_pp_dp topology (here
        # dense_dp=G=... never even validates) must NOT fail the master;
        # no NodeGroupSchedule is attached so resolve_group_id keeps the
        # contiguous mapping.
        manager = self._new_manager_with_worker_count(24, gpu_num=8)
        manager._topology_rerank_enabled = True
        manager._init_group_affinity(
            SimpleNamespace(
                group_affinity={0: 8, 1: 8, 2: 8},
                node_group_strategy=NodeGroupStrategy.EP_PP_DP,
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=3,
                expert_model_parallel_size=8,
                context_parallel_size=1,
            )
        )
        self.assertEqual(
            manager._job_resource.group_affinity, {0: 8, 1: 8, 2: 8}
        )
        self.assertIsNone(manager._job_resource.node_group_schedule)

    def test_init_group_affinity_placement_only_sizes_independent(self):
        # The placement-only path does not even require the group sizes
        # to divide anything: arbitrary sizes are accepted with rerank.
        manager = self._new_manager_with_worker_count(1152, gpu_num=8)
        manager._topology_rerank_enabled = True
        sizes = {3: 128, 5: 128, 7: 128, 11: 256, 17: 512}
        manager._init_group_affinity(
            SimpleNamespace(
                group_affinity=dict(sizes),
                node_group_strategy=NodeGroupStrategy.EP_PP_DP,
                pipeline_model_parallel_size=4,
                expert_model_parallel_size=17,
                context_parallel_size=1,
            )
        )
        self.assertEqual(manager._job_resource.group_affinity, sizes)
        self.assertIsNone(manager._job_resource.node_group_schedule)

    def test_init_group_affinity_ep_pp_dp_without_rerank_still_validates(
        self,
    ):
        # Backward compatibility: ep_pp_dp with an affinity but WITHOUT
        # --enable-topology-rerank keeps the coupled behavior — the
        # topology is validated and the schedule is attached (the EP-PP
        # packing is then the layout, not the rerank).
        manager = self._new_manager_with_worker_count(24, gpu_num=8)
        sizes = {0: 8, 1: 8, 2: 8}
        with self.assertRaisesRegex(ValueError, "EP group size"):
            manager._init_group_affinity(
                SimpleNamespace(
                    group_affinity=dict(sizes),
                    node_group_strategy=NodeGroupStrategy.EP_PP_DP,
                    pipeline_model_parallel_size=1,
                    # EP group 5*3=15 does not divide S=dense_dp/G=64 and
                    # is too large for the segment block.
                    expert_model_parallel_size=5,
                    context_parallel_size=1,
                )
            )
        self.assertIsNone(manager._job_resource.group_affinity)
        self.assertIsNone(manager._job_resource.node_group_schedule)

    def test_init_group_affinity_strategy_requires_affinity(self):
        # A strategy without --group-affinity/--soft-group-affinity is
        # also a hard error.
        manager = self._new_manager_with_worker_count(4, gpu_num=8)
        with self.assertRaisesRegex(
            ValueError, "requires --group-affinity or --soft-group-affinity"
        ):
            manager._init_group_affinity(
                SimpleNamespace(
                    group_affinity=None,
                    node_group_strategy=NodeGroupStrategy.EP_DP_PP,
                )
            )

    def test_init_group_affinity_etp_requires_ep(self):
        # An explicitly set expert-tensor-parallel-size must be used
        # together with expert-model-parallel-size.
        manager = self._new_manager_with_worker_count(25)
        with self.assertRaisesRegex(
            ValueError, "--expert-tensor-parallel-size must be used together"
        ):
            manager._init_group_affinity(
                SimpleNamespace(
                    group_affinity={0: 10, 1: 15},
                    node_group_strategy=NodeGroupStrategy.EP_DP_PP,
                    expert_tensor_parallel_size=2,
                )
            )
        self.assertIsNone(manager._job_resource.group_affinity)

    def test_init_group_affinity_ep_pp_dp_ok(self):
        # Valid 4-node topology: R=8, EP=8, PP=2, G=2 -> schedule attached.
        manager = self._new_manager_with_worker_count(4, gpu_num=8)
        manager._init_group_affinity(
            SimpleNamespace(
                group_affinity={0: 2, 1: 2},
                node_group_strategy=NodeGroupStrategy.EP_PP_DP,
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=2,
                expert_model_parallel_size=8,
                context_parallel_size=1,
            )
        )
        self.assertEqual(manager._job_resource.group_affinity, {0: 2, 1: 2})
        schedule = manager._job_resource.node_group_schedule
        self.assertIsNotNone(schedule)
        self.assertEqual(schedule.strategy, NodeGroupStrategy.EP_PP_DP)
        self.assertEqual((schedule.pp, schedule.ep, schedule.etp), (2, 8, 1))
        self.assertEqual((schedule.tp, schedule.cp), (1, 1))
        self.assertEqual((schedule.num_nodes, schedule.ranks_per_node), (4, 8))

    def test_init_group_affinity_ep_pp_dp_invalid_topology(self):
        # Invalid topology (EP=24 > S=16) must raise and leave the resource
        # untouched (neither group_affinity nor schedule applied).
        manager = self._new_manager_with_worker_count(4, gpu_num=8)
        with self.assertRaisesRegex(ValueError, "EP"):
            manager._init_group_affinity(
                SimpleNamespace(
                    group_affinity={0: 2, 1: 2},
                    node_group_strategy=NodeGroupStrategy.EP_PP_DP,
                    tensor_model_parallel_size=1,
                    pipeline_model_parallel_size=1,
                    expert_model_parallel_size=24,
                    context_parallel_size=1,
                )
            )
        self.assertIsNone(manager._job_resource.group_affinity)
        self.assertIsNone(manager._job_resource.node_group_schedule)

    def test_init_group_affinity_ep_pp_dp_requires_group_affinity(self):
        # ep_pp_dp without group_affinity is a hard error.
        manager = self._new_manager_with_worker_count(4, gpu_num=8)
        with self.assertRaisesRegex(ValueError, "requires --group-affinity"):
            manager._init_group_affinity(
                SimpleNamespace(
                    group_affinity=None,
                    node_group_strategy=NodeGroupStrategy.EP_PP_DP,
                    tensor_model_parallel_size=1,
                    pipeline_model_parallel_size=2,
                    expert_model_parallel_size=8,
                    context_parallel_size=1,
                )
            )
        self.assertIsNone(manager._job_resource.group_affinity)
        self.assertIsNone(manager._job_resource.node_group_schedule)

    def test_init_group_affinity_guard_exempted_by_topology_rerank(self):
        # With the topology rerank enabled, a strategy WITHOUT any
        # affinity is accepted (the rerank carries the strategy itself);
        # the legacy guard must not fire and nothing is applied.
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        manager._topology_rerank_enabled = True
        manager._init_group_affinity(
            SimpleNamespace(
                group_affinity=None,
                soft_group_affinity=None,
                node_group_strategy=NodeGroupStrategy.EP_PP_DP,
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=2,
                expert_model_parallel_size=8,
                context_parallel_size=1,
            )
        )
        self.assertIsNone(manager._job_resource.group_affinity)
        self.assertIsNone(manager._job_resource.node_group_schedule)

    def test_init_group_affinity_ep_pp_dp_via_job_manager_init(self):
        # End-to-end via create_job_manager with a valid topology:
        # MockK8sAllreduceJobArgs worker = NodeResource gpu_num=8, count=16.
        params = MockK8sAllreduceJobArgs()
        params.initilize(16)
        params.node_group_strategy = NodeGroupStrategy.EP_PP_DP
        params.group_affinity = {0: 8, 1: 8}
        params.tensor_model_parallel_size = 1
        params.pipeline_model_parallel_size = 2
        params.expert_model_parallel_size = 8
        params.context_parallel_size = 1
        manager = create_job_manager(params, PerfMonitor())
        self.assertEqual(manager._job_resource.group_affinity, {0: 8, 1: 8})
        self.assertIsNotNone(manager._job_resource.node_group_schedule)
        self.assertEqual(
            manager._job_resource.node_group_schedule.strategy,
            NodeGroupStrategy.EP_PP_DP,
        )

    def test_init_group_affinity_via_job_manager_init(self):
        # Exercise the __init__ path: create_job_manager must call
        # _init_group_affinity and apply a matching group_affinity.
        params = MockK8sAllreduceJobArgs()
        params.initilize(16)
        params.group_affinity = {0: 8, 1: 8}
        params.node_group_strategy = NodeGroupStrategy.EP_DP_PP
        manager = create_job_manager(params, PerfMonitor())
        self.assertEqual(manager._job_resource.group_affinity, {0: 8, 1: 8})

    def test_init_group_affinity_via_job_manager_init_mismatch(self):
        # A mismatched group_affinity must fail the manager construction.
        params = MockK8sAllreduceJobArgs()
        params.initilize(16)
        params.group_affinity = {0: 10, 1: 15}
        params.node_group_strategy = NodeGroupStrategy.EP_DP_PP
        with self.assertRaisesRegex(ValueError, "requires worker replicas=25"):
            create_job_manager(params, PerfMonitor())

    def _soft_group_args(self, **overrides):
        args = dict(
            group_affinity=None,
            soft_group_affinity={0: 8, 1: 8},
            node_group_strategy=NodeGroupStrategy.EP_PP_DP,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=2,
            expert_model_parallel_size=16,
            expert_tensor_parallel_size=1,
            context_parallel_size=1,
            no_group_failover=False,
        )
        args.update(overrides)
        return SimpleNamespace(**args)

    def test_init_soft_group_affinity_requires_strategy(self):
        # soft-group-affinity configured without the strategy is a hard
        # error.
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        with self.assertRaisesRegex(
            ValueError, "requires --node-group-strategy"
        ):
            manager._init_soft_group_affinity(
                self._soft_group_args(node_group_strategy=None)
            )
        self.assertIsNone(manager._job_resource.soft_group_schedule)

    def test_init_soft_group_etp_requires_ep(self):
        # An explicitly set expert-tensor-parallel-size must be used
        # together with expert-model-parallel-size.
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        with self.assertRaisesRegex(
            ValueError, "--expert-tensor-parallel-size must be used together"
        ):
            manager._init_soft_group_affinity(
                self._soft_group_args(
                    expert_model_parallel_size=1,
                    expert_tensor_parallel_size=2,
                )
            )
        self.assertIsNone(manager._job_resource.soft_group_schedule)

    def test_init_soft_group_affinity_ok(self):
        # 16 workers, {0:8, 1:8}, PP=2, EP=16: unequal sizes are legal and
        # both are multiples of the EP slot (ep_workers=2) as required by
        # the default EP alignment.
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        manager._init_soft_group_affinity(
            self._soft_group_args(no_group_failover=True)
        )
        schedule = manager._job_resource.soft_group_schedule
        self.assertIsNotNone(schedule)
        self.assertEqual(schedule.sizes, {0: 8, 1: 8})
        self.assertEqual((schedule.pp, schedule.ep, schedule.etp), (2, 16, 1))
        self.assertEqual((schedule.tp, schedule.cp), (1, 1))
        self.assertEqual(
            (schedule.num_nodes, schedule.ranks_per_node), (16, 8)
        )
        self.assertTrue(schedule.no_group_failover)
        self.assertIsNone(manager._job_resource.group_affinity)
        self.assertIsNone(manager._job_resource.node_group_schedule)
        self.assertEqual(manager.get_expected_ranks_per_node(), 8)

    def test_init_soft_group_affinity_mutually_exclusive(self):
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        with self.assertRaisesRegex(
            ValueError, "cannot be combined with --group-affinity"
        ):
            manager._init_soft_group_affinity(
                self._soft_group_args(group_affinity={0: 8, 1: 8})
            )
        self.assertIsNone(manager._job_resource.soft_group_schedule)

    def test_init_soft_group_affinity_sum_mismatch(self):
        manager = self._new_manager_with_worker_count(15, gpu_num=8)
        with self.assertRaisesRegex(ValueError, "sum to 16"):
            manager._init_soft_group_affinity(self._soft_group_args())
        self.assertIsNone(manager._job_resource.soft_group_schedule)

    def test_init_soft_group_affinity_requires_worker_resource(self):
        manager = self._new_manager_with_worker_count(None, gpu_num=8)
        with self.assertRaisesRegex(ValueError, "worker replica spec"):
            manager._init_soft_group_affinity(self._soft_group_args())
        self.assertIsNone(manager._job_resource.soft_group_schedule)

    def test_init_soft_group_invalid_leaves_resource_untouched(self):
        # N=16, R=8, PP=2 -> dense_dp=64 not divisible by the EP group
        # size ETP*EP=12.
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        with self.assertRaisesRegex(ValueError, "EP group size"):
            manager._init_soft_group_affinity(
                self._soft_group_args(expert_model_parallel_size=12)
            )
        self.assertIsNone(manager._job_resource.soft_group_schedule)
        self.assertIsNone(manager._job_resource.group_affinity)

    def test_init_soft_group_disabled_without_mapping(self):
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        manager._init_soft_group_affinity(
            self._soft_group_args(soft_group_affinity=None)
        )
        self.assertIsNone(manager._job_resource.soft_group_schedule)

    def test_init_soft_group_via_job_manager_init(self):
        params = MockK8sAllreduceJobArgs()
        params.initilize(16)
        params.soft_group_affinity = {0: 8, 1: 8}
        params.node_group_strategy = NodeGroupStrategy.EP_PP_DP
        params.pipeline_model_parallel_size = 2
        params.expert_model_parallel_size = 16
        params.no_group_failover = True
        manager = create_job_manager(params, PerfMonitor())
        schedule = manager._job_resource.soft_group_schedule
        self.assertIsNotNone(schedule)
        self.assertTrue(schedule.no_group_failover)
        self.assertIsNone(manager._job_resource.group_affinity)
        self.assertEqual(manager.get_expected_ranks_per_node(), 8)
        # The constructor forwarded the schedule to the scaler (the
        # mocked job scaler only exposes the no-op base setter; the
        # PodScaler-side labeling is covered by test_pod_scaler).
        self.assertTrue(callable(manager._scaler.set_soft_group_schedule))

    def _topology_rerank_args(self, **overrides):
        args = dict(
            group_affinity=None,
            soft_group_affinity=None,
            node_group_strategy=NodeGroupStrategy.EP_PP_DP,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=2,
            expert_model_parallel_size=8,
            expert_tensor_parallel_size=1,
            context_parallel_size=1,
            enable_topology_rerank=True,
        )
        args.update(overrides)
        return SimpleNamespace(**args)

    def test_init_topology_rerank_requires_strategy(self):
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        with self.assertRaisesRegex(
            ValueError, "requires --node-group-strategy"
        ):
            manager._init_topology_rerank(
                self._topology_rerank_args(node_group_strategy=None)
            )
        self.assertFalse(getattr(manager, "_topology_rerank_enabled", False))
        self.assertIsNone(manager._job_resource.soft_group_schedule)

    def test_init_topology_rerank_coexists_with_group(self):
        # The declared hard groups steer the initial pod placement
        # while the rerank reorders the world; the rerank validation
        # accepts the combination.
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        manager._init_topology_rerank(
            self._topology_rerank_args(group_affinity={0: 8, 1: 8})
        )
        self.assertTrue(manager._topology_rerank_enabled)
        self.assertIsNone(manager._job_resource.group_affinity)

    def test_init_topology_rerank_coexists_with_soft(self):
        # Same for the soft groups: declared box counts for the
        # initial placement, observed psw groups for the final order.
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        manager._init_topology_rerank(
            self._topology_rerank_args(soft_group_affinity={0: 8, 1: 8})
        )
        self.assertTrue(manager._topology_rerank_enabled)
        self.assertIsNone(manager._job_resource.soft_group_schedule)

    def test_init_topology_rerank_etp_requires_ep(self):
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        with self.assertRaisesRegex(
            ValueError, "--expert-tensor-parallel-size must be used together"
        ):
            manager._init_topology_rerank(
                self._topology_rerank_args(
                    expert_model_parallel_size=1,
                    expert_tensor_parallel_size=2,
                )
            )

    def test_init_topology_rerank_ok(self):
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        manager._init_topology_rerank(self._topology_rerank_args())
        self.assertTrue(manager._topology_rerank_enabled)
        # The rerank itself attaches no affinity schedule to the job
        # resource: the observed psw groups are synthesized at the
        # rendezvous. (With a coconfigured affinity the schedule is
        # attached by the affinity initializers in __init__, not here.)
        self.assertIsNone(manager._job_resource.soft_group_schedule)
        self.assertIsNone(manager._job_resource.group_affinity)
        self.assertIsNone(manager._job_resource.node_group_schedule)

    def test_init_topology_rerank_via_job_manager_init(self):
        # End-to-end: the rerank carries the strategy itself, so the
        # legacy "--node-group-strategy requires an affinity" guard must
        # not fire and the affinity schedules stay unset.
        params = MockK8sAllreduceJobArgs()
        params.initilize(16)
        params.enable_topology_rerank = True
        params.node_group_strategy = NodeGroupStrategy.EP_PP_DP
        params.pipeline_model_parallel_size = 2
        params.expert_model_parallel_size = 8
        manager = create_job_manager(params, PerfMonitor())
        self.assertTrue(manager._topology_rerank_enabled)
        self.assertIsNone(manager._job_resource.group_affinity)
        self.assertIsNone(manager._job_resource.node_group_schedule)
        self.assertIsNone(manager._job_resource.soft_group_schedule)

    def test_init_group_affinity_rerank_coexist_via_job_manager_init(
        self,
    ):
        # End-to-end coexistence (placement-only affinity): the declared
        # hard groups steer the initial pod placement (labels) while the
        # rerank reorders the world from the psw topology observed at the
        # rendezvous; no ep_pp_dp schedule is attached so the contiguous
        # resolver labels the pods and the ranks-per-node check is off.
        params = MockK8sAllreduceJobArgs()
        params.initilize(16)
        params.enable_topology_rerank = True
        params.group_affinity = {0: 8, 1: 8}
        params.node_group_strategy = NodeGroupStrategy.EP_PP_DP
        params.tensor_model_parallel_size = 1
        params.pipeline_model_parallel_size = 2
        params.expert_model_parallel_size = 8
        params.context_parallel_size = 1
        manager = create_job_manager(params, PerfMonitor())
        self.assertTrue(manager._topology_rerank_enabled)
        self.assertEqual(manager._job_resource.group_affinity, {0: 8, 1: 8})
        self.assertIsNone(manager._job_resource.node_group_schedule)
        self.assertIsNone(manager._job_resource.soft_group_schedule)
        self.assertIsNone(manager.get_expected_ranks_per_node())

    def test_init_soft_group_rerank_coexist_via_job_manager_init(self):
        # End-to-end coexistence: the declared soft groups steer the
        # initial pod placement while the rerank reorders the world;
        # no_group_failover keeps its standalone meaning.
        params = MockK8sAllreduceJobArgs()
        params.initilize(16)
        params.enable_topology_rerank = True
        params.soft_group_affinity = {0: 8, 1: 8}
        params.node_group_strategy = NodeGroupStrategy.EP_PP_DP
        params.pipeline_model_parallel_size = 2
        params.expert_model_parallel_size = 16
        params.no_group_failover = True
        manager = create_job_manager(params, PerfMonitor())
        self.assertTrue(manager._topology_rerank_enabled)
        schedule = manager._job_resource.soft_group_schedule
        self.assertIsNotNone(schedule)
        self.assertTrue(schedule.no_group_failover)
        self.assertIsNone(manager._job_resource.group_affinity)
        self.assertEqual(manager.get_expected_ranks_per_node(), 8)
        # The constructor forwarded the schedule to the scaler (see
        # test_init_soft_group_via_job_manager_init).
        self.assertTrue(callable(manager._scaler.set_soft_group_schedule))

    def test_soft_hard_rerank_triple_raises(self):
        # The soft/hard internal mutual exclusion stays: the triple
        # config is rejected by _init_soft_group_affinity before the
        # hard initializer runs (the rerank no longer rejects either).
        params = MockK8sAllreduceJobArgs()
        params.initilize(16)
        params.enable_topology_rerank = True
        params.group_affinity = {0: 8, 1: 8}
        params.soft_group_affinity = {0: 8, 1: 8}
        params.node_group_strategy = NodeGroupStrategy.EP_PP_DP
        params.pipeline_model_parallel_size = 2
        params.expert_model_parallel_size = 16
        with self.assertRaisesRegex(
            ValueError, "cannot be combined with --group-affinity"
        ):
            create_job_manager(params, PerfMonitor())

    def test_init_topology_rerank_disabled_via_job_manager_init(self):
        # A strategy WITHOUT any affinity and WITHOUT the rerank still
        # fails: the legacy guard is untouched.
        params = MockK8sAllreduceJobArgs()
        params.initilize(16)
        params.node_group_strategy = NodeGroupStrategy.EP_PP_DP
        with self.assertRaisesRegex(ValueError, "requires --group-affinity"):
            create_job_manager(params, PerfMonitor())

    def test_node_group_relaunch_disabled_with_topology_rerank(self):
        # With the rerank on, the failover stays single-pod (the
        # relaunched pod keeps its group labels and the drift is
        # absorbed at the next rendezvous): a group-level relaunch
        # would reassign the whole group's labels and forfeit the
        # observed-topology placement, so it is disabled.
        manager = self._new_manager_with_worker_count(16, gpu_num=8)
        manager._topology_rerank_enabled = True
        self.assertFalse(manager._should_relaunch_node_group(0))

    def test_job_resource_soft_group_init_node_meta(self):
        job = JobResource()
        job.node_group_resources[NodeType.WORKER] = NodeGroupResource(
            2, NodeResource(8, 10240)
        )
        job.soft_group_schedule = SoftGroupSchedule(
            strategy=NodeGroupStrategy.EP_DP_PP,
            sizes={0: 1, 1: 1},
            tp=1,
            pp=2,
            ep=8,
            cp=1,
            num_nodes=2,
            ranks_per_node=8,
        )
        nodes = job.init_job_node_meta(1, get_service_fn, _get_node_name)
        workers = nodes[NodeType.WORKER]
        self.assertEqual(workers[0].group, 0)
        self.assertEqual(workers[0].group_size, 2)
        self.assertEqual(workers[0].group_id, 0)
        self.assertEqual(workers[1].group, 1)
        self.assertEqual(workers[1].group_size, 2)
        self.assertEqual(workers[1].group_id, 1)

    def _capture_soft_scaler(self, no_group_failover=True):
        """A real PodScaler whose execution side (_scale) is stubbed to
        capture the plan; set_soft_group_schedule stays intact so the
        scale() common exit applies the real no-group-failover logic."""
        scaler = PodScaler("ej", "default")
        scaler.set_soft_group_schedule(
            SoftGroupSchedule(
                strategy=NodeGroupStrategy.EP_DP_PP,
                sizes={0: 2, 1: 2},
                tp=1,
                pp=2,
                ep=8,
                cp=1,
                num_nodes=4,
                ranks_per_node=8,
                no_group_failover=no_group_failover,
            )
        )
        captured = []
        scaler._scale = lambda p: captured.append(p)
        return scaler, captured

    @staticmethod
    def _grouped_worker_node(node_id=0, rank_index=1):
        return Node(
            NodeType.WORKER,
            node_id,
            NodeResource(4, 8192),
            rank_index=rank_index,
            name=f"ej-edljob-worker-{node_id}",
            node_group=1,
            node_group_size=2,
            node_group_id=1,
        )

    def _assert_exception_free_event_report(self):
        return SimpleNamespace(
            report_node_relaunch=lambda old, new: None,
        )

    def _null_job_context(self, node=None):
        return SimpleNamespace(
            update_job_node=lambda n: None,
            update_job_node_by_group=lambda n: None,
        )

    def test_relaunch_node_chain_strips_labels_via_scale_exit(self):
        # Chain 1: _relaunch_node -> scaler.scale(with_merge=True). The
        # strip now lives at the common scaler exit, not the manager.
        scaler, captured = self._capture_soft_scaler(no_group_failover=True)
        node = self._grouped_worker_node()
        relaunched = node.generate_relaunch_node(2)
        plan = ScalePlan()
        plan.launch_nodes.append(relaunched)

        manager = DistributedJobManager.__new__(DistributedJobManager)
        manager._remove_exited_node = False
        manager._event_reporter = self._assert_exception_free_event_report()
        manager._set_ps_addrs_in_plan = lambda p: None
        manager._job_context = self._null_job_context()
        manager._worker_manager = SimpleNamespace(
            relaunch_node=lambda n, remove: plan
        )
        manager._scaler = scaler
        manager._relaunch_node(node)
        # with_merge=True runs asynchronously; wait for the capture.
        scaler._current_scaling.result()
        self.assertEqual(len(captured), 1)
        stashed = captured[0].launch_nodes[0]
        self.assertIsNone(stashed.group)
        self.assertIsNone(stashed.group_id)
        self.assertIsNone(stashed.group_size)

    def test_restart_chain_strips_labels_via_scale_exit(self):
        # Chain 2: the job-level restart() (relaunch all workers)
        # funnels into the same scaler exit.
        scaler, captured = self._capture_soft_scaler(no_group_failover=True)
        node = self._grouped_worker_node()
        relaunched = node.generate_relaunch_node(2)
        plan = ScalePlan()
        plan.launch_nodes.append(relaunched)

        manager = DistributedJobManager.__new__(DistributedJobManager)
        manager._job_args = SimpleNamespace(
            distribution_strategy=DistributionStrategy.ALLREDUCE
        )
        manager._job_resource = JobResource()
        manager._job_resource.node_group_resources[NodeType.WORKER] = (
            NodeGroupResource(1, NodeResource(1, 4096))
        )
        manager._job_context = SimpleNamespace(
            job_nodes_by_type=lambda t: {0: node},
            update_job_node=lambda n: None,
            update_job_node_by_group=lambda n: None,
        )
        manager._worker_manager = SimpleNamespace(
            relaunch_nodes=lambda nodes, remove: plan
        )
        manager._scaler = scaler

        import dlrover.python.master.node.dist_job_manager as djm_module

        old_ctx = djm_module.job_ctx
        old_max = djm_module._dlrover_context.job_max_restart_count
        djm_module.job_ctx = SimpleNamespace(inc_job_restart_count=lambda: 1)
        djm_module._dlrover_context.job_max_restart_count = 10
        try:
            manager.restart()
        finally:
            djm_module.job_ctx = old_ctx
            djm_module._dlrover_context.job_max_restart_count = old_max

        # restart calls scaler.scale(plan): the sync, no-merge path.
        self.assertEqual(len(captured), 1)
        relaunched = captured[0].launch_nodes[0]
        self.assertIsNone(relaunched.group)
        self.assertIsNone(relaunched.group_id)
        self.assertIsNone(relaunched.group_size)

    def test_relaunch_node_group_chain_strips_labels_via_scale_exit(self):
        # Chain 3: the group relaunch (migrating the group to a new
        # group idx) also abandons group labels under --no-group-failover,
        # whatever path generates the plan.
        scaler, captured = self._capture_soft_scaler(no_group_failover=True)
        node = self._grouped_worker_node()

        def fake_relaunch_nodes(nodes, remove):
            plan = ScalePlan()
            for relaunched_node in nodes:
                plan.launch_nodes.append(
                    relaunched_node.generate_relaunch_node(
                        10 + relaunched_node.id
                    )
                )
            return plan

        manager = DistributedJobManager.__new__(DistributedJobManager)
        manager._job_context = SimpleNamespace(
            next_group_idx=lambda: 7,
            job_node_group=lambda group: {0: node},
            update_job_node=lambda n: None,
            update_job_node_by_group=lambda n: None,
        )
        manager._worker_manager = SimpleNamespace(
            relaunch_nodes=fake_relaunch_nodes
        )
        manager._relaunched_groups = []
        manager._group_relaunch_count = 0
        manager._scaler = scaler

        manager._relaunch_node_group(1)
        relaunched = captured[0].launch_nodes[0]
        self.assertIsNone(relaunched.group)
        self.assertIsNone(relaunched.group_id)
        self.assertIsNone(relaunched.group_size)
        job = JobResource()
        job.node_group_resources[NodeType.PS] = NodeGroupResource(
            3, NodeResource(8, 10240, priority="high")
        )
        job.node_group_resources[NodeType.WORKER] = NodeGroupResource(
            5, NodeResource(8, 10240, priority="0.5")
        )

        nodes = job.init_job_node_meta(1, get_service_fn, _get_node_name)
        update_nodes_priority(nodes)
        ps_priority = []
        for node in nodes[NodeType.PS].values():
            ps_priority.append(node.config_resource.priority)
        self.assertListEqual(ps_priority, ["high"] * 3)
        worker_priority = []
        for node in nodes[NodeType.WORKER].values():
            worker_priority.append(node.config_resource.priority)
        self.assertListEqual(
            worker_priority, ["high", "high", "high", "low", "low"]
        )

    def test_set_critical_node(self):
        job = JobResource()
        job.node_group_resources[NodeType.PS] = NodeGroupResource(
            3, NodeResource(1, 4096)
        )
        job.node_group_resources[NodeType.WORKER] = NodeGroupResource(
            5, NodeResource(1, 4096)
        )

        nodes = job.init_job_node_meta(1, get_service_fn, _get_node_name)
        set_critical_node(
            nodes, ps_relaunch_max_num=2, critical_worker_index={0: 3}
        )
        self.assertTrue(nodes[NodeType.PS][0].critical)
        self.assertEqual(nodes[NodeType.PS][0].max_relaunch_count, 2)
        self.assertTrue(nodes[NodeType.WORKER][0].critical)
        self.assertEqual(nodes[NodeType.WORKER][0].max_relaunch_count, 3)
        self.assertTrue(nodes[NodeType.WORKER][0].critical)
        self.assertFalse(nodes[NodeType.WORKER][1].critical)

    def test_get_critical_worker_index(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        critical_worker = get_critical_worker_index(params)
        self.assertDictEqual(critical_worker, {0: 3})

        params.node_args[NodeType.WORKER].critical_nodes = "0:1"
        critical_worker = get_critical_worker_index(params)
        self.assertDictEqual(critical_worker, {0: 1})

        params.node_args[NodeType.WORKER].critical_nodes = "all"
        critical_worker = get_critical_worker_index(params)
        self.assertDictEqual(critical_worker, {0: 3, 1: 3, 2: 3})

        params.node_args[NodeType.WORKER].critical_nodes = "0"
        critical_worker = get_critical_worker_index(params)
        self.assertDictEqual(critical_worker, {})

    def test_relaunch_node(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        self.assertEqual(manager._ps_relaunch_max_num, 1)
        manager.start()

        manager._job_optimizer.adjust_oom_resource = MagicMock(
            return_value=None
        )

        # reset failed nodes for testing
        self.job_context._failed_nodes = {}
        self.assertEqual(manager._job_args.job_uuid, _MOCK_JOB_UUID)

        job_nodes = self.job_context.job_nodes()
        self.assertEqual(len(job_nodes), 4)
        self.assertTrue(job_nodes[NodeType.PS][0].critical)

        node = Node(
            node_type=NodeType.WORKER,
            node_id=1,
            status=NodeStatus.RUNNING,
            config_resource=NodeResource(1, 4096),
            max_relaunch_count=1,
            node_group=1000,
            node_group_size=1,
            node_group_id="rack-0",
        )

        gpu_stats: list[GPUStats] = [
            GPUStats(
                index=0,
                total_memory_mb=24000,
                used_memory_mb=4000,
                gpu_utilization=55.5,
            )
        ]

        manager.update_node_resource_usage(
            NodeType.WORKER, 0, 0.7, 2048, gpu_stats
        )  # noqa
        job_nodes = self.job_context.job_nodes()
        self.assertEqual(job_nodes[NodeType.WORKER][0].used_resource.cpu, 0.7)
        self.assertEqual(
            job_nodes[NodeType.WORKER][0].used_resource.memory, 2048
        )
        self.assertEqual(
            job_nodes[NodeType.WORKER][0].used_resource.gpu_stats,
            gpu_stats,  # noqa
        )

        node_event: NodeEvent = NodeEvent(NodeEventType.MODIFIED, node)
        manager._process_event(node_event)
        job_nodes = self.job_context.job_nodes()
        self.assertEqual(
            job_nodes[NodeType.WORKER][1].status, NodeStatus.RUNNING
        )
        should_relaunch = manager._should_relaunch(node, NODE_STATE_FLOWS[5])
        self.assertFalse(should_relaunch)

        should_relaunch = manager._should_relaunch(node, NODE_STATE_FLOWS[6])
        self.assertTrue(should_relaunch)

        self.job_context.update_job_stage(JobStage.JOB_STOPPING)
        should_relaunch = manager._should_relaunch(node, NODE_STATE_FLOWS[6])
        self.assertFalse(should_relaunch)
        self.job_context.update_job_stage(JobStage.JOB_INIT)

        node.relaunch_count = node.max_relaunch_count + 1
        should_relaunch = manager._should_relaunch(node, NODE_STATE_FLOWS[6])
        self.assertFalse(should_relaunch)

        node.exit_reason = NodeExitReason.FATAL_ERROR
        should_relaunch = manager._should_relaunch(node, NODE_STATE_FLOWS[6])
        self.assertFalse(should_relaunch)

        self.assertEqual(self.job_context.get_failed_node_cnt(), 0)
        manager.handle_training_failure(
            NodeType.WORKER, 0, level=TrainingExceptionLevel.NODE_ERROR
        )
        manager.handle_training_failure(
            NodeType.WORKER, 0, level=TrainingExceptionLevel.NODE_ERROR
        )
        self.assertEqual(self.job_context.get_failed_node_cnt(), 1)
        manager.handle_training_failure(
            NodeType.WORKER,
            1,
            level=TrainingExceptionLevel.NODE_ERROR,
            error_data="test_reason",
        )
        self.assertEqual(self.job_context.get_failed_node_cnt(), 2)

        # reset relaunch count
        node.relaunch_count = 0
        node.exit_reason = NodeExitReason.OOM
        node.config_resource.memory = 655
        self.assertTrue(manager._should_relaunch(node, NODE_STATE_FLOWS[6]))

        node.config_resource.memory = 65537
        self.assertFalse(manager._should_relaunch(node, NODE_STATE_FLOWS[6]))

        node.config_resource.memory = 655
        manager.is_all_reduce_type_job = MagicMock(return_value=True)
        node.exit_reason = NodeExitReason.OOM
        self.assertFalse(manager._should_relaunch(node, NODE_STATE_FLOWS[6]))

        node.exit_reason = NodeExitReason.RELAUNCHED
        self.assertFalse(manager._should_relaunch(node, NODE_STATE_FLOWS[6]))

    def test_relaunch_node_records_failed_node_ip(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._worker_manager.relaunch_node = MagicMock(
            return_value=ScalePlan()
        )
        manager._scaler = MagicMock()

        node = Node(
            node_type=NodeType.WORKER,
            node_id=1,
            status=NodeStatus.RUNNING,
            config_resource=NodeResource(1, 4096),
            max_relaunch_count=1,
        )

        # A nodecheck-failed node records its host IP before relaunch.
        node.exit_reason = NodeExitReason.CHECK_FAIL
        node.host_ip = "10.0.0.1"
        manager._relaunch_node(node)
        manager._scaler.add_failed_node_ip.assert_called_once_with("10.0.0.1")

        # Other exit reasons must not record the host IP.
        manager._scaler.add_failed_node_ip.reset_mock()
        node.exit_reason = NodeExitReason.HARDWARE_ERROR
        manager._relaunch_node(node)
        manager._scaler.add_failed_node_ip.assert_not_called()

        # A nodecheck failure without a host IP is skipped.
        manager._scaler.add_failed_node_ip.reset_mock()
        node.exit_reason = NodeExitReason.CHECK_FAIL
        node.host_ip = ""
        manager._relaunch_node(node)
        manager._scaler.add_failed_node_ip.assert_not_called()

    def test_relaunch_node_group(self):
        params = MockK8sAllreduceJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        manager._scaler.scale = mock.MagicMock(return_value=None)

        manager._max_group_relaunch_count = -1
        self.job_context.clear_job_node_groups()
        node = Node(
            NodeType.WORKER,
            0,
            rank_index=0,
            status=NodeStatus.PENDING,
            node_group=0,
            node_group_size=1,
            relaunchable=True,
        )
        self.job_context.update_job_node_by_group(node)
        self.assertFalse(manager._should_relaunch_node_group(0))
        manager._max_group_relaunch_count = 3

        self.job_context.clear_job_node_groups()
        node = Node(
            NodeType.WORKER,
            0,
            rank_index=0,
            status=NodeStatus.PENDING,
            node_group=0,
            node_group_size=1,
            relaunchable=True,
        )
        self.job_context.update_job_node_by_group(node)
        self.assertTrue(manager._should_relaunch_node_group(0))

        self.job_context.clear_job_node_groups()
        node = Node(
            NodeType.WORKER,
            0,
            rank_index=0,
            status=NodeStatus.PENDING,
            node_group=0,
            node_group_size=1,
            relaunchable=True,
        )
        self.job_context.update_job_node_by_group(node)
        manager._relaunched_groups.append(0)
        self.assertFalse(manager._should_relaunch_node_group(0))
        manager._relaunched_groups.clear()

        node = Node(
            NodeType.WORKER,
            1,
            rank_index=1,
            status=NodeStatus.PENDING,
            node_group=0,
            node_group_size=1,
            relaunchable=False,
        )
        self.job_context.update_job_node_by_group(node)
        self.assertFalse(manager._should_relaunch_node_group(0))

        self.job_context.clear_job_node_groups()
        self.job_context.clear_job_nodes()

        node0 = Node(
            NodeType.WORKER,
            0,
            rank_index=0,
            status=NodeStatus.RUNNING,
            node_group=0,
            node_group_size=1,
            node_group_id="rack0",
            relaunchable=True,
            name="test-0",
        )
        node1 = Node(
            NodeType.WORKER,
            1,
            rank_index=1,
            status=NodeStatus.PENDING,
            node_group=0,
            node_group_size=1,
            node_group_id="rack0",
            relaunchable=True,
            name="test-1",
        )
        self.job_context.update_job_node(node0)
        self.job_context.update_job_node(node1)
        self.job_context.update_job_node_by_group(node0)
        self.job_context.update_job_node_by_group(node1)
        self.assertTrue(manager._should_relaunch_node_group(0))

        self.job_context.update_job_stage(JobStage.JOB_STOPPING)
        self.assertFalse(manager._should_relaunch_node_group(0))
        self.job_context.update_job_stage(JobStage.JOB_RUNNING)

        plan = manager._relaunch_node_group(0)
        self.assertEqual(manager._relaunched_groups, [0])
        self.assertEqual(plan.launch_nodes[0].id, 2)
        self.assertEqual(plan.launch_nodes[0].rank_index, 0)
        self.assertEqual(plan.launch_nodes[0].group, 1001)
        self.assertEqual(plan.launch_nodes[0].group_size, 1)
        self.assertEqual(plan.launch_nodes[0].group_id, "")

        self.assertEqual(plan.launch_nodes[1].id, 3)
        self.assertEqual(plan.launch_nodes[1].rank_index, 1)
        self.assertEqual(plan.launch_nodes[1].group, 1001)
        self.assertEqual(plan.launch_nodes[1].group_size, 1)
        self.assertEqual(plan.launch_nodes[1].group_id, "")

        self.assertEqual(plan.remove_nodes[0].id, 0)
        self.assertEqual(plan.remove_nodes[0].rank_index, 0)
        self.assertEqual(plan.remove_nodes[0].group, 0)
        self.assertEqual(plan.remove_nodes[0].group_size, 1)
        self.assertEqual(plan.remove_nodes[0].group_id, "rack0")

        self.assertEqual(plan.remove_nodes[1].id, 1)
        self.assertEqual(plan.remove_nodes[1].rank_index, 1)
        self.assertEqual(plan.remove_nodes[1].group, 0)
        self.assertEqual(plan.remove_nodes[1].group_size, 1)
        self.assertEqual(plan.remove_nodes[1].group_id, "rack0")

        self.job_context.clear_job_node_groups()
        self.job_context.clear_job_nodes()

    def test_relaunch_under_deleted_event(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager.start()

        pods = []
        for i in range(2):
            labels = {
                ElasticJobLabel.APP_NAME: "test",
                ElasticJobLabel.REPLICA_TYPE_KEY: NodeType.WORKER,
                ElasticJobLabel.REPLICA_INDEX_KEY: str(i),
                ElasticJobLabel.RANK_INDEX_KEY: str(i),
                ElasticJobLabel.RELAUNCH_COUNT: "0",
            }
            pod = create_pod(labels)
            pods.append(pod)

        return_pods = client.V1PodList(
            items=pods, metadata=client.V1ListMeta(resource_version="12345678")
        )
        manager._k8s_client.list_namespaced_pod = mock.MagicMock(
            return_value=return_pods
        )

        # deleted event + running status
        node0 = Node(
            NodeType.WORKER,
            0,
            NodeResource(0, 0),
            rank_index=0,
            status=NodeStatus.RUNNING,
        )
        manager._process_event(NodeEvent(NodeEventType.DELETED, node0))

        # modified event + deleted status
        node0 = Node(
            NodeType.WORKER,
            0,
            NodeResource(0, 0),
            rank_index=0,
            status=NodeStatus.DELETED,
            node_group=100,
            node_group_size=1,
            node_group_id="rack0",
        )
        manager._process_event(NodeEvent(NodeEventType.MODIFIED, node0))

        # modified event + running status
        node0 = Node(
            NodeType.WORKER,
            0,
            NodeResource(0, 0),
            rank_index=0,
            status=NodeStatus.RUNNING,
            node_group=100,
            node_group_size=1,
            node_group_id="rack0",
        )
        manager._process_event(NodeEvent(NodeEventType.MODIFIED, node0))

        # modified event + running status + no-heartbeat reason
        node0 = Node(
            NodeType.WORKER,
            0,
            NodeResource(0, 0),
            rank_index=0,
            status=NodeStatus.RUNNING,
            node_group=100,
            node_group_size=1,
            node_group_id="rack0",
        )
        node0.exit_reason = NodeExitReason.NO_HEARTBEAT
        manager._process_event(NodeEvent(NodeEventType.MODIFIED, node0))

    def test_get_dead_node_event(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        ts = int(time.time())
        manager.collect_node_heart_beat(NodeType.WORKER, 0, ts)

        job_nodes = self.job_context.job_nodes()
        worker0 = job_nodes[NodeType.WORKER][0]
        self.assertEqual(worker0.heartbeat_time, ts)
        for node in job_nodes[NodeType.WORKER].values():
            node.status = NodeStatus.RUNNING
            self.job_context.update_job_node(node)
        events = manager._get_dead_node_event()
        self.assertEqual(len(events), 0)

        job_nodes = self.job_context.job_nodes()
        for index, node in enumerate(job_nodes[NodeType.WORKER].values()):
            node.status = NodeStatus.RUNNING
            now = datetime.now()
            node.heartbeat_time = (now - timedelta(seconds=1000)).timestamp()
            if index == 0:
                node.create_time = now - timedelta(seconds=800)
                node.start_time = now - timedelta(seconds=500)
            else:
                node.create_time = now - timedelta(seconds=1400)
                node.start_time = now - timedelta(seconds=1200)
            self.job_context.update_job_node(node)
        events = manager._get_dead_node_event()
        self.assertEqual(len(events), 2)

        nodes_time_info = manager._get_nodes_time_info()
        self.assertIsNotNone(nodes_time_info)
        self.assertEqual(len(nodes_time_info), 3)

        job_nodes = self.job_context.job_nodes()
        for index, node in enumerate(job_nodes[NodeType.WORKER].values()):
            node.status = NodeStatus.RUNNING
            now = datetime.now()
            node.heartbeat_time = (now - timedelta(seconds=1000)).timestamp()
            if index == 0:
                node.create_time = now - timedelta(seconds=800)
                node.start_time = now - timedelta(seconds=600)
            else:
                if index == 1:
                    node.reported_status = (NodeEventType.SUCCEEDED_EXITED, 0)
                node.create_time = now - timedelta(seconds=1400)
                node.start_time = now - timedelta(seconds=1200)
            self.job_context.update_job_node(node)
        events = manager._get_dead_node_event()
        self.assertEqual(len(events), 1)

        job_nodes = self.job_context.job_nodes()
        for index, node in enumerate(job_nodes[NodeType.WORKER].values()):
            node.status = NodeStatus.RUNNING
            now = datetime.now()
            node.heartbeat_time = (now - timedelta(seconds=1000)).timestamp()
            node.reported_status = (NodeEventType.FAILED_EXITED, 0)
            node.create_time = now - timedelta(seconds=800)
            node.start_time = now - timedelta(seconds=600)
            self.job_context.update_job_node(node)
        events = manager._get_dead_node_event()
        self.assertEqual(len(events), 0)

        job_nodes = self.job_context.job_nodes()
        for index, node in enumerate(job_nodes[NodeType.WORKER].values()):
            node.status = NodeStatus.RUNNING
            now = datetime.now()
            node.heartbeat_time = (now - timedelta(seconds=1000)).timestamp()
            if index == 0:
                node.reported_status = (NodeEventType.SUCCEEDED_EXITED, 0)
            else:
                node.reported_status = (NodeEventType.FAILED_EXITED, 0)
            node.create_time = now - timedelta(seconds=1400)
            node.start_time = now - timedelta(seconds=1200)
            self.job_context.update_job_node(node)
        events = manager._get_dead_node_event()
        self.assertEqual(len(events), 2)

    def test_relaunch_training_master(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        group_resources = manager._job_resource.node_group_resources
        group_resources[NodeType.MASTER] = NodeGroupResource(
            1, NodeResource(1, 256)
        )

        manager._init_nodes()
        master = Node(NodeType.MASTER, 0, NodeResource(1, 256))
        self.job_context.update_job_node(master)
        plan = manager._chief_manager.relaunch_node(master)
        self.assertEqual(plan.launch_nodes[0].id, 1)

    def test_process_list_nodes(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        job_nodes = self.job_context.job_nodes()
        self.assertFalse(4 in job_nodes[NodeType.WORKER])
        for node in job_nodes[NodeType.PS].values():
            node.status = NodeStatus.PENDING
            self.job_context.update_job_node(node)
        nodes = []
        for i in range(2):
            node = Node(
                node_type=NodeType.PS,
                node_id=i,
                status=NodeStatus.RUNNING,
                config_resource=NodeResource(1, 4096),
                max_relaunch_count=1,
            )
            nodes.append(node)
        nodes.append(
            Node(
                node_type=NodeType.WORKER,
                node_id=4,
                status=NodeStatus.RUNNING,
                config_resource=NodeResource(1, 4096),
                max_relaunch_count=1,
            )
        )
        manager._process_list_nodes(nodes)

        job_nodes = self.job_context.job_nodes()
        ps_ids = list(job_nodes[NodeType.PS].keys())
        self.assertListEqual(ps_ids, [0, 1, 2])
        self.assertTrue(4 in self.job_context.job_nodes()[NodeType.WORKER])

        self.assertIsNone(
            self.job_context.job_nodes()[NodeType.WORKER][4].group
        )
        self.assertIsNone(
            self.job_context.job_nodes()[NodeType.WORKER][4].group_size
        )
        self.assertIsNone(
            self.job_context.job_nodes()[NodeType.WORKER][4].group_id
        )
        new_node = Node(
            node_type=NodeType.WORKER,
            node_id=100,
            rank_index=100,
            status=NodeStatus.RUNNING,
            config_resource=NodeResource(1, 4096),
            max_relaunch_count=1,
            node_group=1024,
            node_group_size=1,
            node_group_id="rack-0",
        )
        manager._process_list_nodes([new_node])
        self.assertEqual(
            self.job_context.job_nodes()[NodeType.WORKER][100].group, 1024
        )
        self.assertEqual(
            self.job_context.job_nodes()[NodeType.WORKER][100].group_size, 1
        )
        self.assertEqual(
            self.job_context.job_nodes()[NodeType.WORKER][100].group_id,
            "rack-0",
        )
        self.assertEqual(self.job_context.job_node_groups()[1024][100].id, 100)
        self.assertEqual(
            self.job_context.job_node_groups()[1024][100].rank_index, 100
        )
        self.assertEqual(
            self.job_context.job_node_groups()[1024][100].group, 1024
        )
        self.assertEqual(
            self.job_context.job_node_groups()[1024][100].group_size, 1
        )

    @patch.object(DistributedJobManager, "_process_event")
    def test_process_list_nodes_for_empty_case(self, mock_method):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        job_nodes = {
            NodeType.PS: {
                0: Node(
                    node_type=NodeType.PS,
                    node_id=0,
                    status=NodeStatus.RUNNING,
                    config_resource=NodeResource(1, 4096),
                    max_relaunch_count=1,
                )
            },
            NodeType.WORKER: {
                1: Node(
                    node_type=NodeType.WORKER,
                    node_id=1,
                    status=NodeStatus.RUNNING,
                    config_resource=NodeResource(1, 4096),
                    max_relaunch_count=1,
                )
            },
        }
        self.job_context.update_job_nodes(job_nodes)
        manager._process_list_nodes([])
        self.assertEqual(mock_method.call_count, 2)

    def test_create_allreduce_job_manager(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        params.distribution_strategy = DistributionStrategy.ALLREDUCE
        params.node_args.pop(NodeType.PS)
        params.node_args.pop(NodeType.CHIEF)
        params.node_args.pop(NodeType.EVALUATOR)
        manager = create_job_manager(params, PerfMonitor())
        manager._job_optimizer.init_job_resource(manager._job_resource)
        manager._adjust_worker_for_estimator()
        manager._init_nodes()
        manager._init_job_auto_scaler()

        job_nodes = self.job_context.job_nodes()
        self.assertEqual(len(job_nodes[NodeType.WORKER]), 3)
        manager.start_auto_scaling()
        job_nodes = self.job_context.job_nodes()
        self.assertEqual(len(job_nodes[NodeType.WORKER]), 3)

    def test_recover_tasks_for_failed_workers(self):
        ds_name_0 = "test-0"
        ds_name_1 = "test-1"
        task_manager = create_task_manager(ds_name_0)
        splitter = new_dataset_splitter(
            False,
            100,
            1000,
            1,
            ds_name_1,
            "table",
        )
        task_manager.new_dataset(
            batch_size=10,
            dataset_size=1000,
            dataset_name=ds_name_1,
            dataset_splitter=splitter,
            task_type=elastic_training_pb2.EVALUATION,
        )

        task_callback = TaskRescheduleCallback(task_manager)
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        manager.add_node_event_callback(task_callback)

        dataset_0 = task_manager.get_dataset(ds_name_0)
        dataset_1 = task_manager.get_dataset(ds_name_1)
        task_manager.get_dataset_task(NodeType.WORKER, 0, ds_name_0)
        task_manager.get_dataset_task(NodeType.WORKER, 0, ds_name_1)
        node = Node(
            node_type=NodeType.WORKER,
            node_id=0,
            status=NodeStatus.RUNNING,
            config_resource=NodeResource(1, 4096),
        )
        manager._process_node_events(NODE_STATE_FLOWS[9], node)
        self.assertEqual(len(dataset_0.doing), 0)
        self.assertEqual(len(dataset_1.doing), 0)

    def test_create_initial_nodes(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        plan = manager._create_initial_scale_plan()
        self.assertEqual(
            plan.ps_addrs,
            [
                "test-edljob-ps-0.default.svc:2222",
                "test-edljob-ps-1.default.svc:2222",
                "test-edljob-ps-2.default.svc:2222",
            ],
        )
        self.assertEqual(plan.node_group_resources[NodeType.PS].count, 3)
        self.assertEqual(plan.node_group_resources[NodeType.WORKER].count, 3)

    def test_check_worker_status(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        self.assertFalse(manager.all_workers_exited())

        job_nodes = self.job_context.job_nodes()

        for worker in job_nodes[NodeType.WORKER].values():
            worker.status = NodeStatus.FINISHED
        for worker in job_nodes[NodeType.CHIEF].values():
            worker.status = NodeStatus.FINISHED
        for worker in job_nodes[NodeType.EVALUATOR].values():
            worker.status = NodeStatus.FINISHED
        self.job_context.update_job_nodes(job_nodes)
        self.assertTrue(manager.all_workers_exited())

        job_nodes = self.job_context.job_nodes()
        for worker in job_nodes[NodeType.WORKER].values():
            worker.status = NodeStatus.FAILED
            self.job_context.update_job_node(worker)
        for worker in job_nodes[NodeType.CHIEF].values():
            worker.status = NodeStatus.FAILED
            self.job_context.update_job_node(worker)
        for worker in job_nodes[NodeType.EVALUATOR].values():
            worker.status = NodeStatus.FAILED
            self.job_context.update_job_node(worker)
        self.assertTrue(manager.all_workers_failed())

        job_nodes = self.job_context.job_nodes()
        for worker in job_nodes[NodeType.PS].values():
            worker.status = NodeStatus.FINISHED
            self.job_context.update_job_node(worker)
        job_nodes[NodeType.WORKER][0].status = NodeStatus.RUNNING
        self.job_context.update_job_node(job_nodes[NodeType.WORKER][0])
        self.assertFalse(manager.all_critical_node_completed())
        job_nodes[NodeType.WORKER][0].status = NodeStatus.FINISHED
        self.job_context.update_job_node(job_nodes[NodeType.WORKER][0])
        self.assertTrue(manager.all_critical_node_completed())

        for worker in job_nodes[NodeType.WORKER].values():
            worker.reported_status = (NodeEventType.NODE_CHECK_FAILED, 0)
        self.job_context.update_job_nodes(job_nodes)
        self.assertTrue(
            manager._worker_manager.is_all_workers_node_check_failed()
        )

    def test_tf_ps_node_handling(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        master = DistributedJobMaster(2222, params)
        master.job_manager._init_nodes()
        master.job_manager._scaler.scale = mock.MagicMock(return_value=True)
        callback = TFPSNodeHandlingCallback(master)

        node = Node(NodeType.PS, 0, None)
        node.config_resource = NodeResource(1, 10240)
        node.exit_reason = NodeExitReason.OOM
        reason = callback.get_job_exit_reason(node)
        self.assertEqual(reason, JobExitReason.PS_OOM_ERROR)

        node.type = NodeType.WORKER
        reason = callback.get_job_exit_reason(node)
        self.assertEqual(reason, JobExitReason.CODE_ERROR)

        master.perf_monitor.add_running_worker(NodeType.WORKER, 0)
        master.perf_monitor.add_running_worker(NodeType.WORKER, 1)
        cluster_context = ClusterContext(master.job_manager)
        master.perf_monitor.set_target_worker_num(2)
        node.exit_reason = NodeExitReason.FATAL_ERROR
        callback.on_node_failed(node, cluster_context)
        self.assertEqual(master.perf_monitor._target_worker_num, 1)
        self.assertEqual(len(master.perf_monitor.running_workers), 1)
        master.perf_monitor.set_target_worker_num(2)
        master.perf_monitor._workers.add(("worker", 0))
        callback.on_node_succeeded(node, cluster_context)
        self.assertEqual(master.perf_monitor._target_worker_num, 1)

    def test_all_running_node_hang(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()

        hang = manager.all_running_node_hanged()
        self.assertFalse(hang)

        job_nodes = self.job_context.job_nodes()
        for _, nodes in job_nodes.items():
            for _, node in nodes.items():
                node.start_hang_time = time.time() - 3600 * 4
                node.status = NodeStatus.RUNNING
                self.job_context.update_job_node(node)
        manager.update_node_resource_usage(NodeType.WORKER, 0, 0.01, 256)
        hang = manager.all_running_node_hanged()
        self.assertTrue(hang)
        manager.update_node_resource_usage(NodeType.WORKER, 0, 0.5, 256)
        hang = manager.all_running_node_hanged()
        self.assertFalse(hang)

        # test when gpu > 0
        for _, nodes in job_nodes.items():
            for _, node in nodes.items():
                node.start_hang_time = 0
                node.status = NodeStatus.RUNNING
                node.hang = False
                node.config_resource.gpu_num = 1
                self.job_context.update_job_node(node)
        manager.update_node_resource_usage(NodeType.WORKER, 0, 0.01, 256)
        hang = manager.all_running_node_hanged()
        self.assertFalse(hang)
        for _, nodes in job_nodes.items():
            for _, node in nodes.items():
                self.assertFalse(node.start_hang_time)

    def test_no_cpu_request_node_hang(self):
        params = MockK8sJobWithoutCPURequestArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()

        hang = manager.all_running_node_hanged()
        self.assertFalse(hang)

        job_nodes = self.job_context.job_nodes()
        manager.update_node_resource_usage(NodeType.WORKER, 0, 0.01, 256)
        hang = manager.all_running_node_hanged()
        self.assertFalse(hang)

        manager.update_node_resource_usage(NodeType.WORKER, 0, 0.5, 256)
        hang = manager.all_running_node_hanged()
        self.assertFalse(hang)
        for _, nodes in job_nodes.items():
            for _, node in nodes.items():
                node.start_hang_time = time.time() - 3600 * 4
                node.status = NodeStatus.RUNNING
                self.job_context.update_job_node(node)
        manager.update_node_resource_usage(NodeType.WORKER, 0, 0.01, 256)
        hang = manager.all_running_node_hanged()
        self.assertTrue(hang)
        manager.update_node_resource_usage(NodeType.WORKER, 0, 0.5, 256)
        hang = manager.all_running_node_hanged()
        self.assertTrue(hang)

    def test_early_stop_part1(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()

        job_nodes = self.job_context.job_nodes()
        for node in job_nodes[NodeType.PS].values():
            node.status = NodeStatus.PENDING
            node.is_recovered_oom = True
            node.create_time = datetime.now()
            self.job_context.update_job_node(node)
        result, reason, msg = manager.should_early_stop()
        self.assertFalse(result)
        self.assertFalse(reason)
        self.assertFalse(msg)

        manager._remove_exited_node = True
        job_nodes = self.job_context.job_nodes()
        job_nodes[NodeType.WORKER][0].status = NodeStatus.FAILED
        job_nodes[NodeType.WORKER][0].id = 100
        job_nodes[NodeType.WORKER][0].rank_index = 100
        job_nodes[NodeType.WORKER][0].group = 101
        job_nodes[NodeType.WORKER][0].group_size = 1
        job_nodes[NodeType.WORKER][0].group_id = "rack-0"
        self.job_context.update_job_node(job_nodes[NodeType.WORKER][0])
        self.job_context.update_job_node_by_group(
            job_nodes[NodeType.WORKER][0]
        )
        manager.clear_exited_nodes()
        job_nodes = self.job_context.job_nodes()
        self.assertTrue(job_nodes[NodeType.WORKER][0].is_released)

        for node in job_nodes[NodeType.PS].values():
            node.status = NodeStatus.PENDING
            node.create_time = datetime.now() + timedelta(days=-1)
            node.is_recovered_oom = True
            self.job_context.update_job_node(node)
        result, reason, msg = manager.should_early_stop()
        self.assertTrue(result)
        self.assertTrue(reason)
        self.assertTrue(msg)

        job_nodes = self.job_context.job_nodes()
        for node in job_nodes[NodeType.PS].values():
            node.status = NodeStatus.RUNNING
            node.create_time = datetime.now() + timedelta(days=-1)
            node.is_recovered_oom = True
            self.job_context.update_job_node(node)
        result, reason, msg = manager.should_early_stop()
        self.assertFalse(result)
        self.assertFalse(reason)
        self.assertFalse(msg)

    def test_early_stop_part2(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()

        # ps normal + worker pending
        manager._ps_manager.find_pending_node_caused_training_hang = (
            mock.MagicMock(return_value=None)
        )
        manager._worker_manager.find_pending_node_caused_training_hang = (
            mock.MagicMock(return_value="worker0")
        )
        result, reason, msg = manager.should_early_stop()
        self.assertTrue(result)
        self.assertEqual(reason, JobExitReason.PENDING_TIMEOUT)
        self.assertTrue(msg)

        # ps normal + worker normal
        manager._ps_manager.find_pending_node_caused_training_hang = (
            mock.MagicMock(return_value=None)
        )
        manager._worker_manager.find_pending_node_caused_training_hang = (
            mock.MagicMock(return_value=None)
        )
        result, reason, msg = manager.should_early_stop()
        self.assertFalse(result)

        # ps pending + worker normal
        manager._ps_manager.find_pending_node_caused_training_hang = (
            mock.MagicMock(return_value="worker0")
        )
        manager._worker_manager.find_pending_node_caused_training_hang = (
            mock.MagicMock(return_value=None)
        )
        result, reason, msg = manager.should_early_stop()
        self.assertTrue(result)

        # ps pending + worker pending
        manager._ps_manager.find_pending_node_caused_training_hang = (
            mock.MagicMock(return_value="worker0")
        )
        manager._worker_manager.find_pending_node_caused_training_hang = (
            mock.MagicMock(return_value="worker0")
        )
        result, reason, msg = manager.should_early_stop()
        self.assertTrue(result)

    def test_early_stop_part3(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()

        manager.is_all_reduce_type_job = mock.MagicMock(return_value=True)
        manager._worker_manager.is_training_hang_by_insufficient_worker = (
            mock.MagicMock(return_value=True)
        )
        result, reason, msg = manager.should_early_stop()
        self.assertTrue(result)
        self.assertEqual(reason, JobExitReason.UNCOMPLETED_TIMEOUT)
        self.assertTrue(msg)

        manager.is_all_reduce_type_job = mock.MagicMock(return_value=False)
        result, reason, msg = manager.should_early_stop()
        self.assertFalse(result)

    def test_early_stop_part4(self):
        params = MockK8sAllreduceJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()

        manager._worker_manager.is_all_initial_workers_node_check_failed = (
            mock.MagicMock(return_value=True)
        )
        result, reason, msg = manager.should_early_stop()
        self.assertTrue(result)
        self.assertEqual(reason, JobExitReason.NODE_CHECK_FAILED)

        manager._worker_manager.is_all_initial_workers_node_check_failed = (
            mock.MagicMock(return_value=False)
        )
        manager._worker_manager.is_training_hang_by_pending = mock.MagicMock(
            return_value=False
        )
        manager._worker_manager.is_training_hang_by_insufficient_worker = (
            mock.MagicMock(return_value=False)
        )
        manager._worker_manager.get_pending_node_groups = mock.MagicMock(
            return_value=[]
        )
        manager.handle_node_group_pending()

    def test_when_node_not_init(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        job_context = get_job_context()
        job_nodes = job_context.job_nodes()
        self.assertTrue(len(job_nodes) == 0)

        manager.update_node_resource_usage(NodeType.WORKER, 0, 10, 10240, None)

    def test_start_and_stop(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())

        manager.start()
        node = Node(
            NodeType.WORKER,
            100,
            rank_index=0,
            status=NodeStatus.INITIAL,
            node_group=0,
            node_group_size=1,
            node_group_id="rack0",
            relaunchable=True,
            name="test-0",
        )
        self.job_context.update_job_node(node)
        self.job_context.update_job_node_by_group(node)

        active_threads_name = [t.name for t in threading.enumerate()]
        self.assertIn("node_monitor", active_threads_name)
        self.assertIn("node_heartbeat_monitor", active_threads_name)
        manager.stop()

    def test_concurrency_heart_beat_collecting(self):
        params = MockK8sAllreduceJobArgs()
        worker_size = 1000
        params.initilize(worker_size)
        manager = create_job_manager(params, PerfMonitor())
        manager._scaler._check_master_service_avaliable = mock.MagicMock(
            return_value=True
        )
        manager.start()

        job_nodes = self.job_context.job_nodes()
        self.assertEqual(len(job_nodes[NodeType.WORKER]), worker_size)
        for i, node in job_nodes[NodeType.WORKER].items():
            self.assertEqual(node.id, i)
            self.assertEqual(node.heartbeat_time, 0)
        futures = []
        with ThreadPoolExecutor(max_workers=100) as executor:
            for i in range(worker_size):
                futures.append(
                    executor.submit(
                        manager.collect_node_heart_beat, NodeType.WORKER, i, i
                    )
                )

            for future in futures:
                future.result()

        self.assertEqual(len(futures), worker_size)
        job_nodes = self.job_context.job_nodes()
        for i, node in job_nodes[NodeType.WORKER].items():
            self.assertEqual(node.id, i)
            self.assertEqual(node.heartbeat_time, i)

        manager.stop()
        self.job_context.clear_job_nodes()

        # test when job manager not init
        try:
            manager.collect_node_heart_beat("worker", 1, 111)
        except Exception:
            self.fail()

    def test_get_pending_timeout(self):
        _dlrover_context.seconds_to_wait_pending_pod = 700
        self.assertEqual(get_pending_timeout(), 700)
        _dlrover_context.seconds_to_wait_pending_pod = 0
        self.assertEqual(get_pending_timeout(), 600)
        # reset
        _dlrover_context.seconds_to_wait_pending_pod = 900

    @patch.object(DistributedJobManager, "_report_event")
    def test_process_diagnosis_action(self, mock_method):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())

        manager.process_diagnosis_action(None)
        self.assertEqual(mock_method.call_count, 0)

        manager.process_diagnosis_action(NoAction())
        self.assertEqual(mock_method.call_count, 0)

        manager.process_diagnosis_action(EventAction())
        self.assertEqual(mock_method.call_count, 1)

    def test_process_event_safely(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())

        manager._process_event = mock.MagicMock(side_effect=RuntimeError)
        try:
            manager._process_event_safely(None)
        except Exception:
            self.fail()

    @patch(
        "dlrover.python.master.node.dist_job_manager.DistributedJobManager."
        "_process_event_safely"
    )
    def test_process_node_action(self, mock_process_event):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())

        # no target node
        action = NodeAction(node_id=123, node_type="worker")
        manager._process_node_action(action)

        # with target node
        get_job_context()._job_nodes = {"worker": {0: Node("worker", 0)}}
        action = NodeAction(node_id=0, node_type="worker")
        manager._process_node_action(action)
        mock_process_event.assert_called_once()

    @patch(
        "dlrover.python.master.node.dist_job_manager.DistributedJobManager."
        "_process_event_safely"
    )
    def test_master_restart_with_node_relaunched(self, mock_process_event):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())

        # node0 -> node2 and node1 -> node3 before master restart
        node0 = Node(
            NodeType.WORKER, 0, rank_index=0, status=NodeStatus.INITIAL
        )
        node1 = Node(
            NodeType.WORKER, 1, rank_index=1, status=NodeStatus.INITIAL
        )
        node2 = Node(
            NodeType.WORKER, 2, rank_index=0, status=NodeStatus.RUNNING
        )
        node3 = Node(
            NodeType.WORKER, 3, rank_index=1, status=NodeStatus.RUNNING
        )

        list_nodes = [node2, node3]
        exist_nodes: Dict[str, Dict[int, Node]] = {
            NodeType.WORKER: {0: node0, 1: node1}
        }
        manager.get_job_nodes = mock.MagicMock(return_value=exist_nodes)
        manager._process_list_nodes(list_nodes)

        # assert node0 and node1 got deleted event
        self.assertEqual(mock_process_event.call_count, 4)

        third_call_args, _ = mock_process_event.call_args_list[2]
        third_event = third_call_args[0]
        self.assertEqual(third_event.event_type, NodeEventType.DELETED)
        self.assertEqual(third_event.node.id, 0)
        self.assertEqual(third_event.node.rank_index, 0)

        fourth_call_args, _ = mock_process_event.call_args_list[3]
        forth_event = fourth_call_args[0]
        self.assertEqual(forth_event.event_type, NodeEventType.DELETED)
        self.assertEqual(forth_event.node.id, 1)
        self.assertEqual(forth_event.node.rank_index, 1)

    def test_restart_allreduce_job(self):
        params = MockK8sAllreduceJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        manager._scaler.scale = mock.MagicMock(return_value=None)

        # Mock job context methods
        job_context = get_job_context()
        job_context.inc_job_restart_count = mock.MagicMock(return_value=1)
        job_context.request_stop = mock.MagicMock(return_value=None)

        # Set initial job stage
        job_context.update_job_stage(JobStage.JOB_RUNNING)

        # Set worker nodes to various statuses to test different scenarios
        job_nodes = job_context.job_nodes()
        job_nodes[NodeType.WORKER][0].status = NodeStatus.RUNNING
        job_nodes[NodeType.WORKER][0].rank_index = 0
        job_nodes[NodeType.WORKER][1].status = NodeStatus.PENDING
        job_nodes[NodeType.WORKER][1].rank_index = 1
        job_nodes[NodeType.WORKER][2].status = NodeStatus.FINISHED
        job_nodes[NodeType.WORKER][2].rank_index = 2
        job_nodes[NodeType.WORKER][3].status = NodeStatus.FINISHED
        job_nodes[NodeType.WORKER][3].rank_index = 0

        manager.restart()
        manager._scaler.scale.assert_called_once()
        call_args_list = manager._scaler.scale.call_args[0][0]
        self.assertGreaterEqual(len(call_args_list.launch_nodes), 3)

    def test_restart_non_allreduce_job(self):
        params = MockK8sPSJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._scaler.scale = mock.MagicMock(return_value=None)

        manager.restart()
        manager._scaler.scale.assert_not_called()

    def test_restart_over_limit(self):
        params = MockK8sAllreduceJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        manager._scaler.scale = mock.MagicMock(return_value=None)

        job_context = get_job_context()
        job_context.inc_job_restart_count = mock.MagicMock(return_value=10)
        job_context.request_stop = mock.MagicMock(return_value=None)

        # Set global max restart count to a low value
        from dlrover.python.common.global_context import Context

        dlrover_context = Context.singleton_instance()
        dlrover_context.job_max_restart_count = 5

        manager.restart()
        job_context.request_stop.assert_called_once()
        manager._scaler.scale.assert_not_called()

    def test_stop_job_when_insufficient_nodes_for_allreduce(self):
        params = MockK8sAllreduceJobArgs()
        params.initilize(worker_count=4)
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()

        # Mock the worker manager to return a min_nodes_required value
        manager._worker_manager.update_node_required_info((4, 4, 300))

        # Create a node that cannot be relaunched
        job_nodes = self.job_context.job_nodes()
        worker0 = job_nodes[NodeType.WORKER][0]
        worker0.status = NodeStatus.RUNNING
        worker0.max_relaunch_count = 3
        worker0.relaunch_count = 3  # Already relaunched max times
        self.job_context.update_job_node(worker0)

        # Mock _relaunch_node to verify it's not called
        manager._relaunch_node = mock.MagicMock()
        manager._k8s_client.list_namespaced_pod = mock.MagicMock(
            return_value=[]
        )

        # Create a deleted event for the worker
        node = Node(
            NodeType.WORKER,
            0,
            NodeResource(1, 4096),
            rank_index=0,
            status=NodeStatus.DELETED,
            max_relaunch_count=3,
            relaunch_count=3,
            name="test-worker-0",
        )
        node.exit_reason = NodeExitReason.FATAL_ERROR

        # Process the event - should trigger stop due to insufficient nodes
        manager._process_event(NodeEvent(NodeEventType.DELETED, node))

        # Verify that _relaunch_node was not called (should_relaunch=False)
        manager._relaunch_node.assert_not_called()

        # Verify that job was requested to stop
        self.assertTrue(self.job_context.is_stopped())

    def test_handle_training_failure_truncates_large_error_data(self):
        params = MockK8sAllreduceJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        manager._scaler.scale = MagicMock(return_value=None)

        large_payload = "X" * (10 * 1024 * 1024)  # 10 MB

        manager.handle_training_failure(
            NodeType.WORKER,
            0,
            error_data=large_payload,
            level=TrainingExceptionLevel.NODE_ERROR,
        )

        node = self.job_context.job_node(NodeType.WORKER, 0)
        from dlrover.python.master.node.dist_job_manager import (
            _MAX_ERROR_DATA_LEN,
        )

        self.assertLessEqual(len(node.exit_reason), _MAX_ERROR_DATA_LEN)
        self.assertEqual(node.exit_reason, large_payload[:_MAX_ERROR_DATA_LEN])

    def test_no_heartbeat_persists_terminal_deleted_status(self):
        """Regression for BUG#1.

        A no-heartbeat synthetic event carries status=FAILED with
        event_type=DELETED (see DistributedJobManager._get_dead_node_event).
        The state machine resolves it to the terminal DELETED status, so the
        node must be persisted as DELETED rather than left in the non-terminal
        FAILED state. Otherwise, when the stuck terminating pod later
        re-emits a DELETED event, the node transitions FAILED->DELETED
        (should_relaunch=False) and spuriously stops an all-reduce job even
        though the worker has already been relaunched.
        """
        params = MockK8sAllreduceJobArgs()
        params.initilize(worker_count=4)
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        manager._scaler.scale = mock.MagicMock(return_value=None)
        manager._k8s_client.list_namespaced_pod = mock.MagicMock(
            return_value=client.V1PodList(items=[])
        )

        # Fixed-size all-reduce world: min_nodes == worker_num, so losing one
        # non-relaunchable worker must stop the job.
        manager._worker_manager.update_node_required_info((4, 4, 300))

        worker0 = self.job_context.job_nodes()[NodeType.WORKER][0]
        worker0.status = NodeStatus.RUNNING
        worker0.relaunch_count = 0
        self.job_context.update_job_node(worker0)

        # 1) no-heartbeat synthetic event (status=FAILED, event DELETED),
        #    exactly as built by _get_dead_node_event.
        dead_node = Node(
            NodeType.WORKER,
            0,
            NodeResource(1, 4096),
            rank_index=0,
            status=NodeStatus.FAILED,
            name="test-worker-0",
        )
        dead_node.exit_reason = NodeExitReason.NO_HEARTBEAT
        manager._process_event(NodeEvent(NodeEventType.DELETED, dead_node))

        persisted = self.job_context.job_nodes()[NodeType.WORKER][0]
        # The node must be in the terminal DELETED status, not FAILED.
        self.assertEqual(persisted.status, NodeStatus.DELETED)
        # The dead node has been relaunched (count 0 -> 1) and is not
        # relaunchable anymore.
        self.assertEqual(persisted.relaunch_count, 1)
        self.assertFalse(persisted.relaunchable)

        # 2) The stuck terminating pod re-emits a DELETED event later. Since
        #    the node is already terminal DELETED, this must be a no-op and
        #    must NOT stop the job (its replacement is already running).
        reemit_node = Node(
            NodeType.WORKER,
            0,
            NodeResource(1, 4096),
            rank_index=0,
            status=NodeStatus.DELETED,
            name="test-worker-0",
        )
        manager._process_event(NodeEvent(NodeEventType.DELETED, reemit_node))

        self.assertFalse(self.job_context.is_stopped())

    def test_allreduce_not_stopped_when_replacement_pending(self):
        """Regression: a failed worker that has already been relaunched
        must not stop an all-reduce job when its old pod's trailing
        FAILED->DELETED event arrives.

        This mirrors the incident where a worker crashed (RUNNING->FAILED
        via a genuine K8s MODIFIED event, relaunch decided) and then the
        old crashed pod's deletion (FAILED->DELETED via MODIFIED) arrived
        before the replacement pod was running. The top-of-_process_event
        skip guard cannot help here because it queries K8s pods and the
        replacement pod is not up yet; the all-reduce stop check must
        instead see the replacement node already tracked in the job
        context and skip the stop.
        """
        params = MockK8sAllreduceJobArgs()
        params.initilize(worker_count=4)
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        manager._scaler.scale = mock.MagicMock(return_value=None)
        # No K8s pod for the replacement yet: the race window in which the
        # top skip guard (which queries K8s pods) cannot find a running
        # replacement pod.
        manager._k8s_client.list_namespaced_pod = mock.MagicMock(
            return_value=[]
        )
        # Fixed-size all-reduce world: min_nodes == worker_num, so losing
        # one non-relaunchable worker with no replacement must stop the job.
        manager._worker_manager.update_node_required_info((4, 4, 300))

        worker0 = self.job_context.job_nodes()[NodeType.WORKER][0]
        worker0.status = NodeStatus.RUNNING
        worker0.relaunch_count = 0
        self.job_context.update_job_node(worker0)

        # The crash carries exit_reason "Error" (== FATAL_ERROR); the job
        # is configured to relaunch fatal errors, so the worker relaunches.
        old_relaunch_always = _dlrover_context.relaunch_always
        _dlrover_context.relaunch_always = True
        try:
            # 1) worker-0 crashes: RUNNING -> FAILED (genuine K8s MODIFIED),
            #    relaunch is decided and the replacement node is registered.
            failed_node = Node(
                NodeType.WORKER,
                0,
                NodeResource(1, 4096),
                rank_index=0,
                status=NodeStatus.FAILED,
                name="test-worker-0",
            )
            failed_node.exit_reason = NodeExitReason.FATAL_ERROR
            manager._process_event(
                NodeEvent(NodeEventType.MODIFIED, failed_node)
            )
        finally:
            _dlrover_context.relaunch_always = old_relaunch_always

        # The replacement (rank 0) is now tracked, still INITIAL/PENDING,
        # and worker-0 has been relaunched (count 0 -> 1).
        persisted = self.job_context.job_nodes()[NodeType.WORKER][0]
        self.assertEqual(persisted.relaunch_count, 1)
        replacements = [
            w
            for wid, w in (manager.get_job_nodes()[NodeType.WORKER].items())
            if wid != 0 and w.rank_index == 0
        ]
        self.assertTrue(replacements)
        self.assertIn(
            replacements[0].status,
            [NodeStatus.INITIAL, NodeStatus.PENDING, NodeStatus.RUNNING],
        )
        self.assertFalse(self.job_context.is_stopped())

        # 2) The old crashed pod's deletion arrives (FAILED -> DELETED via
        #    MODIFIED) while the replacement pod is still not running. The
        #    job must NOT stop, because the rank is still covered.
        deleted_node = Node(
            NodeType.WORKER,
            0,
            NodeResource(1, 4096),
            rank_index=0,
            status=NodeStatus.DELETED,
            name="test-worker-0",
        )
        deleted_node.exit_reason = NodeExitReason.FATAL_ERROR
        manager._process_event(NodeEvent(NodeEventType.MODIFIED, deleted_node))

        self.assertFalse(self.job_context.is_stopped())

    def test_handle_training_failure_truncates_large_error_data(self):
        params = MockK8sAllreduceJobArgs()
        params.initilize()
        manager = create_job_manager(params, PerfMonitor())
        manager._init_nodes()
        manager._scaler.scale = MagicMock(return_value=None)

        large_payload = "X" * (10 * 1024 * 1024)  # 10 MB

        manager.handle_training_failure(
            NodeType.WORKER,
            0,
            error_data=large_payload,
            level=TrainingExceptionLevel.NODE_ERROR,
        )

        node = self.job_context.job_node(NodeType.WORKER, 0)
        self.assertEqual(JobConstant.MAX_ERROR_DATA_LEN, 8 * 1024)
        self.assertLessEqual(
            len(node.exit_reason), JobConstant.MAX_ERROR_DATA_LEN
        )
        self.assertEqual(
            node.exit_reason,
            large_payload[: JobConstant.MAX_ERROR_DATA_LEN],
        )


class JobContextTest(unittest.TestCase):
    def setUp(self):
        self.job_ctx = get_job_context()

    def tearDown(self):
        self.job_ctx.clear_job_node_groups()

    def test_node_group(self):
        self.assertEqual(self.job_ctx.job_node_groups(), {})
        self.assertEqual(list(self.job_ctx.job_node_groups_keys()), [])
        self.assertEqual(self.job_ctx.job_node_group(1), {})
        self.assertIsNone(self.job_ctx.job_group_node_by_rank(1, 0))

        node = Node(
            NodeType.WORKER,
            100,
            rank_index=0,
            status=NodeStatus.INITIAL,
            node_group=0,
            node_group_size=2,
            node_group_id="rack0",
        )
        self.job_ctx.update_job_node_by_group(node)
        self.assertEqual(list(self.job_ctx.job_node_groups_keys()), [0])
        self.assertEqual(list(self.job_ctx.job_node_group(0).keys()), [0])
        self.assertEqual(self.job_ctx.job_group_node_by_rank(0, 0).id, 100)

        node = Node(
            NodeType.WORKER,
            101,
            rank_index=1,
            status=NodeStatus.INITIAL,
            node_group=0,
            node_group_size=2,
            node_group_id="rack0",
        )
        self.job_ctx.update_job_node_by_group(node)
        self.assertEqual(list(self.job_ctx.job_node_groups_keys()), [0])
        self.assertEqual(list(self.job_ctx.job_node_group(0).keys()), [0, 1])
        self.assertEqual(self.job_ctx.job_group_node_by_rank(0, 1).id, 101)

        node = Node(
            NodeType.WORKER,
            200,
            rank_index=2,
            status=NodeStatus.INITIAL,
            node_group=1,
            node_group_size=2,
            node_group_id="rack1",
        )
        self.job_ctx.update_job_node_by_group(node)
        node = Node(
            NodeType.WORKER,
            201,
            rank_index=3,
            status=NodeStatus.INITIAL,
            node_group=1,
            node_group_size=2,
            node_group_id="rack1",
        )
        self.job_ctx.update_job_node_by_group(node)
        self.assertEqual(list(self.job_ctx.job_node_groups_keys()), [0, 1])
        self.assertEqual(list(self.job_ctx.job_node_group(0).keys()), [0, 1])
        self.assertEqual(list(self.job_ctx.job_node_group(1).keys()), [2, 3])


class LocalJobManagerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.job_context = get_job_context()

    def tearDown(self):
        self.job_context.clear_job_nodes()
        self.job_context.request_stop()

    def test_local_job_manager(self):
        args = LocalJobArgs("local", "default", "test")
        args.initilize()
        args.node_args[NodeType.WORKER].group_resource.count = 4
        job_manager = LocalJobManager(args)
        job_manager.start()

        job_context = get_job_context()
        job_nodes = job_context.job_nodes()
        self.assertEqual(len(job_nodes[NodeType.WORKER]), 4)
        gpu_stats: list[GPUStats] = [
            GPUStats(
                index=0,
                total_memory_mb=24000,
                used_memory_mb=4000,
                gpu_utilization=55.5,
            )
        ]
        job_manager.update_node_resource_usage(
            NodeType.WORKER, 0, 10, 10240, gpu_stats
        )

        job_nodes = job_context.job_nodes()
        worker = job_nodes[NodeType.WORKER][0]
        self.assertEqual(worker.used_resource.cpu, 10)
        self.assertEqual(worker.used_resource.memory, 10240)
        self.assertEqual(worker.used_resource.gpu_stats, gpu_stats)

        dataloader_config = DataLoaderConfig(1, "test_dataloader", 2, 3, 4)
        optimizer_config = OptimizerConfig(1, "test_optimizer", 2)
        paral_config = ParallelConfig(dataloader_config, optimizer_config)
        job_manager.update_node_paral_config(NodeType.WORKER, 0, paral_config)

        job_nodes = job_context.job_nodes()
        worker = job_nodes[NodeType.WORKER][0]
        self.assertEqual(worker.paral_config, paral_config)
        job_manager.handle_training_failure(NodeType.WORKER, 3)

        job_context.set_pre_check_status(PreCheckStatus.FAIL)
        self.assertEqual(job_context.get_pre_check_status(), "FAIL")

        job_context.update_total_worker_num(123)
        self.assertEqual(job_context.get_total_worker_num(), 123)

        self.assertFalse(job_context.is_stopped())
        job_context.request_stop()
        self.assertTrue(job_context.is_stopped())

        job_manager.restart()
        job_manager.stop()
        self.assertEqual(job_manager._stopped, True)

    def test_suspend_unsuspend_job_context(self):
        job_context = get_job_context()

        # test for regular suspend
        init_job_stage = JobStage.JOB_INIT
        job_context.update_job_stage(init_job_stage)

        job_context.request_suspend()
        self.assertEqual(job_context.is_suspended(), True)

        job_context.request_unsuspend()
        self.assertEqual(job_context.get_job_stage(), init_job_stage)

        # try to suspend stopped job, but not work
        job_context.request_stop()
        job_context.request_unsuspend()
        self.assertEqual(job_context.get_job_stage(), JobStage.JOB_STOPPED)

        job_context.request_suspend()
        self.assertEqual(job_context.get_job_stage(), JobStage.JOB_STOPPED)

    def test_job_restart_job_context(self):
        job_context = get_job_context()
        self.assertEqual(job_context.get_job_restart_count(), 0)
        self.assertEqual(job_context.inc_job_restart_count(), 1)


class _FakeKVStore:
    """A minimal in-memory KV store mimicking the master KVStoreService."""

    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key, b"")

    def set(self, key, value):
        self.store[key] = value
        return True


class PodEvictionSaveTest(unittest.TestCase):
    """EVICTION events: urgent save first, then relaunch the evicted pod.

    The eviction branch bypasses the node state machine: the node keeps
    its RUNNING status while the master waits for the urgent save.
    """

    def setUp(self):
        import dlrover.python.master.node.dist_job_manager as djm_module

        self._djm = djm_module
        self._ctx = djm_module._dlrover_context
        self._saved_ctx = (
            self._ctx.save_ckpt_on_eviction,
            self._ctx.eviction_save_timeout,
            self._ctx.urgent_save_dir,
        )
        self._ctx.save_ckpt_on_eviction = True
        self._ctx.eviction_save_timeout = 0.5
        self._ctx.urgent_save_dir = "/tmp/ckpt"
        self._saved_job_ctx = djm_module.job_ctx
        djm_module.job_ctx = SimpleNamespace(
            is_stopping=lambda: False,
            is_restarting=lambda: False,
        )
        self.kv = _FakeKVStore()
        register_master_kv_store(self.kv)
        self._poll_patch = patch(
            "dlrover.python.master.node.dist_job_manager"
            "._EVICTION_SAVE_POLL_INTERVAL_SECONDS",
            0.01,
        )
        self._poll_patch.start()

    def tearDown(self):
        self._poll_patch.stop()
        (
            self._ctx.save_ckpt_on_eviction,
            self._ctx.eviction_save_timeout,
            self._ctx.urgent_save_dir,
        ) = self._saved_ctx
        self._djm.job_ctx = self._saved_job_ctx
        register_master_kv_store(None)

    def _new_manager(self, node_status=NodeStatus.RUNNING):
        manager = DistributedJobManager.__new__(DistributedJobManager)
        manager._eviction_lock = threading.Lock()
        manager._eviction_pending = {}
        manager._eviction_save_ts = 0.0
        manager._eviction_save_finished_at = 0.0
        manager._k8s_client = MagicMock()
        manager._relaunch_node = MagicMock()
        manager._job_context = SimpleNamespace(
            update_job_node=lambda n: None,
            update_job_node_by_group=lambda n: None,
        )
        node = Node(
            NodeType.WORKER,
            0,
            NodeResource(4, 8192),
            name="worker-0",
            status=node_status,
        )
        manager.get_job_nodes = lambda: {NodeType.WORKER: {0: node}}
        return manager, node

    def _wait_condition(self, fn, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if fn():
                return True
            time.sleep(0.01)
        return False

    def test_eviction_disabled_is_noop(self):
        self._ctx.save_ckpt_on_eviction = False
        manager, node = self._new_manager()
        manager._process_event(NodeEvent(NodeEventType.EVICTION, node))
        self.assertEqual(manager._eviction_pending, {})
        self.assertEqual(self.kv.store, {})
        manager._relaunch_node.assert_not_called()

    def test_flagged_modified_event_becomes_eviction(self):
        # A MODIFIED event of a pod carrying the eviction label is routed
        # to the eviction branch without touching the state machine.
        manager, node = self._new_manager()
        node.is_evicted = True
        manager._process_event(NodeEvent(NodeEventType.MODIFIED, node))
        self.assertTrue(manager._eviction_save_ts > 0)
        self.assertIn("worker-0", manager._eviction_pending)
        # The node status is untouched by the eviction branch.
        self.assertEqual(node.status, NodeStatus.RUNNING)

    def test_eviction_publishes_urgent_save_cmd(self):
        manager, node = self._new_manager()
        manager._process_event(NodeEvent(NodeEventType.EVICTION, node))

        cmd = parse_payload(self.kv.store.get(KV_CMD_KEY))
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["action"], ACTION_SAVE)
        self.assertEqual(cmd["save_dir"], "/tmp/ckpt")
        self.assertIn("eviction:worker-0", cmd["reason"])
        self.assertEqual(manager._eviction_save_ts, cmd["ts"])

        # The waiter relaunches the node on timeout (no result comes).
        self.assertTrue(
            self._wait_condition(lambda: manager._relaunch_node.called)
        )
        self.assertFalse(node.relaunchable)
        manager._k8s_client.delete_pod.assert_called_with("worker-0")
        self.assertEqual(manager._eviction_pending, {})
        self.assertEqual(manager._eviction_save_ts, 0.0)
        # A timed-out save does not open the skip-saving window.
        self.assertEqual(manager._eviction_save_finished_at, 0.0)

    def test_eviction_dedupes_nodes_during_in_flight_save(self):
        manager, node = self._new_manager()
        manager._process_event(NodeEvent(NodeEventType.EVICTION, node))
        first_ts = manager._eviction_save_ts

        # A repeated event of the same node and an event of another
        # evicted node join the in-flight save without a new command.
        manager._process_event(NodeEvent(NodeEventType.EVICTION, node))
        node1 = Node(
            NodeType.WORKER,
            1,
            NodeResource(4, 8192),
            name="worker-1",
            status=NodeStatus.RUNNING,
        )
        manager.get_job_nodes = lambda: {NodeType.WORKER: {0: node, 1: node1}}
        manager._process_event(NodeEvent(NodeEventType.EVICTION, node1))

        self.assertEqual(manager._eviction_save_ts, first_ts)
        self.assertEqual(len(manager._eviction_pending), 2)
        cmd = parse_payload(self.kv.store.get(KV_CMD_KEY))
        self.assertEqual(cmd["ts"], first_ts)

        self.assertTrue(
            self._wait_condition(lambda: manager._relaunch_node.called)
        )

    def test_saved_result_relaunches_and_opens_skip_window(self):
        manager, node = self._new_manager()
        manager._process_event(NodeEvent(NodeEventType.EVICTION, node))
        cmd_ts = manager._eviction_save_ts
        self.kv.store[result_key(cmd_ts)] = build_result(
            cmd_ts, STATUS_SAVED, "tracker flipped", step=42
        )

        self.assertTrue(
            self._wait_condition(lambda: manager._relaunch_node.called)
        )
        self.assertFalse(node.relaunchable)
        manager._k8s_client.delete_pod.assert_called_with("worker-0")
        self.assertTrue(manager._eviction_save_finished_at > 0)

        # Training sleeps after the urgent save: another eviction within
        # one timeout window is relaunched directly without a new save.
        self.kv.store.pop(KV_CMD_KEY)
        node2 = Node(
            NodeType.WORKER,
            2,
            NodeResource(4, 8192),
            name="worker-2",
            status=NodeStatus.RUNNING,
        )
        manager.get_job_nodes = lambda: {NodeType.WORKER: {2: node2}}
        manager._process_event(NodeEvent(NodeEventType.EVICTION, node2))
        manager._relaunch_node.assert_called_with(node2)
        self.assertNotIn(KV_CMD_KEY, self.kv.store)
        self.assertEqual(manager._eviction_pending, {})

    def test_error_result_relaunches_without_skip_window(self):
        manager, node = self._new_manager()
        manager._process_event(NodeEvent(NodeEventType.EVICTION, node))
        cmd_ts = manager._eviction_save_ts
        self.kv.store[result_key(cmd_ts)] = build_result(
            cmd_ts, STATUS_ERROR, "aborted: workers stopped"
        )

        self.assertTrue(
            self._wait_condition(lambda: manager._relaunch_node.called)
        )
        self.assertEqual(manager._eviction_save_finished_at, 0.0)

    def test_eviction_ignores_not_running_or_non_worker_nodes(self):
        manager, node = self._new_manager(node_status=NodeStatus.FAILED)
        manager._process_event(NodeEvent(NodeEventType.EVICTION, node))
        self.assertEqual(manager._eviction_pending, {})

        ps_node = Node(
            NodeType.PS,
            0,
            NodeResource(4, 8192),
            name="ps-0",
            status=NodeStatus.RUNNING,
        )
        manager._process_event(NodeEvent(NodeEventType.EVICTION, ps_node))
        self.assertEqual(manager._eviction_pending, {})

    def test_eviction_without_save_dir_relaunches_directly(self):
        self._ctx.urgent_save_dir = ""
        manager, node = self._new_manager()
        manager._process_event(NodeEvent(NodeEventType.EVICTION, node))
        manager._relaunch_node.assert_called_once_with(node)
        self.assertEqual(self.kv.store, {})
        manager._k8s_client.delete_pod.assert_called_with("worker-0")

    def test_relaunch_evicted_node_skips_released_node(self):
        manager, node = self._new_manager()
        node.is_released = True
        manager._relaunch_evicted_node(node)
        manager._relaunch_node.assert_not_called()
        manager._k8s_client.delete_pod.assert_not_called()


class PodLabelCheckpointTest(unittest.TestCase):
    """A growing checkpoint label on worker-0 requests an urgent save.

    The save uses the same marker protocol as the eviction save, but
    training keeps running afterwards: nothing is relaunched. Only the
    worker-0 pod is watched and only a strictly growing value triggers.
    """

    _LABEL_KEY = "kubemaker.alipay.com/checkpoint"
    _SAVED_LABEL_KEY = "kubemaker.alipay.com/checkpoint-saved"

    def setUp(self):
        import dlrover.python.master.node.dist_job_manager as djm_module

        self._djm = djm_module
        self._ctx = djm_module._dlrover_context
        self._saved_ctx = (
            self._ctx.save_ckpt_on_label,
            self._ctx.save_ckpt_on_eviction,
            self._ctx.checkpoint_pod_label_key,
            getattr(self._ctx, "checkpoint_saved_pod_label_key", ""),
            self._ctx.eviction_save_timeout,
            self._ctx.urgent_save_dir,
        )
        self._ctx.save_ckpt_on_label = True
        self._ctx.save_ckpt_on_eviction = False
        self._ctx.checkpoint_pod_label_key = self._LABEL_KEY
        self._ctx.checkpoint_saved_pod_label_key = self._SAVED_LABEL_KEY
        self._ctx.eviction_save_timeout = 0.5
        self._ctx.urgent_save_dir = "/tmp/ckpt"
        self._saved_job_ctx = djm_module.job_ctx
        djm_module.job_ctx = SimpleNamespace(
            is_stopping=lambda: False,
            is_restarting=lambda: False,
        )
        self.kv = _FakeKVStore()
        register_master_kv_store(self.kv)
        self._poll_patch = patch(
            "dlrover.python.master.node.dist_job_manager"
            "._EVICTION_SAVE_POLL_INTERVAL_SECONDS",
            0.01,
        )
        self._poll_patch.start()

    def tearDown(self):
        self._poll_patch.stop()
        (
            self._ctx.save_ckpt_on_label,
            self._ctx.save_ckpt_on_eviction,
            self._ctx.checkpoint_pod_label_key,
            self._ctx.checkpoint_saved_pod_label_key,
            self._ctx.eviction_save_timeout,
            self._ctx.urgent_save_dir,
        ) = self._saved_ctx
        self._djm.job_ctx = self._saved_job_ctx
        register_master_kv_store(None)

    def _new_manager(self, node_status=NodeStatus.RUNNING):
        manager = DistributedJobManager.__new__(DistributedJobManager)
        manager._eviction_lock = threading.Lock()
        manager._eviction_pending = {}
        manager._eviction_save_ts = 0.0
        manager._eviction_save_finished_at = 0.0
        manager._checkpoint_labels = {}
        manager._checkpoint_labels_acknowledged = {}
        manager._checkpoint_pod_name = ""
        manager._k8s_client = MagicMock()
        manager._relaunch_node = MagicMock()
        manager._relaunch_evicted_node = MagicMock()
        manager._job_context = SimpleNamespace(
            update_job_node=lambda n: None,
            update_job_node_by_group=lambda n: None,
        )
        node = Node(
            NodeType.WORKER,
            0,
            NodeResource(4, 8192),
            name="worker-0",
            status=node_status,
        )
        node.checkpoint_label_value = 0
        manager.get_job_nodes = lambda: {NodeType.WORKER: {0: node}}
        return manager, node

    def _wait_condition(self, fn, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if fn():
                return True
            time.sleep(0.01)
        return False

    def _wait_idle(self, manager):
        return self._wait_condition(lambda: manager._eviction_save_ts == 0.0)

    def test_disabled_or_no_label_is_noop(self):
        self._ctx.save_ckpt_on_label = False
        manager, node = self._new_manager()
        node.checkpoint_label_value = 100
        manager._handle_pod_checkpoint(node)
        self.assertEqual(manager._checkpoint_labels, {})
        self.assertEqual(self.kv.store, {})

        self._ctx.save_ckpt_on_label = True
        self._ctx.checkpoint_pod_label_key = ""
        manager._handle_pod_checkpoint(node)
        self.assertEqual(manager._checkpoint_labels, {})
        self.assertEqual(self.kv.store, {})

    def test_growth_requests_urgent_save_once(self):
        manager, node = self._new_manager()

        # No label yet (value 0): only the record is created.
        manager._handle_pod_checkpoint(node)
        self.assertEqual(
            manager._checkpoint_labels, {self._LABEL_KEY: {"worker-0": 0}}
        )
        self.assertEqual(self.kv.store, {})

        # The label appears with a timestamp: an urgent save is
        # requested through the marker protocol.
        node.checkpoint_label_value = 1761500000
        manager._handle_pod_checkpoint(node)
        cmd = parse_payload(self.kv.store.get(KV_CMD_KEY))
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["action"], ACTION_SAVE)
        self.assertEqual(cmd["save_dir"], "/tmp/ckpt")
        self.assertEqual(
            cmd["reason"],
            "checkpoint-label:worker-0=1761500000",
        )
        self.assertEqual(manager._eviction_save_ts, cmd["ts"])
        self.assertEqual(
            manager._checkpoint_labels,
            {self._LABEL_KEY: {"worker-0": 1761500000}},
        )
        cmd_ts = cmd["ts"]

        # Watch events and the periodic list re-sync re-read the same
        # pod yaml: an unchanged value must not request another save.
        manager._handle_pod_checkpoint(node)
        manager._handle_pod_checkpoint(node)
        self.assertEqual(manager._eviction_save_ts, cmd_ts)
        self.assertEqual(
            parse_payload(self.kv.store.get(KV_CMD_KEY))["ts"],
            cmd_ts,
        )

        # Training keeps running: nothing is relaunched, and the
        # label save does not open the eviction skip-saving window.
        self.kv.store[result_key(cmd_ts)] = build_result(
            cmd_ts, STATUS_SAVED, "tracker flipped", step=7
        )
        self.assertTrue(self._wait_idle(manager))
        manager._relaunch_node.assert_not_called()
        manager._relaunch_evicted_node.assert_not_called()
        manager._k8s_client.delete_pod.assert_not_called()
        self.assertEqual(manager._eviction_save_finished_at, 0.0)

        # A later, larger timestamp requests another save.
        self.kv.store.clear()
        node.checkpoint_label_value = 1761500900
        manager._handle_pod_checkpoint(node)
        cmd = parse_payload(self.kv.store.get(KV_CMD_KEY))
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["reason"], "checkpoint-label:worker-0=1761500900")
        self.assertTrue(self._wait_idle(manager))

    def test_label_removal_resets_the_record(self):
        manager, node = self._new_manager()
        node.checkpoint_label_value = 500
        manager._handle_pod_checkpoint(node)
        self.assertEqual(
            parse_payload(self.kv.store.get(KV_CMD_KEY))["reason"],
            "checkpoint-label:worker-0=500",
        )
        self.assertTrue(self._wait_idle(manager))

        # The label is removed (e.g. worker-0 is relaunched without
        # it): the record drops to 0 without requesting a save.
        self.kv.store.clear()
        node.checkpoint_label_value = 0
        manager._handle_pod_checkpoint(node)
        self.assertEqual(
            manager._checkpoint_labels, {self._LABEL_KEY: {"worker-0": 0}}
        )
        self.assertEqual(self.kv.store, {})

        # The same timestamp on the new pod grows from 0 again.
        self.kv.store.clear()
        node.checkpoint_label_value = 500
        manager._handle_pod_checkpoint(node)
        cmd = parse_payload(self.kv.store.get(KV_CMD_KEY))
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["reason"], "checkpoint-label:worker-0=500")
        self.assertTrue(self._wait_idle(manager))

    def test_growth_joins_in_flight_save(self):
        manager, node = self._new_manager()
        node.checkpoint_label_value = 100
        manager._handle_pod_checkpoint(node)
        cmd_ts = manager._eviction_save_ts

        # The label grows again while the first save is in flight: the
        # pending save covers it, no second command is published.
        node.checkpoint_label_value = 200
        manager._handle_pod_checkpoint(node)
        self.assertEqual(manager._eviction_save_ts, cmd_ts)
        self.assertEqual(
            manager._checkpoint_labels, {self._LABEL_KEY: {"worker-0": 200}}
        )
        self.assertEqual(
            parse_payload(self.kv.store.get(KV_CMD_KEY))["ts"], cmd_ts
        )

        self.assertTrue(self._wait_idle(manager))

    def test_eviction_joins_label_save(self):
        # An eviction seen while a label save is in flight joins it
        # (one pending marker request at a time) and is relaunched once
        # that save completes.
        self._ctx.save_ckpt_on_eviction = True
        manager, node = self._new_manager()
        node.checkpoint_label_value = 100
        manager._handle_pod_checkpoint(node)
        cmd_ts = manager._eviction_save_ts
        manager._relaunch_evicted_node.reset_mock()

        evicted = Node(
            NodeType.WORKER,
            1,
            NodeResource(4, 8192),
            name="worker-1",
            status=NodeStatus.RUNNING,
        )
        manager.get_job_nodes = lambda: {NodeType.WORKER: {1: evicted}}
        evicted.is_evicted = True
        manager.get_job_nodes = lambda: {NodeType.WORKER: {1: evicted}}
        manager._process_event(NodeEvent(NodeEventType.MODIFIED, evicted))
        self.assertEqual(manager._eviction_save_ts, cmd_ts)
        self.assertIn("worker-1", manager._eviction_pending)
        self.assertEqual(
            parse_payload(self.kv.store.get(KV_CMD_KEY))["ts"], cmd_ts
        )

        self.kv.store[result_key(cmd_ts)] = build_result(
            cmd_ts, STATUS_SAVED, "tracker flipped", step=9
        )
        self.assertTrue(
            self._wait_condition(lambda: manager._relaunch_evicted_node.called)
        )
        # The eviction save opened the skip window (training slept).
        self.assertTrue(manager._eviction_save_finished_at > 0)

    def test_ignores_other_nodes_and_not_running_worker0(self):
        manager, node = self._new_manager(node_status=NodeStatus.PENDING)
        node.checkpoint_label_value = 100
        manager._handle_pod_checkpoint(node)
        self.assertEqual(self.kv.store, {})
        self.assertEqual(manager._checkpoint_labels, {})

        for node_type, node_id in (
            (NodeType.WORKER, 2),
            (NodeType.PS, 0),
        ):
            other = Node(
                node_type,
                node_id,
                NodeResource(4, 8192),
                name=f"{node_type}-{node_id}",
                status=NodeStatus.RUNNING,
            )
            other.checkpoint_label_value = 100
            manager._handle_pod_checkpoint(other)
        self.assertEqual(self.kv.store, {})
        self.assertEqual(manager._checkpoint_labels, {})

        deleted = Node(
            NodeType.WORKER,
            0,
            NodeResource(4, 8192),
            name="worker-0",
            status=NodeStatus.DELETED,
        )
        deleted.checkpoint_label_value = 100
        manager._handle_pod_checkpoint(deleted)
        self.assertEqual(self.kv.store, {})
        self.assertEqual(manager._checkpoint_labels, {})

    def test_process_event_routes_the_label(self):
        # _process_event checks the label of every non-DELETED event
        # before it goes on into the node state machine (the event is
        # not short-circuited: worker-0 stays a regular RUNNING node).
        manager, node = self._new_manager()
        node.checkpoint_label_value = 100
        manager._handle_pod_checkpoint = MagicMock()
        try:
            manager._process_event(NodeEvent(NodeEventType.MODIFIED, node))
        except AttributeError:
            # The __new__-built manager has no state machine behind
            # the hook; only the routing is under test here.
            pass
        manager._handle_pod_checkpoint.assert_called_once_with(node)

        node.checkpoint_label_value = None
        manager._handle_pod_checkpoint.reset_mock()
        try:
            manager._process_event(NodeEvent(NodeEventType.MODIFIED, node))
        except AttributeError:
            pass
        manager._handle_pod_checkpoint.assert_not_called()

    def test_skipped_while_job_restarting(self):
        manager, node = self._new_manager()
        node.checkpoint_label_value = 100
        self._djm.job_ctx = SimpleNamespace(
            is_stopping=lambda: False,
            is_restarting=lambda: True,
        )
        manager._handle_pod_checkpoint(node)
        self.assertEqual(self.kv.store, {})
        self.assertEqual(manager._checkpoint_labels, {})

        # The request is honoured once the job is back to training
        # and the next pod yaml (watch event or list re-sync) arrives.
        self._djm.job_ctx = SimpleNamespace(
            is_stopping=lambda: False,
            is_restarting=lambda: False,
        )
        manager._handle_pod_checkpoint(node)
        self.assertIsNotNone(parse_payload(self.kv.store.get(KV_CMD_KEY)))
        self.assertTrue(self._wait_idle(manager))

    def _saved_result(self, cmd_ts, step=7):
        self.kv.store[result_key(cmd_ts)] = build_result(
            cmd_ts, STATUS_SAVED, "tracker flipped", step=step
        )

    def _saved_label_patches(self, manager):
        return manager._k8s_client.patch_labels_to_pod.call_args_list

    def test_saved_label_is_set_after_the_save(self):
        manager, node = self._new_manager()

        # No checkpoint label: nothing is requested and nothing is
        # acknowledged, even when some other save completes.
        manager._handle_pod_checkpoint(node)
        self.kv.store[result_key(1.0)] = build_result(
            1.0, STATUS_SAVED, "unrelated"
        )
        self.assertEqual(manager._eviction_save_ts, 0.0)
        self.assertEqual(self._saved_label_patches(manager), [])

        node.checkpoint_label_value = 1761500000
        manager._handle_pod_checkpoint(node)
        cmd_ts = manager._eviction_save_ts
        # Not before the agent reports the completed save.
        self.assertEqual(self._saved_label_patches(manager), [])

        self._saved_result(cmd_ts)
        self.assertTrue(self._wait_idle(manager))
        self.assertEqual(
            self._saved_label_patches(manager),
            [call("worker-0", {self._SAVED_LABEL_KEY: "1761500000"})],
        )
        self.assertEqual(
            manager._checkpoint_labels_acknowledged,
            {self._LABEL_KEY: {"worker-0": 1761500000}},
        )

        # The pod yaml re-read after the patch carries the unchanged
        # checkpoint label: no new save and no second acknowledgement.
        self.kv.store.clear()
        manager._handle_pod_checkpoint(node)
        self.assertNotIn(KV_CMD_KEY, self.kv.store)
        self.assertEqual(len(self._saved_label_patches(manager)), 1)

    def test_growth_in_flight_is_acknowledged_with_the_final_value(self):
        manager, node = self._new_manager()
        node.checkpoint_label_value = 100
        manager._handle_pod_checkpoint(node)
        cmd_ts = manager._eviction_save_ts
        # The label grows again while the save is in flight.
        node.checkpoint_label_value = 200
        manager._handle_pod_checkpoint(node)
        self.assertEqual(manager._eviction_save_ts, cmd_ts)

        # The completed checkpoint covers the later value too: it is
        # acknowledged once, with the value the platform sees now.
        self._saved_result(cmd_ts)
        self.assertTrue(self._wait_idle(manager))
        self.assertEqual(
            self._saved_label_patches(manager),
            [call("worker-0", {self._SAVED_LABEL_KEY: "200"})],
        )

    def test_no_saved_label_unless_the_save_completed(self):
        # A timed-out save (the agent never reported) is not
        # acknowledged.
        manager, node = self._new_manager()
        node.checkpoint_label_value = 100
        manager._handle_pod_checkpoint(node)
        self.assertTrue(self._wait_idle(manager))
        self.assertEqual(self._saved_label_patches(manager), [])

        # Neither is a save the agent reported as failed.
        self.kv.store.clear()
        node.checkpoint_label_value = 200
        manager._handle_pod_checkpoint(node)
        self.kv.store[result_key(manager._eviction_save_ts)] = build_result(
            manager._eviction_save_ts, STATUS_ERROR, "aborted"
        )
        self.assertTrue(self._wait_idle(manager))
        self.assertEqual(self._saved_label_patches(manager), [])
        self.assertEqual(manager._checkpoint_labels_acknowledged, {})

    def test_eviction_alone_gets_no_saved_label(self):
        self._ctx.save_ckpt_on_eviction = True
        manager, node = self._new_manager()
        evicted = Node(
            NodeType.WORKER,
            1,
            NodeResource(4, 8192),
            name="worker-1",
            status=NodeStatus.RUNNING,
        )
        evicted.is_evicted = True
        manager.get_job_nodes = lambda: {NodeType.WORKER: {1: evicted}}
        manager._process_event(NodeEvent(NodeEventType.MODIFIED, evicted))
        self._saved_result(manager._eviction_save_ts)
        self.assertTrue(
            self._wait_condition(lambda: manager._relaunch_evicted_node.called)
        )
        self.assertEqual(self._saved_label_patches(manager), [])

    def test_eviction_joining_a_label_save_acknowledges_first(self):
        # The checkpoint label requested the save and an eviction joins
        # it: the platform gets its acknowledgement, and it is written
        # before the relaunch (which may replace worker-0 itself).
        self._ctx.save_ckpt_on_eviction = True
        manager, node = self._new_manager()
        node.checkpoint_label_value = 100
        manager._handle_pod_checkpoint(node)
        cmd_ts = manager._eviction_save_ts

        evicted = Node(
            NodeType.WORKER,
            1,
            NodeResource(4, 8192),
            name="worker-1",
            status=NodeStatus.RUNNING,
        )
        evicted.is_evicted = True
        manager.get_job_nodes = lambda: {NodeType.WORKER: {1: evicted}}
        manager._process_event(NodeEvent(NodeEventType.MODIFIED, evicted))
        self.assertEqual(manager._eviction_save_ts, cmd_ts)

        order = []
        manager._k8s_client.patch_labels_to_pod.side_effect = (
            lambda *a, **k: order.append("ack")
        )
        manager._relaunch_evicted_node.side_effect = (
            lambda *a, **k: order.append("relaunch")
        )
        self._saved_result(cmd_ts)
        self.assertTrue(
            self._wait_condition(lambda: manager._relaunch_evicted_node.called)
        )
        self.assertEqual(order, ["ack", "relaunch"])
        self.assertEqual(
            self._saved_label_patches(manager)[0],
            call("worker-0", {self._SAVED_LABEL_KEY: "100"}),
        )

    def test_relaunched_worker0_is_compared_from_zero(self):
        # The checkpoint label record is per pod: a relaunched worker-0
        # that receives the same timestamp is served too and gets its
        # own acknowledgement on the new pod.
        manager, node = self._new_manager()
        node.checkpoint_label_value = 500
        manager._handle_pod_checkpoint(node)
        self._saved_result(manager._eviction_save_ts)
        self.assertTrue(self._wait_idle(manager))

        self.kv.store.clear()
        new_node = Node(
            NodeType.WORKER,
            0,
            NodeResource(4, 8192),
            name="worker-0-relaunch",
            status=NodeStatus.RUNNING,
        )
        new_node.checkpoint_label_value = 500
        manager.get_job_nodes = lambda: {NodeType.WORKER: {0: new_node}}
        manager._handle_pod_checkpoint(new_node)
        cmd = parse_payload(self.kv.store.get(KV_CMD_KEY))
        self.assertIsNotNone(cmd)
        self.assertEqual(
            cmd["reason"], "checkpoint-label:worker-0-relaunch=500"
        )
        self._saved_result(cmd["ts"])
        self.assertTrue(self._wait_idle(manager))
        self.assertEqual(
            self._saved_label_patches(manager)[-1],
            call("worker-0-relaunch", {self._SAVED_LABEL_KEY: "500"}),
        )

    def test_failed_saved_label_patch_is_retried(self):
        manager, node = self._new_manager()
        node.checkpoint_label_value = 100
        manager._handle_pod_checkpoint(node)
        manager._k8s_client.patch_labels_to_pod.side_effect = RuntimeError(
            "api error"
        )
        self._saved_result(manager._eviction_save_ts)
        self.assertTrue(self._wait_idle(manager))
        self.assertEqual(manager._checkpoint_labels_acknowledged, {})

        # The next completed save reports the still-unacknowledged
        # value again.
        manager._k8s_client.patch_labels_to_pod.side_effect = None
        self.kv.store.clear()
        node.checkpoint_label_value = 300
        manager._handle_pod_checkpoint(node)
        self._saved_result(manager._eviction_save_ts)
        self.assertTrue(self._wait_idle(manager))
        self.assertEqual(
            self._saved_label_patches(manager)[-1],
            call("worker-0", {self._SAVED_LABEL_KEY: "300"}),
        )

    def test_no_saved_label_without_the_saved_label_key(self):
        self._ctx.checkpoint_saved_pod_label_key = ""
        manager, node = self._new_manager()
        node.checkpoint_label_value = 100
        manager._handle_pod_checkpoint(node)
        self._saved_result(manager._eviction_save_ts)
        self.assertTrue(self._wait_idle(manager))
        self.assertEqual(self._saved_label_patches(manager), [])
        # The label-triggered save itself still happened.
        self.assertEqual(
            manager._checkpoint_labels, {self._LABEL_KEY: {"worker-0": 100}}
        )
