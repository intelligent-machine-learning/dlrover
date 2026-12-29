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

import os

from dlrover.dashboard.integrate_with_master import add_dashboard_to_master
from dlrover.python.common.constants import (
    Accelerators,
    DistributionStrategy,
    NodeType,
    PlatformType,
    ElasticDimension,
)
from dlrover.python.common.event.reporter import get_event_reporter
from dlrover.python.common.global_context import Context, DefaultValues
from dlrover.python.common.log import default_logger as logger
from dlrover.python.master.args import parse_master_args
from dlrover.python.scheduler.factory import new_job_args
from dlrover.python.scheduler.job import JobArgs

_dlrover_context = Context.singleton_instance()
_event_reporter = get_event_reporter()


def update_context(job_args: JobArgs):
    for node_type, node_args in job_args.node_args.items():
        if node_type == NodeType.WORKER:
            _dlrover_context.auto_worker_enabled = node_args.auto_scale
        elif node_type == NodeType.PS:
            _dlrover_context.auto_ps_enabled = node_args.auto_scale
    _dlrover_context.relaunch_always = job_args.relaunch_always
    if job_args.distribution_strategy == DistributionStrategy.ALLREDUCE:
        _dlrover_context.relaunch_always = True
    _dlrover_context.training_elastic_mode = job_args.training_elastic_mode

    _dlrover_context.elastic_dimension = job_args.elastic_dimension
    _dlrover_context.configmap_manual_scale_switch = job_args.configmap_manual_scale_switch

    _dlrover_context.set_params_from_brain()
    _dlrover_context.print_config()


def run(args):
    job_args = new_job_args(args.platform, args.job_name, args.namespace)
    job_args.initilize()

    if args.xpu_type.lower() == "ascend":
        job_args.xpu_type = Accelerators.ASCEND_NPU
    elif args.xpu_type.lower() == "nvidia":
        job_args.xpu_type = Accelerators.NVIDIA_GPU
    elif args.xpu_type.lower() == "mthreads":
        job_args.xpu_type = Accelerators.MTHREADS_GPU
    else:
        logger.info(f"{args.xpu_type}, use cpu as default")
        job_args.xpu_type = Accelerators.GENERIC_CPU

    job_args.elastic_dimension = args.elastic_dimension.lower()
    job_args.configmap_manual_scale_switch = args.configmap_manual_scale_switch.lower()

    logger.info("Job args : %s", job_args.to_json(indent=4))
    _dlrover_context.config_master_port(port=args.port)
    _dlrover_context.seconds_to_timeout_task_process = (
        args.task_process_timeout
    )
    _dlrover_context.hang_detection = args.hang_detection
    _dlrover_context.hang_dump_kernel = args.hang_dump_kernel
    _dlrover_context.hang_downtime = args.hang_downtime
    if _dlrover_context.hang_downtime < DefaultValues.MIN_HANG_DOWNTIME:
        _dlrover_context.hang_downtime = DefaultValues.MIN_HANG_DOWNTIME

    _dlrover_context.max_hang_downtime = args.max_hang_downtime
    if _dlrover_context.max_hang_downtime < DefaultValues.MIN_HANG_DOWNTIME:
        _dlrover_context.max_hang_downtime = DefaultValues.MIN_HANG_DOWNTIME
    # max_hang_downtime is a ceiling for non-pure-train/first step and should
    # be no less than hang_downtime; otherwise the corner case is stricter than
    # the normal case, which defeats the purpose.
    if _dlrover_context.max_hang_downtime < _dlrover_context.hang_downtime:
        logger.warning(
            f"max_hang_downtime({_dlrover_context.max_hang_downtime}) is "
            f"less than hang_downtime({_dlrover_context.hang_downtime}), "
            "fallback to hang_downtime."
        )
        _dlrover_context.max_hang_downtime = _dlrover_context.hang_downtime

    _dlrover_context.pending_fail_strategy = args.pending_fail_strategy
    _dlrover_context.pending_timeout = args.pending_timeout
    _dlrover_context.master_service_type = args.service_type
    _dlrover_context.pre_check_operators = args.pre_check_ops
    _dlrover_context.dynamic_failover_extension = (
        args.dynamic_failover_extension
    )
    _dlrover_context.enable_dashboard = args.enable_dashboard.lower() in (
        "true",
        "1",
        "yes",
    )
    _dlrover_context.dashboard_port = args.dashboard_port

    job_args.training_elastic_mode = args.training_elastic_mode
    job_args.group_affinity = args.group_affinity
    job_args.node_group_strategy = args.node_group_strategy
    job_args.tensor_model_parallel_size = args.tensor_model_parallel_size
    job_args.pipeline_model_parallel_size = args.pipeline_model_parallel_size
    job_args.expert_model_parallel_size = args.expert_model_parallel_size
    # None (unset) is forwarded as-is; the node-group schedule resolves it
    # by inheriting tensor_model_parallel_size.
    job_args.expert_tensor_parallel_size = args.expert_tensor_parallel_size
    job_args.context_parallel_size = args.context_parallel_size
    job_args.soft_group_affinity = args.soft_group_affinity
    job_args.no_group_failover = args.no_group_failover
    job_args.enable_topology_rerank = args.enable_topology_rerank

    if job_args.platform == PlatformType.LOCAL:
        from dlrover.python.master.local_master import LocalJobMaster

        worker = job_args.node_args[NodeType.WORKER].group_resource
        worker.count = args.node_num
        master = LocalJobMaster(args.port, job_args)
    else:
        from dlrover.python.master.dist_master import DistributedJobMaster

        update_context(job_args)
        master = DistributedJobMaster(_dlrover_context.master_port, job_args)
    master.prepare()
    master.pre_check()

    # Add dashboard
    dashboard_config = {
        "enable": _dlrover_context.enable_dashboard,
        "host": "0.0.0.0",
        "port": _dlrover_context.dashboard_port,
    }
    logger.info(f"Dashboard config: {dashboard_config}")
    add_dashboard_to_master(master, dashboard_config)

    return master.run()


def main():
    args = parse_master_args()
    _event_reporter.report_master_start(args)

    exit_code = run(args)
    _event_reporter.report_master_end(args, exit_code)

    return exit_code


if __name__ == "__main__":
    os._exit(main())
