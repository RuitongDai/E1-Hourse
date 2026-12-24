"""Bounded SDK queries for the E1 controllers. No SDK constructor side effects."""

from contextlib import ExitStack
from time import monotonic

import grpc
import numpy as np
from droidup.api.droidup_msg_pb2 import Empty
from droidup.api.leg_service_pb2_grpc import LegServiceStub

from deploy.common.types import Feedback

from .joint_mapping import MODULES, Mapping, rear_imu
from .safety import FeedbackClock, positive


def call(method, request, timeout, label):
    try:
        return method(request, timeout=timeout)
    except grpc.RpcError as error:
        raise ConnectionError(f"{label}: {error.code().name} {error.details()}") from error


class Robot:
    def __init__(self, settings, control, policy=None):
        self.settings = settings
        self.policy = policy
        self.timeout = positive(control["rpc_timeout_s"], "rpc_timeout_s")
        self.startup = positive(control["startup_timeout_s"], "startup_timeout_s")
        self.clock = FeedbackClock(control["feedback_max_age_s"])
        self.stack = ExitStack()
        self.stubs = {}
        self.mappings = {}

    def __enter__(self):
        modules = MODULES if self.policy is not None else ("rear",)
        addresses = [self.settings[m]["address"] for m in modules]
        if len(set(addresses)) != len(modules):
            raise ValueError("Front and rear must have distinct addresses")
        try:
            for module, address in zip(modules, addresses, strict=True):
                channel = self.stack.enter_context(grpc.insecure_channel(address))
                stub = self.stubs[module] = LegServiceStub(channel)
                try:
                    grpc.channel_ready_future(channel).result(timeout=self.startup)
                except grpc.FutureTimeoutError as error:
                    raise ConnectionError(f"{module} unavailable at {address}") from error
                if self.policy is not None:
                    config = call(stub.GetLegConfig, Empty(), self.startup, f"{module} GetLegConfig")
                    self.mappings[module] = Mapping.from_device(
                        self.settings, module, self.policy.names, config
                    )
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *_):
        self.stack.close()

    def read(self):
        states, stamps, timings = {}, {}, {}
        for module, stub in self.stubs.items():
            start = monotonic()
            state = call(stub.GetLegState, Empty(), self.timeout, f"{module} GetLegState")
            timings[module] = 1000 * (monotonic() - start)
            stamps[module] = state.system_tic
            states[module] = state
        rear = states["rear"]
        stamps["rear_imu"] = rear.imu_stamp
        advanced = self.clock.check(stamps, monotonic())
        gyro, gravity = rear_imu(rear)
        row = {
            "stamps": stamps,
            "advanced": advanced,
            "read_ms": timings,
            "imu_euler": list(rear.imu_euler),
            "imu_gyro": list(rear.imu_gyro),
            "gyro": gyro.tolist(),
            "gravity": gravity.tolist(),
        }
        if self.policy is None:
            return None, row
        q, dq = np.empty(26), np.empty(26)
        for module, mapping in self.mappings.items():
            mapping.decode(states[module], q, dq)
        row.update(
            q=q.tolist(),
            dq=dq.tolist(),
            modules={
                m: {"position": list(s.position), "velocity": list(s.velocity)} for m, s in states.items()
            },
        )
        return Feedback(gyro, gravity, q, dq), row
