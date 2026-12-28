"""Separate explicit drives for the E1 payload task."""

import hashlib

from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.utils import replace

from . import ASSETS_DIR
from .e1_quadruped import E1_QUADRUPED_CFG

_ROOT = ASSETS_DIR / "E1_Quadruped"
# Both P2 tasks record this TorchScript path and digest in the run's params/env.yaml.
NOMINAL_POLICY_PATH = _ROOT / "policies/walk/policy_9999.pt"
NOMINAL_POLICY_SHA256 = hashlib.sha256(NOMINAL_POLICY_PATH.read_bytes()).hexdigest()

# Keep both the explicit model clip and the solver limit in joint units.
E1_QUADRUPED_PAYLOAD_CFG = replace(
    E1_QUADRUPED_CFG,
    spawn=replace(E1_QUADRUPED_CFG.spawn, asset_path=str(_ROOT / "mjcf/E1_Quadruped_payload.xml")),
    actuators={
        name: IdealPDActuatorCfg(
            joint_names_expr=list(drive.joint_names_expr),
            stiffness=drive.stiffness,
            damping=drive.damping,
            armature=drive.armature,
            actuator_effort_limit=drive.joint_effort_limit,
            joint_effort_limit=drive.joint_effort_limit,
        )
        for name, drive in E1_QUADRUPED_CFG.actuators.items()
    },
)
