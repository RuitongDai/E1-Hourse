"""Native MuJoCo with policy-ordered feedback and explicit PD at every physics step."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from deploy.common.policy import Policy
from deploy.common.types import Feedback

# model_8000 params/env.yaml: two solver substeps per explicit actuator update.
SUBSTEPS = 2
MODEL = (
    Path(__file__).resolve().parents[2] / "source/e1_hourse/assets/E1_Quadruped/mjcf/E1_Quadruped_payload.xml"
)


def build_scene(mass, dt):
    root = ET.parse(MODEL).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((MODEL.parent / compiler.get("meshdir")).resolve()))
    link = root.find(".//body[@name='payload_link']")
    inertial = link.find("inertial")
    physical_mass = max(mass, 1e-6)
    ratio = physical_mass / float(inertial.get("mass"))
    inertia = np.fromstring(inertial.get("diaginertia"), sep=" ") * ratio
    inertial.set("diaginertia", " ".join(map(str, inertia)))
    inertial.set("mass", str(physical_mass))
    if not mass:
        link.find("geom").set("rgba", "0 0 0 0")
    # Match the previous E1 sim2sim floor and foot contact pairs without editing training assets.
    ET.SubElement(
        root.find("worldbody"),
        "geom",
        name="floor",
        type="plane",
        size="0 0 0.01",
        material="groundplane",
        conaffinity="1",
    )
    for foot in root.findall(".//geom[@class='foot_capsule']"):
        ET.SubElement(
            root.find("contact"),
            "pair",
            geom1=foot.get("name"),
            geom2="floor",
            solref="0.01 1",
            friction="0.8 0.8",
        )
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = dt / SUBSTEPS
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    return model


class Robot:
    def __init__(self, policy: Policy, actual_mass=None):
        self.policy = policy
        self.stiffness = policy.stiffness.copy()
        self.actual_mass = policy.mass if actual_mass is None else float(actual_mass)
        if not 0 <= self.actual_mass <= policy.max_mass:
            raise ValueError("Invalid physical payload")
        m = self.model = build_scene(self.actual_mass, policy.physics_dt)
        self.base = m.body("quadruped_base").id
        if (
            (m.nq, m.nv, m.nu) != (33, 32, 26)
            or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
            or m.jnt_bodyid[0] != self.base
        ):
            raise ValueError("Expected E1 free base and 26 actuated joints")
        joints = np.array([m.joint(name).id for name in policy.names])
        self.q_idx, self.dq_idx = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        motors = {int(j): i for i, j in enumerate(m.actuator_trnid[:, 0])}
        if set(motors) != set(joints):
            raise ValueError("Expected a unique motor for each policy joint")
        ids = self.motor_idx = np.array([motors[j] for j in joints])
        bounds = np.column_stack((-policy.torque_limits, policy.torque_limits))
        if not (
            np.all(m.jnt_type[joints] == mj.mjtJoint.mjJNT_HINGE)
            and np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
            and np.allclose(m.actuator_gear, [1, 0, 0, 0, 0, 0])
            and np.all(m.actuator_dyntype == mj.mjtDyn.mjDYN_NONE)
            and np.all(m.actuator_gaintype == mj.mjtGain.mjGAIN_FIXED)
            and np.allclose(m.actuator_gainprm[:, 0], 1)
            and np.all(m.actuator_biastype == mj.mjtBias.mjBIAS_NONE)
            and np.all(m.actuator_ctrllimited)
            and np.allclose(m.actuator_ctrlrange[ids], bounds)
            and np.allclose(m.jnt_actfrcrange[joints], bounds)
        ):
            raise ValueError("Expected direct torque motors with the exported joint limits")
        self.data = mj.MjData(m)
        self.reset()

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = [0, 0, 0.663, 1, 0, 0, 0]
        self.data.qpos[self.q_idx] = self.policy.default_joint_positions
        mj.mj_forward(self.model, self.data)

    @property
    def q(self):
        return self.data.qpos[self.q_idx]

    def feedback(self):
        # Free-joint angular velocity is local, translation is world-frame.
        rot = self.data.xmat[self.base].reshape(3, 3)
        return Feedback(self.data.qvel[3:6].copy(), -rot[2].copy(), self.q, self.data.qvel[self.dq_idx])

    def body_velocity(self):
        return self.data.xmat[self.base].reshape(3, 3).T @ self.data.qvel[:3]

    def step(self, target, feedforward, damping=False):
        p, d = self.policy, self.data
        for _ in range(p.decimation):
            tau = -p.damping * d.qvel[self.dq_idx]
            if not damping:
                tau += self.stiffness * (target - self.q) + feedforward
            d.ctrl[self.motor_idx] = np.clip(tau, -p.torque_limits, p.torque_limits)
            mj.mj_step(self.model, d, nstep=SUBSTEPS)
        mj.mj_forward(self.model, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or any(w.number for w in d.warning):
            raise RuntimeError("MuJoCo reported a warning or invalid state")
