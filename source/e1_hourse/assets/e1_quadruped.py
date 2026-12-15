"""Isaac Lab articulation configuration for the E1 Quadruped."""

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from . import ASSETS_DIR

_MJCF_PATH = ASSETS_DIR / "E1_Quadruped/mjcf/E1_Quadruped_payload.xml"

# Nominal values from the model's mjlab configuration: Kp, Kd, effort limit (N·m), home angle (rad).
_JOINT_PARAMETERS = {
    "hip_pitch": (200.0, 5.0, 120.0, -0.1),
    "hip_roll": (200.0, 5.0, 120.0, 0.0),
    "hip_yaw": (80.0, 3.0, 36.0, 0.0),
    "knee": (200.0, 5.0, 120.0, 0.35),
    "ankle_pitch": (80.0, 3.0, 36.0, -0.25),
    "ankle_roll": (60.0, 2.0, 30.0, 0.0),
    "waist_yaw": (150.0, 4.0, 60.0, 0.0),
}

# Policy order, independent of the ordering in the MJCF or imported articulation.
E1_QUADRUPED_JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint"
    for leg in ("front_right", "front_left", "rear_right", "rear_left")
    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
) + ("front_waist_yaw_joint", "rear_waist_yaw_joint")

E1_QUADRUPED_ACTION_SCALE = {
    f".*_{joint}_joint": 0.25 * effort_limit / kp for joint, (kp, _, effort_limit, _) in _JOINT_PARAMETERS.items()
}

E1_QUADRUPED_CFG = ArticulationCfg(
    spawn=sim_utils.MjcfFileCfg(
        asset_path=str(_MJCF_PATH),
        fix_base=False,
        self_collision=True,
        collision_from_visuals=False,
        import_physics_scene=False,
        activate_contact_sensors=True,
        run_asset_transformer=True,
        run_multi_physics_conversion=True,
        articulation_props=[
            PhysxArticulationCfg(enabled_self_collisions=True),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # At the nominal joint angles, the lowest foot capsule is about 5 mm above a flat plane.
        pos=(0.0, 0.0, 0.663),
        joint_pos={
            ".*_hip_pitch_joint": -0.10,
            ".*_left_hip_roll_joint": 0.10,
            ".*_right_hip_roll_joint": -0.10,
            ".*_hip_yaw_joint": 0.0,
            ".*_knee_joint": 0.35,
            ".*_ankle_pitch_joint": -0.25,
            ".*_left_ankle_roll_joint": -0.10,
            ".*_right_ankle_roll_joint": 0.10,
            ".*_waist_yaw_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        joint: ImplicitActuatorCfg(
            joint_names_expr=[f".*_{joint}_joint"],
            stiffness=kp,
            damping=kd,
            joint_effort_limit=effort_limit,
            armature=0.01,
        )
        for joint, (kp, kd, effort_limit, _) in _JOINT_PARAMETERS.items()
    },
)
