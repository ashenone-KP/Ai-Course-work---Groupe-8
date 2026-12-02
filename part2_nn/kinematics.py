"""Motor limits and forward kinematics of the Webots spider (SpiderOctopod.proto).

Each leg has a hip, thigh and knee motor (angles in radians). The hip turns about a
tilted axis and the thigh and knee turn about the coxa's own x axis. Positions are in
metres with x forward, y to the left and z up.

Run  python -m part2_nn.kinematics  to check it against the proto file.
"""
import numpy as np

FRAMES = 300
LEGS = ["L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1"]
MOTOR_NAMES = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "knee")]   # motor names in Webots
MOTOR_LO = np.tile([-1.5708, -1.5708, -2.0], 8)                # motor limits, copied from the proto file
MOTOR_HI = np.tile([1.5708, 1.5708, 1.0], 8)

# where the hips are on the body (from the proto file)
HIP_X = np.array([0.4875, 0.1625, -0.1625, -0.4875])
SIDE = np.repeat([1.0, -1.0], 4)                               # +1 for the left legs, -1 for the right legs
HIP_POS = np.stack([np.concatenate([HIP_X, HIP_X[::-1]]), 0.2 * SIDE, np.zeros(8)], axis=1)
SEG_LEN = np.array([0.5, 0.6, 0.7])                            # coxa, thigh and tibia length (m)
BODY_HALF = np.array([0.65, 0.2, 0.15])                        # half the size of the body box, for the plots

# directions in each leg when all its angles are 0 (the legs are mounted rolled by 45 degrees)
_c = np.cos(np.pi / 4)
_HIP_AXIS = np.stack([np.zeros(8), -_c * SIDE, np.full(8, _c)], axis=1)
_COXA0 = np.stack([np.zeros(8), _c * SIDE, np.full(8, _c)], axis=1)       # direction of the coxa
_DOWN0 = np.stack([np.zeros(8), _c * SIDE, np.full(8, -_c)], axis=1)      # direction of the tibia (pointing down)


def _rodrigues(v, k, a):
    """Rotate vectors v about unit axes k by angles a (Rodrigues' rotation formula, works on whole arrays)."""
    a = a[..., None]
    return v * np.cos(a) + np.cross(k, v) * np.sin(a) + k * (k * v).sum(-1, keepdims=True) * (1 - np.cos(a))


def forward_kinematics(angles):
    """Joint angles (..., 24) to the positions of the hip, knee 1, knee 2 and foot of every leg, shape (..., 8, 4, 3).
    The angles are clipped to the motor limits first, like the Webots motors would do."""
    a = np.clip(np.asarray(angles, dtype=float), MOTOR_LO, MOTOR_HI)
    a = a.reshape(*a.shape[:-1], 8, 3)
    hip, thigh, knee = a[..., 0], a[..., 1], a[..., 2]
    # turn the zero-angle directions with the hip first
    coxa = _rodrigues(np.broadcast_to(_COXA0, a.shape), _HIP_AXIS, hip)
    down = _rodrigues(np.broadcast_to(_DOWN0, a.shape), _HIP_AXIS, hip)
    ex = _rodrigues(np.broadcast_to(np.eye(3)[0], a.shape), _HIP_AXIS, hip)   # the coxa's x axis, thigh and knee turn about it
    p1 = HIP_POS + SEG_LEN[0] * coxa                                  # end of the coxa
    p2 = p1 + SEG_LEN[1] * _rodrigues(coxa, ex, thigh)                # end of the thigh
    p3 = p2 + SEG_LEN[2] * _rodrigues(down, ex, thigh + knee)         # the foot (the knee angle adds onto the thigh angle)
    return np.stack([np.broadcast_to(HIP_POS, p1.shape), p1, p2, p3], axis=-2)


def plot_pose(ax, angles, title=None):
    """Draw one pose on a 3D matplotlib axis: body outline, coxa in black, thigh in blue and tibia in red."""
    pts = forward_kinematics(angles)
    ax.cla()
    x, y = BODY_HALF[:2]
    ax.plot([x, -x, -x, x, x], [y, y, -y, -y, y], [0] * 5, "k-", lw=3)
    ax.plot([x + 0.1], [0], [0], "r^", ms=10)                                # marks the front of the robot
    for leg in range(8):
        for seg, colour in enumerate("kbr"):
            ax.plot(*pts[leg, seg:seg + 2].T, colour + "-", lw=2)
        ax.plot(*pts[leg, 3], "ro", ms=4)
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), zlim=(-0.75, 0.75), xlabel="X", ylabel="Y", zlabel="Z")
    ax.set_box_aspect((4, 4, 2))
    ax.view_init(30, -60)
    if title:
        ax.set_title(title)


if __name__ == "__main__":
    import math

    def rot(axis, a):
        """3 x 3 rotation matrix about an axis, so we can check the Rodrigues code a different way."""
        x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
        c, s, C = math.cos(a), math.sin(a), 1 - math.cos(a)
        return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                         [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                         [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])

    # build every leg with rotation matrices the way the proto file describes it
    # (hinge axis, end point rotation and offsets) and compare with forward_kinematics
    rng = np.random.default_rng(0)
    ang = rng.uniform(MOTOR_LO, MOTOR_HI)
    fk = forward_kinematics(ang)
    for leg in range(8):
        s = SIDE[leg]
        h, t, k = ang[3 * leg:3 * leg + 3]
        rc = rot([0, -0.707108 * s, 0.707105], h) @ rot([1, 0, 0], s * 0.7854)
        rt = rc @ rot([1, 0, 0], t)
        p1 = HIP_POS[leg] + rc @ [0, 0.5 * s, 0]
        p2 = p1 + rt @ [0, 0.6 * s, 0]
        p3 = p2 + rt @ rot([1, 0, 0], k) @ [0, 0, -0.7]
        assert np.allclose(fk[leg, 1:], [p1, p2, p3], atol=1e-4), leg

    # in the robot's standard standing pose all 8 feet should be at the same height, below the body
    stand = np.tile([0.0, -1.07, 0.58], 8) * np.repeat(SIDE, 3)          # right legs are mirrored
    feet_z = forward_kinematics(stand)[:, 3, 2]
    assert np.ptp(feet_z) < 1e-9 and feet_z[0] < -BODY_HALF[2]
    print(f"kinematics self-check passed (standing: body {-feet_z[0]:.3f} m above the feet)")
