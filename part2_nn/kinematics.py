"""Geometry of the Webots spider (SpiderOctopod.proto): motor limits, leg forward kinematics and a
3D pose plot. Everything the measuring and the plots need from the robot lives here.

    cd "Group 8 - Course Work"
    python -m part2_nn.kinematics      # self-check

Each leg: hip anchor on the 1.3 x 0.4 x 0.3 m body box -> coxa 0.5 m (raised 45 deg, turned by a
hip axis tilted 45 deg) -> thigh 0.6 m -> tibia 0.7 m (at 90 deg to the thigh when the knee is
0). Thigh and knee both turn about the coxa's local x axis, so after the hip the leg is a
planar chain. The self-check verifies it against a matrix version written straight from the proto.

Angle vectors are the brief's 24 numbers, legs in the order L1, L2, L3, L4, R4, R3, R2, R1, each
(hip, thigh, knee) in radians. Positions are in the body frame: x forward, y left, z up, metres.
"""
import numpy as np

FRAMES = 300                                                   # frames in one gait cycle (the brief's ~300)
LEGS = ["L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1"]
MOTOR_NAMES = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "knee")]   # Webots motor names
MOTOR_LO = np.tile([-1.5708, -1.5708, -2.0], 8)                # motor limits from SpiderOctopod.proto
MOTOR_HI = np.tile([1.5708, 1.5708, 1.0], 8)

HIP_X = np.array([0.4875, 0.1625, -0.1625, -0.4875])
SIDE = np.repeat([1.0, -1.0], 4)                               # +1 left legs, -1 right legs
HIP_POS = np.stack([np.concatenate([HIP_X, HIP_X[::-1]]), 0.2 * SIDE, np.zeros(8)], axis=1)
SEG_LEN = np.array([0.5, 0.6, 0.7])                            # coxa, thigh, tibia (m)
BODY_HALF = np.array([0.65, 0.2, 0.15])

_c = np.cos(np.pi / 4)
_HIP_AXIS = np.stack([np.zeros(8), -_c * SIDE, np.full(8, _c)], axis=1)
_COXA0 = np.stack([np.zeros(8), _c * SIDE, np.full(8, _c)], axis=1)       # Rot(x, side*45deg) @ (0, side, 0)
_DOWN0 = np.stack([np.zeros(8), _c * SIDE, np.full(8, -_c)], axis=1)      # Rot(x, side*45deg) @ (0, 0, -1)


def _rodrigues(v, k, a):
    """Rotate vectors v about unit axes k by angles a (broadcasting)."""
    a = a[..., None]
    return v * np.cos(a) + np.cross(k, v) * np.sin(a) + k * (k * v).sum(-1, keepdims=True) * (1 - np.cos(a))


def forward_kinematics(angles):
    """Motor angles (..., 24) -> [hip, knee1, knee2, foot] positions (..., 8, 4, 3), body frame.
    Angles are clipped to the motor limits first, as the Webots motors would."""
    a = np.clip(np.asarray(angles, dtype=float), MOTOR_LO, MOTOR_HI)
    a = a.reshape(*a.shape[:-1], 8, 3)
    hip, thigh, knee = a[..., 0], a[..., 1], a[..., 2]
    coxa = _rodrigues(np.broadcast_to(_COXA0, a.shape), _HIP_AXIS, hip)
    down = _rodrigues(np.broadcast_to(_DOWN0, a.shape), _HIP_AXIS, hip)
    ex = _rodrigues(np.broadcast_to(np.eye(3)[0], a.shape), _HIP_AXIS, hip)   # coxa's local x axis
    p1 = HIP_POS + SEG_LEN[0] * coxa
    p2 = p1 + SEG_LEN[1] * _rodrigues(coxa, ex, thigh)
    p3 = p2 + SEG_LEN[2] * _rodrigues(down, ex, thigh + knee)
    return np.stack([np.broadcast_to(HIP_POS, p1.shape), p1, p2, p3], axis=-2)


def plot_pose(ax, angles, title=None):
    """One pose on a matplotlib 3D axis: body box outline, coxa black, thigh blue, tibia red."""
    pts = forward_kinematics(angles)
    ax.cla()
    x, y = BODY_HALF[:2]
    ax.plot([x, -x, -x, x, x], [y, y, -y, -y, y], [0] * 5, "k-", lw=3)
    ax.plot([x + 0.1], [0], [0], "r^", ms=10)                                # head marker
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
        """3 x 3 rotation matrix about `axis` by angle a (an independent check of the Rodrigues code above)."""
        x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
        c, s, C = math.cos(a), math.sin(a), 1 - math.cos(a)
        return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                         [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                         [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])

    rng = np.random.default_rng(0)
    ang = rng.uniform(MOTOR_LO, MOTOR_HI)
    fk = forward_kinematics(ang)
    for leg in range(8):                                   # proto: HingeJoint axis, endPoint rotation, offsets
        s = SIDE[leg]
        h, t, k = ang[3 * leg:3 * leg + 3]
        rc = rot([0, -0.707108 * s, 0.707105], h) @ rot([1, 0, 0], s * 0.7854)
        rt = rc @ rot([1, 0, 0], t)
        p1 = HIP_POS[leg] + rc @ [0, 0.5 * s, 0]
        p2 = p1 + rt @ [0, 0.6 * s, 0]
        p3 = p2 + rt @ rot([1, 0, 0], k) @ [0, 0, -0.7]
        assert np.allclose(fk[leg, 1:], [p1, p2, p3], atol=1e-4), leg

    stand = np.tile([0.0, -1.07, 0.58], 8) * np.repeat(SIDE, 3)          # stock standing pose, right legs mirrored
    feet_z = forward_kinematics(stand)[:, 3, 2]
    assert np.ptp(feet_z) < 1e-9 and feet_z[0] < -BODY_HALF[2]           # all 8 feet at one height, below the body
    print(f"kinematics self-check passed (standing: body {-feet_z[0]:.3f} m above the feet)")
