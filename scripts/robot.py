"""Original procedural hard-surface character. Build geometry in local joint frames."""

import numpy as np
from math import pi, sin, cos
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline


def rx(d):
    return Rotation.from_euler("x", d, degrees=True).as_matrix()


def ry(d):
    return Rotation.from_euler("y", d, degrees=True).as_matrix()


def rz(d):
    return Rotation.from_euler("z", d, degrees=True).as_matrix()


I = np.eye(3)
O = np.zeros(3)
X, Y, Z = I


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def mat(s, r=0.35, m=0.05, f=0):
    col = np.array([int(s[i : i + 2], 16) / 255 for i in (0, 2, 4)])
    return [*col**2.2, r, m, float(f)]


cer = mat("F3F4ED", 0.28, 0.09)
white = mat("FCFCF7", 0.34, 0.015)
fog = mat("BDC9CD", 0.32, 0.25)
slate = mat("536372", 0.37, 0.42)
gun = mat("2A3744", 0.27, 0.57)
iron = mat("111F2D", 0.34, 0.36)
rubber = mat("11202C", 0.58, 0.03)
jet = mat("07131F", 0.39, 0.16)
seal = mat("354454", 0.53, 0.16)
mint = mat("16D9C9", 0.27, 0.19)
teal = mat("00AAAE", 0.3, 0.25)
deep = mat("006C78", 0.28, 0.31)
gold = mat("FF862E", 0.28, 0.24)
yellow = mat("FFB22B", 0.28, 0.22)
lamp = mat("22FFF1", 0.25, 0.06, 1)
warm = mat("FFC24B", 0.23, 0.22, 1)
display = mat("102438", 0.32, 0.27, 2)
metal = mat("B6C2CD", 0.22, 0.85)
sole = mat("3B505A", 0.58, 0.15)
stripe = mat("EDF6FD", 0.35, 0.18, 1)


def power(x, k):
    return np.sign(x) * np.abs(x) ** k


def frame(y, axis=Z):
    y = unit(y)
    if np.abs(np.dot(y, axis)) > 0.985:
        axis = X
    x = unit(np.cross(y, axis))
    return np.array([x, y, np.cross(x, y)]).T


class Builder:
    def __init__(self):
        self.verts = []
        self.tris = []
        self.bones = []
        self.n = 0

    def joint(self, name):
        if name not in self.bones:
            self.bones.append(name)
        self.j = self.bones.index(name)

    def mesh(self, p, n, c, tri):
        a = np.zeros((len(p), 13), np.float32)
        a[:, :3] = p
        a[:, 3:6] = n
        a[:, 6:12] = c
        a[:, 12] = self.j
        self.verts.append(a)
        self.tris.append(tri + self.n)
        self.n += len(p)

    def surf(self, p, c, at=O, M=I):
        rows, k = p.shape[:2]
        dv = np.gradient(p, axis=0)
        du = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)
        normal = unit(np.cross(dv, du)).reshape(-1, 3)
        P = p.reshape(-1, 3) @ M.T + at
        q = np.arange((rows - 1) * k).reshape(-1, k)
        r = np.roll(q, -1, axis=1)
        tri = np.stack((q, q + k, r, r, q + k, r + k), axis=-1).reshape(-1, 3)
        self.mesh(P, normal @ M.T, c, tri)

    def loft(self, at, profile, c, M=I, k=32, sq=1):
        k = max(8, (int(k * 0.51) // 2) * 2) if k < 100 else 48
        a = np.array([list(u) + [0.0] * (5 - len(u)) for u in profile])
        y, x, z, b, d = a.T
        ang = np.arange(k) * (2 * pi / k)
        if sq != 1:
            # Evenly spaced azimuth, projected onto the superellipse.
            s = (abs(np.cos(ang)) ** (2 / sq) + abs(np.sin(ang)) ** (2 / sq)) ** (
                -0.5 * sq
            )
        else:
            s = 1.0
        p = np.stack(
            (
                np.outer(np.maximum(0.000001, x), np.cos(ang) * s) + d[:, None],
                np.broadcast_to(y[:, None], (len(y), k)),
                np.outer(np.maximum(0.000001, z), np.sin(ang) * s) + b[:, None],
            ),
            axis=-1,
        )
        self.surf(p, c, at, M)

    def orb(self, at, size, c, M=I, sq=1, k=24, l=14, vp=None):
        l = max(6, int(l * 0.46))
        a = np.linspace(-pi / 2 + 0.00001, pi / 2 - 0.00001, l + 1)
        w = sq if vp == None else vp
        x, y, z = size
        v = power(np.sin(a), w)
        u = power(np.cos(a), w)
        self.loft(at, zip(y * v, x * u, z * u), c, M, k, sq)

    def can(self, at, size, c, M=I, b=0.004, k=28, sq=1):
        x, h, z = size
        h *= 0.5
        b = min(x * 0.97, h * 0.98, z * 0.97, b)
        pf = [(-h, 0, 0), (-h, x - b, z - b)]
        for an in [pi / 6, pi / 3, pi / 2]:
            pf.append((-h + b - b * cos(an), x - b + b * sin(an), z - b + b * sin(an)))
        pf += [(-a, x1, z1) for a, x1, z1 in pf[::-1]]
        self.loft(at, pf, c, M, k, sq)

    def bar(self, p1, p2, size, c, b=0.002, k=14, axis=Z, sq=0.8):
        p1 = np.array(p1)
        p2 = np.array(p2)
        w, d = size if isinstance(size, tuple) else (size, size)
        self.can(
            (p1 + p2) / 2,
            (w, np.linalg.norm(p2 - p1) + b, d),
            c,
            frame(p2 - p1, axis),
            b,
            k,
            sq,
        )

    def tube(self, guide, radius, c, k=10, m=13):
        guide = np.array(guide)
        u = np.linspace(0, len(guide) - 1, m)
        a = CubicSpline(np.arange(len(guide)), guide, bc_type="natural")(u)
        y = unit(np.gradient(a, axis=0))
        b = frame(y[0])[:, 0]
        xx = []
        for yy in y:
            b = unit(b - yy * (yy @ b))
            xx.append(b)
        x = np.array(xx)
        z = np.cross(x, y)
        ang = np.arange(k) * 2 * pi / k
        p = a[:, None] + radius * (
            x[:, None] * np.cos(ang)[None, :, None]
            + z[:, None] * np.sin(ang)[None, :, None]
        )
        self.surf(p, c)

    def ring(self, at, size, radius, c, M=I, sq=1, k=48, l=8):
        angle = np.linspace(0, 2 * pi, l + 1)
        self.loft(
            at,
            zip(
                np.sin(angle) * radius,
                size[0] + np.cos(angle) * radius,
                size[1] + np.cos(angle) * radius,
            ),
            c,
            M,
            k,
            sq,
        )


def helmet():
    joint("head")
    # Pearl shell and inset panoramic faceplate.
    orb(
        (0, 0.006, -0.018), (0.236, 0.186, 0.194), enamel, sq=0.76, k=112, l=60, vp=0.83
    )
    orb((0, -0.001, 0.071), (0.229, 0.157, 0.149), fog, sq=0.78, k=136, l=72, vp=0.74)
    orb((0, -0.003, 0.079), (0.227, 0.154, 0.146), iron, sq=0.8, k=136, l=72, vp=0.73)
    orb(
        (0, -0.005, 0.087),
        (0.220, 0.146, 0.146),
        display,
        sq=0.84,
        k=144,
        l=80,
        vp=0.75,
    )
    for eye in [-1, 1]:
        orb(
            (eye * 0.080, 0.009, 0.225),
            (0.015, 0.033, 0.012),
            lamp,
            k=22,
            l=14,
            sq=0.84,
        )
    tube(
        [(-0.024, -0.038, 0.23), (0, -0.047, 0.231), (0.024, -0.038, 0.23)],
        0.0046,
        lamp,
        k=12,
    )
    # Headset, inset circular pads and moulded accent.
    for s in [-1, 1]:
        M = rz(-90 * s)

        def side(x, r, w, c, b=0.004):
            can((s * x, 0.002, -0.024), (r, w, r), c, M, b, 48)

        side(0.226, 0.114, 0.068, rubber, 0.016)
        side(0.249, 0.106, 0.043, gun, 0.009)
        side(0.262, 0.100, 0.029, teal, 0.009)
        side(0.271, 0.095, 0.028, mint, 0.008)
        side(0.281, 0.087, 0.020, enamel, 0.008)
        side(0.292, 0.067, 0.006, iron, 0.002)
        side(0.296, 0.057, 0.008, slate, 0.002)
        side(0.300, 0.054, 0.009, iron, 0.002)
        ring((s * 0.305, 0.002, -0.024), (0.046, 0.046), 0.002, lamp, M)
        for j in range(-1, 2):
            bar(
                (s * 0.306, -0.018 + abs(j) * 0.008, -0.025 + j * 0.013),
                (s * 0.306, 0.021 - abs(j) * 0.008, -0.025 + j * 0.013),
                (0.003, 0.003),
                mint,
                k=8,
            )
        bar(
            (s * 0.278, -0.072, -0.093),
            (s * 0.273, -0.036, -0.117),
            (0.009, 0.006),
            gold,
            k=12,
        )
        # Small swept-back ear fins integrated with the headphones.
        joint("ear" + str(s))
        M = rz(-s * 13) @ rx(-13)

        def earfront(offset, pf, col):
            loft(
                M @ np.array([0, 0, offset]),
                [(y, w, d, 0, s * bx) for y, w, d, bx in pf],
                col,
                M,
                k=32,
                sq=0.64,
            )

        earfront(
            0,
            [
                (-0.047, 0.077, 0.049, 0),
                (0.013, 0.08, 0.054, 0),
                (0.040, 0.066, 0.048, 0.009),
                (0.105, 0.029, 0.032, 0.025),
                (0.123, 0.020, 0.026, 0.028),
                (0.132, 0.014, 0.020, 0.028),
                (0.135, 0.006, 0.010, 0.028),
                (0.136, 0, 0, 0.028),
            ],
            cer,
        )
        earfront(
            0.032,
            [
                (0.014, 0.062, 0.017, 0),
                (0.027, 0.059, 0.020, 0.003),
                (0.102, 0.014, 0.013, 0.026),
                (0.108, 0.010, 0.011, 0.026),
                (0.11, 0, 0, 0.026),
            ],
            iron,
        )
        earfront(
            0.043,
            [
                (0.012, 0.048, 0.009, 0),
                (0.033, 0.040, 0.010, 0.006),
                (0.089, 0.010, 0.005, 0.022),
                (0.094, 0.003, 0.003, 0.022),
            ],
            mint,
        )
        joint("head")
        # Amber clips beside visor.
        orb(
            (s * 0.216, 0.088, 0.072),
            (0.015, 0.010, 0.031),
            gold,
            rz(-s * 34) @ rx(-24),
            sq=0.73,
            k=18,
            l=9,
        )
        for j in range(3):
            bar(
                (s * (0.108 + j * 0.018), 0.147, -0.114 + j * 0.006),
                (s * (0.105 + j * 0.018), 0.127, -0.151 + j * 0.007),
                (0.004, 0.006),
                slate,
                k=10,
            )
    can((0, -0.175, 0), (0.112, 0.031, 0.102), iron, b=0.012)
    ring((0, -0.184, 0), (0.097, 0.087), 0.006, mint)


def body():
    joint("neck")
    can((0, 0, 0), (0.074, 0.222, 0.071), rubber, b=0.009)
    for j in range(5):
        ring((0, -0.054 + j * 0.027, 0), (0.073, 0.071), 0.0047, gun)
    joint("core")
    orb((0, 0, 0), (0.103, 0.177, 0.084), rubber, sq=0.84)
    for i in range(4):
        m = 0.018 * (i - 1.5)
        can(
            (0, m - 0.034, 0),
            (0.104 + abs(m) * 0.25, 0.015, 0.086),
            iron,
            b=0.004,
            sq=0.81,
        )
    joint("chest")
    # Inner body, cropped hard-shell jacket, collar and structured underlayer.
    orb((0, -0.079, -0.002), (0.146, 0.151, 0.094), iron, sq=0.77, k=32, l=18)
    loft(
        (0, 0, 0),
        [
            (-0.199, 0, 0),
            (-0.197, 0.104, 0.077),
            (-0.188, 0.117, 0.088),
            (-0.165, 0.124, 0.093),
            (-0.112, 0.147, 0.108),
            (-0.067, 0.165, 0.113),
            (-0.021, 0.163, 0.099),
            (0.015, 0.135, 0.083),
            (0.028, 0.095, 0.067),
            (0.03, 0, 0),
        ],
        enamel,
        k=48,
        sq=0.8,
    )
    can((0, -0.193, 0), (0.117, 0.026, 0.092), gun, b=0.008, sq=0.76)
    can((0, -0.188, 0.002), (0.121, 0.013, 0.094), mint, b=0.004, sq=0.78)
    can((0, 0.027, -0.013), (0.128, 0.059, 0.105), teal, rx(-12), 0.024, 36, 0.78)
    ring((0, 0.045, -0.010), (0.110, 0.085), 0.022, mint, rx(-12), 0.8, k=44, l=14)
    can((0, 0.052, 0), (0.086, 0.031, 0.08), jet, b=0.008)
    # Tapered race piping.
    for s in [-1, 1]:
        tube(
            [
                (s * 0.032, -0.134, 0.104),
                (s * 0.083, -0.113, 0.099),
                (s * 0.133, -0.072, 0.084),
                (s * 0.142, -0.036, 0.063),
            ],
            0.009,
            teal,
        )
        tube(
            [
                (s * 0.056, -0.147, 0.097),
                (s * 0.096, -0.127, 0.092),
                (s * 0.117, -0.109, 0.083),
            ],
            0.004,
            iron,
        )
        can((s * 0.158, -0.021, 0), (0.078, 0.060, 0.078), gun, rz(-90 * s), 0.014)
        # Cooling slit and bright catch.
        for i in range(2):
            bar(
                [s * 0.076, -0.042 + i * 0.014, 0.101 - i * 0.004],
                [s * 0.103, -0.042 + i * 0.014, 0.094 - i * 0.004],
                (0.0028, 0.003),
                iron,
                k=8,
            )
        orb(
            (s * 0.127, 0.006, 0.064),
            (0.020, 0.007, 0.014),
            yellow,
            rz(-s * 19),
            sq=0.68,
            k=12,
            l=8,
        )
    # Hand-lettered hard surface emblems.
    M = rx(90)
    can((0, -0.073, 0.110), (0.069, 0.017, 0.069), cer, M, 0.006, 40)
    can((0, -0.073, 0.12), (0.061, 0.013, 0.061), jet, M, 0.004, 40)
    ring((0, -0.073, 0.127), (0.053, 0.053), 0.002, teal, M)

    def strokes(points):
        for p1, p2 in zip(points[:-1], points[1:]):
            p1 = (p1[0] * 0.001, -0.073 + p1[1] * 0.001, 0.130)
            p2 = (p2[0] * 0.001, -0.073 + p2[1] * 0.001, 0.130)
            bar(p1, p2, (0.0067, 0.003), lamp, b=0.003, k=10)
            orb(p2, (0.0064, 0.0064, 0.003), lamp, k=12, l=7)

    if id == 0:
        strokes([(-25, -28), (-3, 29), (3, 29), (25, -28)])
        strokes([(-16, -7), (16, -7)])
    elif id == 1:
        strokes(
            [
                (-19, -29),
                (-19, 29),
                (7, 29),
                (17, 26),
                (21, 19),
                (21, 9),
                (13, 1),
                (-16, 1),
            ]
        )
        strokes([(10, 1), (21, -5), (23, -15), (19, -24), (10, -29), (-19, -29)])
    elif id == 2:
        strokes(
            [
                (22, 18),
                (14, 27),
                (1, 30),
                (-12, 27),
                (-22, 14),
                (-23, -4),
                (-19, -20),
                (-10, -28),
                (5, -29),
                (17, -23),
                (22, -17),
            ]
        )
    elif id == 3:
        strokes(
            [
                (-20, -29),
                (-20, 29),
                (1, 29),
                (14, 24),
                (22, 12),
                (22, -11),
                (14, -23),
                (3, -29),
                (-20, -29),
            ]
        )
    # Rear power unit.
    can((0, -0.083, -0.102), (0.100, 0.054, 0.116), gun, rx(-90), 0.012, 24, 0.5)
    can((0, -0.080, -0.131), (0.086, 0.024, 0.098), cer, rx(-90), 0.009, 24, 0.5)
    for i in range(3):
        bar(
            [-0.043, -0.085 + i * 0.015, -0.145],
            [0.043, -0.085 + i * 0.015, -0.145],
            0.004,
            iron,
            k=10,
        )
    joint("pelvis")
    loft(
        (0, 0, 0),
        [
            (-0.085, 0, 0),
            (-0.079, 0.061, 0.056),
            (-0.043, 0.126, 0.086),
            (0.004, 0.155, 0.103),
            (0.043, 0.148, 0.099),
            (0.083, 0.124, 0.085),
            (0.085, 0, 0),
        ],
        rubber,
        k=36,
        sq=0.8,
    )
    can((0, 0.066, 0), (0.142, 0.051, 0.102), seal, b=0.011, k=36, sq=0.7)
    can((0, 0.068, 0.002), (0.145, 0.032, 0.103), teal, b=0.007, k=36, sq=0.69)
    can((0, 0.066, 0.102), (0.044, 0.021, 0.023), fog, rx(90), 0.005, 24, 0.42)
    can((0, 0.066, 0.115), (0.036, 0.010, 0.017), gun, rx(90), 0.003, 24, 0.46)
    for i in range(3):
        bar(
            [-0.022 + i * 0.018, 0.059, 0.121],
            [-0.014 + i * 0.018, 0.074, 0.121],
            0.004,
            lamp if i < 2 else gold,
            k=8,
        )
    for s in [-1, 1]:
        can(
            (s * 0.123, 0.034, -0.005),
            (0.069, 0.045, 0.048),
            teal,
            rz(-90 * s),
            0.012,
            20,
            0.68,
        )
        bar(
            (s * 0.087, 0.048, 0.099),
            (s * 0.087, 0.091, 0.095),
            (0.008, 0.007),
            cer,
            k=10,
        )
        bar(
            (s * 0.11, 0.05, 0.087),
            (s * 0.11, 0.085, 0.083),
            (0.005, 0.006),
            gold,
            k=10,
        )


def arm(s):
    joint("arm" + str(s))
    orb(O, (0.072, 0.072, 0.072), gun)
    loft(
        O,
        [
            (-0.224, 0.041, 0.041),
            (-0.198, 0.046, 0.046),
            (-0.14, 0.053, 0.054),
            (-0.065, 0.063, 0.063),
            (-0.044, 0.06, 0.06),
        ],
        rubber,
        k=26,
    )
    can((0, -0.057, 0), (0.084, 0.080, 0.084), enamel, b=0.02)
    orb((0, -0.014, 0), (0.083, 0.085, 0.083), enamel, k=30, l=18)
    can((0, -0.099, 0), (0.078, 0.019, 0.078), teal, b=0.006)
    can((0, -0.115, 0), (0.071, 0.02, 0.071), mint, b=0.006)
    can((0, -0.133, 0), (0.060, 0.013, 0.060), iron, b=0.004)
    can((0, -0.194, 0), (0.050, 0.023, 0.050), slate, b=0.004)
    can((0, -0.211, 0), (0.048, 0.012, 0.048), gold, b=0.003)
    joint("fore" + str(s))
    orb(O, (0.056, 0.056, 0.056), iron)
    can((0, -0.045, 0), (0.049, 0.05, 0.049), gun, b=0.007)
    loft(
        O,
        [
            (-0.194, 0.046, 0.05),
            (-0.182, 0.050, 0.054),
            (-0.120, 0.061, 0.062),
            (-0.082, 0.068, 0.068),
            (-0.059, 0.065, 0.066),
            (-0.046, 0.057, 0.058),
            (-0.042, 0.048, 0.05),
        ],
        cer,
        k=32,
    )
    can((0, -0.176, 0), (0.056, 0.018, 0.057), mint, b=0.005)
    can((0, -0.197, 0), (0.052, 0.026, 0.053), gun, b=0.006)
    can((0, -0.213, 0), (0.048, 0.018, 0.049), rubber, b=0.003)
    ring((0, -0.200, 0), (0.052, 0.053), 0.0027, lamp)
    for b in [-1, 1]:
        can(
            (0, -0.103, b * 0.062),
            (0.018, 0.008, 0.039),
            jet,
            rx(90 * b - 9 * b),
            0.003,
            16,
            0.55,
        )
        bar((0, -0.122, b * 0.065), (0, -0.087, b * 0.071), (0.004, 0.003), lamp, k=10)
    joint("hand" + str(s))
    orb(O, (0.041, 0.041, 0.04), gun, k=16, l=10)
    orb((0, -0.051, 0), (0.049, 0.058, 0.034), rubber, sq=0.67, k=18, l=12)
    orb((0, -0.049, 0.023), (0.047, 0.046, 0.018), enamel, sq=0.65, k=20, l=10)
    bar((-0.022, -0.037, 0.041), (0.022, -0.037, 0.041), (0.004, 0.003), teal, k=8)
    # Four articulated digits and a thumb.
    for j in range(5):
        joint("f" + str(s) + "." + str(j))
        l = (0.049, 0.055, 0.051, 0.043, 0.045)[j]
        w = 0.0135 if j == 4 else 0.0116
        orb((0, -0.016, 0), (w, 0.024, w), seal, k=10, l=8)
        orb((0, -l + 0.009, -0.006), (w, 0.020, w), jet, rx(18), k=10, l=8)
        orb((0, -0.017, 0.009), (0.009, 0.016, 0.006), fog, k=10, l=6)


def leg(s):
    joint("thigh" + str(s))
    orb(O, (0.082, 0.082, 0.082), rubber)
    loft(
        O,
        [
            (-0.331, 0.048, 0.050),
            (-0.302, 0.054, 0.057),
            (-0.22, 0.066, 0.067),
            (-0.127, 0.075, 0.078),
            (-0.075, 0.080, 0.082),
            (-0.02, 0.079, 0.079),
            (0.02, 0.066, 0.069),
        ],
        seal,
        k=28,
    )
    # Compression cuff below the shorts.
    loft(
        O,
        [
            (-0.161, 0.083, 0.086),
            (-0.143, 0.088, 0.091),
            (-0.067, 0.092, 0.093),
            (-0.020, 0.088, 0.090),
            (0.021, 0.076, 0.08),
            (0.045, 0.061, 0.062),
        ],
        iron,
        k=32,
        sq=0.83,
    )
    can((0, -0.159, 0), (0.087, 0.022, 0.089), teal, b=0.006, k=32, sq=0.83)
    can((0, -0.152, 0), (0.089, 0.012, 0.092), mint, b=0.003, k=32, sq=0.83)
    can((0, -0.203, 0), (0.072, 0.019, 0.074), jet, b=0.004)
    can((0, -0.291, 0), (0.059, 0.039, 0.061), iron, b=0.006)
    can((0, -0.301, 0), (0.060, 0.013, 0.062), fog, b=0.004)
    for i in range(2):
        bar(
            (s * (0.084 - i * 0.005), -0.142, 0.03 + i * 0.013),
            (s * (0.085 - i * 0.005), -0.013, 0.03 + i * 0.013),
            (0.005, 0.009),
            cer if i == 0 else mint,
            k=10,
        )
    joint("shin" + str(s))
    orb(O, (0.066, 0.066, 0.066), gun)
    can(O, (0.044, 0.14, 0.044), iron, rz(90), 0.009, k=24)
    for i in [-1, 1]:
        can((i * 0.07, 0, 0), (0.033, 0.008, 0.033), slate, rz(90), 0.003, k=20)
        can((i * 0.075, 0, 0), (0.018, 0.006, 0.018), teal, rz(90), 0.002, k=16)
    orb((0, -0.012, 0.046), (0.054, 0.061, 0.032), enamel, sq=0.8, k=22, l=14)
    loft(
        O,
        [
            (-0.289, 0.050, 0.050),
            (-0.26, 0.051, 0.052),
            (-0.194, 0.058, 0.059),
            (-0.135, 0.073, 0.074, -0.005),
            (-0.097, 0.077, 0.075, -0.007),
            (-0.062, 0.073, 0.069),
            (-0.046, 0.057, 0.052),
            (-0.034, 0.043, 0.045),
        ],
        cer,
        k=32,
    )
    can((0, -0.262, 0), (0.055, 0.028, 0.057), gun, b=0.004)
    can((0, -0.283, 0), (0.055, 0.022, 0.055), rubber, b=0.004)
    can((0, -0.312, 0), (0.053, 0.036, 0.053), jet, b=0.003)
    can((0, -0.085, -0.003), (0.076, 0.020, 0.074), teal, b=0.006)
    can((0, -0.105, -0.006), (0.078, 0.016, 0.076), mint, b=0.004)
    bar((0, -0.221, 0.056), (0, -0.137, 0.067), (0.009, 0.004), fog, k=10)
    bar((0, -0.208, 0.061), (0, -0.161, 0.067), (0.004, 0.003), teal, k=8)
    joint("boot" + str(s))
    # Rounded trainers with layered soles, visible treads, laces and pull tabs.
    can((0, -0.090, 0.054), (0.084, 0.030, 0.148), sole, b=0.010, k=36, sq=0.55)
    can((0, -0.074, 0.054), (0.088, 0.036, 0.151), cer, b=0.013, k=36, sq=0.57)
    can((0, -0.056, 0.054), (0.087, 0.019, 0.15), iron, b=0.007, k=36, sq=0.56)
    can((0, -0.043, 0.003), (0.087, 0.019, 0.099), mint, b=0.006, k=32, sq=0.58)
    loft(
        O,
        [
            (-0.057, 0.081, 0.145, 0.054),
            (-0.038, 0.083, 0.143, 0.053),
            (-0.016, 0.08, 0.135, 0.047),
            (0.004, 0.076, 0.115, 0.031),
            (0.037, 0.072, 0.083, 0.009),
            (0.058, 0.071, 0.073, 0),
            (0.065, 0.064, 0.070),
            (0.067, 0.05, 0.05),
        ],
        enamel,
        k=32,
        sq=0.68,
    )
    can((0, 0.054, -0.003), (0.075, 0.035, 0.078), gun, b=0.010, k=28, sq=0.75)
    can((0, 0.066, -0.003), (0.074, 0.013, 0.076), teal, b=0.005, k=28, sq=0.78)
    orb((0, 0.019, 0.081), (0.047, 0.059, 0.023), seal, rx(-38), sq=0.56, k=18, l=10)
    for j in range(3):
        y = 0.040 - j * 0.016
        z = 0.093 + j * 0.016
        bar((-0.039, y, z), (0.039, y, z), (0.006, 0.006), cer, k=10)
    for side in [-1, 1]:
        bar(
            (side * 0.082, -0.026, 0.020),
            (side * 0.070, 0.019, 0.071),
            (0.009, 0.006),
            cer,
            k=10,
        )
        bar(
            (side * 0.083, -0.026, -0.012),
            (side * 0.070, 0.019, 0.039),
            (0.007, 0.006),
            teal,
            k=10,
        )
        bar(
            (side * 0.084, -0.079, -0.031),
            (side * 0.087, -0.079, 0.032),
            (0.005, 0.004),
            slate,
            k=8,
        )
    can((0, 0.034, -0.074), (0.022, 0.09, 0.012), gold, rx(-8), 0.005, k=14, sq=0.6)


def create(index):
    global id, B, joint, orb, can, loft, ring, bar, tube, enamel, teal, mint, lamp, gold
    id = index
    colors = [
        ("02C9C0", "00787F", "11EADB", "31FFF2", "FF9936"),
        ("FFB610", "B25C01", "FFCE24", "FFD44B", "FF7631"),
        ("F13F83", "A51856", "FF6198", "FF709C", "FFBB67"),
        ("8660F4", "4834AB", "AC89FF", "B09BFF", "FFB041"),
        ("578CF2", "2F54A9", "86BAFF", "90E4FF", "FFA643"),
        ("87C83E", "419032", "C5FA7A", "CBFF70", "FF9328"),
    ]
    shell, dark, edge, lit, clip = colors[id % len(colors)]
    enamel = mat(shell, 0.29, 0.115)
    teal = mat(dark, 0.31, 0.16)
    mint = mat(edge, 0.28, 0.11)
    lamp = mat(lit, 0.27, 0.04, 1)
    gold = mat(clip, 0.31, 0.18)
    B = Builder()
    joint, orb, can, loft, ring, bar, tube = (
        B.joint,
        B.orb,
        B.can,
        B.loft,
        B.ring,
        B.bar,
        B.tube,
    )
    helmet()
    body()
    for sign in [1, -1]:
        arm(sign)
        leg(sign)
    return np.vstack(B.verts), np.vstack(B.tris), B.bones, lit
