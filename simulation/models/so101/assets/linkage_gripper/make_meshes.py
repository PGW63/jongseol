"""평행 링크 그리퍼(사진 보고 만든 것)의 메쉬를 만든다.  simulation/ 에서:
    .venv-triposg/bin/python models/so101/assets/linkage_gripper/make_meshes.py
좌표 (m): so101.xml 의 parallel_gripper 바디 프레임 (x = 벌어지는 방향, -y = 손가락 끝 쪽, z = 두께).
손가락·링크는 자기 바디 원점 = 바깥쪽 핀. *_1 = +x 쪽, *_2 = -x 쪽 (거울상)."""
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection, cKDTree

HERE = Path(__file__).parent
SPH = trimesh.creation.icosphere(subdivisions=2).vertices
PX = 0.00034      # 사진 1 px 에 해당하는 길이 (손가락)
L = 0.034         # 링크 길이
PIN_GAP = 33 * PX  # 손가락의 바깥 핀 - 안쪽 핀 거리


def rounded(poly, z0, z1, r):
    """볼록 다각형(xy)을 z0~z1 로 밀어낸 뒤 모서리를 반지름 r 로 둥글린 메쉬 (겉 치수는 그대로)."""
    poly = np.asarray(poly, float)
    pts = np.vstack([np.column_stack([poly, np.full(len(poly), z)]) for z in (z0, z1)])
    h = trimesh.convex.convex_hull(pts)
    N = h.face_normals
    b = -(N * h.triangles[:, 0]).sum(1)
    c = linprog([0, 0, 0, -1], A_ub=np.c_[N, np.ones(len(N))], b_ub=-b, bounds=[(None, None)] * 3 + [(0, None)]).x
    core = HalfspaceIntersection(np.c_[N, b + min(r, c[3] * 0.95)], c[:3]).intersections
    core = np.unique(np.round(core, 6), axis=0)
    r = min(r, c[3] * 0.95)
    P = (core[:, None] + r * SPH[None]).reshape(-1, 3)
    H = trimesh.convex.convex_hull(P)
    n = np.tile(SPH, (len(core), 1))[cKDTree(P).query(H.vertices)[1]]
    return H.vertices, H.faces + 1, n


def write(name, v, f, n):
    s = "".join("v %.6f %.6f %.6f\n" % tuple(a) for a in v) + "".join("vn %.5f %.5f %.5f\n" % tuple(a) for a in n)
    s += "".join("f %d//%d %d//%d %d//%d\n" % (a, a, b, b, c, c) for a, b, c in f)
    (HERE / name).write_text(s)
    print(name, v.min(0).round(4), v.max(0).round(4))


def both(name, poly, *a):
    """poly 는 -x 쪽(사진 왼쪽) 기준. _2 로 저장하고, x 를 뒤집어 _1 로 저장한다."""
    poly = np.asarray(poly, float)
    write(name + "_2.obj", *rounded(poly, *a))
    write(name + "_1.obj", *rounded(poly * [-1, 1], *a))


def stadium(length, w):
    t = np.linspace(0, np.pi, 13)
    return np.vstack([np.c_[w * np.cos(t), w * np.sin(t)], np.c_[-w * np.cos(t), -length - w * np.sin(t)]])


def finger(px):  # 사진 픽셀 -> 바깥 핀(62, 112) 기준 m
    return (np.asarray(px, float) - [62, 112]) * PX


# 몸통: 사다리꼴 판
body = [(-.046, -.0755), (.046, -.0755), (.0485, -.072), (.0385, -.024), (.028, -.010), (-.028, -.010), (-.0385, -.024), (-.0485, -.072)]
write("body.obj", *rounded(body, -.017, .0195, .004))
# 서보 (24.7 x 45 mm). 몸통 앞면에서 19.5 mm 나온다 (카메라 마운트 CAD 의 안쪽 높이 19.7 mm)
write("servo.obj", *rounded([(-.01235, -.066), (.01235, -.066), (.01235, -.0205), (-.01235, -.0205)], .005, .039, .0018))
# 링크: 바깥쪽 굵은 것(뒤), 안쪽 가는 것(앞)
both("link", stadium(L, .0065), -.011, .003, .002)
both("bar", stadium(L, .0052), .000, .0115, .002)
# 손가락과 고무 패드
both("finger", finger([(45, 112), (60, 78), (92, 26), (112, 24), (116, 104), (104, 127), (62, 129), (50, 122)]), -.010, .010, .003)
both("pad", finger([(110, 25), (129, 25), (140, 36), (140, 94), (129, 106), (110, 106)]), -.009, .009, .0015)
