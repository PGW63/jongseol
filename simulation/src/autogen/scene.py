"""에피소드마다 씬을 새로 만든다 (MjSpec 으로 물체 추가/삭제 후 컴파일).

텔레옵용 teleop/randomizer.py 는 이미 컴파일된 모델에서 물체를 조금씩 옮기기만 한다.
자동 생성에서는 훨씬 크게 흔든다:
  - 물체 배치: 넓은 이동/회전 범위, 일부 물체는 아예 빼기
  - 소품: 약병/안약/연고/블록을 크기·색·질량을 바꿔 1~5 개 추가 (집기 대상 겸 방해물)
  - 서랍: 일부는 열린 상태로 시작
  - 겉모습: 바닥 재질/밝기/무늬, 트롤리·물체 색, 조명 개수·위치·색·그림자, 카메라 외부 파라미터
  - 물리: 마찰, 질량, 액추에이터 게인, 관절 감쇠

배치는 위에서 내려다본 윤곽(볼록 껍질)끼리 겹치지 않게 뽑는다 (teleop/randomizer.py 와 같은 방식).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from autogen.kinematics import PREFIX
from teleop.randomizer import _rot, convex_hull, separated

TABLE_Z = 0.73
SHOULDER_XY = np.array([0.0698, 0.1625])  # 원래 자리의 어깨(팬 축) 위치
MIN_PROP_MASS = 0.025  # kg


def _quat_z(theta: float) -> np.ndarray:
    return np.array([np.cos(theta / 2), 0, 0, np.sin(theta / 2)])


def _mulq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def geom_points(model: mujoco.MjModel, data: mujoco.MjData, g: int) -> np.ndarray:
    """geom 하나를 감싸는 월드 좌표 점들 (윤곽, 높이 계산용)."""
    t = int(model.geom_type[g])
    R = data.geom_xmat[g].reshape(3, 3)
    p = data.geom_xpos[g]
    s = model.geom_size[g]
    G = mujoco.mjtGeom
    if t == G.mjGEOM_MESH:
        i = model.geom_dataid[g]
        local = model.mesh_vert[model.mesh_vertadr[i]:model.mesh_vertadr[i] + model.mesh_vertnum[i]].astype(float)
    elif t == G.mjGEOM_BOX:
        local = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * s
    elif t in (int(G.mjGEOM_CYLINDER), int(G.mjGEOM_CAPSULE)):
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        ring = np.stack([s[0] * np.cos(a), s[0] * np.sin(a)], 1)
        hz = s[1] + (s[0] if t == G.mjGEOM_CAPSULE else 0)
        local = np.vstack([np.column_stack([ring, np.full(16, z)]) for z in (-hz, hz)])
    elif t == G.mjGEOM_SPHERE:
        local = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * s[0]
    else:
        return np.zeros((0, 3))
    with np.errstate(all="ignore"):
        return local @ R.T + p


def body_points(model: mujoco.MjModel, data: mujoco.MjData, roots: list[int], collision_only: bool = False,
                descend: bool = True) -> np.ndarray:
    """roots (descend 면 그 자식 body 까지) 에 달린 geom 들의 점."""
    keep = set(roots)
    for b in range(model.nbody if descend else 0):
        x = b
        while x > 0:
            if x in roots:
                keep.add(b)
                break
            x = model.body_parentid[x]
    pts = [geom_points(model, data, g) for g in range(model.ngeom) if model.geom_bodyid[g] in keep
           and (not collision_only or model.geom_contype[g] or model.geom_conaffinity[g])]
    pts = [p for p in pts if len(p)]
    return np.vstack(pts) if pts else np.zeros((0, 3))


@dataclass
class SceneInfo:
    """만든 씬에 대해 작업/검증 코드가 알아야 할 것."""

    present: list[str]  # 씬에 있는 이름 있는 물체 (objects 키)
    groups: dict[str, list[str]]  # 물체 이름 -> body 이름들
    props: list[dict]  # 소품: {name, kind, shape, size, ...}
    drawer_open: dict[str, float]
    params: dict = field(default_factory=dict)  # 기록용 (어떻게 흔들었는지)


class SceneFactory:
    def __init__(self, xml: Path, config: Path | dict):
        self.xml = Path(xml).resolve()
        self.cfg = config if isinstance(config, dict) else json.loads(Path(config).read_text(encoding="utf-8"))
        self.base_spec = mujoco.MjSpec.from_file(str(self.xml))
        for k in list(self.base_spec.keys):  # 소품을 넣으면 qpos 길이가 바뀌어 키프레임이 깨진다
            self.base_spec.delete(k)
        for n in self.cfg.get("exclude_bodies", []):
            # 재질·메쉬도 같이 뺀다: 재질 수만큼 난수를 쓰므로 남겨 두면 같은 seed 의 결과가 달라진다
            body = self.base_spec.body(n)
            mats, meshes = {g.material for g in body.geoms} - {""}, {g.meshname for g in body.geoms} - {""}
            self.base_spec.delete(body)
            for m in mats:
                self.base_spec.delete(self.base_spec.material(m))
            for m in meshes:
                self.base_spec.delete(self.base_spec.mesh(m))
        self.lo = np.array([self.cfg["bounds"]["x"][0], self.cfg["bounds"]["y"][0]])
        self.hi = np.array([self.cfg["bounds"]["x"][1], self.cfg["bounds"]["y"][1]])
        self.margin = float(self.cfg.get("margin", 0.0))
        self.max_tries = int(self.cfg.get("max_tries", 200))

        # 원래 자리 모델로 물체 윤곽을 한 번만 계산해 둔다
        model = self.base_spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.nominal_obstacles = [
            convex_hull(body_points(model, data, [model.body(n).id], descend=False)[:, :2]) for n in self.cfg.get("obstacles", [])
        ]
        self.objects = {}
        for name, o in self.cfg["objects"].items():
            ids = [model.body(n).id for n in o["bodies"]]
            pts = body_points(model, data, ids)[:, :2]
            if name == "drawer":
                # 서랍을 끝까지 뺀 자리도 윤곽에 넣는다 (앞에 물건이 있으면 못 연다)
                for j in ("drawer_lower_slide", "drawer_upper_slide"):
                    data.qpos[model.joint(j).qposadr[0]] = 0.17
                mujoco.mj_kinematics(model, data)
                pts = np.vstack([pts, body_points(model, data, ids)[:, :2]])
                data.qpos[:] = model.qpos0
                mujoco.mj_kinematics(model, data)
            hull = convex_hull(pts)
            self.objects[name] = {
                "bodies": o["bodies"],
                "hull": hull,
                "center": (hull.min(0) + hull.max(0)) / 2,
                "pos": {n: data.xpos[model.body(n).id].copy() for n in o["bodies"]},
                "quat": {n: data.xquat[model.body(n).id].copy() for n in o["bodies"]},
                "cfg": o,
            }

    # ── 배치 ─────────────────────────────────────────────────────────

    def _fits(self, hull: np.ndarray, placed: list[np.ndarray]) -> bool:
        inside = (hull >= self.lo).all() and (hull <= self.hi).all()
        return inside and all(separated(hull, other, self.margin) for other in placed)

    def _sample_layout(self, rng: np.random.Generator, present: list[str], props: list[dict]):
        placed = list(self.nominal_obstacles)
        poses = {}
        for name in present:
            o = self.objects[name]
            c = o["cfg"]
            for _ in range(self.max_tries):
                d = np.array([rng.uniform(*c["x"]), rng.uniform(*c["y"])])
                theta = np.radians(rng.uniform(*c["rot_deg"]))
                hull = (o["hull"] - o["center"]) @ _rot(theta).T + o["center"] + d
                if self._fits(hull, placed):
                    placed.append(hull)
                    poses[name] = (d, theta)
                    break
            else:
                return None
        reach = self.cfg["props"].get("reach", {"p": 0.0})
        for p in props:
            for _ in range(self.max_tries):
                if rng.random() < reach["p"]:
                    r = rng.uniform(*reach["r"])
                    phi = rng.uniform(-np.pi / 2, np.pi / 2) * 0.95
                    xy = SHOULDER_XY + r * np.array([np.cos(phi), np.sin(phi)])
                else:
                    xy = rng.uniform(self.lo, self.hi)
                yaw = rng.uniform(-np.pi, np.pi)
                hull = p["footprint"] @ _rot(yaw).T + xy
                if self._fits(hull, placed):
                    placed.append(hull)
                    p["xy"], p["yaw"] = xy, yaw
                    break
            else:
                return None
        return poses

    def _make_props(self, rng: np.random.Generator) -> list[dict]:
        pc = self.cfg["props"]
        kinds = list(pc["kinds"])
        w = np.array([pc["kinds"][k].get("weight", 1) for k in kinds], float)
        props = []
        for i in range(int(rng.integers(pc["count"][0], pc["count"][1] + 1))):
            kind = kinds[rng.choice(len(kinds), p=w / w.sum())]
            k = pc["kinds"][kind]
            p = {"name": f"prop{i}", "kind": kind, "shape": k["shape"], "density": float(rng.uniform(*k["density"]))}
            if k["shape"] == "cylinder":
                r, hh = rng.uniform(*k["radius"]), rng.uniform(*k["half_height"])
                p["size"] = [float(r), float(hh), 0.0]
                p["half_z"] = float(hh)
                a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                p["footprint"] = np.stack([r * np.cos(a), r * np.sin(a)], 1)
            else:
                half = [float(rng.uniform(*rng_)) for rng_ in k["half"]]
                p["size"] = half
                p["half_z"] = half[2]
                p["footprint"] = np.array([[sx * half[0], sy * half[1]] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            p["rgba"] = self._prop_color(rng)
            props.append(p)
        return props

    @staticmethod
    def _prop_color(rng: np.random.Generator) -> list[float]:
        # 흰색/갈색 약병, 원색 뚜껑 같은 색이 고루 나오게 HSV 로 뽑는다
        h, s, v = rng.random(), rng.uniform(0.0, 0.9), rng.uniform(0.25, 1.0)
        i, f = int(h * 6) % 6, h * 6 - int(h * 6)
        p_, q_, t_ = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
        rgb = [(v, t_, p_), (q_, v, p_), (p_, v, t_), (p_, q_, v), (t_, p_, v), (v, p_, q_)][i]
        return [*map(float, rgb), 1.0]

    # ── 씬 만들기 ────────────────────────────────────────────────────

    def build(self, rng: np.random.Generator) -> tuple[mujoco.MjModel, mujoco.MjData, SceneInfo]:
        """새 씬. 로봇이 아닌 것끼리 처음부터 파고들어 있으면 (윤곽 검사로 못 거른 경우) 다시 만든다."""
        for _ in range(20):
            model, data, info = self._build_once(rng)
            robot = {b for b in range(model.nbody) if model.body(b).name.startswith(PREFIX)}
            bad = [i for i in range(data.ncon) if data.contact[i].dist < -0.001
                   and model.geom_bodyid[data.contact[i].geom1] not in robot
                   and model.geom_bodyid[data.contact[i].geom2] not in robot]
            if not bad:
                return model, data, info
        raise RuntimeError("물체끼리 겹치지 않는 씬을 만들지 못했습니다")

    def _build_once(self, rng: np.random.Generator) -> tuple[mujoco.MjModel, mujoco.MjData, SceneInfo]:
        for _ in range(50):
            present = [n for n, o in self.objects.items() if rng.random() >= o["cfg"].get("p_absent", 0.0)]
            props = self._make_props(rng)
            poses = self._sample_layout(rng, present, props)
            if poses is not None:
                break
        else:
            raise RuntimeError("겹치지 않는 배치를 찾지 못했습니다 (autogen.json 범위를 넓히거나 소품 수를 줄이세요)")

        spec = self.base_spec.copy()
        for name, o in self.objects.items():
            if name not in present:
                for b in o["bodies"]:
                    spec.delete(spec.body(b))
                continue
            d, theta = poses[name]
            qz = _quat_z(theta)
            for b in o["bodies"]:
                pos = o["pos"][b].copy()
                pos[:2] = (pos[:2] - o["center"]) @ _rot(theta).T + o["center"] + d
                # 고정 물체의 부모(trolley)는 원점에 있으므로 월드 좌표 = 로컬 좌표
                spec.body(b).pos = pos
                spec.body(b).quat = _mulq(qz, o["quat"][b])

        for p in props:
            body = spec.worldbody.add_body(name=p["name"], pos=[*p["xy"], TABLE_Z + p["half_z"] + 0.0005],
                                           quat=_quat_z(p["yaw"]))
            body.add_freejoint(name=p["name"] + "_free")
            gtype = mujoco.mjtGeom.mjGEOM_CYLINDER if p["shape"] == "cylinder" else mujoco.mjtGeom.mjGEOM_BOX
            # 질량은 컴파일 전에 정한다 (컴파일 뒤에 바꾸면 접촉 계산에 쓰는 상수가 안 맞는다)
            vol = (np.pi * p["size"][0] ** 2 * 2 * p["size"][1] if p["shape"] == "cylinder"
                   else 8 * np.prod(p["size"]))
            p["mass"] = float(max(MIN_PROP_MASS, vol * p["density"]) * rng.uniform(*self.cfg.get("physics", {}).get(
                "mass", [1, 1])))
            p["mass"] = max(p["mass"], MIN_PROP_MASS)
            body.add_geom(name=p["name"] + "_geom", type=gtype, size=p["size"], rgba=p["rgba"],
                          mass=p["mass"], friction=[1.0, 0.01, 0.001], condim=4,
                          solimp=[0.95, 0.99, 0.001, 0.5, 2], solref=[0.01, 1])

        app = self.cfg.get("appearance", {})
        lights = app.get("lights", {})
        n_extra = int(rng.integers(lights.get("extra", [0, 0])[0], lights.get("extra", [0, 0])[1] + 1))
        for i in range(n_extra):
            pos = [rng.uniform(-0.5, 1.5), rng.uniform(-1.0, 1.5), rng.uniform(1.2, 2.5)]
            target = np.array([rng.uniform(0.1, 0.8), rng.uniform(0.0, 0.5), TABLE_Z])
            direction = target - pos
            k = rng.uniform(*lights.get("extra_diffuse", [0.2, 0.3]))
            spec.worldbody.add_light(name=f"extra_light{i}", pos=pos, dir=direction / np.linalg.norm(direction),
                                     diffuse=[k, k, k], castshadow=bool(rng.random() < 0.3))

        model = spec.compile()
        data = mujoco.MjData(model)
        params = {
            "appearance": self._appearance(model, rng),
            "physics": self._physics(model, rng, present, props),
            "layout": {n: [*map(float, poses[n][0]), float(poses[n][1])] for n in present},
            "n_extra_lights": n_extra,
        }
        # 질량/게인/감쇠를 바꿨으니 파생 상수를 다시 계산 (data 를 덮어쓰므로 상태를 정하기 전에)
        mujoco.mj_setConst(model, data)
        mujoco.mj_resetData(model, data)
        drawer_open = {}
        if "drawer" in present:
            dc = self.cfg.get("drawers", {"p_open": 0.0})
            for j in ("drawer_lower_slide", "drawer_upper_slide"):
                v = float(rng.uniform(*dc["open"])) if rng.random() < dc["p_open"] else 0.0
                data.qpos[model.joint(j).qposadr[0]] = v
                drawer_open[j] = v
        mujoco.mj_forward(model, data)
        info = SceneInfo(
            present=present,
            groups={n: self.objects[n]["bodies"] for n in present},
            props=[{k: v for k, v in p.items() if k != "footprint"} | {"xy": list(map(float, p["xy"])),
                                                                         "yaw": float(p["yaw"])} for p in props],
            drawer_open=drawer_open,
            params=params,
        )
        return model, data, info

    def _appearance(self, m: mujoco.MjModel, rng: np.random.Generator) -> dict:
        app = self.cfg.get("appearance", {})
        out = {}
        fl = app.get("floor")
        if fl:
            mats = [m.material(n).id for n in fl["materials"]]
            mat = int(rng.choice(mats))
            m.geom_matid[m.geom(fl["geom"]).id] = mat
            tint = fl.get("tint", 0.0)
            scale = rng.uniform(*fl.get("brightness", [1, 1])) * (1 + rng.uniform(-tint, tint, 3))
            m.mat_rgba[mat, :3] = np.clip(m.mat_rgba[mat, :3] * scale, 0, 1)
            if "texrepeat" in fl:
                ratio = m.mat_texrepeat[mat] / m.mat_texrepeat[mat].mean()
                m.mat_texrepeat[mat] = ratio * rng.uniform(*fl["texrepeat"])
            out["floor"] = m.material(mat).name
        if "trolley_brightness" in app:
            t = m.material("mat_trolley").id
            m.mat_rgba[t, :3] = np.clip(m.mat_rgba[t, :3] * rng.uniform(*app["trolley_brightness"]), 0, 1)
        # 실제 물체 재질은 색을 조금만 흔든다 (실물과 너무 달라지지 않게)
        tint = app.get("object_tint", 0.0)
        bright = app.get("object_brightness", [1, 1])
        skip = {"mat_trolley"} | set(fl["materials"] if fl else [])
        for i in range(m.nmat):
            name = m.material(i).name
            if name in skip or name.startswith(PREFIX) or "so101" in name:
                continue
            m.mat_rgba[i, :3] = np.clip(m.mat_rgba[i, :3] * rng.uniform(*bright) * (1 + rng.uniform(-tint, tint, 3)), 0, 1)
        lc = app.get("lights", {})
        if lc:
            k = rng.uniform(*lc.get("brightness", [1, 1]))
            for i in range(m.nlight):
                warm = rng.uniform(-lc.get("color_temp", 0), lc.get("color_temp", 0))
                color = np.array([1 + warm, 1.0, 1 - warm])
                m.light_diffuse[i] = np.clip(m.light_diffuse[i] * k * color, 0, 1)
                if not m.light(i).name.startswith("extra"):
                    m.light_pos[i] += rng.uniform(-1, 1, 3) * lc.get("pos_jitter", 0) * np.array([1, 1, 0.3])
                    d = m.light_dir[i] + rng.uniform(-0.3, 0.3, 3)
                    m.light_dir[i] = d / np.linalg.norm(d)
                    m.light_castshadow[i] = rng.random() < lc.get("shadow_prob", 1.0)
            out["light_k"] = float(k)
        if "headlight" in app:
            h = rng.uniform(*app["headlight"])
            m.vis.headlight.ambient[:] = h
            m.vis.headlight.diffuse[:] = h * rng.uniform(0.6, 1.2)
        out["camera"] = {}
        for cam, c in app.get("camera", {}).items():
            cid = m.camera(cam).id
            dp = rng.normal(0, c["pos"] / 2, 3).clip(-c["pos"], c["pos"])
            m.cam_pos[cid] += dp
            axis = rng.normal(size=3)
            ang = np.radians(rng.uniform(-c["rot_deg"], c["rot_deg"]))
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, axis / np.linalg.norm(axis), ang)
            m.cam_quat[cid] = _mulq(m.cam_quat[cid], dq)
            m.cam_fovy[cid] += rng.uniform(-c["fovy"], c["fovy"])
            out["camera"][cam] = {"dpos": dp.round(4).tolist(), "rot_deg": float(np.degrees(ang))}
        return out

    def _physics(self, m: mujoco.MjModel, rng: np.random.Generator, present: list[str], props: list[dict]) -> dict:
        ph = self.cfg.get("physics", {})
        out = {}
        robot = {b for b in range(m.nbody) if m.body(b).name.startswith(PREFIX)}
        if "friction" in ph:
            for g in range(m.ngeom):
                if m.geom_bodyid[g] not in robot and (m.geom_contype[g] or m.geom_conaffinity[g]):
                    m.geom_friction[g, 0] = rng.uniform(*ph["friction"])
        if "mass" in ph:
            # 소품 질량은 컴파일 전에 정했다. 여기서는 원래 물체만
            out["mass"] = {p["name"]: p["mass"] for p in props}
            for n in [n for n in ("cup", "pouch", "pill_tray") if n in present]:
                b = m.body(n).id
                k = rng.uniform(*ph["mass"])
                m.body_mass[b] *= k
                m.body_inertia[b] *= k
                out["mass"][n] = float(m.body_mass[b])
        if "actuator_kp" in ph:
            for i in range(m.nu):
                k = rng.uniform(*ph["actuator_kp"])
                m.actuator_gainprm[i, 0] *= k
                m.actuator_biasprm[i, 1] *= k
        if "joint_damping" in ph:
            for j in range(m.njnt):
                if m.joint(j).name.startswith(PREFIX):
                    m.dof_damping[m.jnt_dofadr[j]] *= rng.uniform(*ph["joint_damping"])
        if "drawer_damping" in ph:
            for j in ("drawer_lower_slide", "drawer_upper_slide"):
                try:
                    m.dof_damping[m.joint(j).dofadr[0]] *= rng.uniform(*ph["drawer_damping"])
                except KeyError:
                    pass
        return out
