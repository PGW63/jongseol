"""한 에피소드 동안 작업/계획/기록 코드가 같이 쓰는 씬 정보와 도우미."""

import mujoco
import numpy as np

from autogen.kinematics import PREFIX, Arm
from autogen.scene import TABLE_Z, SceneInfo, body_points
from teleop.randomizer import convex_hull

# 그룹 이름: 접촉 기록과 검증에서 물체를 부르는 이름. jaw_fixed/jaw_moving = 손가락 1(+x 쪽)/2
ROBOT_ARM, JAW_FIXED, JAW_MOVING = "robot_arm", "jaw_fixed", "jaw_moving"
MOVABLE = ("cup", "pouch", "pill_tray", "medicine1", "medicine2", "medicine3", "medicine4", "medicine5",
           "stick")  # freejoint 가 있는 원래 물체


class Context:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, info: SceneInfo, rng: np.random.Generator, fps: int):
        self.model, self.data, self.info, self.rng, self.fps = model, data, info, rng, fps
        self.arm = Arm(model)
        self.props = {p["name"]: p for p in info.props}
        self.movable = [n for n in MOVABLE if n in info.present] + list(self.props)
        self._build_groups()
        self._scratch = None
        self.held = None  # (이름, 손 기준 위치, 손 기준 회전): 충돌 검사에서 손에 붙어 움직이는 물체

    # ── 그룹 (접촉 기록용) ───────────────────────────────────────────

    def _build_groups(self) -> None:
        m = self.model
        names = [ROBOT_ARM, JAW_FIXED, JAW_MOVING, "trolley", "floor"]
        body_group = np.full(m.nbody, -1, int)
        body_group[0] = names.index("floor")
        special = {"drawer_lower": "drawer_lower", "drawer_upper": "drawer_upper",
                   "case_lower": "drawer_case", "case_upper": "drawer_case",
                   "bell_base": "bell", "bell_top": "bell"}
        for b in range(1, m.nbody):
            n = m.body(b).name
            if n in (PREFIX + "link_1", PREFIX + "finger_1", PREFIX + "bar_1"):
                g = JAW_FIXED
            elif n in (PREFIX + "link_2", PREFIX + "finger_2", PREFIX + "bar_2"):
                g = JAW_MOVING
            elif n.startswith("purple_"):
                g = "purple_arm"  # 반대편 로봇
            elif n.startswith(PREFIX) or n == "so101_mount":
                g = ROBOT_ARM
            elif n in special:
                g = special[n]
            elif n == "trolley":
                g = "trolley"
            else:
                g = n
            if g not in names:
                names.append(g)
            body_group[b] = names.index(g)
        self.group_names = names
        self.body_group = body_group
        self.geom_group = body_group[m.geom_bodyid]

    def contacts(self) -> tuple[int, int, int, float]:
        """-> (고정 조가 닿은 그룹 비트마스크, 움직이는 조 마스크, 나머지 팔 마스크, 최대 관통 깊이 m).

        물리 스텝마다 불러서 OR 로 모은다 (틱 끝에서만 보면 잠깐 스친 접촉을 놓친다).
        """
        d = self.data
        n = d.ncon
        if n == 0:
            return 0, 0, 0, 0.0
        geoms = d.contact.geom[:n]
        g1, g2 = self.geom_group[geoms[:, 0]], self.geom_group[geoms[:, 1]]
        pen = float(max(0.0, -d.contact.dist[:n].min()))
        out = []
        for robot in (1, 2, 0):  # JAW_FIXED, JAW_MOVING, ROBOT_ARM
            other = np.concatenate([g2[(g1 == robot) & (g2 > 2)], g1[(g2 == robot) & (g1 > 2)]])
            out.append(int(np.bitwise_or.reduce(np.left_shift(1, other))) if len(other) else 0)
        return out[0], out[1], out[2], pen

    def path_clear(self, qa: np.ndarray, qb: np.ndarray, allow: set[str] = frozenset(), n: int = 8,
                   jaw_allow: set[str] = frozenset(), margin: float = 0.001) -> list[str]:
        """관절 공간 직선 경로를 n 점으로 나눠 충돌을 본다 -> 닿는 그룹 이름 (없으면 빈 목록)."""
        hit = set()
        for s in np.linspace(0, 1, n + 1)[1:]:
            hit.update(self.robot_collides(qa + s * (qb - qa), allow, jaw_allow=jaw_allow, margin=margin))
            if hit:
                break
        return sorted(hit)

    # ── 물체 상태 ────────────────────────────────────────────────────

    def bodies_of(self, name: str) -> list[int]:
        if name in self.info.groups:
            return [self.model.body(b).id for b in self.info.groups[name]]
        return [self.model.body(name).id]

    def pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.bodies_of(name)[0]
        return self.data.xpos[b].copy(), self.data.xquat[b].copy()

    def points(self, name: str, collision_only: bool = True) -> np.ndarray:
        return body_points(self.model, self.data, self.bodies_of(name), collision_only)

    def hull(self, name: str) -> np.ndarray:
        pts = self.points(name, collision_only=False)
        return convex_hull(pts[:, :2])

    def q(self) -> np.ndarray:
        return self.data.qpos[self.arm.qadr].copy()

    def joint_q(self, joint: str) -> float:
        return float(self.data.qpos[self.model.joint(joint).qposadr[0]])

    def has_joint(self, joint: str) -> bool:
        try:
            self.model.joint(joint)
            return True
        except KeyError:
            return False

    def obstacle_hulls(self, exclude: set[str]) -> list[np.ndarray]:
        names = [n for n in self.info.present if n not in exclude] + [p for p in self.props if p not in exclude]
        hulls = [self.hull(n) for n in names]
        base = self.model.body(PREFIX + "base").id
        hulls.append(convex_hull(body_points(self.model, self.data, [base], descend=False)[:, :2]))
        return hulls

    # ── 충돌 미리보기 ────────────────────────────────────────────────

    def robot_collides(self, q: np.ndarray, allow: set[str] = frozenset(), margin: float = 0.001,
                       jaw_allow: set[str] = frozenset()) -> list[str]:
        """팔을 q 에 두면 닿는 그룹 이름. 시뮬레이션 상태는 그대로 둔다.

        allow 는 로봇 어디가 닿아도 되는 것, jaw_allow 는 집게(두 조)만 닿아도 되는 것 (손목·카메라 마운트는 안 됨).
        """
        if self._scratch is None:
            self._scratch = mujoco.MjData(self.model)
        d2 = self._scratch
        d2.qpos[:] = self.data.qpos
        self.arm.set_q(d2, q)
        mujoco.mj_kinematics(self.model, d2)
        held_body = -1
        if self.held is not None:
            name, rel_p, rel_R = self.held
            held_body = self.bodies_of(name)[0]
            p, R = self.arm.ee(d2)
            adr = self.model.jnt_qposadr[self.model.body_jntadr[held_body]]
            d2.qpos[adr:adr + 3] = p + R @ rel_p
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (R @ rel_R).reshape(-1))
            d2.qpos[adr + 3:adr + 7] = quat
            mujoco.mj_kinematics(self.model, d2)
        # 잠깐 margin 을 키우면 (아직 안 닿아도) 이만큼 가까운 것이 접촉으로 잡힌다 -> margin 인자를 음수로 줘 여유를 볼 수 있다.
        # 모델을 복사하면 텍스처·메쉬까지 150 MB 가 늘어나므로 같은 모델에서 바꿨다 되돌린다
        saved = self.model.geom_margin.copy()
        self.model.geom_margin[:] = 0.006
        mujoco.mj_collision(self.model, d2)
        self.model.geom_margin[:] = saved
        n = d2.ncon
        if n == 0:
            return []
        geoms = d2.contact.geom[:n]
        deep = d2.contact.dist[:n] < -margin
        g1, g2 = self.geom_group[geoms[:, 0]], self.geom_group[geoms[:, 1]]
        held_g = int(self.body_group[held_body]) if held_body >= 0 else -1
        hit = set()
        for a, b in ((g1, g2), (g2, g1)):
            for r, o in zip(a[deep], b[deep]):
                held_r = held_g >= 0 and r == held_g
                if (r > 2 and not held_r) or o <= 2 or o == held_g:
                    continue
                name = self.group_names[o]
                if name in allow or ((r > 0 or held_r) and name in jaw_allow):
                    continue
                hit.add(name)
        return sorted(hit)

    # ── 말로 부르기 ──────────────────────────────────────────────────

    def describe(self, name: str) -> str:
        if name in self.props:
            p = self.props[name]
            noun = {"pill_bottle": "pill bottle", "eye_drop": "eye-drop bottle", "ointment": "ointment",
                    "block": "block"}[p["kind"]]
            same = [q for q in self.props.values() if q["kind"] == p["kind"]]
            if len(same) > 1:
                return f"the {color_name(p['rgba'])} {noun}"
            return f"the {noun}"
        return {"cup": "the cup", "pill_tray": "the tray", "pouch": "the prescription bag", "bell": "the bell",
                "medicine1": "the yellow cream container", "medicine3": "the medicine pouch", "medicine2": "the liquid sachet",
                "medicine4": "the white small round effervescent tablet", "medicine5": "the yellow eye drop",
                "stick": "the stick"}.get(
            name, "the " + name.replace("_", " "))

    @staticmethod
    def region_name(xy: np.ndarray) -> str:
        """로봇 기준으로 트롤리 위 위치를 말로. (+X 가 앞, +Y 가 왼쪽)"""
        depth = "near" if xy[0] < 0.22 else "far"
        side = "left" if xy[1] > 0.25 else ("right" if xy[1] < 0.08 else "center")
        return f"{depth} {side}" if side != "center" else f"{depth} center"


def color_name(rgba) -> str:
    r, g, b = rgba[:3]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 0.25:
        return "black"
    if mx - mn < 0.12:
        return "white" if mx > 0.75 else "gray"
    if mx == r:
        h = ((g - b) / (mx - mn)) % 6
    elif mx == g:
        h = (b - r) / (mx - mn) + 2
    else:
        h = (r - g) / (mx - mn) + 4
    h *= 60
    for limit, name in ((15, "red"), (45, "orange"), (70, "yellow"), (160, "green"), (200, "cyan"),
                        (255, "blue"), (290, "purple"), (335, "pink"), (360, "red")):
        if h < limit:
            return name
    return "red"


def table_z() -> float:
    return TABLE_Z
