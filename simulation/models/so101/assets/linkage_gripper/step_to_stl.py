"""open_gripper_mount_with_cam.step (카메라 마운트 CAD) -> cam_mount_body.stl, cam_mount_cover.stl (mm, CAD 좌표 그대로).
MuJoCo 는 STEP 을 못 읽는다. cadquery-ocp 가 있는 파이썬으로:  python step_to_stl.py <step 파일>"""
import sys
from pathlib import Path

import trimesh
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.STEPControl import STEPControl_Reader
from OCP.StlAPI import StlAPI_Writer
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer

reader = STEPControl_Reader()
reader.ReadFile(sys.argv[1])
reader.TransferRoots()
ex = TopExp_Explorer(reader.OneShape(), TopAbs_SOLID)
for name in ("cam_mount_body", "cam_mount_cover"):
    out = str(Path(__file__).parent / f"{name}.stl")
    BRepMesh_IncrementalMesh(ex.Current(), 0.05, False, 0.2)
    StlAPI_Writer().Write(ex.Current(), out)
    trimesh.load(out).export(out)  # 글자 STL -> 이진 STL (MuJoCo 는 이진만 읽는다)
    ex.Next()
