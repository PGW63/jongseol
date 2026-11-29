# Parallel gripper (Robonine)

SO-ARM100/101 용 오픈소스 평행 그리퍼. https://github.com/roboninecom/SO-ARM100-101-102-Parallel-Gripper
(`simulation/so_arm_101_description/meshes`, 하드웨어 라이선스 CERN-OHL-P-2.0)

- `link5_1.stl`, `clamp_1.stl`, `clamp_2.stl`: 원본 시각 메쉬 (mm, URDF 의 link5_1 / clamp_1 / clamp_2)
- `*_col.obj`: 원본 충돌 메쉬에서 잘라낸 정점만 (MuJoCo 가 볼록 껍질로 만든다). link5 는 레일 프레임 / 위쪽(혼 연결부, 카메라 홀더), 조는 손가락 쐐기 부분만
- so101.xml 의 `parallel_gripper` 바디 = URDF link5_1 프레임. 위치는 URDF link4 메쉬를 우리 wrist 바디 메쉬에 정합해서 구했다 (중앙 오차 1.7 mm, 손목 롤 축 오차 약 1.5 도)
