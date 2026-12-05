# Linkage gripper

제품 사진을 보고 만든 평행 링크(4절) 그리퍼. 치수는 사진 비율 + 서보 크기(24.7 x 45 mm)로 잡은 추정값이다.

- 메쉬는 `make_meshes.py` 로 다시 만든다 (치수는 스크립트 안에 있다): `simulation/` 에서 `.venv-triposg/bin/python models/so101/assets/linkage_gripper/make_meshes.py`
- 카메라 마운트 = `cam_mount_body.stl` + `cam_mount_cover.stl`: 저장소 맨 위의 `open_gripper_mount_with_cam.step` 을 `step_to_stl.py` 로 바꾼 것(실물 CAD). 모터 옆 나사구멍 4 개에 달고, 실물처럼 180° 돌려 끼워 카메라가 손가락을 본다 (아래로 30°)
- 관절: gripper(서보) -> link_1/2, finger_1/2, bar_1/2 (모두 0.6246 * gripper, so101.xml 의 equality). 손가락은 늘 평행하다
- 충돌: 몸통·링크·손가락은 볼록 껍질, 패드는 상자
