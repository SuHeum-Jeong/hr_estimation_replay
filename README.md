# hr_estimation_replay

PPG 기반 heart rate estimation 모델 재현 및 비교 실험 프로젝트.

대상 모델:
- KID-PPG
- Q-PPG
- BeliefPPG
- NAS-PPG

목표:
1. 공통 전처리 파이프라인 구축
2. canonical dataset format 정의
3. 모델별 adapter 구현
4. 동일 조건에서 재현 및 비교 실험 수행