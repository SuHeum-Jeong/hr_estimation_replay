# Project Plan

## 목적
PPG 기반 HR estimation 오픈소스 모델 4종의 재현 실험 수행

## 대상 모델
- KID-PPG
- Q-PPG
- BeliefPPG
- NAS-PPG

## 우선순위
1. 프로젝트 구조 정리
2. 공통 canonical preprocessing pipeline 구현
3. PPG-DaLiA reader 구현
4. KID-PPG부터 연결
5. 공통 평가 지표 통일

## 원칙
- raw data는 수정하지 않는다.
- 외부 repo 원본은 external/ 아래에 둔다.
- 내가 직접 작성하는 코드는 src/ 아래에 둔다.
- 전처리와 모델 adapter를 분리한다.