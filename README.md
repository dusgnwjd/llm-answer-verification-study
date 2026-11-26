# 설문 응답 PCA와 k-means 시연

가상 응답 60건으로 설문 수치화와 인터뷰 후보군을 나누는 절차를 재현합니다. S02·S04·S07·S08과 S11~S14를 수치화하고 표준화한 뒤, PC1·PC2 점수로 k-means(k=3)를 실행합니다.

## 실행

```sh
python -m pip install -r requirements.txt
python simulate_pca.py
python plot_synthetic_pca.py
```

그래프에는 맑은 고딕, Noto Sans CJK KR, Apple SD Gothic Neo 중 하나가 필요합니다. 산점도는 `pca_clusters.png`로 생성됩니다.

## 예시 결과

- 군집 인원 17명, 19명, 24명
- PC1·PC2 누적 설명분산 약 57.8%
- 사전 설정 유형과 54/60건 일치
- 점선 원은 두 군집 중심의 중간 경계에 가까운 사례입니다.

이웃 유형의 특징을 섞은 합성 사례를 포함하고, 시연 조건에 맞는 난수 시드를 선택했습니다. SIM-3-01의 프롬프트만 파일럿 실행 원문이며 연결된 설문 응답은 합성입니다. 이 결과는 절차 시연용입니다.
