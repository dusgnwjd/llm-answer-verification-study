import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


folder = Path(__file__).parent
seed = 20262261
rng = np.random.default_rng(seed)
groups = ["1 · 꼼꼼한 검증", "2 · 보통", "3 · 모호한 요청"]
group_sizes = [17, 19, 24]
prompt_groups = [
    block.strip().splitlines() for block in re.split(
        r"^\[\d\]\s*$", (folder / "synthetic_prompts.txt").read_text(encoding="utf-8"), flags=re.M
    )[1:]
]
assert all(len(block) >= size for block, size in zip(prompt_groups, group_sizes))
prompt_groups = [block[:size] for block, size in zip(prompt_groups, group_sizes)]
prototype = prompt_groups[2][0]
assert len(set(sum(prompt_groups, []))) == 60

choice = lambda values, p=None: str(rng.choice(values.split(" / "), p=p))
levels = lambda z: int(np.clip(np.rint(z), 1, 5))
awareness = "1 전혀 몰랐다 / 2 잘 몰랐다 / 3 어느 정도 알고 있었다 / 4 잘 알고 있었다 / 5 매우 잘 알고 있었다".split(" / ")
discovery = "1 한 번도 없었다 / 2 드물게 발견했다 / 3 가끔 발견했다 / 4 자주 발견했다 / 5 항상 발견했다".split(" / ")
behaviour = "1 전혀 하지 않았다 / 2 드물게 했다 / 3 가끔 했다 / 4 자주 했다 / 5 항상 했다".split(" / ")
education = "고등학교 졸업 이하 / 전문학사 / 학사 / 석사 / 박사"
age_codes = ["20~29세", "30~39세", "40~49세"]
education_codes = education.split(" / ")
duration_codes = ["3개월 미만", "3개월 이상 1년 미만", "1년 이상 3년 미만", "3년 이상"]
frequency_codes = ["사용하지 않음", "월 1회 미만", "월 1회 이상~주 1회 미만", "주 1회", "주 2~6회", "매일"]
survey = []
prompts = []
scores = []
labels = []
# S11 self-review, S12 independent corroboration, S13 source provision, S14 withholding.
profiles = [[4.20, 4.75, 4.65, 4.75], [4.60, 2.35, 3.00, 2.25], [1.55, 1.40, 1.85, 1.35]]
# Give six illustrative respondents a mix of two neighboring behavior profiles.
mixed_profiles = {(0, 5): 1, (0, 12): 1, (1, 4): 0, (1, 10): 2, (1, 16): 2, (2, 9): 1}
for group, sample_prompts in enumerate(prompt_groups):
    for row, prompt in enumerate(sample_prompts, 1):
        sid = f"SIM-{group+1}-{row:02}"
        baseline = rng.normal(0, .20)
        profile = np.array(profiles[group])
        if (group, row) in mixed_profiles:
            neighbor = profiles[mixed_profiles[group, row]]
            profile = .45 * profile + .55 * np.array(neighbor)
        four = [levels(mean + baseline + rng.normal(0, .36)) for mean in profile]
        detected_label = discovery[levels(2.65 + rng.normal(0, .95)) - 1]
        survey.append([
            sid, groups[group], "동의함",
            choice("20~29세 / 30~39세 / 40~49세", [.40, .35, .25]),
            "있다",
            choice(education, [.10, .13, .52, .22, .03]),
            choice("전일제 근로자 / 시간제 근로자 / 자영업 / 프리랜서 / 기타 / 응답하지 않음", [.63, .09, .11, .09, .04, .04]),
            choice("과학·기술·공학 / 경영·금융 / 공공·교육 / 인문·사회서비스 / 예술·미디어 / 기타 / 응답하지 않음", [.25, .20, .19, .12, .11, .09, .04]),
            choice("3개월 미만 / 3개월 이상 1년 미만 / 1년 이상 3년 미만 / 3년 이상", [.14, .28, .39, .19]),
            choice("월 1회 미만 / 월 1회 이상~주 1회 미만 / 주 1회 / 주 2~6회 / 매일", [.10, .22, .18, .32, .18]),
            awareness[levels([4.35, 3.5, 2.4][group] + rng.normal(0, .65)) - 1],
            detected_label, *[behaviour[x - 1] for x in four]
        ])
        prompts.append([
            sid, groups[group], prompt,
            "파일럿 원문 · 같은 Luna 조건에서 B+E41 1회, A 1회"
            if prompt == prototype else "합성 프롬프트 · 모델 미실행"
        ])
        reply = survey[-1]
        ordered = [
            age_codes.index(reply[3]) + 1,
            education_codes.index(reply[5]) + 1,
            duration_codes.index(reply[8]) + 1,
            frequency_codes.index(reply[9]),
        ]
        scores.append([*ordered, *four])
        labels.append(group)

scores = np.array(scores)
labels = np.array(labels)
scaled = (scores - scores.mean(axis=0)) / scores.std(axis=0)
u, s, vt = np.linalg.svd(scaled, full_matrices=False)
if vt[0, 4:].sum() < 0:
    vt[0] *= -1
if vt[1, 4] < 0:
    vt[1] *= -1
projection = scaled @ vt.T
variance = s**2 / np.sum(s**2)
correlations = np.corrcoef(scaled.T, projection.T)[:8, 8:10]

kmeans = KMeans(n_clusters=3, n_init=30, random_state=20261122).fit(projection[:, :2])
center_order = np.argsort(kmeans.cluster_centers_[:, 0])[::-1]
cluster = np.argsort(center_order)[kmeans.labels_]
confusion = [[int(np.sum((labels == i) & (cluster == j))) for j in range(3)] for i in range(3)]
centers = kmeans.cluster_centers_[center_order]
distances = np.linalg.norm(projection[:, None, :2] - centers, axis=2)
nearest = np.argsort(distances, axis=1)[:, :2]
boundary_cases = {}
for pair in [(0, 1), (1, 2)]:
    a, b = pair
    gap = np.linalg.norm(centers[a] - centers[b])
    boundary_distance = np.abs(distances[:, a]**2 - distances[:, b]**2) / (2 * gap)
    midpoint = (centers[a] + centers[b]) / 2
    midpoint_distance = np.linalg.norm(projection[:, :2] - midpoint, axis=1)
    candidates = [
        i for i in np.argsort(boundary_distance)
        if tuple(sorted(nearest[i])) == pair and boundary_distance[i] <= .24 and midpoint_distance[i] <= 1.35
    ]
    boundary_cases[f"{pair[0]+1}-{pair[1]+1}"] = [survey[i][0] for i in candidates[:2]]

assert Counter(labels.tolist()) == dict(enumerate(group_sizes))
assert 1 <= scores.min() <= scores.max() <= 5
assert [line[0] for line in survey] == [line[0] for line in prompts]
assert all(len(row) == 16 for row in survey)
assert np.allclose(scaled.std(axis=0), 1)
assert np.allclose(variance.sum(), 1)
assert sum(map(sum, confusion)) == 60
data = {
    "survey": survey,
    "prompts": prompts,
    "pca": [
        [row[0], row[1], *scores[i].tolist(), *projection[i, :2].round(5).tolist(), groups[cluster[i]]]
        for i, row in enumerate(survey)
    ],
    "variance": variance.tolist(),
    "correlations": correlations.tolist(),
    "means": [scores[labels == j].mean(axis=0).tolist() for j in range(3)],
    "codes": [age_codes, education_codes, duration_codes, frequency_codes, behaviour],
    "confusion": confusion,
    "matching": int((cluster == labels).sum()),
    "centers": kmeans.cluster_centers_[center_order].tolist(),
    "silhouette": float(silhouette_score(projection[:, :2], cluster)),
    "groups": groups,
    "seed": seed,
    "group_sizes": group_sizes,
    "boundary_cases": boundary_cases,
}
(folder / "synthetic_data_8items_17_19_24_overlap.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
print(f"variance={variance.round(4).tolist()}, matching={data['matching']}/60, confusion={confusion}, silhouette={data['silhouette']:.3f}")
