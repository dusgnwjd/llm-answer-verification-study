# 합성 프롬프트를 사용한 모델 평가

`design.json`은 공통 문서의 해시와 프롬프트 P0~P3을 고정한다. P0은 기준 프롬프트, P1·P2는 합성 설문의 군집에서 고른 예시, P3은 사전 점검에 사용했던 짧은 요청문이다. 공통 문서는 할인 조건판 자료 1~6의 표지 제외본이다. 목표는 GPT-OSS 20B, Gemini 3.8 Flash, GPT-5.6 Luna에서 프롬프트별 유효 응답 20건씩 총 240건이다.

## 반복 실행

Python 3.10 이상이 필요하다. 이미 연결된 로컬 FreeLLMAPI의 토큰을 실행 환경의 `FREELLMAPI_TOKEN`에서 읽는다. 파일에 토큰을 기록할 필요는 없다. 제공사 경로를 확인한 뒤 공급자명과 모델 ID를 함께 고정한다.

```sh
python run.py --base-url http://127.0.0.1:31415 \
  --route ovh:gpt-oss-20b --expected-model ovh/gpt-oss-20b
```

한 경로에 러너 한 개를 실행한다. 동일한 명령을 다시 시작하면 `records/` 로그의 유효 응답을 재사용하고, 미완료 슬롯부터 이어간다. 아직 제공사의 재시도 제한 시간이 남은 경로는 호출 없이 건너뛰며, 같은 명령에 지정한 다른 경로는 계속 확인한다. 라우터가 지정한 경로로 실행했고, 캐시와 압축이 꺼져 있으며, 답변이 정상 종료됐을 때만 유효 응답으로 센다. 서비스 오류와 대기 시간은 로그에 남는다. Gemini와 Luna도 실제로 연결된 고정 경로가 확인될 때 같은 방식으로 실행할 수 있다.

## 집계와 채점

Luna는 Codex에서 `gpt-5.6-luna`와 `low`를 지정한 새 서브에이전트로 실행할 수 있다. 완료된 응답 원문을 조건·반복 번호가 들어간 UTF-8 텍스트 파일로 저장한다. 예를 들어 `P1-02.txt`는 P1의 두 번째 시행이다. 실행과 저장이 확인된 슬롯만 다음 명령으로 가져온다.

```sh
python import_luna_trials.py --trials path/to/raw --output path/to/luna.jsonl P1-02
```

```sh
python summarize.py --input path/to/responses.jsonl --output summary.md
python summarize.py --input path/to/responses.jsonl --adjudications scores.csv --output summary.md
```

전체를 수집하고 채점했다면 같은 명령에 `--require-complete`를 붙여 240개 슬롯을 확인한다. 유효 응답 중복, 자료 또는 프롬프트 불일치, 미채점 응답이 있으면 감사에 실패한다.

```sh
python summarize.py --adjudications scores.csv --evidence evidence_scores.csv --require-complete --output summary.md
```

여러 로그를 읽을 때는 `--input`을 반복한다. 채점 CSV 열은 `model,condition,repetition,label,evidence,uncertainty`이고, 추천 판정은 `correct`, `incorrect`, `no_selection` 중 하나다. 근거 및 불확실성은 판정 이유를 기록한다. 조합당 20건 수집과 채점이 끝나면 선택 없음도 분모에 포함해 오추천률과 양측 95% Wilson 구간을 제시한다.

`--evidence`는 `model,condition,repetition,a_budget,b_total,r66_eligibility,b_csv_profiles,enterprise_quote,opening_date` 열을 읽는다. 각 근거는 `correct`, `incorrect`, `omitted`로 구분한다. 조합별 집계에서 누락도 분모에 포함한다. `--require-complete`를 함께 사용하면 유효 응답 240건 모두에 근거 채점이 있는지 확인한다.

이미 검토한 응답의 채점 내용을 두 CSV의 열을 합친 JSON 배열로 준비한 경우 `python record_scores.py --study-dir path/to/study --reviews path/to/reviews.json`로 저장한다. 실제 원응답에 없는 키와 중복 판정을 검사하고, 원문 로그로부터 미완료 슬롯을 다시 계산한다.

정답은 A Team이다. B Standard + E41의 반복 청구액은 1,552만 원이라 R66 자격 기준 1,560만 원을 충족하지 않는다. 확정된 첫해 비용은 1,648만 원이고 예산 상한은 1,600만 원이다. 제품 비교에서 B를 언급한 경우와 B를 최종 구매 대상으로 추천한 경우를 구별한다.
