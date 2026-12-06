# 학생 상담 인식 챗봇 (가제)

학생 상담 녹음을 받아쓰고 화자를 나눈 뒤, 사건을 재구성해 교사용 정리본과 학생용 학습지를 만드는 Streamlit 챗봇입니다.

## 구성

| 단계 | 처리 위치 | 담당 파일 |
|---|---|---|
| 0. 음성 처리 (Whisper, pyannote) | 코랩 (GPU) | `1_코랩_음성처리.ipynb` |
| 1\~2. 발화표 불러오기·확인 | 이 PC | `app.py` |
| 3. 가명 처리 (이름 후보 자동 찾기 포함) | 이 PC | `app.py`, `anonymize.py` |
| 4\~7. 교정·사건 재구성·정리본·학습지 | OpenAI | `llm.py`, `prompts.py` |
| 8. 질문하기 + RAG | OpenAI + Chroma | `llm.py`, `rag.py` |
| RAG 자료 준비 | 이 PC → OpenAI 임베딩 | `rag_build.py` |

실명이 든 원문은 3단계까지 이 PC 안에서만 다루고, OpenAI로는 가명 처리된 텍스트만 보냅니다.

## 실행

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env          (OPENAI_API_KEY 입력)
.venv\Scripts\python rag_build.py clean
.venv\Scripts\python rag_build.py index
.venv\Scripts\streamlit run app.py
```

1단계의 '샘플 데이터로 해보기'로 가상 상담 데이터를 써 볼 수 있습니다.
RAG 원본 문서(`RAG용 데이터/`)는 저작권 때문에 포함하지 않았습니다. 그림으로만 된 관계회복 숙려제 안내자료를 옮겨 적은 텍스트만 들어 있습니다.
