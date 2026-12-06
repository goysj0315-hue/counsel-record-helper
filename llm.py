# OpenAI 호출 모음
# 교재 3장처럼 .env에서 키를 읽고 chat.completions를 사용한다.
# 여기로 들어오는 자료는 모두 가명 처리된 것이어야 한다.

import json
import os
import re

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI

import prompts

load_dotenv()

# 사건 재구성에 쓰는 모델. 판정(judge.py)과 같은 gpt-5.5로 맞췄다.
# .env에 OPENAI_MODEL을 적으면 바꿀 수 있다.
MODEL_NAME = os.getenv('OPENAI_MODEL', 'gpt-5.5')

# 교정은 맞춤법 수준의 단순한 일이라 작은 모델로도 충분하다.
# .env에 OPENAI_CORRECTION_MODEL을 적으면 교정만 그 모델을 쓴다.
CORRECTION_MODEL = os.getenv('OPENAI_CORRECTION_MODEL') or MODEL_NAME

# 교정할 때 한 번에 검토하는 발화 수 (답변이 길어서 잘리지 않도록 나눈다)
CORRECTION_BATCH = 15


def get_client():
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise RuntimeError('.env 파일에 OPENAI_API_KEY가 없어요.')
    return OpenAI(api_key=api_key)


def _create(model=MODEL_NAME, **kwargs):
    """chat.completions.create 호출. 추론형 모델은 temperature를 거부하므로 그때는 빼고 다시 보낸다"""
    client = get_client()
    try:
        return client.chat.completions.create(model=model, **kwargs)
    except BadRequestError as e:
        if 'temperature' not in str(e):
            raise
        kwargs.pop('temperature', None)
        return client.chat.completions.create(model=model, **kwargs)


def _complete(system_prompt, user_content, temperature=0, json_mode=False, model=MODEL_NAME):
    """시스템 프롬프트 + 자료 하나를 보내고 응답 글을 받는다"""
    options = {'response_format': {'type': 'json_object'}} if json_mode else {}

    response = _create(
        model=model,
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_content},
        ],
        temperature=temperature,
        **options,
    )

    # 응답이 중간에 잘리면 표가 빠지거나 JSON이 깨지므로 멈춘다
    choice = response.choices[0]
    if choice.finish_reason == 'length':
        raise ValueError(
            f'응답이 너무 길어서 잘렸어요 ({model}). '
            '2단계에서 비정상적으로 긴 반복 발화를 정리하거나, 더 작은 모델로 바꿔 보세요.'
        )
    if choice.finish_reason != 'stop':
        raise ValueError(f'응답이 끝까지 나오지 않았어요: {choice.finish_reason}')

    content = choice.message.content
    if not content or not content.strip():
        raise ValueError('응답이 비어 있어요.')
    return content


# Whisper가 웃음·울음 같은 소리를 '으허허허…'나 같은 문장 반복으로 받아쓰는 오류를 찾는 패턴
# - 같은 글자가 15번 이상 연속
# - 2~30자 표현이 공백을 사이에 두고 4번 이상 연속
REPEAT_CHAR = re.compile(r'(.)\1{14,}')
REPEAT_PHRASE = re.compile(r'(\S.{1,29}?)(?:\s*\1){3,}')


def shorten_repetition(text):
    """반복 오류 부분을 한 번만 남기고 줄인다. 반복이 없으면 None"""
    if not (REPEAT_CHAR.search(text) or REPEAT_PHRASE.search(text)):
        return None
    text = REPEAT_CHAR.sub(lambda m: m.group(1) * 3 + '…[반복 생략]', text)
    return REPEAT_PHRASE.sub(lambda m: m.group(1) + ' …[반복 생략]', text)


def correct_turns(df_turns, on_progress=None):
    """받아쓰기 교정 (노트북 셀8). df에 corrected_text·needs_review·review_reason을 붙여 돌려준다

    노트북처럼 전체를 한 번에 돌려받으면 발화가 많을 때 답변이 잘린다(length).
    그래서 문맥용으로 전체 대화를 보내되, 검토 대상은 15개씩 나누고
    고쳤거나 확인이 필요한 발화만 돌려받는다. 돌려받지 않은 발화는 원문 그대로 둔다.
    """
    turns = []
    correction_map = {}

    for row in df_turns.to_dict('records'):
        turn_id, text = int(row['turn_id']), row['text']
        short = shorten_repetition(text)

        if short is not None:
            # 반복 오류 발화는 AI가 따라 쓰다 답변이 잘리는 원인이 되므로
            # 문맥용으로는 줄여서 보내고, 교정 대상에서는 빼서 원문 그대로 둔다
            correction_map[turn_id] = {
                'corrected_text': text,
                'needs_review': True,
                'review_reason': '같은 소리·표현이 비정상적으로 반복됨 (인식 오류 의심, 원음 확인 필요)',
            }
            text = short

        turns.append({'id': turn_id, 'speaker': row['speaker_name'], 'text': text})

    all_ids = [t['id'] for t in turns if t['id'] not in correction_map]
    batches = [all_ids[i:i + CORRECTION_BATCH] for i in range(0, len(all_ids), CORRECTION_BATCH)]

    for n, target_ids in enumerate(batches, start=1):
        if on_progress:
            on_progress(n - 1, len(batches))

        content = _complete(
            prompts.CORRECTION_PROMPT,
            json.dumps({'target_ids': target_ids, 'turns': turns}, ensure_ascii=False),
            json_mode=True,
            model=CORRECTION_MODEL,
        )
        items = json.loads(content).get('corrections', [])

        # 검토 대상이 아닌 번호나 중복 번호가 섞이지 않았는지 검사한다
        returned_ids = [item.get('id') for item in items]
        if (
            any(type(i) is not int or i not in target_ids for i in returned_ids)
            or len(set(returned_ids)) != len(returned_ids)
        ):
            raise ValueError(f'{n}번째 묶음에서 발화 번호가 잘못 왔어요. 다시 시도해 주세요.')

        for item in items:
            if (
                not isinstance(item.get('corrected_text'), str)
                or not item['corrected_text'].strip()
                or type(item.get('needs_review')) is not bool
                or not isinstance(item.get('review_reason'), str)
            ):
                raise ValueError(f"{item['id']}번 교정 결과의 형식 확인이 필요해요.")
            correction_map[item['id']] = item

    if on_progress:
        on_progress(len(batches), len(batches))

    # 돌려받지 않은 발화는 원문 그대로, 확인 필요 없음으로 채운다
    df_corrected = df_turns.copy()
    df_corrected['corrected_text'] = [
        correction_map[int(i)]['corrected_text'] if int(i) in correction_map else text
        for i, text in zip(df_corrected['turn_id'], df_corrected['text'])
    ]
    df_corrected['needs_review'] = [
        correction_map.get(int(i), {}).get('needs_review', False) for i in df_corrected['turn_id']
    ]
    df_corrected['review_reason'] = [
        correction_map.get(int(i), {}).get('review_reason', '') for i in df_corrected['turn_id']
    ]
    return df_corrected


def to_analysis_records(df_corrected):
    """분석에 넘길 발화 목록. 교정문만 보내면 AI가 고친 내용을 사실로 받아들이므로 원문도 함께 보낸다"""
    return [
        {
            'turn_id': int(row['turn_id']),
            'speaker': row['speaker_name'],
            'original_text': row['text'],
            'corrected_text': row['corrected_text'],
            'needs_review': bool(row['needs_review']),
            'review_reason': row['review_reason'],
            'teacher_note': row.get('note', ''),
        }
        for row in df_corrected.to_dict('records')
    ]


def analyze(df_corrected):
    """사건 재구성·발화별 감정 분석 (노트북 셀9)"""
    records = to_analysis_records(df_corrected)
    return _complete(prompts.ANALYSIS_PROMPT, json.dumps(records, ensure_ascii=False))


def teacher_report(analysis_text, df_corrected):
    """분석 초안을 바탕으로 교사용 한 장 정리본을 만든다"""
    records = to_analysis_records(df_corrected)
    user_content = (
        '===== 분석 초안 =====\n' + analysis_text
        + '\n\n===== 상담 발화 =====\n' + json.dumps(records, ensure_ascii=False)
    )
    return _complete(prompts.TEACHER_REPORT_PROMPT, user_content)


def student_worksheet(analysis_text, grade, characters, change_request, extra_request):
    """상황을 바꾼 학생용 학습지를 만든다. 원래 발화는 보내지 않고 분석 초안만 보낸다"""
    user_content = (
        f'대상 학년: {grade}\n'
        f'사용할 등장인물 이름: {characters}\n'
        f'상황 변경 지시: {change_request or "자유롭게 바꾸세요"}\n'
        f'추가 요청: {extra_request or "없음"}\n\n'
        '===== 상담 분석 자료 =====\n' + analysis_text
    )
    # 이야기를 새로 지어야 하므로 분석보다 temperature를 높인다
    return _complete(prompts.WORKSHEET_PROMPT, user_content, temperature=0.7)


def make_search_query(history, analysis_text):
    """RAG 검색어 만들기 (교재 9장 query augmentation). 마지막 질문을 문서 검색용 문장으로 바꾼다"""
    recent = '\n'.join(f"{m['role']}: {m['content']}" for m in history[-5:])
    user_content = (
        '===== 분석 요약 =====\n' + analysis_text[:1500]
        + '\n\n===== 최근 대화 (마지막이 교사의 질문) =====\n' + recent
    )
    return _complete(prompts.SEARCH_QUERY_PROMPT, user_content).strip()


def chat_stream(df_corrected, analysis_text, history, references='(참고 문서 없음)'):
    """후속 질문 채팅 (교재 7장 스트리밍 방식). 글자 조각을 하나씩 돌려준다

    references: rag.format_references()로 만든 참고 문서 글 (RAG를 켰을 때)
    """
    system_prompt = prompts.CHAT_PROMPT.format(
        records=json.dumps(to_analysis_records(df_corrected), ensure_ascii=False),
        analysis=analysis_text,
        references=references,
    )

    response = _create(
        messages=[{'role': 'system', 'content': system_prompt}] + history,
        temperature=0.3,
        stream=True,
    )

    for chunk in response:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
