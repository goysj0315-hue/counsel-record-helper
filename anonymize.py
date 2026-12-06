# 가명 처리 도구
# OpenAI로 보내기 전에 실명을 가명으로 바꾸고,
# 교사용 정리본은 이 PC 안에서만 다시 실명으로 되돌린다.

import re
import pandas as pd


def _clean(value):
    # 빈 칸(NaN, None)을 빈 문자열로 바꾼다
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ''
    return str(value).strip()


def build_pairs(df_map):
    """가명 표 → {표기: 가명} 딕셔너리

    df_map 열: real(실명), variants(다른 표기, 쉼표 구분), alias(가명)
    '유호'와 '율휘'처럼 잘못 인식된 표기도 같은 가명으로 묶는다.
    """
    pairs = {}
    for row in df_map.to_dict('records'):
        alias = _clean(row.get('alias'))
        if not alias:
            continue

        names = [_clean(row.get('real'))] + _clean(row.get('variants')).split(',')
        for name in names:
            name = name.strip()
            if name:
                pairs[name] = alias
    return pairs


def _pattern(words):
    # 긴 표기부터 찾아야 '김유호'가 '김' + '유호'로 쪼개지지 않는다
    words = sorted(words, key=len, reverse=True)
    return re.compile('|'.join(re.escape(w) for w in words))


def replace_names(text, pairs):
    """문장 속 실명을 가명으로 바꾸고, 바꾼 횟수를 함께 돌려준다

    한 번에 찾아 바꾸므로 바꾼 가명이 다시 바뀌는 일이 없다.
    '유호가', '유호는'처럼 조사가 붙어도 이름 부분만 바뀐다.
    """
    text = _clean(text)
    if not pairs or not text:
        return text, {}

    counts = {}

    def swap(match):
        name = match.group(0)
        counts[name] = counts.get(name, 0) + 1
        return pairs[name]

    return _pattern(pairs).sub(swap, text), counts


def anonymize_turns(df_turns, df_map):
    """발화표의 text·speaker_name·note 열을 가명으로 바꾼다"""
    pairs = build_pairs(df_map)
    df_anon = df_turns.copy()
    total_counts = {}

    for column in ['text', 'speaker_name', 'note']:
        if column not in df_anon.columns:
            continue

        new_values = []
        for value in df_anon[column]:
            new_value, counts = replace_names(value, pairs)
            new_values.append(new_value)
            for name, n in counts.items():
                total_counts[name] = total_counts.get(name, 0) + n
        df_anon[column] = new_values

    return df_anon, total_counts


def restore_names(text, df_map):
    """가명 → 대표 실명으로 되돌린다 (교사용 정리본을 이 PC에서 볼 때만 사용)"""
    reverse = {}
    for row in df_map.to_dict('records'):
        alias, real = _clean(row.get('alias')), _clean(row.get('real'))
        if alias and real:
            reverse[alias] = real

    if not reverse:
        return text
    return _pattern(reverse).sub(lambda m: reverse[m.group(0)], text)


# ── 이름 후보 자동 찾기 ──────────────────────────────
# 외부로 보내지 않고 이 PC에서 규칙으로 찾는다. 교사가 확인하고 고르는 후보일 뿐이다.

# 이름처럼 쓰이지만 이름이 아닌 흔한 말
NOT_NAMES = set(
    '사람 선생 학생 친구 동생 아들 우리 너희 저희 걔네 얘네 그것 이것 저것 무엇 마음 생각 기분 '
    '다음 처음 지금 오늘 내일 어제 수업 시간 게임 축구 농구 피구 운동 교실 학교 엄마 아빠 형님 '
    '언니 오빠 누나 정말 진짜 사실 모습 행동 말씀 이름 반장 짝꿍 모둠 상황 문제 이유 방법 순간 '
    '사이 자리 패스 공격 수비 실수 장난 사과 화해 약속 규칙 차례 순서 경기 다들 혼자 같이 많이 '
    '있어 없어 좋아 싫어 그래 해야 가야 와야 봐야 줘야 그럼 근데 그냥 이제 아까 나중 때문 정도 '
    '아니 그거 애들 일일 빈틈 누구 거기 여기 저기 자기 서로 모두 제일 그게 이게 하루 매일 '
    '이거 저거 요거 기회 느낌 마지막 하나 두리 나머지 해주 도와 말해 보여 가주 '
    '신고 사안 심의 요건 해결 조치 절차 제도 조정 처벌 반성 상담 부모 결과 내용 얘기 조사 접수 '
    '보호 지도 교육 회의 연락 확인 동의 기록 녹음 대화 관계 회복 피해 가해 폭력 갈등 오해'.split()
)

# 이름 끝에 오지 않는 글자 (움직이, 똑같이, 줬잖아 같은 동사·부사를 거른다)
NOT_NAME_ENDINGS = set('잖같직있없했됐봤줬왔갔겠않많싫좋')

# 받침 있는 이름 + 이 + 뒷말: '태범이가', '태범이랑', '태범이쪽으로', '태범이'
NAME_E_PARTICLES = (
    '', '가', '는', '랑', '한테', '도', '를', '네', '하고', '에게', '처럼', '만', '도요', '는요', '가요',
    '쪽으로', '쪽', '랑도', '한테도', '한테서', '보고',
)

# 받침 없는 이름 + 조사: '지후가', '지후랑' (일반 낱말과 헷갈리기 쉬워 2번 이상 나올 때만 후보)
VOWEL_NAME_PARTICLES = ('가', '는', '랑', '한테', '도', '를', '하고', '에게', '랑도', '한테도', '쪽으로')
# 사람 뒤에 주로 붙는 조사. 이것이 붙으면 이름으로 확실하다고 본다 ('신고를', '심의가'와 구분)
PERSON_PARTICLES = ('랑', '한테', '하고', '에게', '랑도', '한테도', '한테서')
# 확실하지 않은 말을 이미 찾은 이름의 다른 표기로 묶을 때는 더 비슷해야 한다 ('심의'가 '시우'에 묶이지 않게)
UNSURE_THRESHOLD = 0.7

HANGUL = re.compile(r'^[가-힣]+$')


def _has_final(syllable):
    """한글 글자에 받침이 있는지 (태범 → 범: 있음, 유호 → 호: 없음)"""
    return (ord(syllable) - 0xAC00) % 28 != 0


def _jamo(word):
    """한글을 자음·모음으로 풀어쓴다. 태봉 → ㅌㅐㅂㅗㅇ (비슷한 표기를 비교할 때 사용)"""
    out = []
    for ch in word:
        code = ord(ch) - 0xAC00
        if 0 <= code < 11172:
            out += [code // 588, 100 + (code % 588) // 28]
            if code % 28:
                out.append(200 + code % 28)
        else:
            out.append(ch)
    return out


def _similarity(a, b):
    """자음·모음 단위로 얼마나 비슷한지 (0~1). 태범·태봉 = 0.6"""
    x, y = _jamo(a), _jamo(b)
    prev = list(range(len(y) + 1))
    for i, cx in enumerate(x, start=1):
        cur = [i]
        for j, cy in enumerate(y, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cx != cy)))
        prev = cur
    return 1 - prev[-1] / max(len(x), len(y))


def _strip_particle(token, particles):
    """어절 끝의 조사를 떼어 낸 앞부분들 (긴 조사부터)"""
    for particle in sorted(particles, key=len, reverse=True):
        if not particle:
            yield token
        elif token.endswith(particle):
            yield token[:-len(particle)]


def _name_from_token(token):
    """한 어절에서 이름 부분을 찾는다. (이름, 확실한지) 또는 (None, False)

    확실한 모양: 부르는 말(세준아, 유호야), 받침 있는 이름 + 이 + 조사(태범이가),
                 받침 없는 이름 + 사람에게 붙는 조사(지후랑, 지후한테)
    덜 확실한 모양: 받침 있는 말 + 이(사안이, 태봉이), 받침 없는 말 + 가/는/를/도(신고를, 지후가)
                    — 일반 낱말과 헷갈리기 쉽다
    """
    token = token.strip('.,?!~"\'…·()[]')
    if not HANGUL.match(token) or len(token) < 3:
        return None, False

    # 1) 부르는 말: 세준아 (받침 있음 + 아), 유호야 (받침 없음 + 야)
    base, last = token[:-1], token[-1]
    if len(base) == 2 and (
        (last == '아' and _has_final(base[-1])) or (last == '야' and not _has_final(base[-1]))
    ):
        return base, True

    # 2) 받침 있는 이름 + 이 + 뒷말: 태범이가, 태봉이, 태범이쪽으로
    for stem in _strip_particle(token, NAME_E_PARTICLES):
        if len(stem) == 3 and stem.endswith('이') and _has_final(stem[1]):
            return stem[:2], stem != token      # '사안이'처럼 조사가 더 없으면 덜 확실

    # 3) 받침 없는 이름 + 조사: 지후가, 지후랑
    for stem in _strip_particle(token, VOWEL_NAME_PARTICLES):
        if len(stem) == 2 and not _has_final(stem[1]):
            return stem, token[len(stem):] in PERSON_PARTICLES
    return None, False


def find_name_candidates(texts, threshold=0.6):
    """발화들에서 이름 후보를 찾고, 비슷한 표기끼리 한 사람 후보로 묶는다

    돌려주는 표의 열: names(묶인 표기, 많이 나온 순), count(등장 횟수), example(예문),
                     sure(이름으로 확실한 모양이 한 번이라도 나왔는지)
    """
    counts, examples, sure = {}, {}, set()
    for text in texts:
        text = _clean(text)
        for token in text.split():
            name, is_sure = _name_from_token(token)
            if not name or name in NOT_NAMES or name[-1] in NOT_NAME_ENDINGS:
                continue
            counts[name] = counts.get(name, 0) + 1
            if is_sure:
                sure.add(name)
            if name not in examples:
                # 이름이 들어간 부분 앞뒤만 잘라 예문으로 보여준다
                at = text.find(token)
                examples[name] = ('…' if at > 20 else '') + text[max(0, at - 20):at + len(token) + 25] + '…'

    # 덜 확실한 모양으로만 나온 말은 2번 이상 나왔거나,
    # 이미 찾은 이름과 비슷할 때만 후보로 둔다 (지후를 '지호'로 한 번 잘못 받아쓴 경우)
    kept = {n for n, c in counts.items() if n in sure or c >= 2}
    kept |= {
        n for n in counts
        if n not in kept and any(_similarity(n, k) >= UNSURE_THRESHOLD for k in kept)
    }
    counts = {n: counts[n] for n in kept}

    # 많이 나온 이름부터, 이미 만든 묶음의 어느 표기와든 비슷하면 그 묶음에 넣는다
    groups = []
    for name in sorted(counts, key=counts.get, reverse=True):
        need = threshold if name in sure else UNSURE_THRESHOLD
        for group in groups:
            if any(_similarity(name, other) >= need for other in group):
                group.append(name)
                break
        else:
            groups.append([name])

    rows = [
        {
            'names': group,
            'count': sum(counts[n] for n in group),
            'example': examples[group[0]],
            'sure': any(n in sure for n in group),
        }
        for group in groups
    ]
    return pd.DataFrame(rows, columns=['names', 'count', 'example', 'sure'])


def add_candidates(df_map, df_cands):
    """교사가 고른 이름 후보를 가명 표에 추가한다. 가명은 학생A, 학생B… 중 안 쓴 것으로 붙인다"""
    rows = [
        r for r in df_map.to_dict('records')
        if _clean(r.get('real')) or _clean(r.get('variants'))   # 비어 있는 줄은 뺀다
    ]
    used = {_clean(r.get('alias')) for r in rows}
    free = (f'학생{chr(c)}' for c in range(ord('A'), ord('Z') + 1) if f'학생{chr(c)}' not in used)

    for c in df_cands.to_dict('records'):
        if c.get('use') and _clean(c.get('real')):
            rows.append({'real': _clean(c['real']), 'variants': _clean(c.get('variants')), 'alias': next(free)})

    return pd.DataFrame(rows, columns=['real', 'variants', 'alias'])


def find_real_names(text, df_map):
    """글 속에 실명(또는 다른 표기)이 남아 있는지 찾는다 (학습지 점검용)"""
    names = build_pairs(df_map).keys()
    return sorted({name for name in names if name in text})
