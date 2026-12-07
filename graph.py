# 교차 판정 그래프 (LangGraph)
#
# 흐름:
#   규칙 점검 → 용어 검색 ─┬→ GPT 판정 ───┐
#                         └→ Claude 판정 ─┴→ 대조 ─ 갈린 발화 없음 ─────────→ 확정
#                                               └ 갈린 발화 있음 → 교사 확인 → 확정
#   확정 → 사건 재구성 → 근거 확인 → 보고 → END
#
# 터미널에서 해 보기:
#   .venv\Scripts\python graph.py                      (샘플 발화표)
#   .venv\Scripts\python graph.py 내_turns.csv --ask   (갈린 발화를 직접 고르기)
#   옵션: --no-rag (용어 검색 끄기)  --no-analysis (사건 재구성 건너뛰기)  --draw (구조 그림 저장)
#
# 여기로 들어오는 발화표는 가명 처리된 것이어야 한다. (아래 main에서 가명 처리를 먼저 한다)

import json
import operator
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, TypedDict

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import anonymize
import judge
import llm
import rag

BASE = Path(__file__).parent
OUTPUT_DIR = BASE / 'output'
SAMPLE_CSV = BASE / 'sample_data' / 'sample_turns.csv'

UNKNOWN_SPEAKER = '화자 미확인'
TERM_WINDOW = 5      # 용어 검색: 발화를 몇 개씩 묶어 검색어로 쓸지
TERM_MAX = 6         # 판정자에게 주는 참고 조각의 최대 개수


# ── 상태: 노드들이 돌려 보는 서류철 ─────────────────────

class State(TypedDict, total=False):
    source_name: str        # 발화표 이름 (기록 파일 이름에 쓴다)
    turns: list             # 가명 처리된 발화표 [{'turn_id', 'start', 'end', 'speaker', 'text'}]
    use_rag: bool           # 용어 검색을 할지
    do_analysis: bool       # 사건 재구성까지 할지

    rule_flags: list        # 규칙으로 찾은 의심 발화
    terms: list             # 지침 문서에서 찾은 참고 조각
    verdict_gpt: list       # GPT의 판정
    verdict_claude: list    # Claude의 판정
    agreed: list            # 두 판정이 같은 발화
    disputed: list          # 두 판정이 갈린 발화 (교사에게 묻는다)
    teacher_choice: dict    # 갈린 발화에 대한 교사의 결정 {발화 번호: 'gpt' | 'claude' | 'keep' | {'parts': [{'speaker', 'text'}]}}
    final_turns: list       # 확정된 발화표
    analysis: str           # 사건 재구성 분석
    bad_refs: list          # 분석에 적힌 근거 발화 번호 중 발화표에 없는 것
    summary: dict           # 실행 요약 (기록 파일에 들어가는 내용)

    # 두 판정자가 동시에 기록을 남기므로, 덮어쓰지 않고 이어 붙인다
    task_history: Annotated[list, operator.add]


def logged(name):
    """노드가 한 일을 task_history에 남긴다 (누가, 언제, 몇 초, 무엇을)"""
    def wrap(func):
        def node(state):
            started = datetime.now()
            clock = time.perf_counter()
            out = func(state) or {}
            out['task_history'] = [{
                'node': name,
                'at': started.strftime('%H:%M:%S'),
                'seconds': round(time.perf_counter() - clock, 1),
                'note': out.pop('_note', ''),
            }]
            return out
        return node
    return wrap


# ── 노드 ───────────────────────────────────────────

@logged('규칙 점검')
def rule_check(state):
    """모델에게 묻지 않고 규칙으로 찾을 수 있는 의심 발화 (SFR-005)"""
    turns = state['turns']
    flags = []

    for i, t in enumerate(turns):
        if llm.shorten_repetition(t['text']) is not None:
            flags.append({'turn_id': t['turn_id'], 'kind': '반복 오류',
                          'reason': '같은 소리·표현이 비정상적으로 반복됨'})
        elif t['speaker'] == UNKNOWN_SPEAKER:
            flags.append({'turn_id': t['turn_id'], 'kind': '화자 미확인',
                          'reason': '화자 분리에서 화자를 정하지 못함'})
        elif (
            0 < i < len(turns) - 1
            and turns[i - 1]['speaker'] == turns[i + 1]['speaker'] != t['speaker']
            and t['end'] - t['start'] < 1.0
        ):
            flags.append({'turn_id': t['turn_id'], 'kind': '짧게 끼어든 발화',
                          'reason': '같은 화자의 말 사이에 1초 미만으로 끼어 있음'})

    return {'rule_flags': flags, '_note': f'의심 발화 {len(flags)}개'}


@logged('용어 검색')
def term_search(state):
    """발화에 나온 말로 지침 문서를 찾아 판정의 근거로 준다 (SFR-006, RAG)"""
    if not state.get('use_rag', True):
        return {'terms': [], '_note': '끔'}
    if not rag.is_ready():
        return {'terms': [], '_note': '문서 저장소 없음 (rag_build.py index 필요)'}

    turns = state['turns']
    found, seen = [], set()
    for i in range(0, len(turns), TERM_WINDOW):
        query = ' '.join(t['text'] for t in turns[i:i + TERM_WINDOW])[:500]
        for r in rag.search(query, k=2):
            key = (r['source'], r['loc'], r['text'][:50])
            if key not in seen:
                seen.add(key)
                found.append(f"[{r['source']} {r['loc']}] {r['text'][:400]}")

    return {'terms': found[:TERM_MAX], '_note': f'참고 조각 {len(found[:TERM_MAX])}개'}


def _judge_input(state):
    """판정자에게 보낼 발화표. 반복 오류 발화는 줄여서 보낸다 (따라 쓰다 답이 잘리지 않게)"""
    turns = [
        {'turn_id': t['turn_id'], 'speaker': t['speaker'],
         'text': llm.shorten_repetition(t['text']) or t['text']}
        for t in state['turns']
    ]
    speakers = list(dict.fromkeys(t['speaker'] for t in turns if t['speaker'] != UNKNOWN_SPEAKER))
    return turns, speakers


def _judge_node(name, key):
    @logged(f'{name.upper() if name == "gpt" else "Claude"} 판정')
    def node(state):
        turns, speakers = _judge_input(state)
        findings, how = judge.judge(name, turns, speakers, state.get('rule_flags'), state.get('terms'))
        return {key: findings, '_note': f'{judge.model_name(name)}, 지적 {len(findings)}개, {how}'}
    return node


judge_gpt = _judge_node('gpt', 'verdict_gpt')
judge_claude = _judge_node('claude', 'verdict_claude')


def _same(a, b):
    """두 판정이 같은 답인지. 문제 종류가 같고 교정안도 같아야 한다"""
    if a['problem'] != b['problem'] or a['problem'] == '판단 불가':
        return False
    if a['problem'] == '화자 오류':
        return a['fix'] == b['fix']
    return judge.same_text(a['fix'], b['fix'])


@logged('대조')
def compare(state):
    """두 판정을 발화 번호별로 비교한다 (SFR-008). 모델을 부르지 않는다"""
    gpt = {f['turn_id']: f for f in state['verdict_gpt']}
    claude = {f['turn_id']: f for f in state['verdict_claude']}
    text = {t['turn_id']: t for t in state['turns']}

    agreed, disputed = [], []
    for turn_id in sorted(set(gpt) | set(claude)):
        g, c = gpt.get(turn_id), claude.get(turn_id)

        if g and c and _same(g, c):
            agreed.append({'turn_id': turn_id, 'problem': g['problem'], 'fix': g['fix'],
                           'reason_gpt': g['reason'], 'reason_claude': c['reason']})
            continue

        if g and c and g['problem'] == c['problem'] == '판단 불가':
            kind = '둘 다 판단 불가'
        elif g and c:
            kind = '답이 다름'
        else:
            kind = '한쪽만 지적'
        disputed.append({
            'turn_id': turn_id, 'kind': kind,
            'speaker': text[turn_id]['speaker'], 'text': text[turn_id]['text'],
            'gpt': g, 'claude': c,   # 지적하지 않은 쪽은 None (= 문제 없음으로 봄)
        })

    clean = len(state['turns']) - len(agreed) - len(disputed)
    note = f'둘 다 문제 없음 {clean}, 같은 교정 {len(agreed)}, 답이 다름 {len(disputed)}'
    return {'agreed': agreed, 'disputed': disputed, '_note': note}


def route_after_compare(state):
    """조건부 엣지: 갈린 발화가 있을 때만 교사에게 간다"""
    return 'teacher_review' if state['disputed'] else 'finalize'


@logged('교사 확인')
def teacher_review(state):
    """그래프를 멈추고 교사의 결정을 기다린다. AI에게 다시 묻지 않는다"""
    answer = interrupt({'disputed': state['disputed']})
    choice = {int(k): v for k, v in answer['choice'].items()}
    decided = sum(1 for v in choice.values() if v != 'keep')
    return {'teacher_choice': choice, '_note': f'갈린 {len(state["disputed"])}개 중 {decided}개 결정'}


def _apply(row, finding, who):
    """판정 하나를 발화에 반영한다"""
    if finding is None:   # 그쪽은 문제 없다고 본 것
        return
    if finding['problem'] == '화자 오류':
        row['review_reason'] = f"화자 수정 ({row['speaker_name']} → {finding['fix']}, {who})"
        row['speaker_name'] = finding['fix']
    elif finding['problem'] == '받아쓰기 오류':
        row['corrected_text'] = finding['fix']
        row['review_reason'] = f'받아쓰기 교정 ({who})'
    else:
        row['needs_review'] = True
        row['review_reason'] = f"판단 불가 ({who}): {finding['reason']}"


@logged('확정')
def finalize(state):
    """합의와 교사 결정을 반영해 발화표를 확정한다"""
    rows = {
        t['turn_id']: {
            'turn_id': t['turn_id'], 'start': t['start'], 'end': t['end'],
            'speaker_name': t['speaker'], 'text': t['text'], 'corrected_text': t['text'],
            'needs_review': False, 'review_reason': '', 'note': '',
        }
        for t in state['turns']
    }

    for flag in state.get('rule_flags', []):
        rows[flag['turn_id']].update(needs_review=True, review_reason=f"{flag['kind']}: {flag['reason']}")

    for a in state['agreed']:
        _apply(rows[a['turn_id']], a, '두 판정의 답이 같음')

    choice = state.get('teacher_choice') or {}
    undecided = 0
    for d in state['disputed']:
        row, picked = rows[d['turn_id']], choice.get(d['turn_id'])
        if isinstance(picked, dict):
            # 교사가 직접 고친 것: {'parts': [{'speaker': 화자, 'text': 글}, ...]}
            parts = picked.get('parts') or [picked]
            if len({p.get('speaker') for p in parts}) == 1:
                # 줄을 나눴어도 모두 한 사람 말이면 한 발화로 다시 잇는다
                parts = [{'speaker': parts[0].get('speaker'), 'text': ' '.join(p['text'] for p in parts)}]
            if len(parts) == 1:
                row.update(speaker_name=parts[0].get('speaker') or row['speaker_name'],
                           corrected_text=parts[0].get('text') or row['text'],
                           review_reason='교사가 직접 고침')
            else:
                # 여러 사람 말이 뭉친 발화: 번호는 그대로 두고(근거 번호가 어긋나지 않게)
                # 글 안에 누구 말인지 적는다. 예: [학생1] 그건 아니에요. / [교사] 잠깐만.
                who = list(dict.fromkeys(p['speaker'] for p in parts))
                row.update(speaker_name=' + '.join(who),
                           corrected_text=' / '.join(f"[{p['speaker']}] {p['text']}" for p in parts),
                           review_reason=f'교사가 {len(parts)}개로 나눠 화자를 적음')
        elif picked in ('gpt', 'claude'):
            _apply(row, d[picked], f'교사가 {"GPT" if picked == "gpt" else "Claude"} 답을 고름')
        else:
            # 교사가 정하지 않았으면 원문을 그대로 두고 '확인 필요'로 남긴다
            undecided += 1
            row.update(needs_review=True, review_reason=f"판정이 갈림 ({d['kind']}), 교사 확인 필요")

    final = [rows[t['turn_id']] for t in state['turns']]
    return {'final_turns': final, '_note': f'확인 필요로 남은 발화 {sum(r["needs_review"] for r in final)}개'}


@logged('사건 재구성')
def reconstruct(state):
    """확정된 발화표로 사건을 재구성한다 (SFR-009). 지금 있는 분석 프롬프트를 그대로 쓴다"""
    if not state.get('do_analysis', True):
        return {'analysis': '', '_note': '건너뜀'}
    analysis = llm.analyze(pd.DataFrame(state['final_turns']))
    return {'analysis': analysis, '_note': f'{llm.MODEL_NAME}, {len(analysis):,}자'}


def find_refs(text):
    """글에 적힌 [발화 3], [발화 4, 6], [발화 27~31]에서 번호를 모두 꺼낸다"""
    numbers = []
    for inside in re.findall(r'\[발화\s*([^\]]+)\]', text):
        for a, b in re.findall(r'(\d+)\s*[~\-]\s*(\d+)', inside):
            numbers += range(int(a), int(b) + 1)
        numbers += [int(n) for n in re.findall(r'\d+', re.sub(r'\d+\s*[~\-]\s*\d+', '', inside))]
    return numbers


@logged('근거 확인')
def ref_check(state):
    """분석에 붙은 근거 발화 번호가 실제 발화표에 있는지 센다 (SFR-010). 모델을 부르지 않는다"""
    valid = {t['turn_id'] for t in state['turns']}
    refs = find_refs(state.get('analysis', ''))
    bad = sorted({n for n in refs if n not in valid})
    return {'bad_refs': bad, '_note': f'근거 표시 {len(refs)}곳, 없는 번호 {len(bad)}개'}


@logged('보고')
def report(state):
    """실행 요약을 만들고 파일로 남긴다 (SFR-011). 가명본만 적는다"""
    total = len(state['turns'])
    agreed, disputed = state['agreed'], state['disputed']
    choice = state.get('teacher_choice') or {}

    summary = {
        'source': state.get('source_name', ''),
        'when': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'models': {'gpt_judge': judge.GPT_MODEL, 'claude_judge': judge.CLAUDE_MODEL,
                   'analysis': llm.MODEL_NAME},
        'use_rag': state.get('use_rag', True),
        'counts': {
            'turns': total,
            'rule_flags': len(state.get('rule_flags', [])),
            'gpt_findings': len(state['verdict_gpt']),
            'claude_findings': len(state['verdict_claude']),
            'agreed_clean': total - len(agreed) - len(disputed),
            'agreed_fix': len(agreed),
            'disputed': len(disputed),
            'to_teacher_ratio': round(len(disputed) / total, 3) if total else 0,
            'teacher_decided': sum(1 for v in choice.values() if v != 'keep'),
            'bad_refs': len(state.get('bad_refs', [])),
        },
    }
    return {'summary': summary, '_note': '요약 작성'}


# ── 그래프 조립 ─────────────────────────────────────

def build_graph():
    builder = StateGraph(State)

    builder.add_node('rule_check', rule_check)
    builder.add_node('term_search', term_search)
    builder.add_node('judge_gpt', judge_gpt)
    builder.add_node('judge_claude', judge_claude)
    builder.add_node('compare', compare)
    builder.add_node('teacher_review', teacher_review)
    builder.add_node('finalize', finalize)
    builder.add_node('reconstruct', reconstruct)
    builder.add_node('ref_check', ref_check)
    builder.add_node('report', report)

    builder.add_edge(START, 'rule_check')
    builder.add_edge('rule_check', 'term_search')
    # 두 판정자는 같은 자료를 받아 따로 일한다
    builder.add_edge('term_search', 'judge_gpt')
    builder.add_edge('term_search', 'judge_claude')
    # 두 판정이 모두 끝나야 대조한다
    builder.add_edge(['judge_gpt', 'judge_claude'], 'compare')
    # 갈림길: 갈린 발화가 있을 때만 교사에게
    builder.add_conditional_edges('compare', route_after_compare, ['teacher_review', 'finalize'])
    builder.add_edge('teacher_review', 'finalize')
    builder.add_edge('finalize', 'reconstruct')
    builder.add_edge('reconstruct', 'ref_check')
    builder.add_edge('ref_check', 'report')
    builder.add_edge('report', END)

    # 교사 확인에서 멈췄다가 이어 가려면 중간 상태를 기억해야 한다
    return builder.compile(checkpointer=MemorySaver())


# ── 실행과 저장 ─────────────────────────────────────

def to_turns(df_anon):
    """가명 처리된 발화표(DataFrame)를 그래프에 넣는 모양으로 바꾼다"""
    return [
        {'turn_id': int(r['turn_id']), 'start': float(r['start']), 'end': float(r['end']),
         'speaker': str(r['speaker_name']), 'text': str(r['text'])}
        for r in df_anon.to_dict('records')
    ]


def save_outputs(state):
    """실행 기록, 확정 발화표, 분석을 output 폴더에 남긴다"""
    OUTPUT_DIR.mkdir(exist_ok=True)
    name = state.get('source_name', 'run')

    record = {
        **state['summary'],
        'task_history': state['task_history'],
        'rule_flags': state.get('rule_flags', []),
        'terms': state.get('terms', []),     # 판정자에게 준 지침 문서 조각 (RAG)
        'verdict_gpt': state['verdict_gpt'],
        'verdict_claude': state['verdict_claude'],
        'agreed': state['agreed'],
        'disputed': state['disputed'],
        'teacher_choice': {str(k): v for k, v in (state.get('teacher_choice') or {}).items()},
        'bad_refs': state.get('bad_refs', []),
    }
    (OUTPUT_DIR / f'{name}_실행기록.json').write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(state['final_turns']).to_csv(
        OUTPUT_DIR / f'{name}_발화표_확정.csv', index=False, encoding='utf-8-sig')
    if state.get('analysis'):
        (OUTPUT_DIR / f'{name}_분석.md').write_text(state['analysis'], encoding='utf-8')
    return OUTPUT_DIR / f'{name}_실행기록.json'


def auto_anonymize(df, only=None):
    """터미널 실행용: 이름 후보를 찾아 모두 가명으로 바꾼다.

    앱에서는 교사가 후보를 확인한 뒤에 바꾼다 (3단계). 여기서는 샘플처럼
    가상 이름만 든 자료를 빨리 돌려 보려고 확인 없이 적용한다.
    only를 주면 그 이름이 든 후보만 바꾼다 (규칙이 '신고', '사안' 같은 낱말을
    이름으로 잘못 고를 때가 있어서, 교사가 후보를 걸러 내는 것을 대신한다).
    """
    cands = anonymize.find_name_candidates(df['text'])
    if only:
        cands = cands[cands['names'].apply(lambda names: bool(set(names) & set(only)))]
    else:
        cands = cands[cands['sure']]     # 확인해 줄 사람이 없으니 확실한 후보만 바꾼다
    picked = pd.DataFrame([
        {'use': True, 'real': names[0], 'variants': ', '.join(names[1:])}
        for names in cands['names']
    ], columns=['use', 'real', 'variants'])
    name_map = anonymize.add_candidates(pd.DataFrame(columns=['real', 'variants', 'alias']), picked)
    df_anon, counts = anonymize.anonymize_turns(df, name_map)
    return df_anon, name_map, counts


def show_finding(f):
    if f is None:
        return '문제 없음'
    return f"{f['problem']}" + (f" → {f['fix']}" if f['fix'] else '') + f"  ({f['reason']})"


def ask_teacher(disputed):
    """터미널에서 갈린 발화를 하나씩 보여 주고 고르게 한다"""
    choice = {}
    for d in disputed:
        print(f"\n[발화 {d['turn_id']}] {d['speaker']}: {d['text']}")
        print('  1) GPT   :', show_finding(d['gpt']))
        print('  2) Claude:', show_finding(d['claude']))
        answer = input('  고르기 (1 / 2 / 엔터 = 나중에 확인): ').strip()
        choice[d['turn_id']] = {'1': 'gpt', '2': 'claude'}.get(answer, 'keep')
    return choice


def main(argv):
    sys.stdout.reconfigure(encoding='utf-8')
    flags = {a for a in argv if a.startswith('--')}
    files = [a for a in argv if not a.startswith('--')]
    graph = build_graph()

    if '--draw' in flags:
        out = BASE / 'docs' / '그래프_구조.mmd'
        out.parent.mkdir(exist_ok=True)
        out.write_text(graph.get_graph().draw_mermaid(), encoding='utf-8')
        print('구조 그림 저장:', out)
        return

    path = Path(files[0]) if files else SAMPLE_CSV
    df = pd.read_csv(path, encoding='utf-8-sig')
    df['text'] = df['text'].fillna('').astype(str)

    df_anon, name_map, counts = auto_anonymize(df)
    print(f'발화표: {path.name} ({len(df)}발화)')
    print('가명 처리:', ', '.join(f'{k}×{v}' for k, v in counts.items()) or '바꾼 이름 없음')

    config = {'configurable': {'thread_id': f'run-{datetime.now():%H%M%S}'}}
    state = graph.invoke({
        'source_name': path.stem.removesuffix('_turns'),
        'turns': to_turns(df_anon),
        'use_rag': '--no-rag' not in flags,
        'do_analysis': '--no-analysis' not in flags,
    }, config)

    # 갈린 발화가 있으면 그래프가 '교사 확인'에서 멈춘 상태로 돌아온다
    if '__interrupt__' in state:
        disputed = state['disputed']
        print(f'\n두 판정이 갈린 발화 {len(disputed)}개 → 교사 확인')
        if '--ask' in flags:
            choice = ask_teacher(disputed)
        else:
            for d in disputed:
                print(f"\n[발화 {d['turn_id']}] {d['speaker']}: {d['text']}  <{d['kind']}>")
                print('  GPT   :', show_finding(d['gpt']))
                print('  Claude:', show_finding(d['claude']))
            # 고르지 않으면 모두 '확인 필요'로 남는다
            choice = {d['turn_id']: 'keep' for d in disputed}
        # 'choice'라는 이름표를 붙여 보낸다 (번호만 든 딕셔너리는 LangGraph가 다른 뜻으로 읽는다)
        state = graph.invoke(Command(resume={'choice': choice}), config)

    print('\n── 두 판정의 답이 같아 자동으로 고친 것 ──')
    for a in state['agreed']:
        print(f"[발화 {a['turn_id']}] {a['problem']} → {a['fix']}")
    if not state['agreed']:
        print('(없음)')

    print('\n── 노드별 기록 ──')
    for h in state['task_history']:
        print(f"{h['at']}  {h['node']:<10} {h['seconds']:>5}초  {h['note']}")

    c = state['summary']['counts']
    print(f"\n요약: {c['turns']}발화 중 둘 다 문제 없음 {c['agreed_clean']}, 같은 교정 {c['agreed_fix']}, "
          f"답이 다름 {c['disputed']} (교사에게 넘어간 비율 {c['to_teacher_ratio']:.0%})")
    if state.get('analysis'):
        print(f"근거 발화 번호 중 발화표에 없는 것: {state['bad_refs'] or '없음'}")
    print('기록 저장:', save_outputs(state))


if __name__ == '__main__':
    main(sys.argv[1:])
