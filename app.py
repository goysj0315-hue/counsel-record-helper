# 화면 (교차 판정 버전)
# 실행: .venv\Scripts\streamlit run app.py
#
# 한 화면에 한 단계씩 보여 준다: ① 녹음 올리기 → ② 화자·이름 → ③ 검토 → ④ 기록
# 왼쪽에는 단계와 지난 기록이 있다.
# graph.py의 흐름을 화면으로 보여 준다.

import html
import json
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from langgraph.types import Command

import anonymize
import graph as flow
import judge
import llm
import rag

st.set_page_config(page_title='상담 기록 도우미', page_icon='🎙️', layout='wide')
state = st.session_state
state.setdefault('step', 1)
state.setdefault('view', 'new')      # 'new' = 새 기록 만들기, 'record' = 지난 기록 보기

STEPS = {1: '녹음 올리기', 2: '화자·이름', 3: '검토', 4: '기록'}
NODE_LABEL = {
    'rule_check': '규칙 점검', 'term_search': '용어 검색', 'judge_gpt': 'GPT 판정',
    'judge_claude': 'Claude 판정', 'compare': '두 판정 대조', 'teacher_review': '선생님 확인',
    'finalize': '확정', 'reconstruct': '사건 정리', 'ref_check': '근거 확인', 'report': '기록 저장',
}

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1080px;}
h1 {font-size: 1.7rem !important; margin-bottom: 0.2rem;}
h3 {font-size: 1.1rem !important; padding-bottom: 0.2rem !important;}
.lead {color: #5d6b70; margin-bottom: 1.4rem;}
.brand {font-size: 1.15rem; font-weight: 700; margin-bottom: 0.1rem;}
.brand-sub {color: #6b777b; font-size: 0.8rem; margin-bottom: 1rem;}
.turn {display: flex; gap: 0.8rem; padding: 0.55rem 0.2rem; border-bottom: 1px solid #ecebe4;}
.turn .time {color: #98a2a5; font-size: 0.78rem; width: 2.2rem; padding-top: 0.2rem; flex-shrink: 0;}
.turn .who {font-weight: 600; font-size: 0.85rem; width: 3.6rem; padding-top: 0.1rem; flex-shrink: 0;}
.turn .who.teacher {color: #2F6F6A;}
.turn .body {flex: 1; line-height: 1.55;}
.turn .old {color: #a0a8aa; text-decoration: line-through; font-size: 0.86rem;}
.badge {display: inline-block; font-size: 0.72rem; padding: 0.05rem 0.45rem; border-radius: 0.6rem; margin-left: 0.4rem;}
.badge.fix {background: #e3f0ee; color: #2F6F6A;}
.badge.check {background: #fbeedb; color: #9a6410;}
.note {background: #F1F0EA; border-radius: 0.6rem; padding: 0.9rem 1.1rem; font-size: 0.9rem; line-height: 1.7;}
.flow {display: flex; align-items: stretch; gap: 0.5rem; margin: 0.6rem 0 1rem; flex-wrap: wrap;}
.flow .box {background: #fff; border: 1px solid #e2e0d6; border-radius: 0.6rem; padding: 0.6rem 0.8rem; flex: 1; min-width: 6.5rem;}
.flow .box .t {font-size: 0.75rem; color: #6b777b;}
.flow .box .n {font-size: 1.5rem; font-weight: 700; line-height: 1.3;}
.flow .box .s {font-size: 0.75rem; color: #6b777b; line-height: 1.4;}
.flow .pair {display: flex; flex-direction: column; gap: 0.5rem; flex: 1; min-width: 7rem;}
.flow .arrow {align-self: center; color: #98a2a5;}
.flow .ok {border-color: #2F6F6A; background: #e9f3f1;}
.flow .ask {border-color: #d9a441; background: #fdf4e3;}
.cmp {width: 100%; border-collapse: collapse; font-size: 0.86rem;}
.cmp th {text-align: left; font-weight: 600; color: #6b777b; font-size: 0.78rem; padding: 0.4rem 0.5rem; border-bottom: 2px solid #e2e0d6;}
.cmp td {padding: 0.5rem; border-bottom: 1px solid #ecebe4; vertical-align: top; line-height: 1.5;}
.cmp .none {color: #b3babc;}
.cmp mark {background: #fde9a8; padding: 0 0.15rem; border-radius: 0.2rem;}
.cmp .why {color: #8a9497; font-size: 0.78rem;}
.chip {display: inline-block; font-size: 0.74rem; padding: 0.1rem 0.5rem; border-radius: 0.7rem; white-space: nowrap;}
.chip.same {background: #eeeeea; color: #6b777b;}
.chip.fix {background: #e3f0ee; color: #2F6F6A;}
.chip.split {background: #fbeedb; color: #9a6410;}
.quote {background: #fff; border-left: 3px solid #2F6F6A; padding: 0.5rem 0.9rem; margin: 0.3rem 0 0.8rem;}
.neighbor {color: #777; font-size: 0.88rem; padding: 0.15rem 0.9rem; border-left: 3px solid #ddd; margin: 0.2rem 0;}
</style>
""", unsafe_allow_html=True)


# ── 도우미 ────────────────────────────────────────────

def clock(seconds):
    return f'{int(seconds) // 60}:{int(seconds) % 60:02d}'


def can_open(step):
    """앞 단계를 마쳐야 다음 단계를 열 수 있다"""
    need = {1: None, 2: 'turns', 3: 'anon', 4: 'result'}[step]
    return need is None or need in state


def go(step):
    state.step = step
    state.view = 'new'


def start_new():
    for key in ('turns', 'anon', 'name_map', 'pending', 'result', 'graph', 'config', 'source_name', 'audio'):
        state.pop(key, None)
    go(1)


def drop_after(key):
    """앞 단계를 다시 하면 뒤 단계 결과는 버린다"""
    order = ['turns', 'anon', 'pending', 'result']
    for later in order[order.index(key) + 1:]:
        state.pop(later, None)


def saved_records():
    """output 폴더에 남은 지난 기록 (새것부터)"""
    files = sorted(flow.OUTPUT_DIR.glob('*_실행기록.json'), key=lambda p: p.stat().st_mtime, reverse=True)
    return [(p.name.removesuffix('_실행기록.json'), p) for p in files]


def render_turns(rows, real_names=None):
    """발화표를 대화 기록처럼 보여 준다. rows: 확정 발화표 또는 받아쓴 발화표"""
    def show(text):
        text = anonymize.restore_names(text, real_names) if real_names is not None and len(real_names) else text
        return html.escape(str(text))

    lines = []
    for r in rows:
        speaker = str(r['speaker_name'])
        final = r.get('corrected_text', r['text'])
        changed = final != r['text']
        reason = str(r.get('review_reason') or '')
        badges = ''
        if changed or reason.startswith('화자 수정'):
            badges += '<span class="badge fix">고침</span>'
        if r.get('needs_review'):
            badges += '<span class="badge check">확인 필요</span>'
        old = f'<div class="old">{show(r["text"])}</div>' if changed else ''
        who_class = 'who teacher' if '교사' in speaker else 'who'
        lines.append(
            f'<div class="turn"><div class="time">{clock(r["start"])}</div>'
            f'<div class="{who_class}">{html.escape(speaker)}</div>'
            f'<div class="body">{show(final)}{badges}{old}</div></div>'
        )
    st.markdown(''.join(lines), unsafe_allow_html=True)


def run_graph(graph_input, status):
    """그래프를 돌리며 노드가 끝날 때마다 한 줄씩 보여 준다. 돌려주는 것: (상태, 멈췄는지)"""
    for update in state.graph.stream(graph_input, state.config, stream_mode='updates'):
        for node, out in update.items():
            if node == '__interrupt__' or not isinstance(out, dict):
                continue
            note = out['task_history'][-1]['note'] if out.get('task_history') else ''
            status.write(f'✓ {NODE_LABEL.get(node, node)} · {note}')
    snapshot = state.graph.get_state(state.config)
    return snapshot.values, bool(snapshot.next)   # next가 남아 있으면 '선생님 확인'에서 멈춘 것


# ── 왼쪽: 단계와 지난 기록 ───────────────────────────────

with st.sidebar:
    st.markdown('<div class="brand">🎙️ 상담 기록 도우미</div>'
                '<div class="brand-sub">말은 금방 잊히니까, 누가 무슨 말을 했는지 남깁니다</div>',
                unsafe_allow_html=True)
    st.button('＋ 새 기록', on_click=start_new, width='stretch', type='primary')

    st.caption('진행')
    for number, label in STEPS.items():
        done = can_open(number + 1) if number < 4 else 'result' in state
        current = state.view == 'new' and state.step == number
        mark = '●' if current else ('✓' if done else '○')
        st.button(f'{mark}  {number}. {label}', key=f'nav_{number}', on_click=go, args=(number,),
                  disabled=not can_open(number), width='stretch',
                  type='secondary' if not current else 'tertiary')

    records = saved_records()
    if records:
        st.caption('지난 기록')
        for name, path in records[:8]:
            when = datetime.fromtimestamp(path.stat().st_mtime).strftime('%m.%d %H:%M')
            if st.button(f'{name}  ·  {when}', key=f'rec_{name}', width='stretch', type='tertiary'):
                state.view, state.record_name = 'record', name
                st.rerun()

    st.divider()
    st.caption(f'받아쓰기는 이 PC에서 합니다. 가명 처리한 글만 {judge.GPT_MODEL}와 '
               f'{judge.CLAUDE_MODEL}에 보냅니다.')


# ── 검토 과정: 두 AI가 각각 무엇을 했고 두 답을 어떻게 비교했는지 ───

def show_review(summary, final_rows, review, name):
    counts = summary['counts']
    gpt = {f['turn_id']: f for f in review['verdict_gpt']}
    claude = {f['turn_id']: f for f in review['verdict_claude']}
    agreed = {a['turn_id'] for a in review['agreed']}
    disputed = {d['turn_id'] for d in review['disputed']}
    choice = {int(k): v for k, v in (review.get('teacher_choice') or {}).items()}
    models = summary['models']

    # 1) 흐름 그림
    st.markdown(f"""
<div class="flow">
  <div class="box"><div class="t">받아쓴 발화</div><div class="n">{counts['turns']}</div>
    <div class="s">가명 처리한 글</div></div>
  <div class="arrow">→</div>
  <div class="pair">
    <div class="box"><div class="t">GPT ({html.escape(models['gpt_judge'])})</div>
      <div class="n">{counts['gpt_findings']}</div><div class="s">개를 문제로 지적</div></div>
    <div class="box"><div class="t">Claude ({html.escape(models['claude_judge'])})</div>
      <div class="n">{counts['claude_findings']}</div><div class="s">개를 문제로 지적</div></div>
  </div>
  <div class="arrow">→</div>
  <div class="box"><div class="t">대조 (코드)</div><div class="n">＝?</div>
    <div class="s">발화마다 두 답이<br>같은지 비교</div></div>
  <div class="arrow">→</div>
  <div class="pair">
    <div class="box ok"><div class="t">답이 같음 → 자동 확정</div>
      <div class="n">{counts['agreed_clean'] + counts['agreed_fix']}</div>
      <div class="s">문제 없음 {counts['agreed_clean']} · 같은 교정 {counts['agreed_fix']}</div></div>
    <div class="box ask"><div class="t">답이 다름 → 선생님께</div>
      <div class="n">{counts['disputed']}</div>
      <div class="s">선생님이 정한 것 {counts['teacher_decided']}</div></div>
  </div>
</div>""", unsafe_allow_html=True)

    # 2) 두 답이 같은지를 누가 어떻게 정하는지
    st.markdown(
        '<div class="note"><b>두 답이 같은지는 누가, 어떻게 정하나요?</b><br>'
        '두 AI는 서로 대화하지 않습니다. 같은 발화표를 따로 받아 각자 답을 냅니다. 상대의 답은 보지 못합니다.<br>'
        '그다음 <b>AI가 아닌 코드</b>가 발화마다 두 답을 나란히 놓고 비교합니다.<br>'
        '· 둘 다 지적하지 않음 → 문제 없음으로 확정<br>'
        '· 둘 다 지적했고, 문제 종류와 고친 내용이 똑같음 → 그 교정으로 확정<br>'
        '· 한쪽만 지적했거나, 고친 내용이 다름 → 정하지 않고 선생님께 물음<br>'
        '다수결이나 재토론은 없습니다. 조금이라도 다르면 사람에게 넘깁니다.</div>',
        unsafe_allow_html=True)

    # 3) 판정자가 참고한 지침 문서 (RAG)
    terms = review.get('terms') or []
    st.markdown('#### 두 AI가 참고한 지침 문서')
    if terms:
        st.caption(f'발화에 나온 말로 지침 문서를 검색해 찾은 {len(terms)}조각입니다. 두 AI에게 똑같이 주었습니다. '
                   '아래 표에서 이 문서를 근거로 든 답에는 "지침 문서 근거" 표시가 붙습니다.')
        for term in terms:
            source, _, body = term.partition('] ')
            with st.expander(source.lstrip('[') if body else '참고 조각'):
                st.write(body or term)
    else:
        st.caption('참고한 문서가 없습니다 (지침 문서 검색을 껐거나, 문서 저장소가 없습니다).')

    # 4) 발화별 비교표
    st.markdown('#### 발화별로 보기')
    only_flagged = st.toggle('지적이 나온 발화만 보기', value=True, key=f'flag_{name}')

    def mark_changes(original, fixed):
        """고친 문장에서 원문과 달라진 낱말만 색칠한다"""
        import difflib
        old, new = original.split(), fixed.split()
        parts = []
        for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, old, new).get_opcodes():
            words = html.escape(' '.join(new[j1:j2]))
            if words:
                parts.append(words if tag == 'equal' else f'<mark>{words}</mark>')
        return ' '.join(parts)

    def cell(finding, original):
        if finding is None:
            return '<span class="none">문제 없음</span>'
        fix = finding['fix']
        if finding['problem'] == '받아쓰기 오류':
            what = f'<b>받아쓰기 오류</b><br>{mark_changes(original, fix)}'
        elif fix:
            what = f'<b>{html.escape(finding["problem"])}</b><br>이 말은 <mark>{html.escape(fix)}</mark>의 말'
        else:
            what = f'<b>{html.escape(finding["problem"])}</b>'
        cited = '<span class="chip same">지침 문서 근거</span> ' if '참고' in finding['reason'] else ''
        return f'{what}<div class="why">{cited}{html.escape(finding["reason"])}</div>'

    picked_label = {'gpt': 'GPT 답으로', 'claude': 'Claude 답으로'}
    body = []
    for r in final_rows:
        turn_id = int(r['turn_id'])
        if only_flagged and turn_id not in gpt and turn_id not in claude:
            continue
        if turn_id in agreed:
            result = '<span class="chip fix">답이 같음 → 자동 확정</span>'
        elif turn_id in disputed:
            picked = choice.get(turn_id)
            decided = '선생님이 직접 고침' if isinstance(picked, dict) else picked_label.get(picked, '확인 필요로 남김')
            result = f'<span class="chip split">갈림 → 선생님</span><div class="why">{decided}</div>'
        else:
            result = '<span class="chip same">둘 다 문제 없음</span>'
        body.append(
            f'<tr><td>{turn_id}</td>'
            f'<td><b>{html.escape(str(r["speaker_name"]))}</b><br>{html.escape(str(r["text"]))}</td>'
            f'<td>{cell(gpt.get(turn_id), str(r["text"]))}</td>'
            f'<td>{cell(claude.get(turn_id), str(r["text"]))}</td><td>{result}</td></tr>'
        )
    if body:
        st.markdown(
            '<table class="cmp"><tr><th>번호</th><th style="width:30%">받아쓴 발화</th>'
            '<th style="width:25%">GPT의 답</th><th style="width:25%">Claude의 답</th><th>결과</th></tr>'
            + ''.join(body) + '</table>', unsafe_allow_html=True)
    else:
        st.info('두 AI 모두 지적한 발화가 없습니다.')


# ── 질문하기 (확정된 발화표와 사건 정리를 놓고 묻는다) ───────

def show_chat(final_rows, analysis, name):
    st.caption('확정된 발화표와 사건 정리, 학교 지침 문서를 근거로 답합니다. '
               '답에는 근거 발화 번호와 문서 출처가 붙습니다. 가명본만 보냅니다.')
    if not final_rows:
        st.info('발화표가 없어 질문할 수 없습니다.')
        return
    chats = state.setdefault('chats', {})
    history = chats.setdefault(name, [])
    box = st.container()
    question = st.chat_input('이 상담에 대해 물어보세요', key=f'chat_{name}')
    with box:
        for m in history:
            with st.chat_message(m['role']):
                st.markdown(m['content'])
                if m.get('note'):
                    st.caption(m['note'])
        if not history and not question:
            st.markdown('<div class="lead">예: 학생A가 한 말만 순서대로 정리해 줘 · '
                        '두 학생의 말이 서로 다른 곳은? · 이런 경우 담임이 먼저 할 일은?</div>',
                        unsafe_allow_html=True)
        if not question:
            return
        history.append({'role': 'user', 'content': question})
        with st.chat_message('user'):
            st.markdown(question)
        plain = [{'role': m['role'], 'content': m['content']} for m in history]
        refs = []
        with st.chat_message('assistant'):
            try:
                if rag.is_ready():
                    with st.spinner('지침 문서를 찾는 중'):
                        refs = rag.search(llm.make_search_query(plain, analysis), k=4)
                answer = st.write_stream(llm.chat_stream(
                    pd.DataFrame(final_rows), analysis, plain,
                    rag.format_references(refs) if refs else '(참고 문서 없음)'))
            except Exception as error:   # 키가 없거나 인터넷이 끊긴 경우
                st.error(f'답을 받지 못했습니다: {error}')
                history.pop()
                return
            note = ''
            if refs:
                unknown = rag.check_citations(answer, refs)
                note = '찾은 문서: ' + ', '.join(dict.fromkeys(f"{r['source']} {r['loc']}" for r in refs))
                if unknown:
                    note += f' / 찾은 문서에 없는 출처가 답에 있습니다: {unknown}'
                st.caption(note)
        history.append({'role': 'assistant', 'content': answer, 'note': note})


# ── 기록 화면 (새 기록의 ④단계와 지난 기록이 함께 쓴다) ───────

def show_record(summary, final_rows, analysis, history, bad_refs, name, review, real_names=None):
    counts = summary['counts']
    a, b, c, d = st.columns(4)
    a.metric('발화', counts['turns'])
    b.metric('자동으로 고침', counts['agreed_fix'], help='두 AI의 답이 같아 묻지 않고 고친 발화')
    c.metric('선생님 확인', counts['disputed'], help='두 AI의 답이 갈려 선생님께 물은 발화')
    d.metric('확인 필요', sum(1 for r in final_rows if r.get('needs_review')),
             help='정하지 않고 남겨 둔 발화')

    tab_talk, tab_review, tab_case, tab_chat, tab_log = st.tabs(
        ['대화 기록', '검토 과정', '사건 정리', '질문하기', '처리 내역'])

    with tab_chat:
        show_chat(final_rows, analysis, name)

    with tab_review:
        show_review(summary, final_rows, review, name)

    with tab_talk:
        only_marked = st.toggle('고쳤거나 확인이 필요한 발화만 보기', key=f'only_{name}')
        rows = [r for r in final_rows
                if not only_marked or r.get('needs_review') or r.get('review_reason')]
        render_turns(rows, real_names)
        st.download_button('발화표 내려받기 (CSV)',
                           pd.DataFrame(final_rows).to_csv(index=False).encode('utf-8-sig'),
                           file_name=f'{name}_발화표.csv', mime='text/csv', key=f'csv_{name}')

    with tab_case:
        if analysis:
            if bad_refs:
                st.warning(f'정리에 적힌 근거 번호 중 발화표에 없는 것이 있습니다: {bad_refs}')
            else:
                st.caption('정리에 적힌 근거 발화 번호는 모두 발화표에 있는 번호입니다.')
            shown = anonymize.restore_names(analysis, real_names) if real_names is not None and len(real_names) else analysis
            st.markdown(shown)
            st.download_button('사건 정리 내려받기', analysis, file_name=f'{name}_사건정리.md', key=f'md_{name}')
        else:
            st.info('이 기록은 사건 정리를 하지 않았습니다.')

    with tab_log:
        st.caption('어느 단계가 언제, 몇 초 동안, 무엇을 했는지 남긴 기록입니다.')
        st.dataframe(pd.DataFrame(history), hide_index=True, width='stretch',
                     column_config={'node': '단계', 'at': '시각', 'seconds': '초', 'note': '한 일'})
        models = summary['models']
        st.caption(f"판정: {models['gpt_judge']} · {models['claude_judge']} / 사건 정리: {models['analysis']} / "
                   f"용어 검색: {'켬' if summary.get('use_rag') else '끔'}")


# ── 지난 기록 보기 ─────────────────────────────────────

if state.view == 'record':
    name = state.record_name
    record = json.loads((flow.OUTPUT_DIR / f'{name}_실행기록.json').read_text(encoding='utf-8'))
    final_csv = flow.OUTPUT_DIR / f'{name}_발화표_확정.csv'
    analysis_md = flow.OUTPUT_DIR / f'{name}_분석.md'
    rows = pd.read_csv(final_csv, encoding='utf-8-sig').fillna('').to_dict('records') if final_csv.exists() else []

    st.title(name)
    st.markdown(f'<div class="lead">{record.get("when", "")} 기록 · 가명으로 저장되어 있습니다</div>',
                unsafe_allow_html=True)
    show_record(record, rows, analysis_md.read_text(encoding='utf-8') if analysis_md.exists() else '',
                record.get('task_history', []), record.get('bad_refs', []), name, record)
    st.stop()


# ── ① 녹음 올리기 ─────────────────────────────────────

if state.step == 1:
    st.title('녹음 올리기')
    st.markdown('<div class="lead">상담을 녹음한 파일을 올리면 누가 무슨 말을 했는지 글로 옮깁니다.</div>',
                unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap='large')
    with left:
        tab_file, tab_record = st.tabs(['파일 올리기', '지금 녹음하기'])
        with tab_file:
            uploaded = st.file_uploader('녹음 파일', type=['m4a', 'mp3', 'wav', 'aac', 'ogg'],
                                        label_visibility='collapsed')
        with tab_record:
            recorded = st.audio_input('녹음', label_visibility='collapsed')
            st.caption('마이크가 연결된 PC에서 쓸 수 있습니다.')
        audio_file = uploaded or recorded

        num_speakers = st.segmented_control('말한 사람 수', [2, 3, 4, '모름'], default=2)
        agreed = st.checkbox('녹음에 나오는 사람 모두에게 녹음 사실과 쓰임을 알리고 동의를 받았습니다.')

        if st.button('받아쓰기 시작', type='primary', disabled=not (audio_file and agreed)):
            import audio   # 무거운 모델 라이브러리라 필요할 때만 불러온다

            suffix = Path(audio_file.name).suffix or '.wav'
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_file.getvalue())
            with st.status('이 PC에서 처리하는 중입니다', expanded=True) as status:
                try:
                    count = num_speakers if isinstance(num_speakers, int) else None
                    df, timing = audio.process(tmp.name, count, on_progress=status.write)
                    state.turns = df
                    state.source_name = Path(audio_file.name).stem
                    drop_after('turns')
                    # 갈린 발화를 다시 들을 수 있게 검토가 끝날 때까지만 메모리에 둔다 (디스크에는 남기지 않는다)
                    state.audio = {'bytes': audio_file.getvalue(), 'format': audio_file.type or 'audio/wav'}
                    status.update(label=f"{clock(timing['audio_seconds'])} 길이의 녹음을 발화 {timing['turns']}개로 옮겼습니다",
                                  state='complete')
                except Exception as e:
                    status.update(label=f'처리하지 못했습니다: {e}', state='error')
                finally:
                    Path(tmp.name).unlink(missing_ok=True)   # 임시 음성 파일은 바로 지운다
            if 'turns' in state:
                go(2)
                st.rerun()
        if not (audio_file and agreed):
            st.caption('파일을 올리고 동의에 표시하면 시작할 수 있습니다.')

    with right:
        st.markdown(
            '<div class="note"><b>이렇게 처리됩니다</b><br>'
            '① 녹음은 이 PC 안에서만 글로 옮깁니다. 음성 파일은 밖으로 나가지 않습니다.<br>'
            '② 이름은 가명으로 바꾼 뒤에만 AI에게 보냅니다.<br>'
            '③ 두 AI가 따로 검토해 답이 같으면 확정하고, 다를 때만 선생님께 묻습니다.</div>',
            unsafe_allow_html=True)
        with st.expander('녹음 없이 예시로 살펴보기'):
            # 아래 둘은 실제로 음성을 받아쓴 발화표라 두 AI의 답이 갈리는 발화가 나온다
            # (그래픽카드 없이도 '선생님 확인' 화면까지 볼 수 있다. 음성이 없어 다시 듣기는 안 나온다)
            samples = {'예시 상담 (받아쓰기 오류 없음)': 'sample_turns.csv',
                       '예시 상담 (받아쓰기·화자 오류 6곳)': 'sample_errors_turns.csv',
                       '녹음을 받아쓴 것 (2명, 받아쓰기 오류 있음)': 'recording1_turns.csv',
                       '합성 음성을 받아쓴 것 (4명, 화자가 섞인 발화 있음)': 'synth4_turns.csv'}
            picked = st.radio('예시', list(samples), label_visibility='collapsed')
            if st.button('이 예시로 시작'):
                state.turns = pd.read_csv(flow.BASE / 'sample_data' / samples[picked], encoding='utf-8-sig')
                state.source_name = Path(samples[picked]).stem.removesuffix('_turns')
                drop_after('turns')
                state.pop('audio', None)   # 예시에는 음성이 없다
                go(2)
                st.rerun()


# ── ② 화자와 이름 ─────────────────────────────────────

elif state.step == 2:
    df_turns = state.turns
    st.title('화자와 이름 확인')
    st.markdown(f'<div class="lead">발화 {len(df_turns)}개로 옮겼습니다. AI에게 보내기 전에 '
                '화자를 역할로 적고, 이름을 가명으로 바꿉니다.</div>', unsafe_allow_html=True)

    left, right = st.columns([2, 3], gap='large')

    with left:
        st.subheader('화자')
        st.caption('목소리로 나눈 사람마다 번호가 붙어 있습니다. **누구인지 알아볼 수 있게 역할로 바꿔 적어 주세요** '
                   '(예: 교사, 학생1). 실명은 적지 마세요. 여기 적은 이름이 뒤 화면에 그대로 나옵니다.')
        rename = {}
        for speaker in df_turns['speaker_name'].unique():
            row = df_turns.loc[df_turns['speaker_name'] == speaker].iloc[0]
            first = row['text']
            rename[speaker] = st.text_input(f'“{first[:28]}…” 라고 말한 사람', value=speaker, key=f'sp_{speaker}')
            if 'audio' in state and pd.notna(row.get('start')):   # 그 사람이 처음 말한 곳을 들어 볼 수 있다
                st.audio(state.audio['bytes'], format=state.audio['format'],
                         start_time=int(row['start']), end_time=int(row['end']) + 1)

        st.subheader('이름')
        st.caption('발화에서 이름으로 보이는 말입니다. 이름이 아니면 체크를 풀고, 빠진 이름은 아래 빈 줄에 적어 주세요. '
                   '이름인지 확실하지 않은 말은 체크를 풀어 두었습니다. 이름이면 체크해 주세요.')
        cands = anonymize.find_name_candidates(df_turns['text'])
        table = pd.DataFrame([
            {'use': bool(sure), 'real': names[0], 'variants': ', '.join(names[1:]), 'count': count, 'example': example}
            for names, count, example, sure in zip(cands['names'], cands['count'], cands['example'], cands['sure'])
        ], columns=['use', 'real', 'variants', 'count', 'example'])
        edited = st.data_editor(
            table, num_rows='dynamic', hide_index=True, width='stretch',
            column_config={'use': '바꾸기', 'real': '이름', 'variants': '다르게 적힌 표기', 'count': '횟수', 'example': '나온 곳'},
        )
        st.caption('이름 찾기는 AI를 쓰지 않고 이 PC에서 규칙으로 합니다.')

        if any(old == new for old, new in rename.items()):
            st.warning('아직 "화자1"처럼 번호 그대로인 사람이 있습니다. 위 칸에서 교사, 학생1처럼 바꿔 두면 '
                       '뒤 화면에서 누구 말인지 알아보기 쉽습니다.')
        if st.button('가명으로 바꾸고 다음으로', type='primary'):
            df_named = df_turns.copy()
            df_named['speaker_name'] = df_named['speaker_name'].map(rename)
            picked = edited[edited['use'].fillna(False).astype(bool) & edited['real'].notna()]
            picked = picked[['use', 'real', 'variants']].fillna({'variants': ''})
            name_map = anonymize.add_candidates(pd.DataFrame(columns=['real', 'variants', 'alias']), picked)
            state.anon, _ = anonymize.anonymize_turns(df_named, name_map)
            state.name_map = name_map
            drop_after('anon')
            go(3)
            st.rerun()

    with right:
        st.subheader('받아쓴 내용')
        with st.container(height=560, border=True):
            render_turns(df_turns.to_dict('records'))


# ── ③ 검토 ───────────────────────────────────────────

elif state.step == 3:
    st.title('검토')

    if 'pending' not in state and 'result' not in state:
        st.markdown('<div class="lead">두 AI가 서로의 답을 보지 않고 받아쓰기 오류와 화자 오류를 찾습니다.</div>',
                    unsafe_allow_html=True)
        left, right = st.columns([3, 2], gap='large')
        with left:
            use_rag = st.toggle('학교 지침 문서에서 용어를 찾아 함께 주기', value=True,
                                help='전담기구, 숙려제 같은 학교 용어가 잘못 받아써졌는지 판단할 근거가 됩니다.')
            do_analysis = st.toggle('사건 정리까지 하기', value=True,
                                    help='확정된 발화표로 사실, 엇갈리는 진술, 확인할 것을 정리합니다.')
            start = st.button('검토 시작', type='primary')
        with right:
            with st.expander('AI에게 보내는 글 미리 보기 (가명본)'):
                st.dataframe(state.anon[['turn_id', 'speaker_name', 'text']], hide_index=True, width='stretch',
                             column_config={'turn_id': '번호', 'speaker_name': '화자', 'text': '발화'})

        if start:
            state.graph = flow.build_graph()
            state.config = {'configurable': {'thread_id': f'run-{datetime.now():%H%M%S}'}}
            with st.status('검토하는 중입니다', expanded=True) as status:
                values, paused = run_graph({
                    'source_name': state.get('source_name', '기록'),
                    'turns': flow.to_turns(state.anon),
                    'use_rag': use_rag, 'do_analysis': do_analysis,
                }, status)
                status.update(label='검토를 마쳤습니다', state='complete')
            if paused:
                state.pending = values
            else:
                state.result = values
                flow.save_outputs(values)
                go(4)
            st.rerun()

    elif 'pending' in state:
        out = state.pending
        total, n_agreed, n_disputed = len(out['turns']), len(out['agreed']), len(out['disputed'])
        st.markdown(f'<div class="lead">선생님이 볼 발화는 <b>{n_disputed}개</b>입니다. '
                    f'나머지 {total - n_disputed}개는 두 AI의 답이 같아 끝났습니다.</div>', unsafe_allow_html=True)
        # 예시 발화표로 시작했으면 음성이 없어 다시 들을 수 없다
        listen = '① 재생 단추로 들어 보고 ② 보기 중 하나를 고릅니다.' if 'audio' in state else (
            '앞뒤 발화를 보고 보기 중 하나를 고릅니다. (예시 발화표라 음성이 없어 다시 듣기는 나오지 않습니다.)')
        st.markdown(
            '<div class="note"><b>할 일</b><br>'
            f'아래 발화마다 {listen} '
            '모르겠으면 맨 아래 보기(표시만 남긴다)를 그대로 두면 됩니다.<br>'
            '다 골랐으면 맨 아래 <b>확정하고 계속</b>을 누릅니다. 그 전에는 아무것도 바뀌지 않습니다.</div>',
            unsafe_allow_html=True)

        with st.expander(f'나머지 {total - n_disputed}개는 어떻게 처리됐나요?'):
            st.write(f'- 둘 다 "문제 없음"이라고 한 발화 **{total - n_agreed - n_disputed}개**: 그대로 둡니다.')
            st.write(f'- 둘이 똑같이 고치자고 한 발화 **{n_agreed}개**: 묻지 않고 고칩니다.')
            for item in out['agreed']:
                st.caption(f"발화 {item['turn_id']} → {item['fix']}")
            st.caption('GPT와 Claude는 발화표를 각자 한 번씩, 서로의 답을 보지 않고 읽었습니다. '
                       '두 답이 같은지는 프로그램이 비교했습니다.')

        by_id = {t['turn_id']: t for t in out['turns']}
        speakers = list(dict.fromkeys(t['speaker'] for t in out['turns']))
        # '화자1'만으로는 누군지 알 수 없다. 그 사람이 처음 한 말을 옆에 붙여 보여 준다.
        # 화자 이름만으로 누군지 모를 때 목소리를 들어 볼 수 있게 한다.
        # 두 AI가 문제 삼지 않은 발화 가운데 가장 긴 것을 튼다 (갈린 발화는 여러 사람이 섞였을 수 있다).
        if 'audio' in state:
            with st.expander('화자 번호가 누구 목소리인지 듣기'):
                st.caption('목소리로 사람을 나눌 때 붙은 번호입니다. 번호마다 그 사람 목소리를 한 군데씩 틀어 줍니다.')
                doubtful = {d['turn_id'] for d in out['disputed']}
                for speaker in speakers:
                    mine = [t for t in out['turns'] if t['speaker'] == speaker and pd.notna(t.get('start'))
                            and t['turn_id'] not in doubtful]
                    if not mine:
                        st.caption(f'{speaker}: 확실한 구간이 없어 들려 드릴 곳이 없습니다.')
                    if mine:
                        longest = max(mine, key=lambda t: t['end'] - t['start'])
                        col_name, col_play = st.columns([1, 4])
                        col_name.markdown(f'**{speaker}**')
                        col_play.audio(state.audio['bytes'], format=state.audio['format'],
                                       start_time=int(longest['start']), end_time=int(longest['end']) + 1)

        def neighbor(turn_id, label):
            """갈린 발화의 앞뒤 발화를 흐리게 보여 준다 (앞뒤를 봐야 판단할 수 있다)"""
            t = by_id.get(turn_id)
            if t:
                st.markdown(f'<div class="neighbor">{label} · {html.escape(t["speaker"])}: '
                            f'{html.escape(t["text"])}</div>', unsafe_allow_html=True)

        def option(finding, who, d):
            """판정자의 답을 '고르면 어떻게 되는지'로 바꿔 적는다. 고칠 내용이 없으면 None"""
            if finding is None:
                return f'고치지 않는다 ({who}: 문제 없음)'
            if finding['problem'] == '화자 오류' and finding['fix']:
                return f"말한 사람을 {d['speaker']} → {finding['fix']}(으)로 바꾼다 ({who} 제안)"
            if finding['problem'] == '받아쓰기 오류' and finding['fix']:
                return f"이렇게 고친다: “{finding['fix']}” ({who} 제안)"
            return None

        choice = {}
        for number, d in enumerate(out['disputed'], start=1):
            with st.container(border=True):
                labels = {}
                for key, who in (('gpt', 'GPT'), ('claude', 'Claude')):
                    text = option(d[key], who, d)
                    if text:
                        labels[key] = text
                labels['edit'] = '직접 고친다 (여러 사람 말이 섞였으면 나눈다)'
                labels['keep'] = '모르겠다. 표시만 남긴다'

                # 무엇을 물어보는지 한 줄로
                check = '들어 보고' if 'audio' in state else '앞뒤 발화를 보고'
                if len(labels) == 2:
                    ask = ('두 AI 모두 이 발화가 이상하다고 했지만 고칠 방법은 내지 못했습니다. '
                           f'여러 사람 말이 한 줄에 붙었을 수 있습니다. {check}, 그렇다면 직접 나눠 주세요.')
                else:
                    ask = f'두 AI의 답이 다릅니다. {check} 맞는 쪽을 골라 주세요.'
                st.markdown(f'**{number} / {n_disputed}**　{ask}')

                neighbor(d['turn_id'] - 1, '앞')
                st.markdown(f'<div class="quote"><b>{html.escape(d["speaker"])}</b>: {html.escape(d["text"])}</div>',
                            unsafe_allow_html=True)
                neighbor(d['turn_id'] + 1, '뒤')

                # 글만으로는 추측이다. 이 발화의 앞뒤 2~3초까지만 다시 들을 수 있게 한다.
                me = by_id[d['turn_id']]
                if 'audio' in state and pd.notna(me.get('start')) and pd.notna(me.get('end')):
                    begin, finish = max(0, int(me['start']) - 2), int(me['end']) + 3
                    st.audio(state.audio['bytes'], format=state.audio['format'], start_time=begin, end_time=finish)

                picked = st.radio(
                    '고르기', list(labels), format_func=labels.get, index=len(labels) - 1,
                    key=f"choice_{d['turn_id']}", label_visibility='collapsed')

                if picked == 'edit':
                    st.caption('아래 글을 고쳐 쓰세요. 여러 사람 말이 섞여 있으면 **사람이 바뀌는 곳에서 Enter**를 눌러 줄을 나누고, '
                               '상자 밖을 한 번 누르면 줄마다 말한 사람을 고를 수 있습니다.')
                    new_text = st.text_area('발화', value=d['text'], key=f"edit_text_{d['turn_id']}",
                                            label_visibility='collapsed')
                    lines = [line.strip() for line in new_text.splitlines() if line.strip()] or [d['text']]
                    parts = []
                    for n, line in enumerate(lines):
                        col_who, col_line = st.columns([1, 4])
                        who_said = col_who.selectbox(
                            '화자', speakers, index=speakers.index(d['speaker']),
                            key=f"edit_who_{d['turn_id']}_{n}", label_visibility='collapsed')
                        col_line.markdown(f'<div class="neighbor">{html.escape(line)}</div>', unsafe_allow_html=True)
                        parts.append({'speaker': who_said, 'text': line})
                    st.caption('이름은 가명(학생A 등) 그대로 두세요.')
                    picked = {'parts': parts}
                choice[d['turn_id']] = picked

                with st.expander('두 AI가 왜 그렇게 봤는지'):
                    for key, who in (('gpt', 'GPT'), ('claude', 'Claude')):
                        finding = d[key]
                        st.write(f"**{who}**: " + ('문제 없음' if finding is None
                                                   else f"{finding['problem']}. {finding['reason']}"))

        if st.button('확정하고 계속', type='primary'):
            with st.status('마무리하는 중입니다', expanded=True) as status:
                values, _ = run_graph(Command(resume={'choice': choice}), status)
                status.update(label='마쳤습니다', state='complete')
            state.result = values
            flow.save_outputs(values)
            del state.pending
            state.pop('audio', None)   # 검토가 끝났으니 음성은 메모리에서도 지운다
            go(4)
            st.rerun()

    else:
        st.markdown('<div class="lead">검토를 마친 기록입니다.</div>', unsafe_allow_html=True)
        st.button('기록 보기', type='primary', on_click=go, args=(4,))


# ── ④ 기록 ───────────────────────────────────────────

elif state.step == 4:
    out = state.result
    name = out.get('source_name', '기록')
    head, side = st.columns([3, 1])
    head.title(name)
    show_real = side.toggle('실명 보기', help='이 화면에서만 가명을 실명으로 바꿔 보여 줍니다. 저장되는 파일은 가명입니다.')
    st.markdown(f'<div class="lead">{out["summary"]["when"]} 기록 · 저장되었습니다</div>', unsafe_allow_html=True)

    show_record(out['summary'], out['final_turns'], out.get('analysis', ''), out['task_history'],
                out.get('bad_refs', []), name, out, state.name_map if show_real else None)
