"""같은 발화표를 여러 번 판정해 결과가 얼마나 같은지, RAG를 켰을 때와 껐을 때 무엇이 다른지 본다.

    python evaluate.py sample_data\\sample_errors_turns.csv --truth sample_data\\sample_turns.csv --runs 3
    python evaluate.py 표.csv --truth 정답표.csv --names 도윤,시우     (이 이름만 가명으로 바꾼다)

--truth에는 오류가 없는 같은 발화표를 준다. 두 표에서 화자나 글이 다른 발화를 '넣은 오류'로 본다.
교사 확인 앞에서 멈추고 더 나아가지 않는다 (판정과 대조까지만 본다).
결과는 output/평가_<이름>.md에 저장한다.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

import graph as g
import judge


def read_table(path, only=None, name_map=None):
    """name_map을 주면 그 가명표를 그대로 쓴다 (정답표와 가명이 어긋나지 않게)"""
    df = pd.read_csv(path, encoding='utf-8-sig')
    df['text'] = df['text'].fillna('').astype(str)
    if name_map is None:
        df_anon, name_map, _ = g.auto_anonymize(df, only)
    else:
        df_anon, _ = g.anonymize.anonymize_turns(df, name_map)
    return g.to_turns(df_anon), name_map


def is_right(finding, truth_row):
    """교정안이 정답 발화표와 같은지"""
    if finding['problem'] == '화자 오류':
        return finding['fix'] == truth_row['speaker']
    if finding['problem'] == '받아쓰기 오류':
        return judge.same_text(finding['fix'], truth_row['text'])
    return False


def one_run(graph, name, turns, use_rag, truth, errors):
    config = {'configurable': {'thread_id': f'eval-{time.time_ns()}'}}
    started = time.time()
    state = graph.invoke({'source_name': name, 'turns': turns, 'use_rag': use_rag,
                          'do_analysis': False}, config)
    seconds = time.time() - started

    def found(findings):
        ids = {f['turn_id'] for f in findings}
        return len(ids & errors), len(ids - errors)

    gpt_hit, gpt_extra = found(state['verdict_gpt'])
    claude_hit, claude_extra = found(state['verdict_claude'])
    agreed = state['agreed']
    wrong = [a for a in agreed if not is_right(a, truth[a['turn_id']])]
    return {
        'rag': '켬' if use_rag else '끔',
        'terms': len(state.get('terms') or []),
        'gpt_hit': gpt_hit, 'gpt_extra': gpt_extra,
        'claude_hit': claude_hit, 'claude_extra': claude_extra,
        'agreed': len(agreed), 'agreed_wrong': len(wrong),
        'disputed': len(state['disputed']),
        'disputed_ids': [d['turn_id'] for d in state['disputed']],
        'wrong': [(a['turn_id'], a['fix']) for a in wrong],
        'seconds': seconds,
    }


def main(argv):
    sys.stdout.reconfigure(encoding='utf-8')
    files = [a for a in argv if not a.startswith('--')]
    opts = dict(zip(argv, argv[1:]))
    path, truth_path = Path(files[0]), Path(opts['--truth'])
    runs = int(opts.get('--runs', 3))

    only = opts['--names'].split(',') if '--names' in opts else None
    turns, name_map = read_table(path, only)
    truth = {t['turn_id']: t for t in read_table(truth_path, only, name_map)[0]}
    errors = {t['turn_id'] for t in turns
              if (t['speaker'], t['text']) != (truth[t['turn_id']]['speaker'], truth[t['turn_id']]['text'])}
    name = path.stem.removesuffix('_turns')
    graph = g.build_graph()

    rows = []
    for use_rag in (True, False):
        for i in range(runs):
            r = one_run(graph, name, turns, use_rag, truth, errors)
            rows.append(r)
            print(f"RAG {r['rag']} {i + 1}회: GPT {r['gpt_hit']}/{len(errors)} (+{r['gpt_extra']}), "
                  f"Claude {r['claude_hit']}/{len(errors)} (+{r['claude_extra']}), "
                  f"자동 확정 {r['agreed']} (오답 {r['agreed_wrong']}), 교사에게 {r['disputed']} {r['disputed_ids']}, "
                  f"{r['seconds']:.0f}초")

    n = len(errors)
    lines = [f'# 평가: {path.name}', '',
             f'- 실행: {datetime.now():%Y-%m-%d %H:%M}, 모델: {judge.model_name("gpt")} / {judge.model_name("claude")}',
             f'- 발화 {len(turns)}개, 넣은 오류 {n}개 (발화 {sorted(errors)})',
             f'- 정답 발화표: {truth_path.name}', '',
             '| RAG | 회 | 참고 조각 | GPT가 찾은 오류 | GPT가 잘못 짚은 발화 | Claude가 찾은 오류 | Claude가 잘못 짚은 발화 | 자동 확정 | 그중 오답 | 교사에게 | 교사에게 간 발화 | 걸린 시간 |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for i, r in enumerate(rows):
        lines.append(f"| {r['rag']} | {i % runs + 1} | {r['terms']} | {r['gpt_hit']}/{n} | {r['gpt_extra']} | "
                     f"{r['claude_hit']}/{n} | {r['claude_extra']} | {r['agreed']} | {r['agreed_wrong']} | "
                     f"{r['disputed']} | {', '.join(map(str, r['disputed_ids'])) or '-'} | {r['seconds']:.0f}초 |")
    wrong = [(r['rag'], w) for r in rows for w in r['wrong']]
    if wrong:
        lines += ['', '자동 확정됐지만 정답과 다른 교정:'] + [f'- RAG {rag}: 발화 {tid} → {fix}' for rag, (tid, fix) in wrong]

    out = g.OUTPUT_DIR / f'평가_{name}_{judge.model_name("gpt")}_{datetime.now():%m%d_%H%M}.md'
    out.parent.mkdir(exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('저장:', out)


if __name__ == '__main__':
    main(sys.argv[1:])
