# 합성 음성으로 4인 대화 녹음 만들기 (시험용)
#
# 실제 사람 네 명을 모으기 어려워, OpenAI 음성 합성으로 사람마다 다른 목소리를 써서 만든다.
# 이름과 사건은 지어낸 것이다. 합성 음성은 실제 녹음보다 또렷하고 잡음이 없어 더 쉽다.
#
#   .venv\Scripts\python synth_audio.py        → 합성_4인.wav, docs/합성_대본.md
#
# 겹침: gap이 음수면 그만큼 앞사람 말끝에 겹쳐 붙인다.

import io
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE = Path(__file__).parent
RATE = 24000
VOICES = {'교사': 'sage', '하준': 'onyx', '지안': 'nova', '예린': 'fable'}

# (화자, 말, 앞 발화와의 간격 초)
LINES = [
    ('교사', '하준이, 지안이, 예린이 다 왔구나. 점심시간에 운동장에서 있었던 일을 한 명씩 얘기해 보자. 하준이부터 말해 줄래?', 0.5),
    ('하준', '네. 저희가 축구를 하고 있었는데요, 지안이가 갑자기 공을 들고 가 버렸어요.', 0.5),
    ('지안', '그건 아니에요. 제가 먼저 맡아 놓은 공이었어요.', 0.2),
    ('교사', '지안아, 잠깐만. 하준이 말이 끝나면 지안이 얘기도 들을게.', 0.3),
    ('지안', '네.', 0.2),
    ('하준', '그래서 제가 공을 달라고 했는데 지안이가 저를 밀었어요. 그래서 넘어져서 무릎이 까졌어요.', 0.5),
    ('교사', '무릎이 까졌구나. 보건실에는 다녀왔니?', 0.4),
    ('하준', '네, 다녀왔어요.', 0.3),
    ('교사', '그래. 이번에는 지안이가 말해 볼까?', 0.5),
    ('지안', '저는 민 게 아니에요. 하준이가 공을 뺏으려고 잡아당겨서 손을 뿌리친 거예요.', 0.4),
    ('하준', '아니야, 네가 밀었잖아.', -0.3),
    ('지안', '안 밀었어.', 0.1),
    ('교사', '둘 다 잠깐 멈추자. 예린이는 옆에서 봤다고 했지? 본 대로만 말해 줄래?', 0.4),
    ('예린', '네. 저는 골대 옆에 있었는데요, 둘이 공을 잡고 서로 당기고 있었어요.', 0.5),
    ('교사', '서로 당기고 있었구나.', 0.3),
    ('예린', '네. 그러다가 하준이가 뒤로 넘어졌는데, 지안이가 민 건지 손이 미끄러진 건지는 잘 못 봤어요.', 0.3),
    ('교사', '못 본 건 못 봤다고 말해 줘서 고마워. 혹시 그 전에 무슨 말이 오갔는지 들은 게 있니?', 0.5),
    ('예린', '제가 들은 건 아니고요, 도현이가 그러는데 하준이가 먼저 지안이한테 너는 빠지라고 했대요.', 0.5),
    ('하준', '그런 말 안 했어요.', 0.1),
    ('교사', '하준아, 그건 도현이한테 선생님이 따로 물어볼게. 지금은 예린이가 전해 들은 얘기라는 것만 적어 둘게.', 0.4),
    ('지안', '선생님, 이거 학교폭력으로 신고되는 거예요?', 0.6),
    ('교사', '아직 그런 건 아니야. 신고가 접수되면 전담기구에서 사실을 확인하고, 학교장 자체해결이 되는지 살펴봐.', 0.5),
    ('예린', '저도 불려 가요?', 0.4),
    ('교사', '본 사람으로 확인서를 쓸 수는 있어. 그래도 지금은 걱정하지 않아도 돼.', 0.4),
    ('하준', '저는 지안이가 사과하면 괜찮아요.', 0.6),
    ('지안', '저도 공 가져간 건 미안해요. 근데 민 건 진짜 아니에요.', 0.5),
    ('교사', '알겠어. 둘이 생각이 다른 부분은 그대로 적어 둘게. 오늘은 여기까지 하고, 내일 관계회복 대화를 할지 다시 물어볼게.', 0.5),
    ('예린', '네.', 0.3),
    ('하준', '네, 알겠습니다.', -0.2),
]


def speak(client, voice, text):
    response = client.audio.speech.create(model='gpt-4o-mini-tts', voice=voice, input=text, response_format='wav')
    samples, rate = sf.read(io.BytesIO(response.content), dtype='float32')
    assert rate == RATE, rate
    return samples


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    client = OpenAI()
    audio = np.zeros(0, dtype='float32')
    rows = []
    for i, (who, text, gap) in enumerate(LINES):
        clip = speak(client, VOICES[who], text)
        start = max(0, len(audio) + int(gap * RATE))
        end = start + len(clip)
        if end > len(audio):
            audio = np.concatenate([audio, np.zeros(end - len(audio), dtype='float32')])
        audio[start:end] += clip
        rows.append((i, start / RATE, end / RATE, who, text))
        print(f'{i:>2} {start / RATE:6.1f}~{end / RATE:6.1f} {who}: {text}')

    sf.write(BASE / '합성_4인.wav', np.clip(audio, -1, 1), RATE)

    doc = ['# 합성 음성 대본 (4인)', '',
           '실제 녹음이 아니라 음성 합성으로 만든 시험용 대화입니다. 이름과 사건은 지어낸 것입니다.',
           '`synth_audio.py`가 이 대본으로 `합성_4인.wav`를 만듭니다. 시각은 만든 음성에서의 위치(초)입니다.', '',
           '| 번호 | 시작 | 끝 | 화자 | 말 |', '|---|---|---|---|---|']
    doc += [f'| {i} | {s:.1f} | {e:.1f} | {who} | {text} |' for i, s, e, who, text in rows]
    (BASE / 'docs' / '합성_대본.md').write_text('\n'.join(doc) + '\n', encoding='utf-8')
    print(f'\n저장: 합성_4인.wav ({len(audio) / RATE:.0f}초), docs/합성_대본.md')


if __name__ == '__main__':
    main()
