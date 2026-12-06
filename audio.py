# 음성 처리 (SFR-001, SFR-002)
# 녹음 파일 → 받아쓰기(Whisper) + 화자 분리(pyannote) → 발화표
#
# 두 모델 모두 이 PC의 그래픽카드에서 돈다. 음성 파일은 밖으로 나가지 않는다.
# (예전에는 코랩 노트북에서 하던 일이다: 결과물(10.27)/1_코랩_음성처리.ipynb)
#
# 터미널에서 해 보기:
#   .venv\Scripts\python audio.py 녹음.m4a              (화자 수를 알아서 찾기)
#   .venv\Scripts\python audio.py 녹음.m4a --speakers 2 (화자가 2명이라고 알려 주기)

import gc
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings('ignore')   # 모델 라이브러리가 쏟아내는 안내 문구를 가린다 (오류는 그대로 보인다)
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')

WHISPER_MODEL = os.getenv('WHISPER_MODEL', 'openai/whisper-large-v3-turbo')
DIARIZATION_MODEL = 'pyannote/speaker-diarization-3.1'
SAMPLE_RATE = 16000

MAX_GAP = 3.0        # 같은 화자의 말이 이 시간(초) 안에 이어지면 한 발화로 묶는다
MAX_DURATION = 60.0  # 한 발화가 이보다 길어지면 끊는다
NEAR_SEGMENT = 0.5   # 낱말이 말 구간 밖에 있을 때, 이 시간(초) 안의 구간이면 그 화자로 본다
UNKNOWN_SPEAKER = '화자 미확인'

OUTPUT_DIR = Path(__file__).parent / 'output'


def device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def free_gpu():
    """모델 하나를 다 쓰면 그래픽카드 메모리를 비운다 (두 모델을 차례로 올리려고)"""
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── 1. 파일을 모델이 읽는 모양으로 ───────────────────────

def load_audio(path):
    """어떤 음성 파일이든 16kHz 한 채널로 바꿔 숫자 배열로 읽는다"""
    import imageio_ffmpeg
    import soundfile as sf

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()   # 패키지에 든 ffmpeg (따로 설치하지 않아도 된다)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / 'audio.wav'
        result = subprocess.run(
            [ffmpeg, '-y', '-i', str(path), '-ac', '1', '-ar', str(SAMPLE_RATE), str(wav)],
            capture_output=True,
        )
        if result.returncode != 0 or not wav.exists():
            raise ValueError('음성 파일을 읽지 못했어요. m4a, mp3, wav 파일인지 확인해 주세요.')
        samples, _ = sf.read(wav, dtype='float32')
    return samples


# ── 2. 받아쓰기: 무슨 말을 했나 ─────────────────────────

def transcribe(samples):
    """돌려주는 것: [{'chunk_id', 'start', 'end', 'text'}] (낱말 단위)

    처음에는 문장 단위 시각을 받았는데, 실제 녹음에서 Whisper가 2분을 한 덩어리로
    돌려줘 화자를 나눌 수 없었다. 그래서 낱말마다 시각을 받아 낱말마다 화자를 붙인다.
    """
    import torch
    from transformers import pipeline

    asr = pipeline(
        'automatic-speech-recognition',
        model=WHISPER_MODEL,
        torch_dtype=torch.float16 if device() == 'cuda' else torch.float32,
        device=device(),
    )
    result = asr(
        {'raw': samples, 'sampling_rate': SAMPLE_RATE},
        return_timestamps='word',
        generate_kwargs={'language': 'korean', 'task': 'transcribe'},
    )
    del asr
    free_gpu()

    chunks = []
    for c in result['chunks']:
        start, end = c['timestamp']
        text = c['text'].strip()
        if not text or start is None:
            continue
        if end is None:   # 마지막 조각은 끝 시각이 비어 올 때가 있다
            end = len(samples) / SAMPLE_RATE
        chunks.append({'chunk_id': len(chunks), 'start': round(start, 2), 'end': round(end, 2), 'text': text})
    return chunks


# ── 3. 화자 분리: 누가 말했나 ───────────────────────────

def diarize(samples, num_speakers=None):
    """돌려주는 것: [{'start', 'end', 'speaker'}] (speaker는 SPEAKER_00 같은 번호)"""
    import torch
    from pyannote.audio import Pipeline

    token = os.getenv('HF_TOKEN')
    if not token:
        raise ValueError('.env에 HF_TOKEN이 없어요. 화자 분리 모델을 받으려면 필요해요.')

    pipe = Pipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=token)
    pipe.to(torch.device(device()))

    waveform = torch.from_numpy(samples).unsqueeze(0)   # (채널 1개, 길이)
    result = pipe({'waveform': waveform, 'sample_rate': SAMPLE_RATE}, num_speakers=num_speakers)
    del pipe
    free_gpu()

    return [
        {'start': round(turn.start, 2), 'end': round(turn.end, 2), 'speaker': speaker}
        for turn, _, speaker in result.itertracks(yield_label=True)
    ]


# ── 4. 둘을 맞추기 ────────────────────────────────────

def assign_speakers(chunks, segments):
    """낱말마다, 시간이 가장 많이 겹치는 화자를 붙인다"""
    for c in chunks:
        overlap = {}
        for s in segments:
            shared = min(c['end'], s['end']) - max(c['start'], s['start'])
            if shared > 0:
                overlap[s['speaker']] = overlap.get(s['speaker'], 0) + shared
        if overlap:
            c['speaker_id'] = max(overlap, key=overlap.get)
            continue
        # 낱말이 말 구간 사이 틈에 떨어지면 가장 가까운 구간(0.5초 안)의 화자를 붙인다.
        # 그것도 없으면 지어내지 않고 '화자 미확인'으로 둔다.
        middle = (c['start'] + c['end']) / 2
        near = min(segments, key=lambda s: min(abs(s['start'] - middle), abs(s['end'] - middle)), default=None)
        close = near and min(abs(near['start'] - middle), abs(near['end'] - middle)) <= NEAR_SEGMENT
        c['speaker_id'] = near['speaker'] if close else UNKNOWN_SPEAKER

    # 0.2초도 안 되는 낱말 하나만 앞뒤와 화자가 다르면 경계에서 튄 것으로 보고 앞뒤 화자에 맞춘다
    for before, c, after in zip(chunks, chunks[1:], chunks[2:]):
        alone = before['speaker_id'] == after['speaker_id'] != c['speaker_id']
        if alone and c['end'] - c['start'] < 0.2:
            c['speaker_id'] = before['speaker_id']
    return chunks


def merge_turns(chunks):
    """같은 화자가 이어 말한 조각들을 한 발화로 묶는다"""
    turns = []
    for c in chunks:
        last = turns[-1] if turns else None
        if (
            last
            and last['speaker_id'] == c['speaker_id']
            and c['start'] - last['end'] <= MAX_GAP
            and c['end'] - last['start'] <= MAX_DURATION
        ):
            last['end'] = c['end']
            last['text'] += ' ' + c['text']
            last['chunk_ids'].append(c['chunk_id'])
        else:
            turns.append({
                'start': c['start'], 'end': c['end'], 'speaker_id': c['speaker_id'],
                'text': c['text'], 'chunk_ids': [c['chunk_id']],
            })
    return turns


def to_table(turns):
    """발화표로 만든다. 화자 이름은 먼저 말한 순서대로 화자1, 화자2... (교사가 화면에서 바꾼다)"""
    names = {}
    for t in turns:
        if t['speaker_id'] != UNKNOWN_SPEAKER and t['speaker_id'] not in names:
            names[t['speaker_id']] = f'화자{len(names) + 1}'

    return pd.DataFrame([
        {
            'turn_id': i, 'start': t['start'], 'end': t['end'],
            'speaker_id': t['speaker_id'],
            'speaker_name': names.get(t['speaker_id'], UNKNOWN_SPEAKER),
            'text': t['text'],
            'chunk_ids': ';'.join(str(n) for n in t['chunk_ids']),
        }
        for i, t in enumerate(turns)
    ], columns=['turn_id', 'start', 'end', 'speaker_id', 'speaker_name', 'text', 'chunk_ids'])


# ── 전체 ─────────────────────────────────────────────

def process(path, num_speakers=None, on_progress=None):
    """녹음 파일 하나를 발화표로 만든다. 돌려주는 것: (발화표, 걸린 시간 기록)"""
    def say(message):
        if on_progress:
            on_progress(message)

    timing = {'device': device()}
    clock = time.perf_counter()

    say('음성 파일을 읽는 중')
    samples = load_audio(path)
    timing['audio_seconds'] = round(len(samples) / SAMPLE_RATE, 1)

    say('받아쓰는 중 (Whisper)')
    chunks = transcribe(samples)
    timing['transcribe_seconds'] = round(time.perf_counter() - clock, 1)
    clock = time.perf_counter()

    say('화자를 나누는 중 (pyannote)')
    segments = diarize(samples, num_speakers)
    timing['diarize_seconds'] = round(time.perf_counter() - clock, 1)

    df = to_table(merge_turns(assign_speakers(chunks, segments)))
    timing['turns'] = len(df)
    timing['speakers'] = df.loc[df['speaker_name'] != UNKNOWN_SPEAKER, 'speaker_name'].nunique()
    return df, timing


def main(argv):
    sys.stdout.reconfigure(encoding='utf-8')
    files = [a for a in argv if not a.startswith('--')]
    if not files:
        print('사용법: python audio.py 녹음파일 [--speakers 2]')
        return
    num_speakers = int(argv[argv.index('--speakers') + 1]) if '--speakers' in argv else None
    files = [f for f in files if not f.isdigit()]

    path = Path(files[0])
    df, timing = process(path, num_speakers, on_progress=print)

    OUTPUT_DIR.mkdir(exist_ok=True)
    out = OUTPUT_DIR / f'{path.stem}_turns.csv'
    df.to_csv(out, index=False, encoding='utf-8-sig')

    print()
    for row in df.to_dict('records'):
        print(f"[{row['turn_id']}] {row['start']:>6.1f}~{row['end']:<6.1f} {row['speaker_name']}: {row['text']}")
    print(f"\n음성 {timing['audio_seconds']}초, 받아쓰기 {timing['transcribe_seconds']}초, "
          f"화자 분리 {timing['diarize_seconds']}초 ({timing['device']})")
    print('발화표 저장:', out)


if __name__ == '__main__':
    main(sys.argv[1:])
