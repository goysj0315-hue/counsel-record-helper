# RAG 자료 준비 스크립트 (교재 4장 PDF 정리 + 9장 Chroma 저장)
#
# 1단계 정리: .venv\Scripts\python rag_build.py clean
#   → 'RAG용 데이터/정리본/'에 문서별 텍스트 파일을 만든다. 열어서 확인할 수 있다.
# 2단계 저장: .venv\Scripts\python rag_build.py index
#   → 정리본을 잘라 OpenAI 임베딩으로 바꾸고 'rag_store/'(Chroma)에 저장한다.
#
# 공개 문서만 다룬다. 학생 상담 기록은 여기에 넣지 않는다.

import re
import shutil
import struct
import sys
import zipfile
import zlib
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE = Path(__file__).parent
DATA_DIR = BASE / 'RAG용 데이터'
CLEAN_DIR = DATA_DIR / '정리본'
STORE_DIR = BASE / 'rag_store'

# 정리본 파일에서 위치(쪽, 슬라이드, 주제)를 나누는 표시. 예: === p.51 ===
MARK = re.compile(r'^=== (.+?) ===$', re.MULTILINE)

# 넣을 문서 목록. label은 답변에서 출처로 표시되는 이름이다.
# clip은 PDF에서 남길 영역 (왼쪽, 위, 오른쪽, 아래). 머리말·쪽번호·옆 탭을 잘라 낸다.
SOURCES = [
    # skip은 표지·일러두기·목차 쪽. 목차에 적힌 쪽 번호를 모델이 출처로 잘못 인용해서 뺀다.
    {
        'label': '학교폭력 가이드북',
        'file': '2026년도 일부개정 학교폭력 사안처리 가이드북(단면).pdf',
        'clip': (0, 55, 500, 695),
        'skip': {1, 2, 3, 4},
    },
    {
        'label': '생활지도 고시 해설서',
        'file': '서울특별시교육청 민주시민교육과_교원의 학생생활지도에 관한 고시 해설서 개정안.pdf',
        'clip': (0, 45, 533, 675),
        'skip': {1, 2, 3, 4},
    },
    # 2026-12-06 추가: 상담 기록을 어떻게 남기고 관리하는지 다루는 문서 두 개
    {
        'label': '생기부 기재요령',
        'file': '2026학년도 학교생활기록부 기재요령(초등학교).pdf',
        'clip': (0, 60, 612, 810),
        'skip': {1, 2, 3, 4, 5, 6, 7},
    },
    {
        'label': 'Wee 상담 가이드',
        'file': '위(Wee) 상담 가이드.pdf',
        'clip': (0, 55, 746, 700),
        'skip': {1, 2, 3, 4, 5, 6, 7, 8},
    },
    # 원본이 그림뿐인 PDF라 직접 옮겨 적은 파일
    {'label': '관계회복 숙려제', 'file': '직접 입력/관계회복 숙려제.txt'},
]


# ── 1단계: 문서 → 정리본 텍스트 ─────────────────────

def clean_text(text):
    # 가이드북은 띄어쓰기 자리에 보이지 않는 문자(U+200C)가 들어 있어 공백으로 바꾼다
    text = text.replace('‌', ' ').replace(' ', ' ')
    lines = [' '.join(line.split()) for line in text.splitlines()]
    return '\n'.join(line for line in lines if line)


def pdf_pages(path, clip, skip=()):
    import pymupdf

    pages = []
    for i, page in enumerate(pymupdf.open(path), start=1):
        text = clean_text(page.get_text(clip=clip))
        # '1장. ○○ 2장. ○○'처럼 제목만 있는 간지 쪽은 질문과 글자가 잘 겹쳐
        # 검색에 끼어들기 쉬우므로, 본문이 거의 없는 쪽(120자 미만)은 건너뛴다
        if i in skip or len(text) < 120:
            continue
        pages.append((f'p.{i}', text))
    return pages


def hwp_text(path):
    """HWP5 본문에서 글자만 꺼낸다 (BodyText/Section* 레코드 중 문단 글자 = 태그 67)"""
    import olefile

    ole = olefile.OleFileIO(str(path))
    compressed = ole.openstream('FileHeader').read()[36] & 1
    sections = sorted(
        (s for s in ole.listdir() if s[0] == 'BodyText'),
        key=lambda s: int(s[1].replace('Section', '')),
    )

    paragraphs = []
    for section in sections:
        data = ole.openstream(section).read()
        if compressed:
            data = zlib.decompress(data, -15)

        i = 0
        while i < len(data):
            header = struct.unpack_from('<I', data, i)[0]
            i += 4
            tag, size = header & 0x3FF, (header >> 20) & 0xFFF
            if size == 0xFFF:   # 긴 레코드는 크기가 다음 4바이트에 있다
                size = struct.unpack_from('<I', data, i)[0]
                i += 4

            if tag == 67:
                raw, chars, j = data[i:i + size], [], 0
                while j < len(raw):
                    code = struct.unpack_from('<H', raw, j)[0]
                    if code < 32:
                        # 표·그림 같은 조절 문자는 16바이트, 줄바꿈 등은 2바이트를 차지한다
                        j += 2 if code in (0, 10, 13, 24, 25, 26, 27, 28, 29, 30, 31) else 16
                        continue
                    chars.append(chr(code))
                    j += 2
                paragraphs.append(''.join(chars).strip())
            i += size

    return clean_text('\n'.join(paragraphs))


def hwp_sections(path):
    """써클 질문처럼 '● 주제:'로 나뉜 HWP는 주제별로, 아니면 통째로 돌려준다"""
    text = hwp_text(path)
    parts = re.split(r'(?=● 주제:)', text)
    if len(parts) == 1:
        return [('전체', text)]

    sections = [('머리말', parts[0])] if parts[0].strip() else []
    for part in parts[1:]:
        title = part.splitlines()[0].replace('●', '').strip()
        sections.append((title, part))
    return sections


def pptx_slides(path):
    """슬라이드 글자 + 발표자 노트를 슬라이드별로 꺼낸다"""
    z = zipfile.ZipFile(path)
    names = set(z.namelist())
    slide_files = sorted(
        (n for n in names if re.fullmatch(r'ppt/slides/slide\d+\.xml', n)),
        key=lambda n: int(re.findall(r'\d+', n)[0]),
    )

    def xml_text(name):
        xml = z.read(name).decode('utf-8')
        # 문단(<a:p>)마다 한 줄로 모은다
        return '\n'.join(
            ''.join(re.findall(r'<a:t>([^<]*)</a:t>', p))
            for p in re.findall(r'<a:p>.*?</a:p>', xml, re.S)
        )

    slides = []
    for number, name in enumerate(slide_files, start=1):
        text = xml_text(name)

        # 이 슬라이드에 연결된 발표자 노트를 찾는다
        rels = f'ppt/slides/_rels/{Path(name).name}.rels'
        if rels in names:
            note = re.search(r'Target="\.\./notesSlides/(notesSlide\d+\.xml)"', z.read(rels).decode('utf-8'))
            if note:
                note_text = xml_text(f'ppt/notesSlides/{note.group(1)}')
                # 노트에는 슬라이드 번호 숫자만 들어 있는 경우가 많아 짧은 건 뺀다
                if len(note_text.strip()) > 10:
                    text += '\n[발표자 노트]\n' + note_text

        text = clean_text(text)
        if len(text) >= 15:
            slides.append((f'슬라이드 {number}', text))
    return slides


def build_clean():
    CLEAN_DIR.mkdir(exist_ok=True)

    for source in SOURCES:
        path = DATA_DIR / source['file']
        suffix = path.suffix.lower()

        # 원문이 없으면 (저장소에 넣지 못한 큰 파일) 이미 있는 정리본을 그대로 쓴다
        if not path.exists():
            kept = (CLEAN_DIR / f"{source['label']}.txt").exists()
            print(f"{source['label']}: 원문 없음 → " + ('있는 정리본을 그대로 씀' if kept else '정리본도 없음. 건너뜀'))
            continue

        if suffix == '.pdf':
            parts = pdf_pages(path, source['clip'], source.get('skip', ()))
        elif suffix == '.hwp':
            parts = hwp_sections(path)
        elif suffix == '.pptx':
            parts = pptx_slides(path)
        else:   # 직접 옮겨 적은 .txt는 이미 위치 표시가 들어 있다
            out = CLEAN_DIR / f"{source['label']}.txt"
            out.write_text(path.read_text(encoding='utf-8'), encoding='utf-8')
            print(f"{source['label']}: 직접 입력본 복사")
            continue

        body = '\n\n'.join(f'=== {where} ===\n{text}' for where, text in parts)
        (CLEAN_DIR / f"{source['label']}.txt").write_text(body, encoding='utf-8')
        print(f"{source['label']}: {len(parts)}개 위치, {len(body):,}자")


# ── 2단계: 정리본 → Chroma ───────────────────────────

def load_documents():
    from langchain_core.documents import Document

    documents = []
    for source in SOURCES:
        path = CLEAN_DIR / f"{source['label']}.txt"
        text = path.read_text(encoding='utf-8')

        # '=== 위치 ===' 표시로 나눈다: [앞부분, 위치1, 내용1, 위치2, 내용2, ...]
        pieces = MARK.split(text)
        for where, body in zip(pieces[1::2], pieces[2::2]):
            if body.strip():
                documents.append(Document(
                    page_content=body.strip(),
                    metadata={'source': source['label'], 'loc': where},
                ))
    return documents


def build_index():
    from langchain_chroma import Chroma
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    import rag

    documents = load_documents()

    # 교재 9장처럼 적당한 길이로 자른다. 위치 정보(metadata)는 조각마다 그대로 따라간다.
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    # 다시 만들 때 옛 조각이 중복으로 쌓이지 않도록 지우고 새로 만든다
    if STORE_DIR.exists():
        shutil.rmtree(STORE_DIR)

    print(f'문서 {len(documents)}개 위치 → 조각 {len(chunks)}개, 임베딩 중...')
    Chroma.from_documents(
        chunks,
        embedding=rag.get_embedding(),
        persist_directory=str(STORE_DIR),
        collection_name=rag.COLLECTION,
    )
    print('저장 완료:', STORE_DIR)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'clean':
        build_clean()
    elif command == 'index':
        build_index()
    else:
        print('사용법: python rag_build.py clean  또는  python rag_build.py index')
