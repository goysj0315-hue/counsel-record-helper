# RAG 검색 (교재 9장 retriever.py와 같은 역할)
# rag_build.py로 만든 Chroma 저장소에서 질문과 가까운 문서 조각을 찾는다.

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

STORE_DIR = Path(__file__).parent / 'rag_store'
COLLECTION = 'school_guides'

# 한국어 검색 품질 때문에 교재 9장과 같은 large 모델을 쓴다
EMBED_MODEL = 'text-embedding-3-large'


def get_embedding():
    from langchain_openai import OpenAIEmbeddings

    # 한 번에 보내는 조각 수를 줄여 요청 하나가 너무 커지지 않게 한다
    return OpenAIEmbeddings(model=EMBED_MODEL, chunk_size=200)


def is_ready():
    """rag_build.py index를 실행해 저장소가 만들어졌는지"""
    return STORE_DIR.exists() and any(STORE_DIR.iterdir())


@lru_cache(maxsize=1)
def _store():
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embedding(),
        persist_directory=str(STORE_DIR),
    )


def search(query, k=5):
    """질문과 가까운 문서 조각 k개를 [{'source', 'loc', 'text'}] 형태로 돌려준다

    가장 가까운 순으로만 고르면 같은 쪽의 비슷한 조각이 겹쳐 나오므로,
    후보 20개 중에서 서로 내용이 다른 조각을 고르는 MMR 검색을 쓴다.
    """
    docs = _store().max_marginal_relevance_search(query, k=k, fetch_k=20)
    return [
        {'source': d.metadata.get('source', ''), 'loc': d.metadata.get('loc', ''), 'text': d.page_content}
        for d in docs
    ]


def check_citations(answer, refs):
    """답변에 붙은 [문서명 위치] 중 실제로 검색되지 않은 출처를 찾는다

    모델이 목차의 쪽 번호나 프롬프트 예시를 보고 출처를 지어내는 경우가 있어서,
    검색된 조각 목록과 대조해 없는 출처를 돌려준다. 예: ['학교폭력 가이드북 p.73~77']
    """
    import re

    from rag_build import SOURCES

    labels = '|'.join(re.escape(s['label']) for s in SOURCES)

    def is_found(source, loc):
        # '[해설서 p.14 학생생활지도의 범위]'처럼 위치 뒤에 설명을 덧붙인 경우도 인정한다
        # ('p.1'이 'p.14'에 잘못 맞지 않도록 위치 뒤는 끝이거나 공백이어야 한다)
        return any(
            r['source'] == source and (loc == r['loc'] or loc.startswith(r['loc'] + ' '))
            for r in refs
        )

    unknown = []
    for source, locs in re.findall(rf'\[({labels})\s*([^\]]*)\]', answer):
        # '[학교폭력 가이드북 p.77, p.81]'처럼 여러 위치를 한꺼번에 쓴 경우도 하나씩 본다
        for loc in (part.strip() for part in locs.split(',')):
            if not loc:
                unknown.append(source)
            elif not is_found(source, loc):
                unknown.append(f'{source} {loc}')
    return sorted(set(unknown))


def format_references(refs):
    """프롬프트에 넣을 참고 문서 글. 출처 표시는 [문서명 위치] 형태"""
    if not refs:
        return '(참고 문서 없음)'
    return '\n\n'.join(f"[{r['source']} {r['loc']}]\n{r['text']}" for r in refs)
