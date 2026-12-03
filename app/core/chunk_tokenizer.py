"""本地 PDF 切块的 token 口径及原文字符边界。"""

from __future__ import annotations

from base64 import b64decode
from collections.abc import Iterator
from functools import lru_cache
from gzip import decompress
from hashlib import sha256
from pathlib import Path

DEFAULT_CHUNK_TOKENS = 512
MIN_CHUNK_TOKENS = 32
MAX_CHUNK_TOKENS = 2048
CHUNK_OVERLAP_PERCENT = 15
CHUNK_TOKENIZER = "cl100k_base"

# tiktoken 0.12.0 的 cl100k_base 预切分规则。PDF 内容一律按普通文本编码。
_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
)
_VOCAB_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"


@lru_cache(maxsize=1)
def get_chunk_tokenizer():
    from tiktoken import Encoding

    path = Path(__file__).with_name("tokenizer_data") / "cl100k_base.tiktoken.gz"
    vocab = decompress(path.read_bytes())
    if sha256(vocab).hexdigest() != _VOCAB_SHA256:
        raise ValueError("PDF 切块词表校验失败")
    ranks = {b64decode(token): int(rank) for token, rank in (
        line.split() for line in vocab.splitlines()
    )}
    return Encoding(
        CHUNK_TOKENIZER, pat_str=_PATTERN, mergeable_ranks=ranks, special_tokens={},
    )


def token_windows(text: str, max_tokens: int) -> Iterator[tuple[int, int]]:
    """切出原文的字符区间，默认 512 tokens 对应 77 tokens 的目标重叠。"""
    tokenizer = get_chunk_tokenizer()
    tokens = tokenizer.encode_ordinary(text)
    if len(tokens) <= max_tokens:
        yield 0, len(text)
        return

    # WHY: token 字节边界可能落在中文或 emoji 内，证据偏移只能指向完整字符。
    char_offsets = {0: 0}
    byte_offset = 0
    for index, char in enumerate(text, start=1):
        byte_offset += len(char.encode("utf-8"))
        char_offsets[byte_offset] = index
    boundaries = {0: 0}
    byte_offset = 0
    for index, token_bytes in enumerate(tokenizer.decode_tokens_bytes(tokens), start=1):
        byte_offset += len(token_bytes)
        if byte_offset in char_offsets:
            boundaries[index] = char_offsets[byte_offset]

    overlap = (max_tokens * CHUNK_OVERLAP_PERCENT + 50) // 100
    cursor = 0
    while cursor < len(tokens):
        stop = min(cursor + max_tokens, len(tokens))
        start = boundaries[cursor]
        # WHY: 独立编码块正文时，边界附近的分词可能变化，需校验真实块长。
        while stop not in boundaries or len(tokenizer.encode_ordinary(
            text[start:boundaries[stop]]
        )) > max_tokens:
            stop -= 1
        yield start, boundaries[stop]
        if stop == len(tokens):
            break
        cursor = max(cursor + 1, stop - overlap)
        while cursor not in boundaries:
            cursor += 1
