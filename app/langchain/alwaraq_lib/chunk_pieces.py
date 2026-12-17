"""
OpenAI pieces: each chunk embedded with OpenAI text-embedding-3-large ("prepared" book).

The local model (windows, chunk_windows.py) matches a question to passages that
use its words or close ones. OpenAI's model also matches paraphrases, synonyms
and a question asked in another language than the book. Measured on 6 books /
74 spoken questions, right passage in the top 4: windows + keywords 49, windows
+ OpenAI pieces + keywords 58.

Each chunk is cut into PIECE_TOKENS-token pieces, a new one every STRIDE_TOKENS
(~3 per 512-token chunk), and each piece is embedded once and kept in
`alwaraq_chunk_pieces` (migrations/013). Pieces of unchanged text are copied on
a re-upload, so a book is paid for once; questions cost a few tokens each.
Cutting uses the local model's tokenizer (the same pieces as BGE-M3's
tokenizer: identical character offsets on 300/300 test chunks).

The voice search embeds each question with the same MODEL and DIMS
(alwaraq_voice config); keep them equal.
"""

import os
import time

from app.langchain.alwaraq_lib import chunk_windows

TABLE = "alwaraq_chunk_pieces"
MODEL = os.getenv("ALWARAQ_PIECES_MODEL", "text-embedding-3-large")
DIMS = int(os.getenv("ALWARAQ_PIECES_DIMS", "1024"))
PIECE_TOKENS = 250
STRIDE_TOKENS = 200
REQUEST_INPUTS = 128          # pieces per OpenAI request (~45k tokens)
REQUEST_TIMEOUT_S = 120
RETRIES = 5
PRICE_PER_M_TOKENS = 0.13     # text-embedding-3-large list price, $ per 1M tokens
# OpenAI tokens per local-tokenizer token, for estimates when tiktoken is not
# installed (measured 1.96-2.12 on Arabic books 2226, 12, 19, 94: ~1,230 OpenAI
# tokens per chunk).
OPENAI_TOKEN_RATIO = 2.0


def api_key() -> str:
    return os.getenv("OPENAI_API_KEY", "").strip()


def chunk_pieces(text: str, tokenizer) -> list[tuple[int, int, str]]:
    """(start_char, end_char, piece_text) for one chunk."""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    spans = chunk_windows.window_spans(enc["offset_mapping"], window=PIECE_TOKENS, stride=STRIDE_TOKENS)
    return [(a, b, text[a:b]) for a, b in spans if text[a:b].strip()]


class OpenAIEmbedder:
    """`encode(texts) -> vectors` in REQUEST_INPUTS-sized requests, with retries; counts tokens."""

    def __init__(self, key: str | None = None, on_batch=None):
        from openai import OpenAI

        self.client = OpenAI(api_key=key or api_key(), timeout=REQUEST_TIMEOUT_S, max_retries=0)
        self.tokens = 0
        self.on_batch = on_batch  # called with the number of texts embedded so far in this call

    def _request(self, texts: list[str]):
        for attempt in range(RETRIES):
            try:
                return self.client.embeddings.create(model=MODEL, input=texts, dimensions=DIMS)
            except Exception as e:
                if attempt == RETRIES - 1 or not _retryable(e):
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))

    def __call__(self, texts: list[str]) -> list[list[float]]:
        out = []
        for k in range(0, len(texts), REQUEST_INPUTS):
            reply = self._request(texts[k:k + REQUEST_INPUTS])
            self.tokens += int(getattr(reply.usage, "total_tokens", 0) or 0)
            out.extend(d.embedding for d in sorted(reply.data, key=lambda d: d.index))
            if self.on_batch:
                self.on_batch(min(k + REQUEST_INPUTS, len(texts)))
        return out

    @property
    def cost_usd(self) -> float:
        return round(self.tokens / 1e6 * PRICE_PER_M_TOKENS, 4)


def _retryable(e: Exception) -> bool:
    import openai

    # Out of money (spend limit or no credit) is a 429 too, but waiting does not help: stop at once.
    if getattr(e, "code", None) in ("insufficient_quota", "api_key_spend_limit_exceeded", "billing_hard_limit_reached"):
        return False
    if isinstance(e, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                      openai.InternalServerError)):
        return True
    return isinstance(e, openai.APIStatusError) and getattr(e, "status_code", 0) >= 500


def _tokenizer():
    return chunk_windows._model().tokenizer


def build_book(
    document_id: str,
    dry_run: bool = False,
    log=print,
    *,
    reuse_by_hash: dict[str, int] | None = None,
    force: bool = False,
    encode=None,
    on_plan=None,
) -> dict:
    """
    Make the book's OpenAI pieces match its current chunks (chunk_windows.build_vectors).
    `encode` defaults to an OpenAIEmbedder; the result carries the tokens it used and their cost.
    """
    tokenizer = []

    def cut(text: str):
        if not tokenizer:
            tokenizer.append(_tokenizer())
        return chunk_pieces(text, tokenizer[0])

    embedder = None
    if dry_run:
        encode = lambda texts: []  # a dry run never calls OpenAI: see estimate() for the cost
    elif encode is None:
        embedder = encode = OpenAIEmbedder()
    result = chunk_windows.build_vectors(
        document_id, TABLE, cut, encode, dry_run=dry_run, log=log,
        reuse_by_hash=reuse_by_hash, force=force, label="pieces", on_plan=on_plan,
    )
    if embedder is not None:
        result.update({"tokens": embedder.tokens, "cost_usd": embedder.cost_usd})
    result["model"] = f"{MODEL}:{DIMS}"
    return result


def _openai_token_counter():
    """len(tokens) with OpenAI's own tokenizer (cl100k_base, used by text-embedding-3), or None."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None
    return lambda text: len(enc.encode(text, disallowed_special=()))


def estimate(texts: list[str], prepared_hashes: set[str] | None = None, tokenizer=None) -> dict:
    """
    What preparing these chunk texts would cost: pieces to embed and OpenAI
    tokens / dollars, leaving out text that already has pieces (`prepared_hashes`,
    md5s from chunk_windows.snapshot(..., TABLE)).
    """
    tokenizer = tokenizer or _tokenizer()
    count = _openai_token_counter()
    prepared_hashes = prepared_hashes or set()
    pieces = tokens = reused = 0
    for text in texts:
        if chunk_windows._md5(text) in prepared_hashes:
            reused += 1
            continue
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        spans = chunk_windows.window_spans(offsets, window=PIECE_TOKENS, stride=STRIDE_TOKENS)
        pieces += len(spans)
        # tokens sent: every piece in full (overlaps are paid twice)
        if count:
            tokens += sum(count(text[a:b]) for a, b in spans)
        else:
            local = sum(min(PIECE_TOKENS, len(offsets) - i * STRIDE_TOKENS) for i in range(len(spans)))
            tokens += int(local * OPENAI_TOKEN_RATIO)
    return {
        "chunks_to_embed": len(texts) - reused,
        "chunks_reused": reused,
        "pieces": pieces,
        "tokens_estimate": tokens,
        "cost_usd_estimate": round(tokens / 1e6 * PRICE_PER_M_TOKENS, 4),
        "model": f"{MODEL}:{DIMS}",
    }
