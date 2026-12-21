"""Skydive protocol token definitions and zero-resize tail-slot binding.

Blueprint §4.2 invariants:
- Reuse Qwen3.5 / Qwen4 native multimodal IDs unchanged:
    VISION_START_ID = 248053  (<|vision_start|>)
    VISION_END_ID   = 248054  (<|vision_end|>)
    IMAGE_TOKEN_ID  = 248056  (<|image_pad|>, Bucket 3 static single-turn ONLY)
    VIDEO_TOKEN_ID  = 248057  (<|video_pad|>, ALL streaming ticks with <t.t seconds>)
- Bind exactly 8 protocol control tokens into unused tail slots of the existing
  vocabulary/embedding table WITHOUT ever expanding vocab/embedding shape:
    <|say|>, <|/say|>, <|act|>, <|/act|>, <note>, </note>, <|wait|>, <|sleep|>
- Explicitly forbid deprecated/rejected tokens:
    <|noop|>, <|yield|>, <|abort|>, <|mv|>
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import torch

# Native Qwen3.5 / Qwen4 multimodal special token IDs (immutable).
VISION_START_ID: int = 248053
VISION_END_ID: int = 248054
IMAGE_TOKEN_ID: int = 248056
VIDEO_TOKEN_ID: int = 248057

VISION_START_TOKEN: str = "<|vision_start|>"
VISION_END_TOKEN: str = "<|vision_end|>"
IMAGE_PAD_TOKEN: str = "<|image_pad|>"
VIDEO_PAD_TOKEN: str = "<|video_pad|>"
THINK_START_TOKEN: str = "<think>"
THINK_END_TOKEN: str = "</think>"

# Default Qwen3.5 / Qwen4 model embedding table size (padded tail slots exist beyond tokenizer len).
DEFAULT_QWEN_VOCAB_SIZE: int = 248320

# The exact 8 Skydive protocol control tokens.
SAY_START: str = "<|say|>"
SAY_END: str = "<|/say|>"
ACT_START: str = "<|act|>"
ACT_END: str = "<|/act|>"
NOTE_START: str = "<note>"
NOTE_END: str = "</note>"
WAIT_TOKEN: str = "<|wait|>"
SLEEP_TOKEN: str = "<|sleep|>"

PROTOCOL_TOKENS: Tuple[str, ...] = (
    SAY_START,
    SAY_END,
    ACT_START,
    ACT_END,
    NOTE_START,
    NOTE_END,
    WAIT_TOKEN,
    SLEEP_TOKEN,
)

# Red-team banned control tokens (Blueprint §3 & §4.2).
FORBIDDEN_TOKENS: Tuple[str, ...] = (
    "<|noop|>",
    "<|yield|>",
    "<|abort|>",
    "<|mv|>",
)


@dataclass(frozen=True)
class ProtocolTokens:
    """Resolved token IDs for the Skydive full-duplex protocol."""

    say_start_id: int
    say_end_id: int
    act_start_id: int
    act_end_id: int
    note_start_id: int
    note_end_id: int
    wait_id: int
    sleep_id: int
    pad_align_id: int
    vocab_size: int
    vision_start_id: int = VISION_START_ID
    vision_end_id: int = VISION_END_ID
    image_token_id: int = IMAGE_TOKEN_ID
    video_token_id: int = VIDEO_TOKEN_ID
    think_start_id: Optional[int] = None
    think_end_id: Optional[int] = None

    @property
    def protocol_token_ids(self) -> Tuple[int, ...]:
        """Tuple of the 8 protocol control token IDs in canonical order."""
        return (
            self.say_start_id,
            self.say_end_id,
            self.act_start_id,
            self.act_end_id,
            self.note_start_id,
            self.note_end_id,
            self.wait_id,
            self.sleep_id,
        )

    @property
    def token_to_id(self) -> Dict[str, int]:
        return dict(zip(PROTOCOL_TOKENS, self.protocol_token_ids))

    @property
    def id_to_token(self) -> Dict[int, str]:
        return dict(zip(self.protocol_token_ids, PROTOCOL_TOKENS))

    def validate(self) -> None:
        ids = self.protocol_token_ids
        if len(ids) != 8:
            raise ValueError(f"Expected 8 protocol tokens, got {len(ids)}")
        if len(set(ids)) != 8:
            raise ValueError(f"Protocol token IDs must be unique, got {ids}")
        native_visual = {
            self.vision_start_id,
            self.vision_end_id,
            self.image_token_id,
            self.video_token_id,
        }
        for tid in ids:
            if not (0 <= tid < self.vocab_size):
                raise ValueError(
                    f"Protocol token ID {tid} out of bounds for vocab_size={self.vocab_size}; "
                    "never expand vocab/embedding shape!"
                )
            if tid in native_visual:
                raise ValueError(f"Protocol token ID {tid} collides with native visual token ID")
        if self.vision_start_id != VISION_START_ID:
            raise ValueError(f"VISION_START_ID must be {VISION_START_ID}, got {self.vision_start_id}")
        if self.vision_end_id != VISION_END_ID:
            raise ValueError(f"VISION_END_ID must be {VISION_END_ID}, got {self.vision_end_id}")
        if self.image_token_id != IMAGE_TOKEN_ID:
            raise ValueError(f"IMAGE_TOKEN_ID must be {IMAGE_TOKEN_ID}, got {self.image_token_id}")
        if self.video_token_id != VIDEO_TOKEN_ID:
            raise ValueError(f"VIDEO_TOKEN_ID must be {VIDEO_TOKEN_ID}, got {self.video_token_id}")


def assert_no_forbidden_tokens(tokens: Iterable[str]) -> None:
    """Raise ValueError if any red-team forbidden token is present."""
    present = [t for t in tokens if t in FORBIDDEN_TOKENS]
    if present:
        raise ValueError(f"Forbidden protocol tokens detected: {present}")


def get_single_whitespace_pad_id(
    tokenizer: Any,
    candidates: Sequence[str] = ("\n", " "),
) -> int:
    """Return a verified single-token whitespace/newline ID for pre-timestamp mod-4 alignment."""
    for text in candidates:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    raise ValueError(
        f"Tokenizer cannot encode any of {candidates!r} as a single token for mod-4 alignment."
    )


def _lookup_token_id(tokenizer: Any, token: str) -> Optional[int]:
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if token in vocab:
        return int(vocab[token])
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        tid = tokenizer.convert_tokens_to_ids(token)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if isinstance(tid, int) and tid >= 0 and tid != unk_id:
            # Verify round-trip so unknown tokens returning an integer don't slip through.
            if hasattr(tokenizer, "convert_ids_to_tokens"):
                if tokenizer.convert_ids_to_tokens(tid) == token:
                    return int(tid)
            else:
                return int(tid)
    return None


def _bind_qwen4_reserved_slots(
    tokenizer: Any,
    missing_tokens: Sequence[str],
    model_vocab_size: int,
) -> bool:
    """In-place bind protocol tokens into `<|reserved_token_*|>` slots (e.g. `Qwen4Tokenizer`).

    Returns True if bound in-place without expanding vocab, False if tokenizer is not a
    reserved-slot tiktoken tokenizer.
    """
    special_tokens = getattr(tokenizer, "special_tokens", None)
    tiktoken_model = getattr(tokenizer, "model", None)
    decoder = getattr(tokenizer, "decoder", None)
    encoder = getattr(tokenizer, "encoder", None)
    byte_encoder = getattr(tokenizer, "byte_encoder", None)
    if not (
        isinstance(special_tokens, dict)
        and isinstance(decoder, dict)
        and isinstance(encoder, dict)
        and tiktoken_model is not None
        and hasattr(tiktoken_model, "_mergeable_ranks")
    ):
        return False

    reserved = sorted(
        (int(tid), name)
        for name, tid in special_tokens.items()
        if isinstance(name, str)
        and name.startswith("<|reserved_token_")
        and name.endswith("|>")
        and 0 <= int(tid) < model_vocab_size
    )
    if len(reserved) < len(missing_tokens):
        return False

    import tiktoken

    for tok, (tid, old_name) in zip(missing_tokens, reserved):
        special_tokens.pop(old_name, None)
        special_tokens[tok] = tid
        old_dec = decoder.get(tid)
        if old_dec is not None:
            encoder.pop(old_dec, None)
        raw_bytes = tok.encode("utf-8")
        dec_str = (
            "".join(byte_encoder[b] for b in raw_bytes)
            if isinstance(byte_encoder, dict)
            else tok
        )
        decoder[tid] = dec_str
        encoder[dec_str] = tid

    tokenizer.model = tiktoken.Encoding(
        name=getattr(tiktoken_model, "name", "qwen4_skydive"),
        pat_str=getattr(tokenizer, "pat_str", tiktoken_model._pat_str),
        mergeable_ranks=tiktoken_model._mergeable_ranks,
        special_tokens=special_tokens,
    )
    if hasattr(tokenizer, "_added_tokens_decoder") and hasattr(tokenizer, "_added_tokens_encoder"):
        try:
            from tokenizers import AddedToken

            for tok in missing_tokens:
                tid = special_tokens[tok]
                at = AddedToken(tok, special=True, normalized=False, lstrip=False, rstrip=False)
                tokenizer._added_tokens_decoder[tid] = at
                tokenizer._added_tokens_encoder[tok] = tid
        except Exception:
            pass
    if hasattr(tokenizer, "_update_trie"):
        try:
            tokenizer._update_trie()
        except Exception:
            pass
    if hasattr(tokenizer, "all_special_ids_set"):
        tokenizer.all_special_ids_set = set(tokenizer.all_special_ids) | {
            special_tokens[t] for t in missing_tokens
        }
    return True


def bind_protocol_tokens(
    tokenizer: Any,
    model_vocab_size: int = DEFAULT_QWEN_VOCAB_SIZE,
    tail_slot_ids: Optional[Sequence[int]] = None,
    verify_native_vision_ids: bool = True,
) -> ProtocolTokens:
    """Bind the 8 Skydive protocol tokens into unused tail slots without resizing embeddings.

    Strategy:
    1. Reject any attempt to register forbidden tokens (`<|noop|>`, `<|yield|>`, `<|abort|>`, `<|mv|>`).
    2. If the tokenizer already has all 8 protocol tokens registered and within `model_vocab_size`,
       reuse them idempotently.
    3. Otherwise, bind into unused tail slots `< model_vocab_size`:
       - If `tail_slot_ids` is supplied (or tokenizer exposes a `bind_tail_slot` API), use those exact IDs.
       - For standard HF `PreTrainedTokenizerFast` (e.g., Qwen3.5 / Qwen4 where `len(tokenizer)` is
         ~248077 and `model.config.vocab_size == 248320`), `add_special_tokens` allocates the next
         unused tail slots `[len_before .. len_before + 7]`, which remain strictly `< model_vocab_size`
         so `model.resize_token_embeddings` is NEVER called.
    4. Verify `len(tokenizer) <= model_vocab_size` so vocab shape never expands.
    """
    existing_vocab: Dict[str, int] = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}

    # Check that none of the forbidden tokens were mistakenly added as custom special tokens.
    existing_specials = set(getattr(tokenizer, "additional_special_tokens", []) or [])
    assert_no_forbidden_tokens(existing_specials)

    if verify_native_vision_ids:
        for tok_str, expected_id in (
            (VISION_START_TOKEN, VISION_START_ID),
            (VISION_END_TOKEN, VISION_END_ID),
            (IMAGE_PAD_TOKEN, IMAGE_TOKEN_ID),
            (VIDEO_PAD_TOKEN, VIDEO_TOKEN_ID),
        ):
            found = _lookup_token_id(tokenizer, tok_str)
            if found is not None and found != expected_id:
                raise ValueError(
                    f"Tokenizer maps {tok_str} to {found}, expected Qwen native ID {expected_id}"
                )

    missing = [tok for tok in PROTOCOL_TOKENS if _lookup_token_id(tokenizer, tok) is None]

    if missing:
        if tail_slot_ids is not None:
            if len(tail_slot_ids) != len(PROTOCOL_TOKENS):
                raise ValueError(f"tail_slot_ids must have length {len(PROTOCOL_TOKENS)}")
            used_ids = set(existing_vocab.values())
            for tok, tid in zip(PROTOCOL_TOKENS, tail_slot_ids):
                if _lookup_token_id(tokenizer, tok) is not None:
                    continue
                if tid in used_ids:
                    raise ValueError(f"Requested tail slot ID {tid} is already in use")
                if not (0 <= tid < model_vocab_size):
                    raise ValueError(f"Requested tail slot ID {tid} >= model_vocab_size={model_vocab_size}")
                if hasattr(tokenizer, "bind_tail_slot"):
                    tokenizer.bind_tail_slot(tok, int(tid))
                else:
                    raise TypeError(
                        "Tokenizer does not support explicit slot binding via bind_tail_slot(); "
                        "omit tail_slot_ids to use standard unused tail allocation."
                    )
        else:
            current_len = len(tokenizer)
            if current_len + len(missing) > model_vocab_size:
                if not _bind_qwen4_reserved_slots(tokenizer, missing, model_vocab_size):
                    raise ValueError(
                        f"Cannot bind {len(missing)} protocol tokens without expanding vocab: "
                        f"len(tokenizer)={current_len} + {len(missing)} > model_vocab_size={model_vocab_size}"
                    )
            else:
                existing_additional = list(getattr(tokenizer, "additional_special_tokens", []) or [])
                new_additional = existing_additional + [t for t in missing if t not in existing_additional]
                tokenizer.add_special_tokens({"additional_special_tokens": new_additional})

    if len(tokenizer) > model_vocab_size:
        raise ValueError(
            f"Tokenizer length {len(tokenizer)} exceeds model_vocab_size={model_vocab_size}; "
            "vocab shape expansion is strictly forbidden!"
        )

    resolved: List[int] = []
    for tok in PROTOCOL_TOKENS:
        tid = _lookup_token_id(tokenizer, tok)
        if tid is None:
            raise RuntimeError(f"Failed to resolve bound protocol token {tok!r}")
        resolved.append(tid)

    pad_align_id = get_single_whitespace_pad_id(tokenizer)
    think_start_id = _lookup_token_id(tokenizer, THINK_START_TOKEN)
    think_end_id = _lookup_token_id(tokenizer, THINK_END_TOKEN)

    bindings = ProtocolTokens(
        say_start_id=resolved[0],
        say_end_id=resolved[1],
        act_start_id=resolved[2],
        act_end_id=resolved[3],
        note_start_id=resolved[4],
        note_end_id=resolved[5],
        wait_id=resolved[6],
        sleep_id=resolved[7],
        pad_align_id=pad_align_id,
        vocab_size=model_vocab_size,
        think_start_id=think_start_id,
        think_end_id=think_end_id,
    )
    bindings.validate()
    return bindings


def build_protocol_grad_mask(
    protocol_tokens: ProtocolTokens,
    vocab_size: Optional[int] = None,
    device: Optional[Any] = None,
) -> "torch.Tensor":
    """Return a 1D bool mask `[vocab_size]` that is True ONLY on the 8 protocol token rows.

    Used by SFT Hook 4 (partial embedding / lm_head gradient masking for MoE+LoRA mode).
    """
    import torch

    vsize = vocab_size if vocab_size is not None else protocol_tokens.vocab_size
    mask = torch.zeros(vsize, dtype=torch.bool, device=device)
    for tid in protocol_tokens.protocol_token_ids:
        mask[tid] = True
    return mask
