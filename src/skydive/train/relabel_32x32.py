"""VM-free batch single-step 32+32 symmetric CoT / 0-CoT relabeler (blueprint §6.1).

Given an SFT-v1 checkpoint trained with 30-50% online think-drop, evaluates each self-built
decision state directly from cached offline-ViT prefixes (zero VM startup):
  1. Empty-think arm (32 samples): force ``<think>\\n\\n</think>`` -> measure hit rate ``p_0``.
  2. CoT arm (32 samples): force ``<think>`` -> measure hit rate ``p_CoT`` & ``E[think_toks]``.
  3. Decision rule: keep CoT iff ``is_s3_exempt`` OR ``p_CoT - c > p_0`` where
     ``c = lambda_tok * E[think_toks]`` (default ``lambda_tok = 0.0025`` -> ``c ~ 0.06-0.09``).
  4. Emits exact flipped ``(script_id, step_idx)`` records for ``@farm-teacher`` to re-render
     at updated student latency before SFT-v2 clean training.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

logger = logging.getLogger(__name__)

from skydive.cache.schema import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, CacheShardReader, CachedSample
from skydive.train.swift_hooks import (
    attach_skydive_hooks,
    get_language_backbone_and_embeddings,
    scatter_offline_visual_embeds,
)


@dataclass
class DecisionTarget:
    """Ground-truth action target for one decision point in a replay script."""

    script_id: str
    step_idx: int
    prefix_end_idx: int  # Exclusive token index in sample.input_ids where model decision begins
    action_type: str  # e.g. "click", "double_click", "type", "scroll", "drag", "hotkey"
    current_has_cot: bool = True
    is_s3_exempt: bool = False
    variant_id: str = ""
    target_bbox_norm: tuple[float, float, float, float] | None = None  # (x1, y1, x2, y2) in [0, 1]
    target_point_norm: tuple[float, float] | None = None  # (x, y) in [0, 1] fallback if no bbox
    coord_tolerance: float = 0.03
    params: dict[str, Any] = field(default_factory=dict)
    coord_scale: float = 1000.0  # Native coordinate scale (set by G5, default 0-1000)


@dataclass
class ParsedAction:
    """Action parsed from a sampled ``<|act|>...<|/act|>`` completion."""

    action_type: str
    x_norm: float | None = None
    y_norm: float | None = None
    params: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""


@dataclass
class RelabelDecisionResult:
    """Symmetric 32+32 relabeling outcome for one (script_id, step_idx)."""

    script_id: str
    variant_id: str
    step_idx: int
    n_empty: int
    n_cot: int
    hits_empty: int
    hits_cot: int
    p_0: float
    p_cot: float
    mean_think_toks: float
    lambda_tok: float
    cost_c: float
    old_has_cot: bool
    new_has_cot: bool
    flipped: bool
    is_s3_exempt: bool


_ACT_BLOCK_RE = re.compile(r"<\|act\|>(.*?)<\|/act\|>", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_FUNC_CALL_RE = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*)\)\s*$", re.DOTALL)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_action_completion(
    text: str,
    *,
    coord_scale: float = 1000.0,
) -> ParsedAction | None:
    """Parse an action completion containing ``<|act|>...<|/act|>`` via canonical ``protocol.ir``.

    Delegates first to ``skydive.protocol.ir.parse_action_text`` (single canonical grammar
    supporting ``click``, ``click(x,y);type("...")``, ``select(x,y,"val")``, ``drag``, ``scroll``,
    ``key``, ``hotkey``, ``move``), with JSON / legacy function-call fallbacks.
    """
    m = _ACT_BLOCK_RE.search(text)
    body = m.group(1).strip() if m else text.strip()
    if not body:
        return None

    # 0. Canonical skydive.protocol.ir.parse_action_text() single source of truth
    try:
        from skydive.protocol.ir import CoordConfig, CoordFormat, parse_action_text

        fmt = (
            CoordFormat.NORM_1000
            if abs(coord_scale - 1000.0) < 1e-3
            else (CoordFormat.NORM_999 if abs(coord_scale - 999.0) < 1e-3 else CoordFormat.FLOAT_01)
        )
        step = parse_action_text(body, coord_config=CoordConfig(coord_format=fmt))
        return ParsedAction(
            action_type=step.action_type,
            x_norm=step.x,
            y_norm=step.y,
            params=dict(step.params),
            raw_text=body,
        )
    except Exception:
        pass

    # 1. Try JSON object format: {"action": "click", "x": 450, "y": 320, ...}
    if body.startswith("{"):
        try:
            obj = json.loads(body)
            act_type = str(obj.get("action_type") or obj.get("action") or obj.get("type") or "").lower()
            if not act_type:
                return None
            x = obj.get("x")
            y = obj.get("y")
            if x is None and "point" in obj and isinstance(obj["point"], (list, tuple)) and len(obj["point"]) >= 2:
                x, y = obj["point"][0], obj["point"][1]
            if x is None and "coordinate" in obj and isinstance(obj["coordinate"], (list, tuple)) and len(obj["coordinate"]) >= 2:
                x, y = obj["coordinate"][0], obj["coordinate"][1]
            x_norm = _normalize_coord(float(x), coord_scale) if x is not None else None
            y_norm = _normalize_coord(float(y), coord_scale) if y is not None else None
            params = {
                k: v
                for k, v in obj.items()
                if k not in ("action", "action_type", "type", "x", "y", "point", "coordinate")
            }
            return ParsedAction(
                action_type=act_type, x_norm=x_norm, y_norm=y_norm, params=params, raw_text=body
            )
        except Exception:
            pass

    # 2. Try function-call syntax: click(450, 320) or type(text="hello")
    fm = _FUNC_CALL_RE.match(body)
    if fm:
        act_type = fm.group(1).lower()
        arg_str = fm.group(2).strip()
        params: dict[str, Any] = {}
        x_norm: float | None = None
        y_norm: float | None = None

        # Extract named string/value args like text="foo" or direction="down"
        for km in re.finditer(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^,\s\)]+))', arg_str):
            k = km.group(1)
            val = km.group(2) if km.group(2) is not None else (
                km.group(3) if km.group(3) is not None else km.group(4)
            )
            params[k] = val

        if "x" in params and "y" in params:
            try:
                x_norm = _normalize_coord(float(params.pop("x")), coord_scale)
                y_norm = _normalize_coord(float(params.pop("y")), coord_scale)
            except ValueError:
                pass
        else:
            # Positional numeric coordinates
            nums = _NUM_RE.findall(re.sub(r'"[^"]*"|\'[^\']*\'', "", arg_str))
            if len(nums) >= 2 and act_type in (
                "click",
                "double_click",
                "right_click",
                "move",
                "hover",
                "drag",
                "scroll",
                "mouse_down",
                "mouse_up",
            ):
                x_norm = _normalize_coord(float(nums[0]), coord_scale)
                y_norm = _normalize_coord(float(nums[1]), coord_scale)
            # Positional single quoted string for type("abc")
            if act_type in ("type", "hotkey", "press", "key") and "text" not in params:
                qm = re.search(r'"([^"]*)"|\'([^\']*)\'', arg_str)
                if qm:
                    params["text"] = qm.group(1) if qm.group(1) is not None else qm.group(2)

        return ParsedAction(
            action_type=act_type, x_norm=x_norm, y_norm=y_norm, params=params, raw_text=body
        )

    return None


def _normalize_coord(val: float, coord_scale: float) -> float:
    if coord_scale <= 1.0:
        return val
    # If val is already in [0, 1] while coord_scale > 1, treat small fractional floats carefully
    if 0.0 <= val <= 1.0 and coord_scale > 1.0 and val != int(val):
        return val
    return val / coord_scale


def is_action_hit(pred: ParsedAction | None, target: DecisionTarget) -> bool:
    """Check whether a sampled action hits the ground-truth target (type + params + a11y box)."""
    if pred is None:
        return False
    if pred.action_type.lower() != target.action_type.lower():
        return False

    # Check non-coordinate required parameters (e.g., text, key, direction)
    for k, expected in target.params.items():
        if k in ("x", "y", "bbox", "coord_scale"):
            continue
        actual = pred.params.get(k)
        if actual is None:
            return False
        if str(actual).strip().lower() != str(expected).strip().lower():
            return False

    # Check spatial target hit against valid a11y bounding box (or fallback point tolerance)
    if target.target_bbox_norm is not None:
        if pred.x_norm is None or pred.y_norm is None:
            return False
        x1, y1, x2, y2 = target.target_bbox_norm
        return (x1 <= pred.x_norm <= x2) and (y1 <= pred.y_norm <= y2)

    if target.target_point_norm is not None:
        if pred.x_norm is None or pred.y_norm is None:
            return False
        tx, ty = target.target_point_norm
        return (
            abs(pred.x_norm - tx) <= target.coord_tolerance
            and abs(pred.y_norm - ty) <= target.coord_tolerance
        )

    return True


def decide_cot_label(
    *,
    hits_empty: int,
    n_empty: int,
    hits_cot: int,
    n_cot: int,
    mean_think_toks: float,
    lambda_tok: float = 0.0025,
    is_s3_exempt: bool = False,
) -> tuple[bool, float, float, float]:
    """Apply blueprint §6.1 symmetric rule: keep CoT iff ``is_s3_exempt`` OR ``p_CoT - c > p_0``.

    Returns:
        ``(keep_cot, p_0, p_cot, cost_c)`` where ``c = lambda_tok * mean_think_toks``.
    """
    if n_empty <= 0 or n_cot <= 0:
        raise ValueError(f"Sample counts must be positive, got n_empty={n_empty}, n_cot={n_cot}")
    p_0 = float(hits_empty) / float(n_empty)
    p_cot = float(hits_cot) / float(n_cot)
    cost_c = float(lambda_tok) * max(0.0, float(mean_think_toks))
    if is_s3_exempt:
        return True, p_0, p_cot, cost_c
    keep_cot = (p_cot - cost_c) > p_0
    return keep_cot, p_0, p_cot, cost_c


def extract_think_text(completion: str) -> str:
    m = _THINK_BLOCK_RE.search(completion)
    if m:
        return m.group(1)
    # Handle case where `<think>` was already part of the forced prompt prefix
    end_pos = completion.find("</think>")
    if end_pos != -1:
        return completion[:end_pos]
    return ""


class Symmetric32x32Relabeler:
    """VM-free single-step 32+32 relabeler running on offline-ViT cached prefixes."""

    def __init__(
        self,
        *,
        sampler_fn: Callable[[CachedSample, DecisionTarget, bool, int], list[tuple[str, int]]] | None = None,
        n_empty: int = 32,
        n_cot: int = 32,
        lambda_tok: float = 0.0025,
    ) -> None:
        """
        Args:
            sampler_fn: Callable ``(sample, target, use_cot, n_samples) -> list[(completion_text, think_tok_count)]``.
                If omitted, use ``build_hf_sampler_fn(...)`` to construct a real GPU sampler from an SFT-v1 model.
            n_empty: Number of empty-think rollouts per decision (default 32).
            n_cot: Number of CoT rollouts per decision (default 32).
            lambda_tok: Per-think-token latency penalty matching Stage-2 RL (default 0.0025 -> ~0.06-0.09).
        """
        self.sampler_fn = sampler_fn
        self.n_empty = int(n_empty)
        self.n_cot = int(n_cot)
        self.lambda_tok = float(lambda_tok)

    def relabel_decision(
        self,
        sample: CachedSample,
        target: DecisionTarget,
    ) -> RelabelDecisionResult:
        if target.is_s3_exempt:
            # S3 scheduled interruption steps MUST keep CoT and are never stripped
            return RelabelDecisionResult(
                script_id=target.script_id,
                variant_id=target.variant_id or sample.meta.variant_id,
                step_idx=target.step_idx,
                n_empty=0,
                n_cot=0,
                hits_empty=0,
                hits_cot=0,
                p_0=0.0,
                p_cot=1.0,
                mean_think_toks=0.0,
                lambda_tok=self.lambda_tok,
                cost_c=0.0,
                old_has_cot=target.current_has_cot,
                new_has_cot=True,
                flipped=not target.current_has_cot,
                is_s3_exempt=True,
            )

        if self.sampler_fn is None:
            raise RuntimeError("Symmetric32x32Relabeler requires a sampler_fn for non-exempt steps")

        empty_outputs = self.sampler_fn(sample, target, False, self.n_empty)
        cot_outputs = self.sampler_fn(sample, target, True, self.n_cot)

        hits_empty = sum(
            1
            for text, _ in empty_outputs
            if is_action_hit(
                parse_action_completion(text, coord_scale=target.coord_scale), target
            )
        )
        hits_cot = sum(
            1
            for text, _ in cot_outputs
            if is_action_hit(
                parse_action_completion(text, coord_scale=target.coord_scale), target
            )
        )
        think_lens = [int(tok_len) for _, tok_len in cot_outputs]
        mean_think = float(sum(think_lens)) / max(1, len(think_lens))

        new_has_cot, p_0, p_cot, cost_c = decide_cot_label(
            hits_empty=hits_empty,
            n_empty=len(empty_outputs),
            hits_cot=hits_cot,
            n_cot=len(cot_outputs),
            mean_think_toks=mean_think,
            lambda_tok=self.lambda_tok,
            is_s3_exempt=False,
        )

        return RelabelDecisionResult(
            script_id=target.script_id,
            variant_id=target.variant_id or sample.meta.variant_id,
            step_idx=target.step_idx,
            n_empty=len(empty_outputs),
            n_cot=len(cot_outputs),
            hits_empty=hits_empty,
            hits_cot=hits_cot,
            p_0=p_0,
            p_cot=p_cot,
            mean_think_toks=mean_think,
            lambda_tok=self.lambda_tok,
            cost_c=cost_c,
            old_has_cot=target.current_has_cot,
            new_has_cot=new_has_cot,
            flipped=(new_has_cot != target.current_has_cot),
            is_s3_exempt=False,
        )

    def run_all(
        self,
        decisions: Sequence[tuple[CachedSample, DecisionTarget]],
        *,
        output_dir: str | Path | None = None,
        log_every: int = 25,
    ) -> dict[str, Any]:
        """Run 32+32 relabeling over all decision states and write flipped list for @farm-teacher."""
        t0 = time.time()
        results: list[RelabelDecisionResult] = []
        n_total = len(decisions)
        for idx, (sample, target) in enumerate(decisions, start=1):
            results.append(self.relabel_decision(sample, target))
            if log_every > 0 and (idx % log_every == 0 or idx == n_total):
                n_flip = sum(1 for r in results if r.flipped)
                n_zero = sum(1 for r in results if not r.new_has_cot)
                non_ex = [r for r in results if not r.is_s3_exempt]
                mean_p0 = sum(r.p_0 for r in non_ex) / max(1, len(non_ex))
                mean_pcot = sum(r.p_cot for r in non_ex) / max(1, len(non_ex))
                elapsed = time.time() - t0
                rate = idx / max(1e-6, elapsed)
                logger.info(
                    "relabel_32x32 %d/%d (%.2f dec/s, %.1fs) | p_0=%.3f p_cot=%.3f | zero_cot=%d (%.1f%%) flips=%d",
                    idx,
                    n_total,
                    rate,
                    elapsed,
                    mean_p0,
                    mean_pcot,
                    n_zero,
                    100.0 * n_zero / max(1, len(results)),
                    n_flip,
                )

        flipped_steps = [
            {
                "script_id": r.script_id,
                "variant_id": r.variant_id,
                "step_idx": r.step_idx,
                "old_has_cot": r.old_has_cot,
                "new_has_cot": r.new_has_cot,
                "new_use_cot": r.new_has_cot,
                "new_expected_tokens": (int(round(r.mean_think_toks)) + 18) if r.new_has_cot else 18,
                "p_0": r.p_0,
                "p_cot": r.p_cot,
                "cost_c": r.cost_c,
                "mean_think_toks": r.mean_think_toks,
            }
            for r in results
            if r.flipped
        ]
        flipped_scripts = sorted({item["script_id"] for item in flipped_steps})
        kept_cot = sum(1 for r in results if r.new_has_cot)
        summary = {
            "total_decisions": len(results),
            "kept_cot_count": kept_cot,
            "zero_cot_count": len(results) - kept_cot,
            "zero_cot_ratio": (len(results) - kept_cot) / max(1, len(results)),
            "flipped_step_count": len(flipped_steps),
            "flipped_script_count": len(flipped_scripts),
            "flipped_steps": flipped_steps,
            "flipped_scripts": flipped_scripts,
        }

        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            _atomic_write_jsonl(out / "relabel_all.jsonl", [asdict(r) for r in results])
            _atomic_write_jsonl(out / "flipped_steps.jsonl", flipped_steps)
            _atomic_write_json(out / "relabel_summary.json", summary)

        return summary


def build_hf_sampler_fn(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    device: torch.device | str = "cuda",
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_new_tokens_empty: int = 36,
    max_new_tokens_cot: int = 96,
    batch_size: int = 32,
    empty_think_prefix: str = "<think>\n\n</think>",
    cot_think_prefix: str = "<think>",
    video_token_id: int = VIDEO_TOKEN_ID,
    image_token_id: int = IMAGE_TOKEN_ID,
) -> Callable[[CachedSample, DecisionTarget, bool, int], list[tuple[str, int]]]:
    """Construct a GPU batched sampler using cached offline-ViT prefixes + Hook 1/2."""
    dev = torch.device(device)
    if dev.type == "cuda" and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        # Avoid ~87ms/step cuDNN SDPA plan rebuild on incremental +1 kv_len (Stage 0 G4 finding #133)
        torch.backends.cuda.enable_cudnn_sdp(False)
    hooks = attach_skydive_hooks(model, drop_visual=True, drop_mtp=True, strict_4d_position_ids=True)
    _, embed_tokens = get_language_backbone_and_embeddings(model)
    model.eval()

    empty_prefix_ids = tokenizer.encode(empty_think_prefix, add_special_tokens=False)
    cot_prefix_ids = tokenizer.encode(cot_think_prefix, add_special_tokens=False)
    act_end_id = tokenizer.convert_tokens_to_ids("<|/act|>")
    eos_ids = [tid for tid in (tokenizer.eos_token_id, act_end_id) if tid is not None and tid >= 0]
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    # Token IDs that represent an immediate empty-think exit after `<think>` (e.g., `\n\n`, `\n`, `</think>`)
    forbid_first_cot_ids = sorted(
        {
            tid
            for tid in (
                [think_end_id]
                + tokenizer.encode("\n\n", add_special_tokens=False)
                + tokenizer.encode("\n", add_special_tokens=False)
            )
            if tid is not None and tid >= 0
        }
    )

    class _ForbidEmptyThinkFirstStep:
        """Mask immediate empty-think tokens (`\\n\\n`, `\\n`, `</think>`) ONLY at decode step 0 of CoT arm."""

        def __init__(self, banned_ids: list[int]) -> None:
            self.banned_ids = banned_ids
            self._called = False

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            if not self._called and self.banned_ids:
                self._called = True
                scores[:, self.banned_ids] = float("-inf")
            return scores

    @torch.inference_mode()
    def _sample(
        sample: CachedSample,
        target: DecisionTarget,
        use_cot: bool,
        n_samples: int,
    ) -> list[tuple[str, int]]:
        L_pre = int(target.prefix_end_idx)
        prefix_ids = sample.input_ids[:L_pre]
        prefix_pos = sample.position_ids[:, :L_pre]
        n_vis_pre = int(
            ((prefix_ids == video_token_id) | (prefix_ids == image_token_id)).sum().item()
        )
        prefix_vis = sample.visual_embeds[:n_vis_pre]

        forced = torch.tensor(
            cot_prefix_ids if use_cot else empty_prefix_ids, dtype=torch.int64
        )
        f_len = int(forced.shape[0])
        full_ids = torch.cat([prefix_ids, forced], dim=0).unsqueeze(0).to(dev)
        if L_pre > 0:
            last_1d = int(prefix_pos[0, -1].item()) + 1
            last_s = int(prefix_pos[1, -1].item()) + 1
        else:
            last_1d = 0
            last_s = 0
        offs = torch.arange(f_len, dtype=torch.int64)
        forced_pos = torch.stack(
            [last_1d + offs, last_s + offs, last_s + offs, last_s + offs], dim=0
        )
        full_pos = torch.cat([prefix_pos, forced_pos], dim=1).unsqueeze(1).to(dev)  # [4, 1, L]

        base_embeds = scatter_offline_visual_embeds(
            input_ids=full_ids,
            visual_embeds=prefix_vis.to(dev),
            embed_tokens=embed_tokens,
            video_token_id=video_token_id,
            image_token_id=image_token_id,
        )

        max_new = max_new_tokens_cot if use_cot else max_new_tokens_empty
        outputs: list[tuple[str, int]] = []
        remaining = n_samples
        while remaining > 0:
            cur_b = min(batch_size, remaining)
            rep_embeds = base_embeds.expand(cur_b, -1, -1).contiguous()
            rep_pos = full_pos.expand(-1, cur_b, -1).contiguous()
            attn_mask = torch.ones((cur_b, rep_embeds.shape[1]), dtype=torch.long, device=dev)

            gen_kwargs: dict[str, Any] = dict(
                inputs_embeds=rep_embeds,
                attention_mask=attn_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new,
                eos_token_id=eos_ids if eos_ids else None,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            if use_cot and forbid_first_cot_ids:
                from transformers import LogitsProcessorList

                gen_kwargs["logits_processor"] = LogitsProcessorList(
                    [_ForbidEmptyThinkFirstStep(forbid_first_cot_ids)]
                )

            with hooks.position_hook.bind_position_ids(rep_pos):
                gen = model.generate(**gen_kwargs)

            for row in gen:
                text = tokenizer.decode(row.tolist(), skip_special_tokens=False)
                if use_cot:
                    think_str = extract_think_text(text)
                    think_toks = len(tokenizer.encode(think_str, add_special_tokens=False)) if think_str else 0
                else:
                    think_toks = 0
                outputs.append((text, think_toks))
            remaining -= cur_b

        return outputs

    return _sample


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.parent / f".{path.name}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _atomic_write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    tmp = path.parent / f".{path.name}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def extract_decision_targets_from_sample(
    sample: CachedSample,
    *,
    tokenizer: Any | None = None,
    fallback_from_supervised: bool = False,
) -> list[DecisionTarget]:
    """Read structured decision targets stored in ``sample.meta.extra['decision_targets']``.

    When ``fallback_from_supervised=True`` and no explicit targets exist (e.g., Phase 2
    ShowUI-pi smoke cache), synthesizes a target from the first supervised ``<|act|>...<|/act|>``
    span in ``sample.input_ids`` so ``relabel_32x32.py`` can be smoke-tested end-to-end.
    """
    raw_targets = sample.meta.extra.get("decision_targets", [])
    out: list[DecisionTarget] = []
    for item in raw_targets:
        bbox = item.get("target_bbox_norm")
        pt = item.get("target_point_norm")
        out.append(
            DecisionTarget(
                script_id=str(item.get("script_id", sample.meta.script_id)),
                variant_id=str(item.get("variant_id", sample.meta.variant_id)),
                step_idx=int(item["step_idx"]),
                prefix_end_idx=int(item["prefix_end_idx"]),
                action_type=str(item["action_type"]),
                current_has_cot=bool(item.get("current_has_cot", True)),
                is_s3_exempt=bool(item.get("is_s3_exempt", False)),
                target_bbox_norm=tuple(float(v) for v in bbox) if bbox is not None else None,
                target_point_norm=tuple(float(v) for v in pt) if pt is not None else None,
                coord_tolerance=float(item.get("coord_tolerance", 0.03)),
                params=dict(item.get("params", {})),
                coord_scale=float(item.get("coord_scale", 1000.0)),
            )
        )
    if out or not fallback_from_supervised or tokenizer is None:
        return out

    sup_indices = torch.nonzero(sample.loss_weights > 0.0, as_tuple=False).squeeze(-1).tolist()
    if not sup_indices:
        return out
    first_sup = int(sup_indices[0])
    sup_text = tokenizer.decode(sample.input_ids[first_sup:].tolist(), skip_special_tokens=False)
    parsed = parse_action_completion(sup_text, coord_scale=1000.0)
    if parsed is not None:
        pt = (parsed.x_norm, parsed.y_norm) if (parsed.x_norm is not None and parsed.y_norm is not None) else None
        out.append(
            DecisionTarget(
                script_id=sample.meta.script_id or sample.meta.sample_id,
                variant_id=sample.meta.variant_id,
                step_idx=0,
                prefix_end_idx=first_sup,
                action_type=parsed.action_type,
                current_has_cot=bool(sample.meta.think_spans),
                is_s3_exempt=sample.meta.is_s3_fork,
                target_point_norm=pt,
                coord_tolerance=0.05,
                params=dict(parsed.params),
                coord_scale=1000.0,
            )
        )
    return out


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="VM-free 32+32 symmetric CoT/0-CoT relabeler")
    parser.add_argument("--model-path", required=True, help="Path to SFT-v1 checkpoint")
    parser.add_argument("--cache-dirs", nargs="+", required=True, help="Cached bucket dirs")
    parser.add_argument("--output-dir", required=True, help="Directory for flipped_steps.jsonl & summary")
    parser.add_argument("--n-empty", type=int, default=32)
    parser.add_argument("--n-cot", type=int, default=32)
    parser.add_argument("--lambda-tok", type=float, default=0.0025)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-decisions", type=int, default=None)
    parser.add_argument("--fallback-from-supervised", action="store_true")
    parser.add_argument("--allow-research-only", action="store_true")
    parser.add_argument("--skip-oversample", action="store_true", help="Skip _os* S3 oversample copies")
    parser.add_argument(
        "--dedup-script-step",
        action="store_true",
        help="Evaluate one canonical variant per (script_id, step_idx) before sharding across ranks",
    )
    parser.add_argument(
        "--only-has-cot",
        action="store_true",
        help="Evaluate only non-S3 states that currently have CoT (old_has_cot=True)",
    )
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--shard-world-size", type=int, default=1)
    args = parser.parse_args(argv)

    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from skydive.protocol.tokens import bind_protocol_tokens

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    attn_impl = "sdpa"
    try:
        import flash_attn  # noqa: F401

        attn_impl = "flash_attention_2"
    except ImportError:
        pass
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        use_kernels=False,
        trust_remote_code=True,
    ).to("cuda")
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 248320))
    bind_protocol_tokens(tokenizer, model_vocab_size=vocab_size)

    reader = CacheShardReader(
        args.cache_dirs, allow_research_only=args.allow_research_only
    )
    decisions: list[tuple[CachedSample, DecisionTarget]] = []
    if args.dedup_script_step or args.skip_oversample or args.only_has_cot:
        # Build deterministic deduplicated (sample_idx, target) list from metadata first,
        # then shard evenly across (shard_rank, shard_world_size) so GPU ranks stay balanced!
        candidate_refs: list[tuple[int, int]] = []
        seen_keys: set[tuple[str, int]] = set()
        for idx in range(len(reader)):
            meta = reader.get_meta(idx)
            if args.skip_oversample and "_os" in meta.sample_id:
                continue
            raw_targets = meta.extra.get("decision_targets", [])
            for t_i, item in enumerate(raw_targets):
                if args.only_has_cot:
                    if bool(item.get("is_s3_exempt", False)) or not bool(
                        item.get("current_has_cot", False)
                    ):
                        continue
                if args.dedup_script_step:
                    key = (str(item.get("script_id", meta.script_id)), int(item["step_idx"]))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                candidate_refs.append((idx, t_i))
        sharded_refs = candidate_refs[args.shard_rank :: args.shard_world_size]
        if args.max_decisions is not None:
            sharded_refs = sharded_refs[: args.max_decisions]
        # Group by sample_idx so each shard tensor is loaded at most once per sample
        by_sample: dict[int, list[int]] = {}
        for s_idx, t_i in sharded_refs:
            by_sample.setdefault(s_idx, []).append(t_i)
        for s_idx, t_indices in by_sample.items():
            sample = reader[s_idx]
            all_targets = extract_decision_targets_from_sample(
                sample,
                tokenizer=tokenizer,
                fallback_from_supervised=args.fallback_from_supervised,
            )
            for t_i in t_indices:
                if t_i < len(all_targets):
                    decisions.append((sample, all_targets[t_i]))
    else:
        for idx in range(args.shard_rank, len(reader), args.shard_world_size):
            sample = reader[idx]
            for tgt in extract_decision_targets_from_sample(
                sample,
                tokenizer=tokenizer,
                fallback_from_supervised=args.fallback_from_supervised,
            ):
                decisions.append((sample, tgt))
                if args.max_decisions is not None and len(decisions) >= args.max_decisions:
                    break
            if args.max_decisions is not None and len(decisions) >= args.max_decisions:
                break

    logger.info(
        "Rank %d/%d: evaluating %d decision targets (n_empty=%d, n_cot=%d, batch_size=%d)",
        args.shard_rank,
        args.shard_world_size,
        len(decisions),
        args.n_empty,
        args.n_cot,
        args.batch_size,
    )

    sampler_fn = build_hf_sampler_fn(
        model, tokenizer, device="cuda", batch_size=args.batch_size
    )
    relabeler = Symmetric32x32Relabeler(
        sampler_fn=sampler_fn,
        n_empty=args.n_empty,
        n_cot=args.n_cot,
        lambda_tok=args.lambda_tok,
    )
    summary = relabeler.run_all(decisions, output_dir=args.output_dir)
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, indent=2))


if __name__ == "__main__":
    main()
