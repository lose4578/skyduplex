"""Unit tests for Skydive open-source dataset cleaners, dedup, and Batch-0 mixer."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from skydive.datasets.agentnet import (  # noqa: E402
    FORBIDDEN_STREAMING_MARKERS,
    assert_non_streaming_isolated,
    clean_agentnet_ubuntu,
    format_tool_call_response,
)
from skydive.datasets.batch0_mixer import (  # noqa: E402
    BATCH0_TOTAL_TOKENS,
    build_batch0_manifest,
    write_batch0_manifests,
)
from skydive.datasets.dedup import (  # noqa: E402
    IMAGE_TOKEN_ID,
    OSWorldInstructionDeduper,
    OSWorldTask,
    assert_isolated_path,
    build_video_dedup_index,
    make_wait_schedule_ms,
    normalize_instruction,
    smart_resize_128x32,
)
from skydive.datasets.onestreamer import (  # noqa: E402
    ALLOWED_EVENT_TYPES,
    assign_bitrate_and_gop,
    binary_search_onset_ms,
    classify_event_type,
    is_excluded_source,
    load_onestreamer_manifests,
    make_muze_vision_judge,
    map_candidates_to_tars,
    pair_stratified_wait_negatives,
    synthesize_positive_sequence,
    two_sided_predictability_filter,
    CandidateEvent,
    wait_duration_stratum,
)
from skydive.datasets.replay_vqa import sample_pixmo_docs  # noqa: E402
from skydive.datasets.showui_pi import convert_episode_rows  # noqa: E402


def _png_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Physical isolation & geometry helpers
# ---------------------------------------------------------------------------
def test_physical_isolation_enforcement(tmp_path: Path) -> None:
    clean_p = tmp_path / "clean" / "bucket3_agentnet"
    res_p = tmp_path / "research_only" / "bucket2_onestreamer"
    assert assert_isolated_path(clean_p, "clean") == clean_p
    assert assert_isolated_path(res_p, "research_only") == res_p

    with pytest.raises(ValueError, match="isolation violation"):
        assert_isolated_path(clean_p, "research_only")
    with pytest.raises(ValueError, match="isolation violation"):
        assert_isolated_path(res_p, "clean")
    with pytest.raises(ValueError, match="isolation violation"):
        assert_isolated_path(tmp_path / "mixed_dir", "clean")


def test_smart_resize_128x32_alignment() -> None:
    for w, h in ((1920, 1080), (1280, 720), (1024, 576), (640, 360), (1440, 900), (720, 1280)):
        rw, rh = smart_resize_128x32(w, h)
        assert rw % 128 == 0, f"width {rw} not divisible by 128 for {(w, h)}"
        assert rh % 32 == 0, f"height {rh} not divisible by 32 for {(w, h)}"
        assert rw > 0 and rh > 0


def test_backoff_wait_schedule() -> None:
    ticks = make_wait_schedule_ms(0, 10_000)
    # 250, +500=750, +1000=1750, +2000=3750, +4000=7750 (<10000)
    assert ticks == [250, 750, 1750, 3750, 7750]
    assert make_wait_schedule_ms(1000, 1200) == []


# ---------------------------------------------------------------------------
# OVO-Bench + StreamingBench dedup & OSWorld 368-task dedup
# ---------------------------------------------------------------------------
def test_ovo_bench_and_streamingbench_dedup(tmp_path: Path) -> None:
    dedup_dir = tmp_path / "dedup"
    sb_dir = dedup_dir / "streaming_bench"
    sb_dir.mkdir(parents=True)

    ovo_data = [
        {"video": "Ego4D/clips/12345678-1234-1234-1234-1234567890ab.mp4"},
        {"video": "COIN/video_abc123.mp4"},
        {"video": "THUMOS/video_test_0000042.mp4"},
    ]
    (dedup_dir / "ovo_bench_new.json").write_text(json.dumps(ovo_data), encoding="utf-8")

    (sb_dir / "real_time_qa.csv").write_text(
        "id,question\nsample_0_1,What happened?\nsample_0_2,Count objects.\n",
        encoding="utf-8",
    )

    idx = build_video_dedup_index(dedup_dir)
    # Exact clip ID / _fps4 suffix normalization
    hit, reason = idx.check_overlap("COIN/video_abc123_fps4.mp4")
    assert hit and "ovo_bench" in reason
    # UUID match inside nested path with extra prefix/suffix
    hit2, reason2 = idx.check_overlap("Ego4D/raw/clip_12345678-1234-1234-1234-1234567890ab_seg01.mp4")
    assert hit2 and "uuid" in reason2
    # Conservative StreamingBench exclusion for YouTube-collected subset when IDs anonymized
    hit3, reason3 = idx.check_overlap("YouTube-Collected/abcxyz12345.mp4", source="YouTube-Collected")
    assert hit3 and "streamingbench_conservative_subset" in reason3
    # Non-overlapping clean clip survives
    hit4, _ = idx.check_overlap("UCF-Crime/Abuse/Abuse001_x264.mp4", source="UCF-Crime")
    assert not hit4
    # Disabling conservative mode lets non-OVO YouTube clip pass if explicitly overridden
    hit5, _ = idx.check_overlap(
        "YouTube-Collected/abcxyz12345.mp4",
        source="YouTube-Collected",
        conservative_streamingbench=False,
    )
    assert not hit5


def test_osworld_instruction_deduper() -> None:
    tasks = [
        OSWorldTask(
            task_id="t1",
            domain="chrome",
            instruction="Please open Chrome and export all bookmarks to a file named bookmarks.html on the Desktop.",
            norm_instruction=normalize_instruction(
                "Please open Chrome and export all bookmarks to a file named bookmarks.html on the Desktop."
            ),
        ),
        OSWorldTask(
            task_id="t2",
            domain="libreoffice_calc",
            instruction="Calculate the average of column B in budget.xlsx and store the result in cell B20.",
            norm_instruction=normalize_instruction(
                "Calculate the average of column B in budget.xlsx and store the result in cell B20."
            ),
        ),
    ]
    deduper = OSWorldInstructionDeduper(tasks)

    # Exact normalized match
    m_exact = deduper.check(
        "please open chrome and export all bookmarks to a file named bookmarks.html on the desktop!"
    )
    assert m_exact.is_duplicate and m_exact.matched_task_id == "t1"

    # Near duplicate paraphrase
    m_near = deduper.check(
        "Open Chrome and export all bookmarks to bookmarks.html on Desktop."
    )
    assert m_near.is_duplicate and m_near.matched_task_id == "t1"

    # Distinct task survives
    m_clean = deduper.check("Rename the PDF invoice in Downloads to 2026_receipt.pdf using the terminal.")
    assert not m_clean.is_duplicate

    with pytest.raises(RuntimeError, match="OSWorld leakage detected"):
        deduper.assert_zero_leaks([
            "Rename the PDF invoice in Downloads to 2026_receipt.pdf.",
            "Calculate the average of column B in budget.xlsx and store it in cell B20.",
        ])


# ---------------------------------------------------------------------------
# OneStreamer-1M cleaning funnel, AVA/JoyVL/Streamo exclusion, 1:1 negs
# ---------------------------------------------------------------------------
def test_onestreamer_source_and_event_filtering() -> None:
    # 5 allowed proactive event types
    assert classify_event_type("alerts/reminders.jsonl") == "alerts_reminders"
    assert classify_event_type("counting/proactive_counting.jsonl") == "proactive_counting"
    assert classify_event_type("UCF-Crime/anomaly_detection.jsonl") == "anomaly_detection"
    assert classify_event_type("COIN/procedural_step_assist.jsonl") == "procedural_step_assist"
    assert classify_event_type("StreamForest/Temporal_grounding/internvid_temporal_25001_25001_clean.jsonl") == "temporal_grounding"
    assert len(ALLOWED_EVENT_TYPES) == 5

    # Discarded tasks: Live-WhisperX narration, dense captions, instant QA
    assert classify_event_type("Live-WhisperX-526K/narration.jsonl") is None
    assert classify_event_type("dense_caption/clips.jsonl") is None
    assert classify_event_type("instant_qa/qa.jsonl") is None

    # Excluded sources: JoyVL, Streamo, AVA, reconstructed_from_frames
    assert is_excluded_source("JoyVL/images_v2/alert.mp4")[0]
    assert is_excluded_source("Streamo/alerts/clip.mp4")[0]
    assert is_excluded_source("AVA/clips/foo.mp4")[0]
    assert is_excluded_source("foo.mp4", {"provenance": "reconstructed_from_frames"})[0]
    assert is_excluded_source("Live-WhisperX/speech.jsonl")[0]
    # Non-AVA name containing "ava" substring should NOT be excluded
    assert not is_excluded_source("TimeLens/java_tutorial_01.mp4")[0]


def test_onestreamer_manifest_tar_mapping(tmp_path: Path) -> None:
    jdir = tmp_path / "onestreamer_1m"
    mdir = tmp_path / "onestreamer_manifests"
    ddir = tmp_path / "dedup"
    odir = tmp_path / "research_only" / "bucket2_onestreamer"
    jdir.mkdir(parents=True)
    mdir.mkdir(parents=True)
    ddir.mkdir(parents=True)

    # OVO-Bench excludes coin_leak_001
    (ddir / "ovo_bench_new.json").write_text(
        json.dumps([{"video": "COIN/coin_leak_001.mp4"}]), encoding="utf-8"
    )

    # Write mixed JSONL containing: valid COIN, valid InternVid, OVO leak, AVA, JoyVL, WhisperX, QA
    rows = [
        {
            "source": "COIN",
            "event_type": "procedural_step_assist",
            "hf_video_path": "COIN/coin_ok_001_fps4.mp4",
            "start_time": 12.0,
            "end_time": 18.0,
            "question": "Alert me when the lid is closed.",
            "answer": "The lid is now closed.",
        },
        {
            "source": "InternVid/StreamForest",
            "event_type": "temporal_grounding",
            "hf_video_path": "InternVid/StreamForest/iv_ok_002.mp4",
            "start_time": 5.0,
            "end_time": 9.0,
            "question": "When does the car turn left?",
            "answer": "The car is turning left.",
        },
        {
            "source": "COIN",
            "event_type": "procedural_step_assist",
            "hf_video_path": "COIN/coin_leak_001_fps4.mp4",
            "start_time": 2.0,
            "end_time": 5.0,
        },
        {
            "source": "AVA",
            "event_type": "anomaly_detection",
            "hf_video_path": "AVA/ava_4fps_003.mp4",
            "start_time": 1.0,
            "end_time": 3.0,
        },
        {
            "source": "JoyVL",
            "event_type": "alerts_reminders",
            "hf_video_path": "JoyVL/images_v2/joy_004.mp4",
            "start_time": 1.0,
            "end_time": 2.0,
        },
        {
            "source": "Streamo",
            "event_type": "alerts_reminders",
            "hf_video_path": "qvhighlight/st_005.mp4",
            "start_time": 1.0,
            "end_time": 2.0,
        },
        {
            "source": "Live-WhisperX",
            "event_type": "narration",
            "hf_video_path": "COIN/coin_ok_001.mp4",
            "start_time": 1.0,
            "end_time": 2.0,
        },
        {
            "source": "COIN",
            "event_type": "instant_qa",
            "hf_video_path": "COIN/coin_ok_001.mp4",
            "start_time": 1.0,
            "end_time": 2.0,
        },
    ]
    (jdir / "core_events.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    # Manifests: shard_001 holds coin_ok_001 + ava_4fps_003 (AVA must be ignored); shard_002 holds iv_ok_002
    (mdir / "coin_shard_001.tar.manifest.json").write_text(
        json.dumps(
            {
                "tar_file": "coin_shard_001.tar",
                "tar_size_bytes": 2 * 1024 ** 3,
                "entries": [
                    {
                        "member": "COIN/coin_ok_001.mp4",
                        "hf_video_path": "COIN/coin_ok_001_fps4.mp4",
                        "provenance": "dataset_video_or_clip",
                        "fps": 30.0,
                    },
                    {
                        "member": "AVA/ava_4fps_003.mp4",
                        "hf_video_path": "AVA/ava_4fps_003.mp4",
                        "provenance": "reconstructed_from_frames",
                        "fps": 4.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (mdir / "internvid_shard_002.tar.manifest.json").write_text(
        json.dumps(
            {
                "tar_file": "internvid_shard_002.tar",
                "tar_size_bytes": 3 * 1024 ** 3,
                "entries": [
                    {
                        "member": "InternVid/StreamForest/iv_ok_002.mp4",
                        "hf_video_path": "InternVid/StreamForest/iv_ok_002.mp4",
                        "provenance": "dataset_video_or_clip",
                        "fps": 25.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    report = map_candidates_to_tars(jdir, mdir, odir, dedup_root=ddir, target_candidates=100)
    assert report["tar_selection"]["selected_candidates"] == 2
    assert set(report["tar_selection"]["event_type_counts"].keys()) == {
        "procedural_step_assist",
        "temporal_grounding",
    }
    selected_tars = (odir / "selected_tars.txt").read_text(encoding="utf-8").strip().splitlines()
    assert set(selected_tars) == {"coin_shard_001.tar", "internvid_shard_002.tar"}
    assert report["discard_reasons"]["ovo_bench_exact_id"] == 1
    assert report["discard_reasons"]["excluded_source:ava_4fps"] == 1
    assert report["discard_reasons"]["excluded_source:joyvl"] == 1
    assert report["discard_reasons"]["excluded_source:streamo"] == 1


def test_onset_binary_search_and_two_sided_predictability() -> None:
    # 61 frames from t=0..6000ms (100ms step); event visually appears at frame color red >= 3500ms.
    ts = [i * 100 for i in range(61)]
    frames = [
        np.full((64, 64, 3), (220, 20, 20) if t >= 3500 else (20, 20, 200), dtype=np.uint8)
        for t in ts
    ]

    def _mean_red(img_b64: str) -> float:
        import base64

        with Image.open(io.BytesIO(base64.b64decode(img_b64))) as im:
            arr = np.asarray(im)
            return float(arr[:, :, 0].mean())

    def good_judge(prompt: str, imgs: list[str]) -> str:
        return "YES" if _mean_red(imgs[0]) > 120 else "NO"

    t_vis, spread, status = binary_search_onset_ms(frames, ts, "screen turns red", good_judge)
    assert status == "ok"
    assert t_vis is not None and 3400 <= t_vis <= 3600
    assert spread <= 250.0

    ok, reason = two_sided_predictability_filter(frames, ts, t_vis, "screen turns red", good_judge)
    assert ok and reason == "ok"

    # Judge that always says YES even at t_vis - 2.0s must fail predictability filter.
    def always_yes(prompt: str, imgs: list[str]) -> str:
        return "YES"

    ok_bad, bad_reason = two_sided_predictability_filter(frames, ts, t_vis, "screen turns red", always_yes)
    assert not ok_bad and "pre_onset_failed" in bad_reason

    # Unstable judge whose two passes disagree by >250ms must be dropped.
    calls = {"n": 0}

    def noisy_judge(prompt: str, imgs: list[str]) -> str:
        calls["n"] += 1
        red = _mean_red(imgs[0]) > 120
        # Shift threshold heavily between pass 1 and pass 2 using frame index proxy impossible on static,
        # so simulate via call count > 10.
        if calls["n"] > 10 and not red:
            return "YES"
        return "YES" if red else "NO"

    t_drop, drop_spread, drop_status = binary_search_onset_ms(
        frames, ts, "screen turns red", noisy_judge, max_spread_ms=250.0
    )
    assert t_drop is None and ("onset_spread_exceeded" in drop_status or "already_visible" in drop_status)


def test_wait_only_negative_1to1_stratification() -> None:
    durations_ms = [1500, 1800, 3200, 4800, 7500, 14000, 25000, 45000]
    positives = []
    for i, d_ms in enumerate(durations_ms):
        ev = CandidateEvent(
            event_id=f"ev_{i}",
            event_type="alerts_reminders",
            source_jsonl="a.jsonl",
            source_name="COIN",
            video_path=f"COIN/v{i}.mp4",
            norm_video_id=f"v{i}",
            coarse_start_s=d_ms / 1000.0,
            coarse_end_s=d_ms / 1000.0 + 1.0,
            instruction="Watch for event.",
            event_description="Event happened.",
        )
        br, gop = assign_bitrate_and_gop(i)
        assert br in (1, 4, 8, 20)
        assert 0.5 <= gop <= 4.0
        positives.append(synthesize_positive_sequence(ev, t_vis_ms=d_ms, bitrate_tier_mbps=br, gop_s=gop))

    negatives, strata = pair_stratified_wait_negatives(positives, safety_margin_ms=500, seed=7)
    assert len(negatives) == len(positives)
    for st_name, counts in strata.items():
        assert counts["positive"] == counts["negative"], f"Imbalanced stratum {st_name}: {counts}"

    for pos, neg in zip(positives, negatives):
        # Strictly truncated before event onset
        assert neg["t_end_ms"] < neg["t_vis_orig_ms"]
        # Zero <|say|> events in negative clips
        assert all(e["kind"] != "say" for e in neg["streaming_events"])
        assert all("<|say|>" not in e["text"] for e in neg["streaming_events"])
        assert neg["wait_stratum"] == wait_duration_stratum(
            next(p["wait_duration_s"] for p in positives if p["pair_id"] == neg["pair_id"])
        )


# ---------------------------------------------------------------------------
# ShowUI-pi converter
# ---------------------------------------------------------------------------
def test_showui_pi_episode_conversion() -> None:
    rows = []
    for i in range(10):
        color = (255, 255, 255) if i < 3 else (200, 220, 240)
        is_drag = 1.0 if 3 <= i <= 7 else 0.0
        rows.append(
            {
                "observation.images.image": {"bytes": _png_bytes(1024, 576, color)},
                "action": [0.1 + 0.05 * i, 0.2 + 0.04 * i, is_drag],
                "timestamp": i * 0.1,
                "frame_index": i,
                "task": "Drag the card to the right column.",
            }
        )
    rec = convert_episode_rows(rows, shard_name="chunk_000.parquet", episode_id=0, fps=10.0)
    assert rec["bucket"] == "bucket4_showui"
    assert rec["license_tier"] == "research_only"
    assert rec["commercial_clean"] is False
    assert rec["resized_width"] % 128 == 0
    assert rec["resized_height"] % 32 == 0
    assert len(rec["steps_ir"]) == 1
    step = rec["steps_ir"][0]
    assert step["action_type"] == "drag"
    assert 0.0 <= step["norm_x"] <= 1.0 and 0.0 <= step["norm_y"] <= 1.0
    assert 0.0 <= step["norm_end_x"] <= 1.0 and 0.0 <= step["norm_end_y"] <= 1.0
    assert step["t_feasible_ms"] >= 0
    assert any(e["kind"] == "action" and "<|act|>drag(" in e["text"] for e in rec["streaming_events"])


# ---------------------------------------------------------------------------
# AgentNet cleaner & non-streaming isolation
# ---------------------------------------------------------------------------
def test_agentnet_filtering_dedup_isolation_and_g5_holdout(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw" / "agentnet"
    out_dir = tmp_path / "clean" / "bucket3_agentnet"
    osworld_file = tmp_path / "osworld.json"
    raw_dir.mkdir(parents=True)

    osworld_file.write_text(
        json.dumps([
            {"id": "ow_1", "domain": "chrome", "instruction": "Export bookmarks from Chrome to Desktop."},
        ]),
        encoding="utf-8",
    )

    tasks = []
    # 1. OSWorld near-dup -> MUST be dropped
    tasks.append({
        "task_id": "dup_task",
        "task_completed": True,
        "instruction": "Please export bookmarks from Chrome to the Desktop.",
        "traj": [
            {"image": "dup.png", "value": {"last_step_correct": True, "last_step_redundant": False, "code": "pyautogui.click(0.5, 0.5)", "thought": "long retrospective CoT"}}
        ],
    })
    # 2. Incomplete task -> MUST be dropped
    tasks.append({
        "task_id": "inc_task",
        "task_completed": False,
        "instruction": "Do something incomplete in GIMP.",
        "traj": [
            {"image": "inc.png", "value": {"last_step_correct": True, "last_step_redundant": False, "code": "pyautogui.click(0.2, 0.3)"}}
        ],
    })
    # 3. Clean tasks with mixed correct / incorrect / redundant steps
    for k in range(6):
        tasks.append({
            "task_id": f"clean_{k}",
            "task_completed": True,
            "instruction": f"Update configuration parameter alpha_{k} in local editor session {k}.",
            "traj": [
                {
                    "image": f"c_{k}_0.png",
                    "value": {
                        "last_step_correct": True,
                        "last_step_redundant": False,
                        "code": f"pyautogui.click(x={0.1 + 0.1 * k:.2f}, y=0.45)",
                        "thought": "RETROSPECTIVE_COT_MUST_BE_STRIPPED",
                        "cot": "MORE_COT_TO_STRIP",
                    },
                },
                {
                    "image": f"c_{k}_1.png",
                    "value": {
                        "last_step_correct": False,  # drop
                        "last_step_redundant": False,
                        "code": "pyautogui.click(0.9, 0.9)",
                    },
                },
                {
                    "image": f"c_{k}_2.png",
                    "value": {
                        "last_step_correct": True,
                        "last_step_redundant": True,  # drop
                        "code": "pyautogui.click(0.1, 0.1)",
                    },
                },
            ],
        })

    jsonl_p = raw_dir / "agentnet_ubuntu_5k.jsonl"
    jsonl_p.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

    summary = clean_agentnet_ubuntu(
        jsonl_p, osworld_file, out_dir, target_train_steps=100, g5_holdout_frames=2, seed=1
    )
    assert summary["surviving_osworld_leaks"] == 0
    assert summary["dropped_osworld_near_dup"] == 1
    assert summary["dropped_incomplete_task"] == 1
    assert summary["g5_holdout_frames"] == 2
    assert summary["clean_steps_batch0"] == 4
    assert summary["image_token_id"] == IMAGE_TOKEN_ID

    train_recs = [json.loads(line) for line in Path(summary["train_jsonl"]).read_text().splitlines() if line.strip()]
    g5_recs = [json.loads(line) for line in Path(summary["g5_holdout_jsonl"]).read_text().splitlines() if line.strip()]

    # Disjoint task IDs between train and G5 holdout
    assert not ({r["task_id"] for r in train_recs} & {r["task_id"] for r in g5_recs})

    for rec in train_recs + g5_recs:
        assert_non_streaming_isolated(rec)
        raw_str = json.dumps(rec)
        assert "RETROSPECTIVE_COT_MUST_BE_STRIPPED" not in raw_str
        assert "MORE_COT_TO_STRIP" not in raw_str
        for bad in FORBIDDEN_STREAMING_MARKERS:
            assert bad not in raw_str
        assert rec["resized_width"] % 128 == 0
        assert rec["resized_height"] % 32 == 0
        assert 0.0 <= rec["ir"]["norm_x"] <= 1.0

    # Tool-call format test across G5 native formats
    tc_1000 = format_tool_call_response({"action_type": "click", "norm_x": 0.5, "norm_y": 0.25}, coord_format="0-1000")
    assert '"coordinate": [500, 250]' in tc_1000
    tc_px = format_tool_call_response(
        {"action_type": "click", "norm_x": 0.5, "norm_y": 0.5}, coord_format="pixel", width=1280, height=704
    )
    assert '"coordinate": [640, 352]' in tc_px


# ---------------------------------------------------------------------------
# pixmo-docs Bucket 5 replay
# ---------------------------------------------------------------------------
def test_pixmo_docs_replay_and_ban_ask_model_anything(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pixmo-ask-model-anything"):
        sample_pixmo_docs(tmp_path / "pixmo-ask-model-anything", tmp_path / "clean" / "bucket5_replay")

    pyarrow = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    raw_dir = tmp_path / "raw" / "pixmo_docs" / "diagrams"
    out_dir = tmp_path / "clean" / "bucket5_replay"
    raw_dir.mkdir(parents=True)

    rows = {
        "image": [{"bytes": _jpeg_bytes(640, 480, (240, 240, 240)), "path": None} for _ in range(4)],
        "questions": [
            {"question": [f"What label is on node {i}?"], "answer": [f"Label {i}"]}
            for i in range(4)
        ],
    }
    pq.write_table(pyarrow.Table.from_pydict(rows), raw_dir / "train-00000.parquet")

    stats = sample_pixmo_docs(tmp_path / "raw" / "pixmo_docs", out_dir, target_samples=4, save_images=True)
    assert stats["samples_written"] == 4
    assert stats["license"] == "ODC-BY"
    assert stats["commercial_clean"] is True
    recs = [json.loads(line) for line in Path(stats["output_jsonl"]).read_text().splitlines() if line.strip()]
    assert len(recs) == 4
    assert recs[0]["image_token_id"] == IMAGE_TOKEN_ID
    assert recs[0]["is_streaming"] is False
    assert "<|image_pad|>" in recs[0]["messages"][0]["content"]
    assert "seconds>" not in recs[0]["messages"][0]["content"]


# ---------------------------------------------------------------------------
# Batch-0 mixer & no-Bucket-3 ablation manifest
# ---------------------------------------------------------------------------
def test_batch0_mixer_exact_proportions_and_ablation(tmp_path: Path) -> None:
    paths = write_batch0_manifests(tmp_path / "manifests", dataset_root=tmp_path)
    full = json.loads(paths["full"].read_text(encoding="utf-8"))
    abl = json.loads(paths["ablation_no_bucket3"].read_text(encoding="utf-8"))
    abl85 = json.loads(paths["ablation_no_bucket3_fixed85m"].read_text(encoding="utf-8"))

    assert full["total_target_tokens"] == BATCH0_TOTAL_TOKENS
    by_b = {b["bucket"]: b for b in full["buckets"]}
    assert by_b["bucket1_farm"]["target_tokens"] == 45_000_000
    assert by_b["bucket2_onestreamer"]["target_tokens"] == 20_000_000
    assert by_b["bucket3_agentnet"]["target_tokens"] == 15_000_000
    assert by_b["bucket5_replay"]["target_tokens"] == 17_000_000
    assert by_b["bucket4_showui"]["target_tokens"] == 3_000_000
    assert full["contains_research_only_data"] is True

    # Renormalized ablation sums to 100M with Bucket 3 = 0
    assert abl["total_target_tokens"] == BATCH0_TOTAL_TOKENS
    abl_b = {b["bucket"]: b for b in abl["buckets"]}
    assert abl_b["bucket3_agentnet"]["target_tokens"] == 0

    # Fixed ablation keeps remaining buckets at 85M
    assert abl85["total_target_tokens"] == 85_000_000

    # Physical cross-tier violation must raise
    with pytest.raises(ValueError, match="Physical isolation error"):
        build_batch0_manifest(
            tmp_path,
            bucket_overrides={"bucket3_agentnet": tmp_path / "research_only" / "bucket3_agentnet"},
        )


# ---------------------------------------------------------------------------
# Regression tests for @verifier #35 fixes
# ---------------------------------------------------------------------------
def test_make_muze_vision_judge_matches_client_chat_sync_signature() -> None:
    calls: list[dict] = []

    class FakeResp:
        text = "YES"

    class FakeMuzeClient:
        def chat_sync(self, messages, *, cache_namespace="default"):
            calls.append({"messages": messages, "cache_namespace": cache_namespace})
            return FakeResp()

        def chat_vision_sync(self, prompt, images):
            raise AssertionError("Should call chat_sync with data URLs instead of chat_vision_sync")

    judge = make_muze_vision_judge(FakeMuzeClient())
    out = judge("Visible?", ["AAAA"])
    assert out == "YES"
    assert len(calls) == 1
    assert calls[0]["cache_namespace"] == "onestreamer_onset"
    content = calls[0]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "Visible?"}
    assert content[1]["image_url"]["url"] == "data:image/jpeg;base64,AAAA"


def test_predictability_filter_rejects_truncated_window() -> None:
    # Only frames around t_vis (3000..3600ms) -> missing t_vis - 2.0s!
    ts = [3000 + i * 100 for i in range(7)]
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in ts]

    def judge(prompt: str, imgs: list[str]) -> str:
        return "NO"

    ok, reason = two_sided_predictability_filter(frames, ts, 3500, "test event", judge)
    assert not ok and reason == "insufficient_pre_onset_context"

    # Full pre-onset present, missing post-onset t_vis + 0.5s
    ts2 = [1000 + i * 100 for i in range(28)]  # 1000..3700ms
    frames2 = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in ts2]
    ok2, reason2 = two_sided_predictability_filter(frames2, ts2, 3500, "test event", judge)
    assert not ok2 and reason2 == "insufficient_post_onset_context"


def test_nested_manifest_paths_do_not_collide(tmp_path: Path) -> None:
    mdir = tmp_path / "manifests"
    (mdir / "COIN").mkdir(parents=True)
    (mdir / "TimeLens").mkdir(parents=True)
    (mdir / "COIN" / "shard_000.tar.manifest.json").write_text(
        json.dumps({"entries": [{"member": "a.mp4", "hf_video_path": "COIN/a.mp4", "fps": 30.0}]}),
        encoding="utf-8",
    )
    (mdir / "TimeLens" / "shard_000.tar.manifest.json").write_text(
        json.dumps({"entries": [{"member": "b.mp4", "hf_video_path": "TimeLens/b.mp4", "fps": 30.0}]}),
        encoding="utf-8",
    )
    by_relkey, _, _ = load_onestreamer_manifests(mdir)
    assert by_relkey["coin/a"][0].tar_name == "COIN/shard_000.tar"
    assert by_relkey["timelens/b"][0].tar_name == "TimeLens/shard_000.tar"


def test_wait_negative_boundary_stratum_uses_longer_source_clip() -> None:
    # Pos 0 is just above 5s boundary (5.2s); pos 1 is 15.0s -> neg for pos 0 MUST
    # draw from the longer clip so its actual duration stays in 5_10s (not 4.7s in 2_5s!).
    def _ev(idx: int, t_ms: int) -> dict:
        ev = CandidateEvent(
            event_id=f"b_{idx}",
            event_type="alerts_reminders",
            source_jsonl="a.jsonl",
            source_name="COIN",
            video_path=f"COIN/v{idx}.mp4",
            norm_video_id=f"v{idx}",
            coarse_start_s=t_ms / 1000.0,
            coarse_end_s=t_ms / 1000.0 + 1.0,
            instruction="Watch.",
            event_description="Event.",
        )
        return synthesize_positive_sequence(ev, t_vis_ms=t_ms)

    positives = [_ev(0, 5200), _ev(1, 15000)]
    negs, stats = pair_stratified_wait_negatives(positives, safety_margin_ms=500, seed=1)
    assert stats["5_10s"]["exact_stratum_match"] == 1
    neg_5_10 = next(n for n in negs if n["target_wait_stratum"] == "5_10s")
    assert neg_5_10["wait_stratum"] == "5_10s"
    assert 5.0 <= neg_5_10["wait_duration_s"] < 10.0
    assert neg_5_10["t_end_ms"] < neg_5_10["t_vis_orig_ms"]


def test_pixmo_docs_dynamic_quota_backfill(tmp_path: Path) -> None:
    pyarrow = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    # 2 categories: charts has only 1 sample, diagrams has 10 samples -> target=6 must return all 6!
    (tmp_path / "raw" / "charts").mkdir(parents=True)
    (tmp_path / "raw" / "diagrams").mkdir(parents=True)
    pq.write_table(
        pyarrow.Table.from_pydict({
            "image": [{"bytes": _jpeg_bytes(256, 256, (250, 250, 250)), "path": None}],
            "questions": [{"question": ["Chart q?"], "answer": ["Chart a."]}],
        }),
        tmp_path / "raw" / "charts" / "train-00000.parquet",
    )
    pq.write_table(
        pyarrow.Table.from_pydict({
            "image": [{"bytes": _jpeg_bytes(256, 256, (240, 240, 240)), "path": None} for _ in range(10)],
            "questions": [{"question": [f"Diag q {i}?"], "answer": [f"Diag a {i}."]} for i in range(10)],
        }),
        tmp_path / "raw" / "diagrams" / "train-00000.parquet",
    )
    stats = sample_pixmo_docs(tmp_path / "raw", tmp_path / "clean" / "bucket5_replay", target_samples=6, save_images=False)
    assert stats["samples_written"] == 6
    assert stats["category_counts"]["charts"] == 1
    assert stats["category_counts"]["diagrams"] == 5


def test_showui_pi_t_feasible_includes_seg_start_idx_change() -> None:
    # Big visual change occurs ON frame 3 (the exact drag start frame).
    rows = []
    for i in range(8):
        color = (0, 0, 0) if i < 3 else (255, 255, 255)
        is_drag = 1.0 if 3 <= i <= 6 else 0.0
        rows.append(
            {
                "observation.images.image": {"bytes": _png_bytes(1024, 576, color)},
                "action": [0.1 + 0.05 * i, 0.2, is_drag],
                "timestamp": i * 0.1,
                "frame_index": i,
                "task": "Drag after flash.",
            }
        )
    rec = convert_episode_rows(rows, shard_name="chunk_000.parquet", episode_id=1, fps=10.0)
    # Visual change at t=300ms -> t_feasible = max(300, 300, 0) + 100ms = 400ms (NOT 100ms!)
    assert rec["steps_ir"][0]["t_feasible_ms"] == 400


def test_showui_pi_real_btn_xy_1920x1080_and_task_map() -> None:
    rows = []
    for i in range(6):
        btn = 1.0 if i < 5 else 0.0
        x_px = 960.0 + i * 20.0
        y_px = 540.0 + i * 10.0
        rows.append(
            {
                "observation.images.screen": {"bytes": _jpeg_bytes(1024, 576, (100, 120, 140))},
                "action": [btn, x_px, y_px],
                "timestamp": i * 0.1,
                "frame_index": i,
                "task_index": 7,
            }
        )
    rec = convert_episode_rows(
        rows,
        shard_name="data/chunk-000/file-000.parquet",
        episode_id=42,
        fps=10.0,
        task_map={7: "Write [Skydive] on the canvas."},
        domain_map={42: "handwriting"},
        action_format="btn_xy",
    )
    assert rec["instruction"] == "Write [Skydive] on the canvas."
    assert rec["domain"] == "handwriting"
    step = rec["steps_ir"][0]
    assert step["action_type"] == "drag"
    assert abs(step["norm_x"] - 0.5) < 1e-4
    assert abs(step["norm_y"] - 0.5) < 1e-4
    assert abs(step["norm_end_x"] - (1040.0 / 1920.0)) < 1e-4
    assert abs(step["norm_end_y"] - (580.0 / 1080.0)) < 1e-4


def test_onestreamer_real_assets_manifest_schema(tmp_path: Path) -> None:
    mdir = tmp_path / "manifests"
    (mdir / "COIN").mkdir(parents=True)
    (mdir / "TVQA").mkdir(parents=True)
    (mdir / "COIN" / "part-00000.manifest.json").write_text(
        json.dumps({
            "schema_version": 1,
            "assets": [
                {
                    "source": "COIN",
                    "hf_video_path": "COIN/videos_frames_fps4/train/-0bbAfOuh-M/",
                    "archive_path": "COIN/part-00000.tar",
                    "archive_member": "COIN/videos_frames_fps4/train/-0bbAfOuh-M.mp4",
                    "bytes": 13295996,
                    "provenance": "dataset_video_or_clip",
                    "sequence": {"storage": "frames", "fps": 4},
                }
            ],
        }),
        encoding="utf-8",
    )
    (mdir / "TVQA" / "part-00000.manifest.json").write_text(
        json.dumps({
            "schema_version": 1,
            "assets": [
                {
                    "source": "TVQA",
                    "hf_video_path": "tvqa/frames/show_001/",
                    "archive_path": "TVQA/part-00000.tar",
                    "archive_member": "tvqa/show_001.mp4",
                    "bytes": 1000000,
                    "provenance": "reconstructed_from_frames",
                }
            ],
        }),
        encoding="utf-8",
    )
    by_relkey, by_stem, tar_sizes = load_onestreamer_manifests(mdir)
    assert "-0bbafouh-m" in by_stem
    assert by_stem["-0bbafouh-m"][0].tar_name == "COIN/part-00000.tar"
    assert by_stem["-0bbafouh-m"][0].member_path == "COIN/videos_frames_fps4/train/-0bbAfOuh-M.mp4"
    assert "show_001" not in by_stem  # TVQA reconstructed_from_frames excluded!
    assert "TVQA/part-00000.tar" not in tar_sizes
