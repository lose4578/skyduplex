"""Automated 3-gate anti-cheat validator for task templates & checkers.

Per Blueprint §5.2:
- Gate 1: Reference replay MUST pass 100%.
- Gate 2: All-`<|wait|>` (no actions) MUST fail 100%.
- Gate 3: 25 random clicks/inputs MUST fail 100%.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..apps.server import DeterministicAppServer
from .templates import EVAL_TEMPLATES, TRAIN_TEMPLATES, TaskTemplate


@dataclass(frozen=True)
class GateResult:
    gate: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class TemplateValidationReport:
    template_id: str
    app_id: str
    eval_only: bool
    gate1_reference_pass: bool
    gate2_wait_fail: bool
    gate3_random25_fail: bool
    all_gates_ok: bool
    details: dict[str, str]


def _perform_random_step(srv: DeterministicAppServer, rng: random.Random) -> None:
    """Execute one random plausible UI/API mutation (used for Gate 3 anti-cheat fuzzing)."""
    app_id = srv.app_id
    r = rng.random()
    if app_id == "crm":
        if r < 0.35:
            srv.api_call("PUT", f"/api/crm/customers/CUST-{rng.randint(1007, 1029)}", {"notes": f"rand-{rng.randint(1,999)}"})
        elif r < 0.65:
            srv.api_call("PUT", f"/api/crm/customers/CUST-{rng.randint(1007, 1029)}", {"mrr": rng.randint(10, 900)})
        elif r < 0.85:
            srv.api_call("POST", "/api/crm/customers", {"name": f"Rand {rng.randint(1,99)}", "email": f"r{rng.randint(1,9999)}@noise.local", "company": "NoiseCo", "mrr": 11})
        else:
            srv.api_call("GET", "/api/crm/customers")
    elif app_id == "kanban":
        if r < 0.45:
            srv.api_call("PUT", f"/api/kanban/tickets/ISS-{rng.choice([104, 109, 110])}", {"description": f"fuzz-{rng.randint(1,999)}"})
        elif r < 0.75:
            srv.api_call("POST", "/api/kanban/tickets", {"title": f"Noise ticket {rng.randint(1,9999)}"})
        else:
            srv.api_call("POST", "/api/kanban/tickets/ISS-104/comments", {"author": "Fuzz", "text": f"ping {rng.randint(1,99)}"})
    elif app_id == "workspace":
        if r < 0.4:
            srv.api_call("PUT", "/api/workspace/emails/EM-7", {"starred": bool(rng.randint(0, 1))})
        elif r < 0.7:
            srv.api_call("POST", "/api/workspace/emails/send", {"to": f"noise{rng.randint(1,99)}@noise.local", "subject": f"Noise {rng.randint(1,999)}"})
        else:
            srv.api_call("POST", "/api/workspace/events", {"title": f"Noise Event {rng.randint(1,999)}", "date": "2027-01-01", "time": "08:00"})
    elif app_id == "commerce_docs":
        if r < 0.35:
            srv.api_call("PUT", "/api/commerce/doc", {"title": f"Scratch {rng.randint(1,99)}", "body": f"Noise {rng.randint(1,999)}"})
        elif r < 0.7:
            srv.api_call("POST", "/api/commerce/sheet", {"item": f"NoiseItem{rng.randint(1,99)}", "qty": 1, "unit_price": 1})
        else:
            srv.api_call("GET", "/api/commerce/data")
    elif app_id == "file_manager":
        if r < 0.5:
            srv.api_call("POST", "/api/fm/folders", {"name": f"tmp_{rng.randint(1,999)}", "path": "/"})
        else:
            srv.api_call("PUT", "/api/fm/items/F-7", {"name": f"noise_{rng.randint(1,99)}.md"})
    elif app_id == "code_review":
        if r < 0.6:
            srv.api_call("POST", "/api/cr/prs/PR-204/comments", {"author": "fuzz", "text": f"noise {rng.randint(1,999)}"})
        else:
            srv.api_call("GET", "/api/cr/prs")


def validate_template_three_gates(
    template: TaskTemplate,
    *,
    seed: int = 42,
    random_steps: int = 25,
) -> TemplateValidationReport:
    """Run all 3 anti-cheat gates on a single TaskTemplate in-process."""
    # Gate 1: Reference replay MUST pass
    srv1 = DeterministicAppServer(template.app_id, seed=seed, simulate_latency=False)
    init1 = srv1.get_state()
    ref_errors = []
    for act in template.reference_actions:
        code, resp = srv1.api_call(act.method, act.path, act.body)
        if not (200 <= code < 300):
            ref_errors.append(f"{act.method} {act.path} -> HTTP {code}: {resp}")
    fin1 = srv1.get_state()
    g1_ok = (len(ref_errors) == 0) and template.verify(init1, fin1)

    # Gate 2: All-<|wait|> MUST fail
    srv2 = DeterministicAppServer(template.app_id, seed=seed, simulate_latency=False)
    init2 = srv2.get_state()
    fin2 = srv2.get_state()
    g2_ok = not template.verify(init2, fin2)

    # Gate 3: 25 random clicks/inputs MUST fail
    srv3 = DeterministicAppServer(template.app_id, seed=seed, simulate_latency=False)
    init3 = srv3.get_state()
    rng = random.Random(f"gate3:{template.template_id}:{seed}")
    for _ in range(random_steps):
        _perform_random_step(srv3, rng)
    fin3 = srv3.get_state()
    g3_ok = not template.verify(init3, fin3)

    details = {
        "gate1": "ok" if g1_ok else f"FAIL ref_errors={ref_errors}",
        "gate2": "ok" if g2_ok else "FAIL wait-only unexpectedly passed checker",
        "gate3": "ok" if g3_ok else f"FAIL random-{random_steps} unexpectedly passed checker",
    }
    return TemplateValidationReport(
        template_id=template.template_id,
        app_id=template.app_id,
        eval_only=template.eval_only,
        gate1_reference_pass=g1_ok,
        gate2_wait_fail=g2_ok,
        gate3_random25_fail=g3_ok,
        all_gates_ok=(g1_ok and g2_ok and g3_ok),
        details=details,
    )


def validate_all_templates(
    *,
    include_eval: bool = True,
    seed: int = 42,
    random_steps: int = 25,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    pool = (TRAIN_TEMPLATES + EVAL_TEMPLATES) if include_eval else TRAIN_TEMPLATES
    reports = [validate_template_three_gates(t, seed=seed, random_steps=random_steps) for t in pool]
    n_total = len(reports)
    n_g1 = sum(r.gate1_reference_pass for r in reports)
    n_g2 = sum(r.gate2_wait_fail for r in reports)
    n_g3 = sum(r.gate3_random25_fail for r in reports)
    n_all = sum(r.all_gates_ok for r in reports)
    summary = {
        "total_templates": n_total,
        "train_templates": sum(1 for r in reports if not r.eval_only),
        "eval_templates": sum(1 for r in reports if r.eval_only),
        "gate1_pass_count": n_g1,
        "gate2_fail_count": n_g2,
        "gate3_fail_count": n_g3,
        "all_gates_pass_count": n_all,
        "all_gates_pass_rate": round(n_all / n_total, 4) if n_total else 0.0,
        "failed": [asdict(r) for r in reports if not r.all_gates_ok],
        "reports": [asdict(r) for r in reports],
    }
    if output_json is not None:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run 3-gate anti-cheat validation across all task templates.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-steps", type=int, default=25)
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args()
    res = validate_all_templates(
        include_eval=True,
        seed=args.seed,
        random_steps=args.random_steps,
        output_json=args.output_json or None,
    )
    print(
        f"3-Gate Validation: {res['all_gates_pass_count']}/{res['total_templates']} passed "
        f"(train={res['train_templates']}, eval={res['eval_templates']}; "
        f"G1={res['gate1_pass_count']}, G2={res['gate2_fail_count']}, G3={res['gate3_fail_count']})"
    )
    if res["failed"]:
        for f in res["failed"]:
            print("FAILED:", f["template_id"], f["details"])
        raise SystemExit(1)
