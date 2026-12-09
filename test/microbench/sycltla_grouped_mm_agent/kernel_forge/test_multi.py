"""Offline check of the async Kernel Forge loop with fake LLM and fake evaluator (no GPU, no claude):
    python -m kernel_forge.test_multi WORKDIR
Exercises: screening ladder (screen -> search), multi-variant sessions (variants/vN -> one child each,
joint repair of a failing variant), knob expansions, the LLM concurrency cap, asynchronous promotion
evaluations and final_eval reuse of promotion results.
"""
import json
import sys
import threading
import time
from pathlib import Path

from . import _paths  # noqa: F401
from ggemm_agent import candidate, evaluate, llm

from . import mcts

CALLS = {"llm": 0, "eval": [], "max_llm_inflight": 0}
_lock = threading.Lock()


def fake_eval(cand_dir, suite="quick", mode="both", ops="", rounds=11, verify_seed=None, label="", timeout=None,
              cold=None, rotate=None):
    hdr, cfgs = candidate.load(cand_dir)
    with _lock:
        CALLS["eval"].append((suite, rounds, label))
    time.sleep(0.05)
    # score from the header: a marker comment decides the fate of the candidate
    if "// BROKEN" in hdr:
        return {"cand": str(cand_dir), "suite": suite, "status": "build_error", "score": 0.0, "rounds": rounds,
                "error": "candidate/grouped_mm_kernel_impl.h:1:1: error: scripted build error", "text": "BUILD FAILED",
                "label": label, "cold": cold}
    sc = 1.0
    if "// GOOD" in hdr:
        sc = 1.03
    if "// BAD" in hdr:
        sc = 0.95
    if cfgs["k_grouped"].get("prefetch") == 2:
        sc *= 1.005
    res = {"cand": str(cand_dir), "suite": suite, "status": "ok", "score": sc, "rounds": rounds, "cold": cold,
           "per_op": {"w13_fwd": sc, "w2_dW": sc}, "label": label,
           "per_case": {"tp4ep4_uniform": {"speedup": sc, "probe": False}},
           "bench": [{"case": "tp4ep4_uniform", "op": "w13_fwd", "cand_tflops": 150.0 * sc}],
           "build": {"spills": []}, "job": "fake", "node": "fake"}
    res["text"] = f"SCORE: {sc:.4f}x on {suite}"
    return res


def fake_claude(prompt, cwd, **kw):
    with _lock:
        CALLS["llm"] += 1
    cwd = Path(cwd)
    time.sleep(0.3)
    if "variants/v1" in prompt and "repair attempt" not in prompt:
        # multi-variant session: v1 good code change, v2 broken, v3 config-only
        v = cwd / "variants"
        h1 = v / "v1/grouped_mm_kernel_impl.h"
        h1.write_text(h1.read_text() + "\n// GOOD\n")
        h2 = v / "v2/grouped_mm_kernel_impl.h"
        h2.write_text(h2.read_text() + "\n// BROKEN\n")
        c3 = v / "v3/configs.json"
        c = json.loads(c3.read_text())
        c["k_grouped"]["prefetch"] = 2
        c3.write_text(json.dumps(c))
        return {"ok": True, "text": "CHANGE v1: good edit\nCHANGE v2: broken edit\nCHANGE v3: prefetch only",
                "cost_usd": 0.5, "error": ""}
    if "repair attempt" in prompt:
        assert "variants/v2" in prompt and "build_error" in prompt, prompt[:400]
        assert "variants/v3" in prompt and "config_only" in prompt, prompt[:400]
        h2 = cwd / "variants/v2/grouped_mm_kernel_impl.h"
        h2.write_text(h2.read_text().replace("// BROKEN", "// BAD"))
        h3 = cwd / "variants/v3/grouped_mm_kernel_impl.h"
        h3.write_text(h3.read_text() + "\n// code edit for v3\n")
        return {"ok": True, "text": "CHANGE v2: fixed (now just slower)\nCHANGE v3: added code", "cost_usd": 0.2,
                "error": ""}
    raise AssertionError("unexpected prompt: " + prompt[:200])


def main():
    wd = Path(sys.argv[1])
    evaluate.evaluate = fake_eval
    llm.run_claude = fake_claude
    mcts.evaluate.save_to_cand = lambda res: None
    argv = ["--workdir", str(wd), "--iterations", "6", "--workers", "3", "--llm-concurrency", "1",
            "--variants", "3", "--knob-ratio", "0.5", "--max-llm-usd", "50", "--seed", "1", "--no-profile",
            "--suite", "search", "--rounds", "5", "--screen-suite", "screen", "--screen-rounds", "3",
            "--screen-min", "0.99", "--promote-min", "1.01", "--final-suite", "all", "--final-rounds", "11",
            "--top-k", "2"]
    rc = mcts.main(argv)
    assert rc == 0
    t = mcts.Tree.load(wd)
    nodes = t.nodes
    multi = [n for n in nodes.values() if "v" in n.id]
    print("nodes:", {k: (round(n.score, 4), n.action, n.eval.get("screened"), bool(n.full_eval)) for k, n in nodes.items()})
    print("failures:", [(f["id"], f["status"]) for f in t.failures])
    print("eval calls:", CALLS["eval"][:12], "... total", len(CALLS["eval"]), "llm calls", CALLS["llm"])
    good = [n for n in multi if n.score > 1.02]
    bad = [n for n in multi if n.score < 0.99]
    assert good and good[0].full_eval and good[0].full_eval["suite"] == "all", "promotion eval missing"
    assert bad and bad[0].eval.get("screened"), "screened-out variant must keep its screen score"
    assert any(l.endswith("-screen") for _, _, l in CALLS["eval"]), "screen rung not used"
    assert all(r == 5 for s, r, _ in CALLS["eval"] if s == "search"), "search rounds"
    assert all(r == 11 for s, r, _ in CALLS["eval"] if s == "all"), "final rounds"
    assert t.iterations_done == 6
    assert (wd / "report.md").exists()
    # the final phase must not re-run promotion results
    finals = [l for s, _, l in CALLS["eval"] if l.startswith("kf-final-")]
    promos = [l for s, _, l in CALLS["eval"] if l.startswith("kf-promo-")]
    print("promotions", promos, "finals", finals)
    assert not any(l.replace("kf-final-", "") in [p.replace("kf-promo-", "") for p in promos] for l in finals)
    print("multi-variant / ladder / promotion test OK")


if __name__ == "__main__":
    main()
