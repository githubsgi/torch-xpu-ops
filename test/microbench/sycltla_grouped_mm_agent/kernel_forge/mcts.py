"""Kernel Forge port: MCTS over kernel versions for the SYCL-TLA grouped GEMM.

    python -m kernel_forge.mcts --workdir RUNDIR --iterations 300 --workers 12 \
        --llm-concurrency 4 --variants 3 --knob-ratio 0.3 --model opus --max-llm-usd 50

Run from the sycltla_grouped_mm_agent/ directory (or with it on PYTHONPATH). Re-running
with the same --workdir resumes from RUNDIR/tree.json; --iterations is the TOTAL target.
See README.md for the mapping to the paper.

Throughput design (standalone loop, 2026-12):
  * --workers expansions run at once; at most --llm-concurrency of them are Claude
    sessions, the rest are knob mutations, so GPU tiles never wait on an LLM.
  * one Claude session writes --variants different kernel variants (variants/vN/);
    each is evaluated in parallel and becomes its own child node.
  * screening ladder: --screen-suite (3 cases, --screen-rounds) first; a candidate
    below --screen-min keeps that score and is not timed on --suite; otherwise it
    is timed on --suite with --rounds; admitted nodes at/above --promote-min get an
    asynchronous --final-suite x --final-rounds evaluation (stored as full_eval).
  * the unitrace profile digest of a parent is reused from its nearest ancestor
    when the weakest op is the same and within --profile-reuse-pct TFLOPS.
"""

import argparse
import concurrent.futures as cf
import difflib
import json
import os
import random
import re
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

from . import _paths  # noqa: F401
from ggemm_agent import candidate, config, evaluate, llm, profile

from . import knobs, prompts
from .tree_store import Node, Tree, content_hash

REPAIRABLE = ("invalid", "build_error", "runtime_error", "verify_failed", "bench_mismatch")
KF_TOOLS = ("Read", "Edit", "Write", "Glob", "Grep", "Bash(ls:*)", "Bash(cat:*)", "Bash(diff:*)",
            "Bash(grep:*)", "Bash(head:*)", "Bash(tail:*)", "Bash(wc:*)", "Bash(sed -n:*)")
INFRA_MARKERS = ("build phase failed", "run phase failed", "ssh ", "Connection", "timed out")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Forge:
    def __init__(self, a):
        self.a = a
        self.wd = Path(a.workdir).resolve()
        self.wd.mkdir(parents=True, exist_ok=True)
        (self.wd / "logs").mkdir(exist_ok=True)
        self.t0 = time.time()
        self.io_lock = threading.Lock()
        self.llm_inflight = 0
        self.cost_avg = []
        self.focus_ctr = {}
        self.promo_ex = cf.ThreadPoolExecutor(max_workers=max(1, a.promote_workers))
        self.promo_futs = []
        if (self.wd / "tree.json").exists():
            self.tree = Tree.load(self.wd)
            log(f"resumed {self.wd}: {len(self.tree.nodes)} nodes, {self.tree.iterations_done} iterations, "
                f"LLM ${self.tree.llm_cost:.2f}")
            self.resumed = True
        else:
            self.tree = Tree(self.wd)
            self.resumed = False
        self.tree.meta.setdefault("runs", []).append(
            {"start": time.strftime("%F %T"), "argv": sys.argv[1:], "args": {k: v for k, v in vars(a).items()}})

    # ------------------------------------------------------------------ io
    def jlog(self, rec):
        rec = {"time": time.strftime("%F %T"), **rec}
        with self.io_lock, open(self.wd / "iterations.jsonl", "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def wall_exceeded(self):
        return self.a.max_wall_min and (time.time() - self.t0) / 60 > self.a.max_wall_min

    # ---------------------------------------------------------------- root
    def ensure_root(self):
        t = self.tree
        if t.root:
            return
        d = t.node_dir("n000")
        seed = getattr(self.a, "start_from", None)
        candidate.init_dir(d, seed)
        hdr, cfgs = candidate.load(d)
        log(f"evaluating {'seed ' + seed if seed else 'production'} root on '{self.a.suite}'")
        res = evaluate.evaluate(d, suite=self.a.suite, rounds=self.a.rounds, label="kf-root")
        evaluate.save_to_cand(res)
        if res["status"] != "ok":
            raise SystemExit(f"production root failed to evaluate: {res['text']}")
        # The root is the reference: L = 1 by definition; the measured self-score is the noise estimate.
        # With --start-from the root is that kernel at its measured score (still vs production).
        n = Node(id="n000", parent=None, depth=0, visits=1, action="root",
                 notes=f"seed kernel {seed}" if seed else "production kernel",
                 chash=content_hash(hdr, cfgs), score=res["score"] if seed else 1.0,
                 eval=self.pack_eval(res))
        n.eval["measured_self_score"] = res["score"]
        t.add_node(n)
        t.save()
        log(f"root ready: production vs itself measured {res['score']:.4f}x (noise estimate)")

    @staticmethod
    def pack_eval(res):
        return {"status": res["status"], "score": res.get("score", 0.0), "suite": res.get("suite"),
                "per_op": res.get("per_op", {}),
                "per_case": {k: {"speedup": round(v["speedup"], 4), "probe": v.get("probe", False)}
                             for k, v in res.get("per_case", {}).items()},
                "tflops": {f"{x['case']}/{x['op']}": round(x["cand_tflops"], 1) for x in res.get("bench", [])},
                "seconds": res.get("seconds"), "job": res.get("job"), "node": res.get("node"),
                "spills": (res.get("build") or {}).get("spills", []),
                "screened": bool(res.get("screened")), "rounds": res.get("rounds"), "cold": res.get("cold")}

    # ----------------------------------------------------------- main loop
    def search(self):
        t, a = self.tree, self.a
        rng = random.Random(a.seed + t.iterations_done)
        pending = {}
        ex = cf.ThreadPoolExecutor(max_workers=a.workers)
        log(f"search: target {a.iterations} iterations, {a.workers} workers, knob ratio {a.knob_ratio}, "
            f"C={a.c}, suite {a.suite}")
        try:
            while True:
                stop = self.wall_exceeded()
                while (not stop and len(pending) < a.workers
                       and t.iterations_done + len(pending) < a.iterations):
                    fut, info = self.launch(ex, rng)
                    pending[fut] = info
                if not pending:
                    break
                done, _ = cf.wait(list(pending), timeout=60, return_when=cf.FIRST_COMPLETED)
                for f in done:
                    self.finish(f, pending.pop(f))
                if stop and not done:
                    log("wall-time budget reached: waiting for in-flight expansions")
        except KeyboardInterrupt:
            log("interrupted: saving tree (in-flight expansions are forgotten)")
            for f in pending:
                f.cancel()
            t.save()
            raise
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
            t.save()
        if self.promo_futs:
            log(f"waiting for {sum(1 for f in self.promo_futs if not f.done())} promotion evaluations")
            cf.wait(self.promo_futs)
            t.save()

    def llm_allowed(self):
        t, a = self.tree, self.a
        if a.knob_ratio >= 1.0:
            return False
        est = max(0.3, sum(self.cost_avg) / len(self.cost_avg)) if self.cost_avg else a.llm_call_usd / 3
        return t.llm_cost + (self.llm_inflight + 1) * est <= a.max_llm_usd

    def launch(self, ex, rng):
        t, a = self.tree, self.a
        path, sel = t.select(rng, a.c, a.vloss, a.alpha0, a.alpha1, a.anneal_steps)
        parent = t.nodes[path[-1]]
        aid = t.new_attempt_id()
        want_knob = rng.random() < a.knob_ratio
        slot_free = self.llm_inflight < a.llm_concurrency
        action = "knob" if (want_knob or not slot_free or not self.llm_allowed()) else "llm"
        if action == "llm":
            self.llm_inflight += 1
        info = {"aid": aid, "path": path, "parent": parent.id, "action": action, "sel": sel,
                "t0": time.time(), "llm_forced_knob": (action == "knob" and not want_knob)}
        log(f"{aid}: expand {parent.id} (depth {parent.depth}, N={parent.visits}, "
            f"{len(parent.children)} children) via {action}; alpha={sel['alpha']}; path {'>'.join(path)}")
        t.save()
        fut = ex.submit(self.expand, aid, parent.id, action, random.Random(f"{a.seed}-{aid}"))
        return fut, info

    def finish(self, fut, info):
        t, a = self.tree, self.a
        if info["action"] == "llm":
            self.llm_inflight -= 1
        try:
            out = fut.result()
        except Exception as e:  # noqa: BLE001  worker bug: record as a failed iteration, keep going
            out = {"ok": False, "status": "harness_error", "error": f"{e!r}\n{traceback.format_exc()[-1500:]}",
                   "notes": "", "cost_usd": 0.0}
        parent = t.nodes[info["parent"]]
        t.release(info["path"])
        t.llm_cost += out.get("cost_usd", 0.0)
        if out.get("llm_calls"):
            t.llm_calls += out["llm_calls"]
            self.cost_avg.append(out["cost_usd"])
        rec = {"iter": t.iterations_done + 1, "aid": info["aid"], "parent": parent.id, "action": info["action"],
               "forced_knob": info["llm_forced_knob"], "path": info["path"], "alpha": info["sel"]["alpha"],
               "selection": info["sel"]["trace"], "seconds": round(time.time() - info["t0"], 1),
               "cost_usd": round(out.get("cost_usd", 0.0), 4), "repairs": out.get("repairs", 0),
               "notes": out.get("notes", "")}
        # one attempt may carry several variants (multi-variant LLM sessions); each admitted
        # variant becomes its own child and its own visit, the session cost is split evenly
        results = out["results"] if out.get("multi") else [out]
        admitted, failed = [], []
        for i, o in enumerate(results):
            # multi-variant: the session cost is split evenly over the variants
            share = out.get("cost_usd", 0.0) / len(results) if out.get("multi") else o.get("cost_usd", 0.0)
            if o["ok"]:
                nid = "n" + info["aid"][1:] + (f"v{i + 1}" if out.get("multi") else "")
                shutil.copytree(o["dir"], t.node_dir(nid), dirs_exist_ok=True)
                node = Node(id=nid, parent=parent.id, depth=parent.depth + 1, visits=0, action=info["action"],
                            notes=o["notes"], auto_change=o["auto_change"], chash=o["chash"],
                            score=o["score"], eval=o["eval"], cost_usd=share,
                            repairs=o.get("repairs", out.get("repairs", 0)), seconds=rec["seconds"])
                t.add_node(node)
                t.backprop(info["path"], nid)
                admitted.append(nid)
                log(f"{info['aid']}: ADMITTED {nid} score {o['score']:.4f}x ({info['action']}"
                    f"{', screened out' if o['eval'].get('screened') else ''}, repairs {node.repairs}, "
                    f"${share:.2f}) {o['notes'][:110]}")
                if a.final_suite and o["score"] >= a.promote_min and not o["eval"].get("screened"):
                    self.promo_futs.append(self.promo_ex.submit(self.promote_eval, nid))
            else:
                t.add_failure(id=info["aid"] + (f"v{i + 1}" if out.get("multi") else ""), parent=parent.id,
                              action=info["action"], status=o["status"], notes=o.get("notes", ""),
                              error=str(o.get("error", ""))[:700], chash=o.get("chash"), cost_usd=share,
                              repairs=o.get("repairs", out.get("repairs", 0)))
                failed.append(o["status"])
                log(f"{info['aid']}{f'v{i + 1}' if out.get('multi') else ''}: failed ({o['status']}, "
                    f"${share:.2f}) {str(o.get('error', ''))[:100]!r}")
        if not admitted:
            t.backprop(info["path"], None)      # the attempt was a visit; no child to admit
        best_sub = 1 / t.best_sub_L(parent.id)
        rec.update(status="ok" if admitted else (failed[0] if failed else out.get("status", "failed")),
                   nodes=admitted, failed=failed, parent_best_subtree=round(best_sub, 4),
                   scores=[round(t.nodes[n].score, 4) for n in admitted],
                   error="" if admitted else str(out.get("error", results[0].get("error", "")))[:300])
        if len(admitted) == 1:
            rec.update(node=admitted[0], score=rec["scores"][0],
                       vs_parent=round(t.nodes[admitted[0]].score / parent.score, 4))
        t.iterations_done += 1
        self.jlog(rec)
        t.save()

    def promote_eval(self, nid):
        """Asynchronous full evaluation of a promising node (--final-suite x --final-rounds)."""
        t, a = self.tree, self.a
        n = t.nodes[nid]
        log(f"promotion check {nid}: {n.score:.4f}x on {a.suite} -> {a.final_suite} ({a.final_rounds} rounds)")
        try:
            res = evaluate.evaluate(t.node_dir(nid), suite=a.final_suite, rounds=a.final_rounds,
                                    label=f"kf-promo-{nid}")
            evaluate.save_to_cand(res)
            with t.lock:
                n.full_eval = {**self.pack_eval(res), "suite": a.final_suite, "text": res["text"]}
            self.jlog({"event": "promotion", "node": nid, "status": res["status"], "suite": a.final_suite,
                       "score": round(res.get("score", 0.0), 4), "search_score": round(n.score, 4)})
            log(f"promotion {nid}: {res['status']} {res.get('score', 0):.4f}x on {a.final_suite} "
                f"(search {n.score:.4f}x)")
            t.save()
        except Exception as e:  # noqa: BLE001
            log(f"promotion {nid} failed: {e!r}")

    # --------------------------------------------------------------- actions
    def expand(self, aid, parent_id, action, rng):
        t = self.tree
        parent = t.nodes[parent_id]
        d = self.wd / "attempts" / aid
        candidate.init_dir(d, src=t.node_dir(parent_id))
        phdr, pcfg = candidate.load(t.node_dir(parent_id))
        if action == "knob":
            return self.knob_expand(aid, d, parent, phdr, pcfg, rng)
        return self.llm_expand(aid, d, parent, phdr, pcfg)

    def evaluate_node(self, d, aid):
        """Screening ladder: --screen-suite first (cheap); losers keep that score and skip --suite."""
        a = self.a
        if a.screen_suite and a.screen_suite != a.suite:
            res = self._eval(d, a.screen_suite, a.screen_rounds, f"kf-{aid}-screen")
            if res["status"] != "ok":
                return res
            if res["score"] < a.screen_min:
                res["screened"] = True
                res["text"] += f"\nSCREENED OUT: {res['score']:.4f}x < {a.screen_min} on {a.screen_suite}\n"
                return res
        return self._eval(d, a.suite, a.rounds, f"kf-{aid}")

    def _eval(self, d, suite, rounds, label):
        res = evaluate.evaluate(d, suite=suite, rounds=rounds, label=label)
        if res["status"] == "runtime_error" and any(m in str(res.get("error", "")) for m in INFRA_MARKERS):
            time.sleep(20)
            res = evaluate.evaluate(d, suite=suite, rounds=rounds, label=label + "-retry")
        evaluate.save_to_cand(res)
        return res

    def pack_ok(self, aid, d, parent, phdr, pcfg, res, notes, cost, repairs, llm_calls=0):
        hdr, cfgs = candidate.load(d)
        return {"ok": True, "status": "ok", "dir": str(d), "score": res["score"], "eval": self.pack_eval(res),
                "chash": content_hash(hdr, cfgs), "notes": notes, "cost_usd": cost, "repairs": repairs,
                "llm_calls": llm_calls, "auto_change": self.auto_change(phdr, pcfg, hdr, cfgs)}

    @staticmethod
    def auto_change(phdr, pcfg, hdr, cfgs):
        plus = minus = 0
        for l in difflib.unified_diff(phdr.splitlines(), hdr.splitlines(), lineterm="", n=0):
            if l.startswith("+") and not l.startswith("+++"):
                plus += 1
            elif l.startswith("-") and not l.startswith("---"):
                minus += 1
        return f"{knobs.config_diff(pcfg, cfgs)}; header +{plus}/-{minus} lines"

    def knob_expand(self, aid, d, parent, phdr, pcfg, rng):
        t = self.tree
        for _ in range(12):
            new, desc = knobs.mutate(pcfg, rng)
            if new is None:
                return {"ok": False, "status": "no_mutation", "error": desc, "notes": desc}
            h = content_hash(phdr, new)
            if t.reserve_hash(h, aid):
                break
        else:
            return {"ok": False, "status": "duplicate", "error": "all sampled mutations already known",
                    "notes": desc}
        (d / "configs.json").write_text(json.dumps(new, indent=2) + "\n")
        res = self.evaluate_node(d, aid)
        if res["status"] != "ok":
            t.mark_failed_hash(h, aid)
            return {"ok": False, "status": res["status"], "error": self.err_text(res), "notes": desc, "chash": h}
        return self.pack_ok(aid, d, parent, phdr, pcfg, res, desc, 0.0, 0)

    @staticmethod
    def err_text(res, limit=3000):
        if res["status"] in ("verify_failed", "bench_mismatch"):
            lines = [l for l in res["text"].splitlines() if "FAILED" in l or "MISMATCH" in l or "CORRECTNESS" in l]
            return "\n".join(lines)[:limit] or res["text"][:limit]
        return str(res.get("error", res["text"]))[:limit]

    def llm_expand(self, aid, d, parent, phdr, pcfg):
        if self.a.variants > 1:
            return self.llm_expand_multi(aid, d, parent, phdr, pcfg)
        t, a = self.tree, self.a
        cost, calls, repairs = 0.0, 0, 0
        prof_text, prof_target = self.parent_profile(parent)
        k = self.next_focus_index(parent)
        prompt = prompts.revision_prompt(
            focus=prompts.FOCI[k % len(prompts.FOCI)], node=parent, lineage_text=t.lineage_text(parent.id),
            parent_eval_text=self.eval_digest(parent),
            profile_text=prof_text, profile_target=prof_target, siblings_text=self.siblings_text(parent),
            recent_failures_text=self.recent_failures(parent), cur_cfg_text=json.dumps(pcfg, indent=1))
        notes = ""
        last = {"status": "llm_error", "error": ""}
        while True:
            r = llm.run_claude(prompt, d, tools=KF_TOOLS, system=prompts.SYSTEM, add_dirs=(config.SYCL_TLA,),
                               model=a.model, budget_usd=a.llm_call_usd, timeout_s=int(a.llm_timeout_min * 60),
                               log_path=self.wd / "logs" / "claude.jsonl")
            cost += r["cost_usd"]
            calls += 1
            if not r["ok"] and not r["text"]:
                return {"ok": False, "status": "llm_error", "error": r["error"], "notes": notes,
                        "cost_usd": cost, "llm_calls": calls, "repairs": repairs}
            notes = self.parse_note(r["text"]) or notes
            problem = None
            try:
                hdr, cfgs = candidate.load(d)
            except (candidate.CandidateError, ValueError, KeyError, json.JSONDecodeError) as e:
                problem = ("invalid", f"candidate.load/normalize failed: {e}")
            if problem is None and a.llm_code_only and hdr == phdr and repairs < a.max_repairs:
                problem = ("config_only", "You only edited configs.json. Tile / sub-group / prefetch / tile_k / grid "
                                          "changes are explored by a separate cheap knob operator; make a CODE change "
                                          "to grouped_mm_kernel_impl.h (keep the config edits it needs).")
            if problem is None:
                h = content_hash(hdr, cfgs)
                if h == parent.chash:
                    problem = ("no_change", "The files are identical to the parent: make your edit.")
                elif not t.reserve_hash(h, aid):
                    problem = ("duplicate", f"Identical to an existing candidate ({t.owner_of(h)}); try a "
                                            f"different change.")
            if problem is None:
                res = self.evaluate_node(d, aid)
                if res["status"] == "ok":
                    out = self.pack_ok(aid, d, parent, phdr, pcfg, res, notes or "(no note)", cost, repairs, calls)
                    return out
                t.mark_failed_hash(h, aid)
                problem = (res["status"], self.err_text(res))
                if "BASELINE build failed" in problem[1] or (res["status"] == "runtime_error" and any(
                        m in problem[1] for m in INFRA_MARKERS)):
                    return {"ok": False, "status": "env_error", "error": problem[1], "notes": notes,
                            "cost_usd": cost, "llm_calls": calls, "repairs": repairs, "chash": h}
            status, err = problem
            if repairs >= a.max_repairs or (status not in REPAIRABLE and status not in ("no_change", "duplicate", "config_only")):
                return {"ok": False, "status": status, "error": err, "notes": notes, "cost_usd": cost,
                        "llm_calls": calls, "repairs": repairs}
            repairs += 1
            log(f"{aid}: repair {repairs}/{a.max_repairs} after {status}")
            self.jlog({"aid": aid, "event": "repair", "attempt": repairs, "status": status, "error": err[:400]})
            hdr_now = (d / "grouped_mm_kernel_impl.h").read_text()
            cfg_now = json.loads((d / "configs.json").read_text()) if (d / "configs.json").exists() else {}
            prompt = prompts.repair_prompt(
                status=status, error_text=err, prior_note=notes or "(none)", attempt=repairs,
                max_attempts=a.max_repairs, diff_stat=self.auto_change(phdr, pcfg, hdr_now, cfg_now)
                if isinstance(cfg_now, dict) and cfg_now else "n/a")

    def next_focus_index(self, parent):
        t = self.tree
        with t.lock:
            k = self.focus_ctr.setdefault(parent.id, sum(1 for c in parent.children if t.nodes[c].action == "llm")
                                          + sum(1 for f in t.failures if f["parent"] == parent.id
                                                and f["action"] == "llm"))
            self.focus_ctr[parent.id] = k + 1
        return k + sum(map(ord, parent.id)) % 3

    def llm_expand_multi(self, aid, d, parent, phdr, pcfg):
        """One Claude session writes --variants different kernels into variants/vN/; all are
        evaluated in parallel. Variants that fail get up to --max-repairs joint repair sessions."""
        t, a = self.tree, self.a
        K = a.variants
        cost, calls, repairs = 0.0, 0, 0
        prof_text, prof_target = self.parent_profile(parent)
        k0 = self.next_focus_index(parent)
        foci = [prompts.FOCI[(k0 + i) % len(prompts.FOCI)] for i in range(K)]
        vdirs = []
        for i in range(1, K + 1):
            vd = d / "variants" / f"v{i}"
            candidate.init_dir(vd, src=t.node_dir(parent.id))
            vdirs.append(vd)
        prompt = prompts.variants_prompt(
            k=K, foci=foci, node=parent, lineage_text=t.lineage_text(parent.id),
            parent_eval_text=self.eval_digest(parent), profile_text=prof_text, profile_target=prof_target,
            siblings_text=self.siblings_text(parent), recent_failures_text=self.recent_failures(parent),
            cur_cfg_text=json.dumps(pcfg, indent=1))
        notes = {}
        results = [None] * K          # per-variant out dicts (ok or failed)
        hashes = [None] * K
        while True:
            r = llm.run_claude(prompt, d, tools=KF_TOOLS, system=prompts.SYSTEM_MULTI, add_dirs=(config.SYCL_TLA,),
                               model=a.model, budget_usd=a.llm_call_usd * (1 + 0.5 * (K - 1)),
                               timeout_s=int(a.llm_timeout_min * 60), log_path=self.wd / "logs" / "claude.jsonl")
            cost += r["cost_usd"]
            calls += 1
            if not r["ok"] and not r["text"]:
                if all(x is None for x in results):
                    return {"ok": False, "status": "llm_error", "error": r["error"], "notes": "",
                            "cost_usd": cost, "llm_calls": calls, "repairs": repairs}
                break
            notes.update(self.parse_notes_multi(r["text"]))
            # validate + dedupe every variant that is not settled yet
            todo = []
            for i, vd in enumerate(vdirs):
                if results[i] is not None and results[i]["ok"]:
                    continue
                problem = None
                try:
                    hdr, cfgs = candidate.load(vd)
                except (candidate.CandidateError, ValueError, KeyError, json.JSONDecodeError) as e:
                    problem = ("invalid", f"candidate.load/normalize failed: {e}")
                if problem is None and a.llm_code_only and hdr == phdr and repairs < a.max_repairs:
                    problem = ("config_only", "variant only edited configs.json; make a CODE change to "
                                              "grouped_mm_kernel_impl.h (keep the config edits it needs)")
                if problem is None:
                    h = content_hash(hdr, cfgs)
                    if h == parent.chash:
                        problem = ("no_change", "identical to the parent: make your edit")
                    elif any(h == hh for j, hh in enumerate(hashes) if j != i and hh):
                        problem = ("duplicate", "identical to another variant of this session")
                    elif hashes[i] != h and not t.reserve_hash(h, f"{aid}v{i + 1}"):
                        problem = ("duplicate", f"identical to an existing candidate ({t.owner_of(h)})")
                    else:
                        hashes[i] = h
                if problem is None:
                    todo.append(i)
                else:
                    results[i] = {"ok": False, "status": problem[0], "error": problem[1],
                                  "notes": notes.get(i + 1, ""), "dir": str(vd), "chash": hashes[i]}
            # evaluate the valid variants in parallel (each takes its own GPU slot)
            if todo:
                def one(i):
                    return i, self.evaluate_node(vdirs[i], f"{aid}v{i + 1}")
                with cf.ThreadPoolExecutor(max_workers=len(todo)) as ex:
                    for i, res in ex.map(one, todo):
                        if res["status"] == "ok":
                            results[i] = self.pack_ok(f"{aid}v{i + 1}", vdirs[i], parent, phdr, pcfg, res,
                                                      notes.get(i + 1) or "(no note)", 0.0, repairs)
                        else:
                            t.mark_failed_hash(hashes[i], f"{aid}v{i + 1}")
                            results[i] = {"ok": False, "status": res["status"], "error": self.err_text(res),
                                          "notes": notes.get(i + 1, ""), "dir": str(vdirs[i]), "chash": hashes[i]}
                            if "BASELINE build failed" in results[i]["error"] or (
                                    res["status"] == "runtime_error"
                                    and any(m in results[i]["error"] for m in INFRA_MARKERS)):
                                results[i]["status"] = "env_error"
            bad = [i for i, o in enumerate(results) if not o["ok"] and o["status"] in REPAIRABLE
                   or (not o["ok"] and o["status"] in ("no_change", "duplicate", "config_only"))]
            if not bad or repairs >= a.max_repairs:
                break
            repairs += 1
            log(f"{aid}: joint repair {repairs}/{a.max_repairs} of variants {[i + 1 for i in bad]}")
            self.jlog({"aid": aid, "event": "repair", "attempt": repairs,
                       "variants": {i + 1: results[i]["status"] for i in bad}})
            prompt = prompts.repair_multi_prompt(
                failures=[(i + 1, results[i]["status"], results[i]["error"], notes.get(i + 1, "(none)"))
                          for i in bad], attempt=repairs, max_attempts=a.max_repairs)
        ok_any = any(o and o["ok"] for o in results)
        return {"ok": ok_any, "multi": True, "results": [o or {"ok": False, "status": "llm_error",
                                                              "error": "variant not produced", "notes": ""}
                                                        for o in results],
                "status": "ok" if ok_any else "variants_failed",
                "error": "" if ok_any else "; ".join(f"v{i + 1} {o['status']}" for i, o in enumerate(results) if o),
                "notes": " | ".join(f"v{i}: {n[:80]}" for i, n in sorted(notes.items())),
                "cost_usd": cost, "llm_calls": calls, "repairs": repairs}

    @staticmethod
    def parse_notes_multi(text):
        """{variant index: note} from lines 'CHANGE vN: ...'."""
        out = {}
        for m in re.finditer(r"CHANGE v(\d+):\s*(.*?)(?=\n\s*CHANGE v\d+:|\Z)", text or "", re.S):
            out[int(m.group(1))] = m.group(2).strip()[:700]
        return out

    @staticmethod
    def parse_note(text):
        text = (text or "").strip()
        i = text.rfind("CHANGE:")
        return (text[i + 7:] if i >= 0 else text[-500:]).strip()[:700]

    # ---------------------------------------------------- prompt ingredients
    def eval_digest(self, node):
        e = node.eval
        lines = [f"score {node.score:.4f}x on suite {e.get('suite')}; per-op " +
                 ", ".join(f"{k} {v:.3f}x" for k, v in e.get("per_op", {}).items())]
        lines += [f"case {k}: {v['speedup']:.3f}x" for k, v in e.get("per_case", {}).items()]
        lines.append("candidate TFLOPS: " + ", ".join(f"{k} {v}" for k, v in e.get("tflops", {}).items()))
        if e.get("spills"):
            lines.append(f"register spills: {e['spills']}")
        return "\n".join(lines)

    def siblings_text(self, parent):
        t = self.tree
        L = []
        for c in parent.children:
            n = t.nodes[c]
            L.append(f"- {n.id} [{n.action}] {n.notes[:200]} => score {n.score:.4f}x "
                     f"({(n.score / parent.score - 1) * 100:+.1f}% vs parent); {n.auto_change[:160]}")
        for f in t.failures:
            if f["parent"] == parent.id:
                L.append(f"- {f['id']} [{f['action']}] {f['notes'][:160]} => FAILED {f['status']}: "
                         f"{f['error'][:200].replace(chr(10), ' ')}")
        return "\n".join(L) or "(none yet: this is the first child)"

    def recent_failures(self, parent):
        t = self.tree
        fs = [f for f in t.failures if f["parent"] != parent.id and f["status"] in
              ("build_error", "verify_failed", "bench_mismatch", "runtime_error")][-5:]
        return "\n".join(f"- [{f['action']}] {f['notes'][:120]} => {f['status']}: "
                         f"{f['error'][:180].replace(chr(10), ' ')}" for f in fs) or "(none)"

    def parent_profile(self, parent):
        """Profile digest of the parent's weakest op by absolute TFLOPS (cached per node)."""
        t = self.tree
        tf = parent.eval.get("tflops", {})
        pref = {k: v for k, v in tf.items() if k.startswith("tp4ep4_uniform/")} or tf
        if not pref or not self.a.profile:
            return "(profiling disabled)", "n/a"
        target = min(pref, key=pref.get)
        case, op = target.split("/")
        label = f"{op} in {case} at {pref[target]} TFLOPS"
        with t.lock:
            lock = t.profile_locks.setdefault(parent.id, threading.Lock())
        with lock:
            if parent.profile is None and self.a.profile_reuse_pct > 0:
                # reuse the nearest ancestor's digest when the weakest op is the same and its
                # TFLOPS are within --profile-reuse-pct: a knob tweak rarely changes the stall picture
                anc = t.nodes.get(parent.parent) if parent.parent else None
                while anc is not None:
                    atf = anc.eval.get("tflops", {}).get(target)
                    if anc.profile and not anc.profile.startswith("(") and atf and anc.eval.get(
                            "profile_target") == target and abs(atf - pref[target]) / max(atf, 1e-9) * 100 <= \
                            self.a.profile_reuse_pct:
                        parent.profile = f"(profile of ancestor {anc.id}, same weakest op within " \
                                         f"{self.a.profile_reuse_pct:g}% TFLOPS)\n" + anc.profile
                        parent.eval["profile_target"] = target
                        log(f"profile {parent.id}: reusing {anc.id}'s digest ({label})")
                        t.save()
                        break
                    anc = t.nodes.get(anc.parent) if anc.parent else None
            if parent.profile is None:
                log(f"profiling {parent.id}: {label}")
                try:
                    pr = profile.profile(t.node_dir(parent.id), case=case, op=op, label=f"kf-{parent.id}")
                    parent.profile = pr["text"][:4500] if pr.get("ok") else "(profile unavailable) " + pr["text"][:300]
                except Exception as e:  # noqa: BLE001
                    parent.profile = f"(profile failed: {e!r})"
                parent.eval["profile_target"] = target
                t.save()
        return parent.profile, label

    # ------------------------------------------------------------ final phase
    def final_eval(self):
        from .report import write_report
        t, a = self.tree, self.a
        ranked = sorted((n for n in t.nodes.values() if n.id != t.root), key=lambda n: -n.score)
        top = ranked[:a.top_k]
        # nodes already measured on the final suite by the asynchronous promotion check are reused
        todo = [n for n in [t.nodes[t.root]] + top
                if not (n.full_eval and n.full_eval.get("suite") == a.final_suite
                        and n.full_eval.get("status") == "ok")]
        log(f"final: re-evaluating {len(todo)} of root + top {len(top)} on '{a.final_suite}' "
            f"({len(top) + 1 - len(todo)} already have promotion results)")
        def one(n):
            res = evaluate.evaluate(t.node_dir(n.id), suite=a.final_suite, rounds=a.final_rounds,
                                    label=f"kf-final-{n.id}")
            evaluate.save_to_cand(res)
            return n.id, res
        if todo:
            with cf.ThreadPoolExecutor(max_workers=min(len(todo), 6)) as ex:
                for nid, res in ex.map(one, todo):
                    t.nodes[nid].full_eval = {**self.pack_eval(res), "suite": a.final_suite, "text": res["text"]}
                    log(f"final {nid}: {res['status']} {res.get('score', 0):.4f}x on {a.final_suite}")
        t.save()
        write_report(self)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--start-from", default=None,
                    help="root = this candidate dir instead of production (score = its measured "
                         "speedup vs production on --suite)")
    ap.add_argument("--iterations", type=int, default=50, help="total expansion attempts (resume: total target)")
    ap.add_argument("--workers", type=int, default=12,
                    help="parallel expansions; one evaluation needs one GPU tile, so about the number of tiles "
                         "this harness owns (GGEMM_TILES x nodes), <= 48")
    ap.add_argument("--llm-concurrency", type=int, default=4,
                    help="at most this many Claude sessions at once; other workers do knob mutations meanwhile")
    ap.add_argument("--variants", type=int, default=1,
                    help="kernel variants asked from one Claude session (variants/vN/), each becomes a child")
    ap.add_argument("--knob-ratio", type=float, default=0.3, help="fraction of expansions that are knob mutations")
    ap.add_argument("--all-knobs", action="store_true",
                    help="mutate every knob value incl. the ones measured as losing warm (.uc hints, L3-only "
                         "prefetch, GRF-128)")
    ap.add_argument("--model", default=os.environ.get("GGEMM_LLM_MODEL", "opus"))
    ap.add_argument("--max-llm-usd", type=float, default=50.0, help="LLM budget; knobs only afterwards")
    ap.add_argument("--llm-call-usd", type=float, default=4.0, help="cap of one claude session")
    ap.add_argument("--llm-timeout-min", type=float, default=40.0)
    ap.add_argument("--max-wall-min", type=float, default=0.0, help="0 = unlimited")
    ap.add_argument("--max-repairs", type=int, default=2)
    ap.add_argument("--llm-allow-config-only", dest="llm_code_only", action="store_false",
                    help="accept LLM revisions that only edit configs.json (default: ask for a header change "
                         "while repair rounds remain; the knob operator covers config changes)")
    ap.add_argument("--suite", default="search", help="search suite the node score is measured on")
    ap.add_argument("--rounds", type=int, default=5, help="A/B rounds per (case, op) on --suite")
    ap.add_argument("--screen-suite", default="screen", help="first rung of the ladder ('' = none)")
    ap.add_argument("--screen-rounds", type=int, default=5)
    ap.add_argument("--screen-min", type=float, default=0.99,
                    help="below this on the screen suite the candidate keeps that score and skips --suite")
    ap.add_argument("--promote-min", type=float, default=1.01,
                    help="admitted nodes at/above this get an asynchronous --final-suite evaluation")
    ap.add_argument("--promote-workers", type=int, default=2)
    ap.add_argument("--final-suite", default="all")
    ap.add_argument("--final-rounds", type=int, default=11)
    ap.add_argument("--profile-reuse-pct", type=float, default=3.0,
                    help="reuse an ancestor's profile digest if the weakest op is the same within this %% "
                         "TFLOPS (0 = always profile)")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--c", type=float, default=0.1,
                    help="LCB exploration constant on L=1/score (paper: 1.0 on ms latencies; see README)")
    ap.add_argument("--vloss", type=float, default=0.05, help="virtual loss added to L per in-flight pass")
    ap.add_argument("--alpha0", type=float, default=0.5)
    ap.add_argument("--alpha1", type=float, default=0.3)
    ap.add_argument("--anneal-steps", type=int, default=1000, help="root visits over which alpha anneals")
    ap.add_argument("--no-profile", dest="profile", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-only", action="store_true", help="skip the search, rebuild report.md")
    ap.add_argument("--skip-final", action="store_true", help="search only, no full re-evaluation")
    a = ap.parse_args(argv)
    if a.workers > 48:
        ap.error("--workers must be <= 48")
    if a.llm_concurrency < 1 or a.variants < 1:
        ap.error("--llm-concurrency and --variants must be >= 1")
    if a.all_knobs:
        knobs.enable_all()
    f = Forge(a)
    if a.report_only:
        from .report import write_report
        write_report(f)
        return 0
    f.ensure_root()
    f.search()
    if not a.skip_final:
        f.final_eval()
    else:
        from .report import write_report
        write_report(f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
