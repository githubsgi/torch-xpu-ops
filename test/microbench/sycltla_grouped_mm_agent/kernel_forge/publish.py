"""Publish validated winners of a Kernel Forge run to git, periodically.

    python -m kernel_forge.publish --workdir RUNDIR [--min 1.01] [--every-min 20] [--once]

Every --every-min minutes: load RUNDIR/tree.json, take the nodes whose asynchronous
full evaluation (`full_eval`, suite `all`, 11 rounds, cold) is ok and >= --min vs
production, and for every one not yet published (state in RUNDIR/published.json):
  * copy header, configs.json, last_eval.txt and the full-eval text into
    kernel_forge/results/<run>/<node>_<score>/ of this checkout, refresh
    results/<run>/report.md, commit and push the current branch
    (ggemm-agent/standalone) to origin;
  * copy the same into kernels/sycltla_grouped_mm/tuned/<run>/<node>_<score>/ of the
    standalone kit repo (~/ANL/distributed), commit only those files, push its
    current branch.
The production header of the kit is NOT replaced here (that would move the baseline
of the running loop); run `ggemm-promote <node dir> --install` for that.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import _paths  # noqa: F401
from ggemm_agent import config

from .tree_store import Tree

AGENT_DIR = Path(__file__).resolve().parent.parent
KIT = config.STANDALONE_KIT


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def git(repo, *args, check=False):
    p = subprocess.run(["git", "-C", str(repo)] + list(args), capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} in {repo}: {p.stderr.strip()[-500:]}")
    return p


def copy_node(src, dst, node):
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("grouped_mm_kernel_impl.h", "configs.json", "last_eval.txt"):
        if (src / f).exists():
            shutil.copy(src / f, dst / f)
    fe = node.full_eval or {}
    (dst / "full_eval.txt").write_text(fe.get("text", "") + "\n")
    (dst / "node.json").write_text(json.dumps({k: v for k, v in node.to_json().items() if k != "profile"}, indent=1))
    try:
        prod = config.PROD_HEADER.read_text().splitlines(keepends=True)
        cand = (src / "grouped_mm_kernel_impl.h").read_text().splitlines(keepends=True)
        import difflib
        (dst / "header.diff").write_text("".join(difflib.unified_diff(
            prod, cand, "production/grouped_mm_kernel_impl.h", "candidate/grouped_mm_kernel_impl.h")))
    except OSError:
        pass


def publish_once(a, state):
    wd = Path(a.workdir).resolve()
    if not (wd / "tree.json").exists():
        return 0
    t = Tree.load(wd)
    # Scores are vs production. With --start-from the root (seed) may itself differ from
    # production on the final suite, so a win must beat BOTH --min and the root's own full
    # score by the same margin (the root's full_eval comes from the loop's final phase).
    root_fe = t.nodes[t.root].full_eval or {}
    root_full = root_fe.get("score") if root_fe.get("status") == "ok" and root_fe.get("suite") == a.final_suite else None
    thr = a.min if root_full is None else max(a.min, root_full * a.min)
    state["root_full"] = root_full
    state["threshold"] = thr
    wins = []
    for n in t.nodes.values():
        fe = n.full_eval
        if n.id == t.root or not fe or fe.get("status") != "ok" or fe.get("suite") != a.final_suite:
            continue
        if fe["score"] >= thr and n.id not in state["published"]:
            wins.append(n)
    if not wins:
        return 0
    wins.sort(key=lambda n: -n.full_eval["score"])
    run = a.run_name or wd.name
    res_dir = AGENT_DIR / "kernel_forge/results" / run
    kit_dir = KIT / "tuned" / run
    for n in wins:
        tag = f"{n.id}_{n.full_eval['score']:.4f}"
        copy_node(t.node_dir(n.id), res_dir / tag, n)
        copy_node(t.node_dir(n.id), kit_dir / tag, n)
        state["published"][n.id] = {"score": n.full_eval["score"], "search_score": n.score, "time": time.strftime("%F %T")}
        log(f"publish {n.id}: {n.full_eval['score']:.4f}x on {a.final_suite} (search {n.score:.4f}x) {n.notes[:90]}")
    if (wd / "report.md").exists():
        shutil.copy(wd / "report.md", res_dir / "report.md")
    summary = ["# Published winners of run " + run, "", f"source {wd}", "",
               f"scores are vs production; the tree root (seed) measures {root_full} on `{a.final_suite}`, "
               f"publish threshold {thr:.4f}", "",
               "| node | full (`all`, cold, 11 rounds) | search | note |", "|---|---|---|---|"]
    for nid, v in sorted(state["published"].items(), key=lambda x: -x[1]["score"]):
        summary.append(f"| {nid} | {v['score']:.4f} | {v['search_score']:.4f} | {t.nodes[nid].notes[:120].replace('|', '/')} |")
    (res_dir / "README.md").write_text("\n".join(summary) + "\n")
    (kit_dir / "README.md").write_text("\n".join(summary) + "\n")
    (wd / "published.json").write_text(json.dumps(state, indent=1))
    best = wins[0]
    msg = (f"grouped GEMM agent: {run} winner {best.id} {best.full_eval['score']:.4f}x on {a.final_suite}\n\n"
           + "\n".join(f"- {n.id}: {n.full_eval['score']:.4f}x (search {n.score:.4f}x): {n.notes[:200]}" for n in wins)
           + "\n\nCo-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>\n")
    kit_repo = Path(subprocess.run(["git", "-C", str(KIT), "rev-parse", "--show-toplevel"], capture_output=True,
                                   text=True).stdout.strip() or KIT)
    for repo, rel in ((AGENT_DIR.parents[2], res_dir), (kit_repo, kit_dir)):
        try:
            git(repo, "add", "-A", str(rel), check=True)
            c = git(repo, "commit", "-q", "-m", msg)
            if c.returncode != 0 and "nothing to commit" not in c.stdout + c.stderr:
                raise RuntimeError(c.stderr.strip()[-300:])
            p = git(repo, "push", "-q")
            log(f"  {repo.name}: commit rc={c.returncode} push rc={p.returncode} {p.stderr.strip()[-150:]}")
        except RuntimeError as e:
            log(f"  {repo.name}: git failed: {e}")
    return len(wins)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--min", type=float, default=1.01)
    ap.add_argument("--final-suite", default="all")
    ap.add_argument("--every-min", type=float, default=20)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    sf = Path(a.workdir) / "published.json"
    state = json.loads(sf.read_text()) if sf.exists() else {"published": {}}
    while True:
        try:
            n = publish_once(a, state)
            if n:
                log(f"published {n} node(s)")
        except Exception as e:  # noqa: BLE001
            log(f"publish failed: {e!r}")
        if a.once:
            return 0
        time.sleep(a.every_min * 60)


if __name__ == "__main__":
    sys.exit(main())
