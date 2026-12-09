"""Promotion gate + sync-back for a tuned candidate.

    python -m ggemm_agent.promote <cand dir> [--runs 2] [--min 1.01] [--install]

A candidate that a harness found (a Kernel Forge node dir, a league global_best)
becomes the new production kernel only after:

  1. verify     --runs independent evaluations on --suite (default all, 19 scored
                cases, --rounds 11, cold operands), each with a fresh hidden
                verification seed: every run must be ok and >= --min vs production
  2. torch      the four torch-xpu-ops kernel files (m/k x bf16/fp16) compile
                against the candidate header (the harness itself builds bf16 only)
  3. standalone a staged copy of the standalone kit with the candidate header
                builds (./build.sh) and passes `--preset check` on a compute node
                (112 cases, bf16 + fp16, tiles 1-4, CPU double reference), then
                prints the dsv3 / dsv3_671b timings for the record
  4. install    (--install only) copy the header into the kit's include dir and
                the torch-xpu-ops checkout's src/ATen/native/xpu/grouped_mm/sycltla,
                rebuild the kit bundle, and show `git status` of both; nothing is
                committed. From then on the harness scores against the new header
                (config.PROD_HEADER points at the kit), so scores reset to 1.0.

Everything is written to RUNS/promote/<timestamp>-<name>/ (summary.md, logs).
The torch compile check runs where this script runs (compile only). The kit
build, its check and the bundle run on a compute node through the harness's
slots: a kit built with the login node's AOT toolchain loads on the GPU but
computes nothing (2026-12-09: 16/112 check cases, err/tol=inf, 650 "TFLOPS").
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import candidate, config, evaluate, slots

MODULE_SH = ("module use {use} >/dev/null 2>&1; module load {mod} >/dev/null 2>&1; ")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def module_prefix():
    use, mod = config.ONEAPI_MODULES.split(":", 1)
    return MODULE_SH.format(use=use, mod=mod)


def sh(cmd, log_path, timeout=3600, cwd=None):
    """bash -lc with the oneAPI module; returns (rc, tail)."""
    p = subprocess.run(["bash", "-lc", module_prefix() + cmd], capture_output=True, text=True, timeout=timeout,
                       cwd=cwd)
    Path(log_path).write_text(f"$ {cmd}\n\n{p.stdout}{p.stderr}")
    return p.returncode, (p.stdout + p.stderr)[-3000:]


def ssh_sh(node, cmd, script_path, log_path, timeout=3600, env=""):
    """Run `cmd` on a compute node in a login shell with the oneAPI module; returns (rc, tail)."""
    script_path = Path(script_path)
    script_path.write_text("#!/bin/bash\n" + module_prefix() + "\n" + env + cmd + "\n")
    try:
        p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", node, f"bash -l {script_path}"],
                           capture_output=True, text=True, timeout=timeout)
        out, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        out, rc = f"timed out after {timeout} s", -9
    Path(log_path).write_text(f"$ ssh {node} {cmd}\n\n{out}")
    return rc, out[-3000:]


# ------------------------------------------------------------------ 1 verify
def step_verify(a, out, cand):
    vdir = out / "verify"
    vdir.mkdir(exist_ok=True)

    def one(i):
        res = evaluate.evaluate(cand, suite=a.suite, rounds=a.rounds, label=f"promote-{out.name}-v{i}")
        (vdir / f"run{i}.txt").write_text(res["text"] + "\n")
        return res

    with ThreadPoolExecutor(max_workers=a.runs) as ex:
        runs = list(ex.map(one, range(a.runs)))
    scores = [r["score"] if r["status"] == "ok" else 0.0 for r in runs]
    ok = all(r["status"] == "ok" for r in runs) and min(scores) >= a.min
    per_op = {}
    for r in runs:
        for k, v in r.get("per_op", {}).items():
            per_op.setdefault(k, []).append(v)
    return {"ok": ok, "scores": scores, "statuses": [r["status"] for r in runs],
            "per_op_mean": {k: sum(v) / len(v) for k, v in per_op.items()},
            "min_required": a.min, "suite": a.suite, "rounds": a.rounds}


# ------------------------------------------------------------- 2 torch files
def step_torch_compile(a, out, cand):
    d = out / "torch_compile"
    ov = d / "overlay/ATen/native/xpu/grouped_mm/sycltla"
    ov.mkdir(parents=True, exist_ok=True)
    shutil.copy(cand / "grouped_mm_kernel_impl.h", ov / "grouped_mm_kernel_impl.h")
    shutil.copy(config.SRC_DIR / "grouped_mm_kernels.h", ov / "grouped_mm_kernels.h")
    tla = config.SYCL_TLA
    files = ["m_bf16", "m_fp16", "k_bf16", "k_fp16"]
    cmds = []
    for f in files:
        cmds.append(f"icpx -fsycl -std=c++20 -O3 -fPIC -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET -I{tla}/include "
                    f"-I{tla}/tools/util/include -I{tla}/applications -I{d / 'overlay'} -I{config.SRC_INCLUDE_ROOT} "
                    f"-fsycl-targets=spir64_gen -Xs '-device {config.AOT_DEVICE}' -Xspirv-translator "
                    "'-spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate' "
                    f"-shared {config.SRC_DIR}/grouped_mm_{f}.cpp -o {d}/lib_{f}.so")

    def one(fc):
        f, c = fc
        rc, tail = sh(c, d / f"{f}.log", timeout=config.BUILD_TIMEOUT_S)
        spills = sorted(set(l.strip() for l in tail.splitlines() if "spill" in l))
        return f, rc == 0 and (d / f"lib_{f}.so").exists(), spills

    with ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(one, zip(files, cmds)))
    return {"ok": all(r[1] for r in res), "files": {f: {"ok": ok, "spills": sp} for f, ok, sp in res}}


# -------------------------------------------------------------- 3 standalone
def stage_kit(a, out, cand):
    """Copy of the standalone kit (sources only) with the candidate header."""
    kit, stage = Path(a.kit), out / "kit"
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(kit, stage, ignore=shutil.ignore_patterns("build", "build-*", "*.tar.gz", ".git", "__pycache__"))
    hdr = stage / "include/ATen/native/xpu/grouped_mm/sycltla/grouped_mm_kernel_impl.h"
    shutil.copy(cand / "grouped_mm_kernel_impl.h", hdr)
    return stage


def step_standalone(a, out, cand):
    stage = stage_kit(a, out, cand)
    with slots.acquire("build", label=f"promote {out.name} kit build") as (node, _):
        log(f"standalone: building staged kit {stage} on {config.short(node)} (about 3 min)")
        rc, tail = ssh_sh(node, f"cd {stage} && XGG_MODULE=none JOBS=16 ./build.sh", out / "standalone_build.sh",
                          out / "standalone_build.log", timeout=config.BUILD_TIMEOUT_S + 300)
    if rc != 0:
        return {"ok": False, "stage": str(stage), "error": "build failed:\n" + tail[-1500:]}
    exe = stage / "build/grouped_mm_standalone"
    runs = {}
    with slots.acquire("gpu", label=f"promote {out.name} standalone check") as (node, tile):
        for name, args in (("check", "--preset check"),
                           ("dsv3_16b", "--preset dsv3_16b --groups 16 --rows-per-group 190 --routing random --cold"),
                           ("dsv3_671b", "--preset dsv3_671b --cold")):
            rc, tail = ssh_sh(node, f"exec {exe} {args}", out / f"standalone_{name}.sh", out / f"standalone_{name}.log",
                              timeout=1800, env=f"export ZE_FLAT_DEVICE_HIERARCHY=FLAT ZE_AFFINITY_MASK={tile}\n")
            summary = [l for l in tail.splitlines() if l.startswith(("PASSED", "FAILED")) or " ms " in l]
            runs[name] = {"rc": rc, "node": config.short(node), "tile": tile, "summary": summary[-8:]}
    ok = runs["check"]["rc"] == 0 and any(l.startswith("PASSED") for l in runs["check"]["summary"])
    return {"ok": ok, "stage": str(stage), "runs": runs}


# ------------------------------------------------------------------ 4 install
def step_install(a, out, cand):
    kit = Path(a.kit)
    targets = [kit / "include/ATen/native/xpu/grouped_mm/sycltla/grouped_mm_kernel_impl.h",
               config.REPO_DIR / "src/ATen/native/xpu/grouped_mm/sycltla/grouped_mm_kernel_impl.h"]
    for t in targets:
        shutil.copy(t, out / f"backup_{t.parent.parent.parent.parent.parent.parent.name}_grouped_mm_kernel_impl.h")
        shutil.copy(cand / "grouped_mm_kernel_impl.h", t)
    shutil.copy(cand / "configs.json", kit / "include/ATen/native/xpu/grouped_mm/sycltla/tuned_configs.json")
    with slots.acquire("build", label=f"promote {out.name} bundle") as (node, _):
        log(f"install: rebuilding the kit and its bundle on {config.short(node)} (about 4 min)")
        rc, tail = ssh_sh(node, f"cd {kit} && XGG_MODULE=none JOBS=16 ./build.sh && XGG_MODULE=none ./bundle.sh",
                          out / "install_bundle.sh", out / "install_bundle.log", timeout=2 * config.BUILD_TIMEOUT_S)
    status = {}
    for name, repo in (("kit", kit), ("torch-xpu-ops", config.REPO_DIR)):
        p = subprocess.run(["git", "-C", str(repo), "status", "--short"], capture_output=True, text=True)
        status[name] = p.stdout.strip()
    return {"ok": rc == 0, "targets": [str(t) for t in targets], "bundle_rc": rc, "git_status": status,
            "note": "configs.json is recorded next to the header as tuned_configs.json; the header's TileCfg "
                    "structs are what production uses, so make sure the candidate's configs match them "
                    "(ggemm-eval diff shows the header change; a config-only win must be folded into the "
                    "TileCfg structs by hand)"}


def write_summary(a, out, cand, steps):
    L = [f"# Promotion gate: {cand}", "", f"run dir {out}", "",
         f"production header: {config.PROD_HEADER}", ""]
    v = steps.get("verify")
    if v:
        L += [f"## 1. verify on `{v['suite']}` x {len(v['scores'])} runs, {v['rounds']} rounds, cold: "
              f"{'PASS' if v['ok'] else 'FAIL'}",
              "scores vs production: " + ", ".join(f"{s:.4f}" for s in v["scores"]) + f" (min required {v['min_required']})",
              "per-op mean: " + ", ".join(f"{k} {x:.3f}x" for k, x in v["per_op_mean"].items()), ""]
    t = steps.get("torch")
    if t:
        L += [f"## 2. torch-xpu-ops kernel files compile: {'PASS' if t['ok'] else 'FAIL'}"]
        L += [f"- {f}: {'ok' if r['ok'] else 'FAIL'} {' '.join(r['spills'])}" for f, r in t["files"].items()] + [""]
    s = steps.get("standalone")
    if s:
        L += [f"## 3. standalone kit (staged at {s.get('stage')}): {'PASS' if s['ok'] else 'FAIL'}"]
        if s.get("error"):
            L += ["```", s["error"], "```"]
        for name, r in (s.get("runs") or {}).items():
            L += [f"### {name} on {r['node']}.{r['tile']} rc={r['rc']}", "```", *r["summary"], "```"]
        L += [""]
    i = steps.get("install")
    if i:
        L += [f"## 4. install: {'done' if i['ok'] else 'bundle FAILED'}", *[f"- {t}" for t in i["targets"]],
              f"- bundle rc {i['bundle_rc']}", f"- {i['note']}", ""]
        for k, st in i["git_status"].items():
            L += [f"git status ({k}):", "```", st or "(clean)", "```"]
    verdict = all(x.get("ok") for k, x in steps.items() if k != "install") and bool(steps)
    L += ["", f"**VERDICT: {'PROMOTABLE' if verdict else 'REJECTED'}**"
          + ("" if not i else " (installed)" if i["ok"] else " (install failed)")]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps({"cand": str(cand), "steps": steps, "promotable": verdict}, indent=1))
    return verdict


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cand")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--min", type=float, default=1.01, help="every verification run must score at least this")
    ap.add_argument("--suite", default="all")
    ap.add_argument("--rounds", type=int, default=11)
    ap.add_argument("--kit", default=str(config.STANDALONE_KIT))
    ap.add_argument("--out", default=None, help="default RUNS/promote/<timestamp>-<cand name>")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--skip-torch", action="store_true")
    ap.add_argument("--skip-standalone", action="store_true")
    ap.add_argument("--install", action="store_true", help="on PROMOTABLE: copy the header into the kit and the "
                                                            "torch-xpu-ops checkout and rebuild the bundle")
    ap.add_argument("--force-install", action="store_true", help="install even if a gate failed")
    a = ap.parse_args(argv)
    cand = Path(a.cand).resolve()
    candidate.load(cand)      # raises if not a candidate dir
    out = Path(a.out) if a.out else config.RUNS / "promote" / f"{time.strftime('%Y%m%d-%H%M%S')}-{cand.name}"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(cand / "grouped_mm_kernel_impl.h", out / "grouped_mm_kernel_impl.h")
    shutil.copy(cand / "configs.json", out / "configs.json")
    log(f"promotion gate for {cand} -> {out}")
    steps = {}
    if not a.skip_verify:
        log(f"1/3 verify: {a.runs} runs on {a.suite}, {a.rounds} rounds")
        steps["verify"] = step_verify(a, out, cand)
        log(f"    scores {steps['verify']['scores']} -> {'PASS' if steps['verify']['ok'] else 'FAIL'}")
    if not a.skip_torch:
        log("2/3 torch-xpu-ops kernel files compile (m/k x bf16/fp16)")
        steps["torch"] = step_torch_compile(a, out, cand)
        log(f"    {'PASS' if steps['torch']['ok'] else 'FAIL'} {steps['torch']['files']}")
    if not a.skip_standalone:
        log("3/3 standalone kit build + --preset check")
        steps["standalone"] = step_standalone(a, out, cand)
        log(f"    {'PASS' if steps['standalone']['ok'] else 'FAIL'}")
    verdict = write_summary(a, out, cand, steps)
    if a.install and (verdict or a.force_install):
        steps["install"] = step_install(a, out, cand)
        verdict = write_summary(a, out, cand, steps)
    print((out / "summary.md").read_text())
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
