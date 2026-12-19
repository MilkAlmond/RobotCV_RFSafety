"""One-command integration pipeline (E / 12-17).

Chains: build(optional) -> infer -> quantify -> assess -> render -> contract check.
Every step checks its output; on failure it reports a human-readable reason and
the exact command to fix it, instead of crashing with a traceback.

Demo batches (e.g. data/sim/20261202_demo) ship pred.json / quant.json / risk.json.
When a module is not implemented yet, the pipeline reuses the batch's existing
artifact and marks it REUSE, so the demo can run before D/C finish their modules.
Use --strict to fail instead of reusing.

Usage:
  python src/app/run_pipeline.py --batch data/sim/20261202_demo
  python src/app/run_pipeline.py --batch <dir> --out artifacts/demo_run --strict
  python src/app/run_pipeline.py --batch <dir> --config configs/calib.yaml

Standard library only; cross-platform; safe with Chinese paths.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

STEPS = []


def log(msg, level="INFO"):
    tag = {"INFO": "[  OK ]", "WARN": "[ WARN]", "FAIL": "[ FAIL]",
           "STEP": "[ STEP]", "REUSE": "[REUSE]", "SKIP": "[ SKIP]"}.get(level, "[     ]")
    print("%s %s" % (tag, msg), flush=True)


def run_script(script, args, cwd=ROOT):
    """Run a python script; return (ok, output_tail)."""
    cmd = [sys.executable, str(script)] + [str(a) for a in args]
    try:
        p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=300)
    except subprocess.TimeoutExpired:
        return False, "超时（>300s）"
    except OSError as e:
        return False, "无法启动 Python: %s" % e
    out = (p.stdout or "") + (p.stderr or "")
    return p.returncode == 0, out.strip().splitlines()[-6:] if out.strip() else ["(无输出)"]


def require_json(path, keys=None):
    """Validate that a JSON artifact exists, parses, and has given top-level keys."""
    p = Path(path)
    if not p.exists():
        return False, "缺少产物 %s" % p
    try:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception as e:
        return False, "产物 %s 不是合法 JSON: %s" % (p, e)
    if keys:
        miss = [k for k in keys if k not in d]
        if miss:
            return False, "产物 %s 缺少字段 %s" % (p, ",".join(miss))
    return True, d


def print_tail(lines):
    for ln in lines[-4:]:
        print("       | %s" % ln, flush=True)


def step(name):
    def deco(fn):
        STEPS.append((name, fn))
        return fn
    return deco


@step("推理 infer")
def do_infer(batch, out, config, strict):
    script = ROOT / "src" / "vision" / "infer.py"
    target = out / "pred.json"
    if script.exists():
        ok, tail = run_script(script, ["--input", batch / "frames", "--out", target])
        if not ok:
            hint = "       python %s --input %s --out %s" % (script, batch / "frames", target)
            return False, "D 的推理脚本执行失败。修正建议：\n%s\n       原始报错：\n%s" % (
                hint, "\n".join(tail))
        log("调用 src/vision/infer.py 生成 pred.json")
        return True, "完成"
    src = batch / "pred.json"
    ok, msg = require_json(src, ["frames"])
    if ok and not strict:
        shutil.copyfile(src, target)
        log("src/vision/infer.py 尚未实现，复用批次自带 pred.json（--strict 会拒绝）", "REUSE")
        return True, "完成"
    return False, ("src/vision/infer.py 不存在（D 的模块未完成），且 %s。" % src +
                   ("--strict 模式禁止复用。" if strict else "批次内也没有 pred.json。") +
                   " 修正建议：等 D 交付 infer.py，或换用自带 pred.json 的 demo 批次。")


@step("量化 quantify")
def do_quantify(batch, out, config, strict):
    script = ROOT / "src" / "calib" / "quantify.py"
    if not script.exists():
        return False, "缺少 %s（E 的模块，应已交付）" % script
    target = out / "quant.json"
    args = ["--batch", batch, "--out", target]
    if config and Path(config).exists():
        args += ["--config", config]
    ok, tail = run_script(script, args)
    if not ok:
        return False, "量化脚本执行失败。原始报错：\n" + "\n".join(tail)
    ok, msg = require_json(target, ["calibration", "instances"])
    if not ok:
        return False, msg
    log("quant.json 生成，实例数=%d" % len(msg["instances"]))
    return True, "完成"


@step("风险评估 assess")
def do_assess(batch, out, config, strict):
    script = ROOT / "src" / "risk" / "assess.py"
    target = out / "risk.json"
    if script.exists():
        ok, tail = run_script(script, ["--quant", out / "quant.json", "--out", target])
        if not ok:
            return False, "C 的风险脚本执行失败。原始报错：\n" + "\n".join(tail)
        log("调用 src/risk/assess.py 生成 risk.json")
        return True, "完成"
    src = batch / "risk.json"
    ok, msg = require_json(src, ["instances"])
    if ok and not strict:
        shutil.copyfile(src, target)
        log("src/risk/assess.py 尚未实现，复用批次自带 risk.json（--strict 会拒绝）", "REUSE")
        return True, "完成"
    return False, ("src/risk/assess.py 不存在（C 的模块未完成），且 %s。" % src +
                   ("--strict 模式禁止复用。" if strict else "批次内也没有 risk.json。") +
                   " 修正建议：等 C 交付 assess.py，或换用自带 risk.json 的 demo 批次。")


@step("展示与台账 render")
def do_render(batch, out, config, strict):
    script = ROOT / "src" / "app" / "render.py"
    if script.exists():
        ok, tail = run_script(script, ["--risk", out / "risk.json", "--out", out / "ledger.xlsx"])
        if not ok:
            return False, "C 的展示脚本执行失败。原始报错：\n" + "\n".join(tail)
        log("调用 src/app/render.py 生成台账与风险图")
        return True, "完成"
    log("src/app/render.py 尚未实现（C 的模块），台账/热力图暂缺——不算失败", "SKIP")
    return True, "完成"


@step("契约校验 validate")
def do_validate(batch, out, config, strict):
    script = ROOT / "tools" / "validate_contract.py"
    if not script.exists():
        return False, "缺少契约校验器 %s" % script
    for name in ("frames_meta.csv", "frames", "masks"):
        src = batch / name
        dst = out / name
        if not src.exists():
            continue
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copyfile(src, dst)
    log("已从批次同步 frames/masks/frames_meta.csv 到产物目录")
    ok, tail = run_script(script, ["--batch", out])
    if not ok:
        return False, "产物目录契约校验未通过。原始报错：\n" + "\n".join(tail)
    log("产物目录契约校验通过（53 项）")
    return True, "完成"


def main():
    ap = argparse.ArgumentParser(description="End-to-end integration pipeline")
    ap.add_argument("--batch", default="data/sim/20261202_demo", help="批次目录")
    ap.add_argument("--out", default="artifacts/demo_run", help="产物输出目录")
    ap.add_argument("--config", default="configs/calib.yaml", help="标定配置")
    ap.add_argument("--strict", action="store_true", help="禁止复用批次自带产物")
    ap.add_argument("--with-build", action="store_true", help="附带运行数据管道 build.py")
    args = ap.parse_args()

    batch = Path(args.batch)
    if not batch.is_absolute():
        batch = ROOT / batch
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 64, flush=True)
    print("端到端集成 pipeline  |  batch=%s" % batch, flush=True)
    print("输出目录: %s  |  模式: %s" % (out, "严格（禁止复用）" if args.strict else "演示（允许复用已有产物）"), flush=True)
    print("=" * 64, flush=True)

    if not batch.exists():
        log("批次目录不存在: %s" % batch, "FAIL")
        log("修正建议：先运行 python tools/make_demo.py 生成 demo 批次", "FAIL")
        return 2
    if not (batch / "frames_meta.csv").exists():
        log("批次缺少 frames_meta.csv，契约校验可能失败", "WARN")

    if args.with_build:
        log("数据管道 build 阶段", "STEP")
        script = ROOT / "src" / "dataset" / "build.py"
        ok, tail = run_script(script, ["--raw", ROOT / "data" / "raw",
                                       "--out", ROOT / "data" / "processed"])
        if not ok:
            log("build.py 失败：\n" + "\n".join(tail), "FAIL")
            return 1
        log("数据管道完成")

    results = []
    t0 = time.time()
    for name, fn in STEPS:
        log("%s ..." % name, "STEP")
        try:
            ok, msg = fn(batch, out, args.config, args.strict)
        except Exception as e:
            ok, msg = False, "未预期的异常: %s: %s" % (type(e).__name__, e)
        results.append((name, ok, msg))
        if not ok:
            log("%s 失败：%s" % (name, msg), "FAIL")
            log(" pipeline 中止于「%s」，前序产物仍保留在 %s" % (name, out), "FAIL")
            return 1

    print("-" * 64, flush=True)
    print("汇总（耗时 %.1fs）" % (time.time() - t0), flush=True)
    for name, ok, _ in results:
        print("  %-22s %s" % (name, "PASS" if ok else "FAIL"), flush=True)
    print("产物目录: %s" % out, flush=True)
    print("=" * 64, flush=True)
    log("端到端链路跑通。连续演示三次请重复运行本脚本，或双击 run_demo.bat。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
