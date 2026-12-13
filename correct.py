"""python -B -X utf8 correct.py status|apply|review 目录 ..."""

import argparse
from collections import Counter
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
import json
import sqlite3
import sys

sys.dont_write_bytecode = True
from comicfix import HOME, PROJECT, LIBRARY, history, pairscan
from comicfix.engine import Engine, selection, PreviewStopped
from comicfix.ledger import Workspace, key, stamp
from comicfix.vision import Detector

LABELS = {
    "skipped": "已核验跳过", "matched": "相同内容跳过",
    "supplemented": "已补查拼接", "unavailable": "无法核实页序",
    "checked": "原样保留", "corrected": "替换完成", "recovered": "恢复完成记录",
    "pending": "待恢复记录", "error": "失败", "known": "已记录", "new": "未匹配",
}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description="在指定的漫画目录中核验朝向和相邻拼接，新的旋转建议在窗口中接受后写回")
    parser.add_argument("action", choices=("status", "apply", "review"),
                        help="status 查进度，apply 执行，review 导出待复核页")
    parser.add_argument("targets", nargs="+", help="完整路径或相对漫画库的目录、文件，可指定多个")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--verify", action="store_true", help="忽略快速匹配，按完整 SHA-256 核对内容")
    parser.add_argument("--limit", type=int, help="仅处理前 N 个待核验文件")
    parser.add_argument("--quiet", action="store_true", help="终端只显示摘要和错误，逐本记录仍写入本地明细")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须是正数")
    if args.action in ("status", "review") and (args.verify or args.limit):
        parser.error("--limit 和 --verify 仅用于 apply")
    return args


def _log(fp, payload):
    if fp:
        print(json.dumps(payload, ensure_ascii=False), file=fp, flush=True)


def run(args, db, paths, log, home, backups, workspace, stop, progress, say, factory, *, library=LIBRARY):
    counts = Counter()
    pages = turns = review = 0
    applying = args.action == "apply"
    # 和 selection 一样按库根解析并去重。目录下只有一本也不算显式选文件。
    targets = {key(library.absolute() / raw) for raw in args.targets}
    engine = Engine(db, home, backups, None)
    model = None
    model_failed = False

    def detect(image):
        nonlocal model, model_failed
        if model is None:
            progress({"kind": "stage", "text": "正在加载本机 AI 模型"})
            try:
                model = factory(args.device)
            except Exception:
                model_failed = True
                raise
            say(f"本机模型就绪，Tinylens Base + 漫画 OCR + 人物检测，{model.device}")
            progress({"kind": "stage", "text": "正在逐页核验朝向"})
        try:
            return model(image)
        except BrokenProcessPool:
            model_failed = True
            raise

    engine.detector = detect

    def committed(path, changed):
        with db.guard:
            event = dict(kind="committed", changed=changed, path=str(path),
                         pending=history.count(db, "inbox"))
        progress(event)

    say(f"范围内 {len(paths)} 个文件，" +
        "，".join(f"{ext} {num}" for ext, num in sorted(Counter(p.suffix.lower() for p in paths).items())))
    for index, path in enumerate(paths, 1):
        if stop is not None and stop.is_set():
            raise PreviewStopped
        progress({"kind": "file", "index": index, "count": len(paths), "path": str(path)})
        try:
            with workspace.book(path):
                signature = stamp(path)
                pending = db.pending(path)
                if not applying:
                    row = db.details(path, signature, visible=True)
                    if pending:
                        counts["pending"] += 1
                    elif row:
                        counts["known"] += 1
                        pages += row["pages"]
                        turns += row["turned"]
                        review += row["review"]
                        if row["review"] and args.action == "review":
                            details = json.loads(row["report"])["review"]
                            _log(log, {"path": str(path), "sha256": row["sha256"], "review": details})
                    else:
                        counts["new"] += 1
                    continue
                current = db.current(path, signature)
                explicit = key(path) in targets
                if (not args.verify and not pending and current and not db.recheck(path, current["sha256"])
                        and not pairscan.needed(db, path, current["sha256"], explicit=explicit)):
                    counts["skipped"] += 1
                    continue
                if not args.quiet:
                    say(f"[{index}/{len(paths)}] {path}")
                result = engine.process(path, apply=True, verify=args.verify, explicit=explicit,
                                        progress=progress, stop=stop)
            pairs = result.pairs
            action = result.action
            if action == "matched" and pairs is not None:
                action = "unavailable" if pairs.unavailable else "supplemented"
            counts[action] += 1
            data = {"path": str(path), "action": action, "reused": result.reused}
            paired = 0
            if pairs is not None:
                paired = pairs.published
                data["pair_scan"] = dict(rtl=pairs.rtl, source=pairs.source, checked=pairs.checked,
                                         published=paired, quiet=pairs.quiet, unavailable=pairs.unavailable)
                if not args.quiet:
                    direction = "从右往左" if pairs.rtl else "从左往右"
                    if pairs.unavailable:
                        say("  未能核实正文页序，仅检查方向")
                    else:
                        say(f"  整本{direction}（{pairs.source}），检查 {pairs.checked} 组邻页，"
                            f"新增拼接候选 {paired} 组，过滤弱提示 {pairs.quiet} 页")
            if result.report:
                r = result.report
                pages += r.pages
                turns += len(r.turned)
                candidates = len(r.review) + paired
                if pairs and r.rechecked is None:
                    candidates -= pairs.combined
                review += candidates
                if r.turned or r.review or paired or r.rechecked is not None:
                    committed(path, len(r.turned))
                data.update(asdict(r))
                if not args.quiet:
                    summary = f"旋转 {len(r.turned)} 页，待处理 {len(r.turned)+len(r.review)} 页"
                    if workspace.precheck:
                        summary = f"本次候选 {candidates} 条，已写回 {len(r.turned)} 页"
                    if r.rechecked is not None:
                        kept = r.pages - len(r.turned) - len(r.review)
                        say(f"  复核 {r.pages} 页，确认原向 {kept}，{summary}")
                    else:
                        say(f"  {LABELS[result.action]}，{r.pages} 页，{summary}")
                    for name, angle in r.changes.items():
                        say(f"    {name}  顺时针 {angle}°")
            elif not args.quiet and pairs is None:
                say("  " + LABELS[result.action])
            if result.action == "matched":
                review += paired
                committed(path, 0)
            _log(log, data)
        except (sqlite3.Error, PreviewStopped):
            raise
        except Exception as exc:
            message = f"{type(exc).__name__} {exc}"
            counts["error"] += 1
            say(f"失败 {path}，{message}")
            _log(log, {"path": str(path), "action": "error", "error": message})
            if applying:
                db.error(path, message)
            if model_failed:
                raise
        if args.limit and sum(counts.values()) - counts["skipped"] - counts["matched"] >= args.limit:
            break
    say("，".join(f"{LABELS[k]} {v}" for k, v in sorted(counts.items())))
    extra = ""
    if workspace.precheck:
        from comicfix.precheck import waiting
        extra = f"，等 AI 复核 {waiting(db)} 页"
    say(f"共 {pages} 页，{'实际旋转' if applying else '记录内旋转'} {turns} 页，"
        f"本次候选 {review} 条，全库待处理 {history.count(db, 'inbox')} 页{extra}")
    return 1 if counts["error"] else 0


def main(argv=None, *, library=LIBRARY, home=HOME, state=PROJECT, backups=None, stop=None,
         workspace=None, progress=None, output=None, detector_factory=None):
    args = arguments(argv)
    if output is None:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="backslashreplace")
    say = output or (lambda text: print(text, flush=True))
    progress = progress or (lambda event: None)
    workspace = workspace or Workspace(state)
    try:
        with workspace.use() as db, ExitStack() as stack:
            # 桌面版在启动线程前已建立轮次和复核桥。命令行独立运行时自行管理。
            if args.action == "apply" and workspace.precheck and not workspace.scanning:
                workspace.begin_scan()
                stack.callback(workspace.end_scan)
                if sys.platform == "win32":
                    from comicfix.review_bridge import Bridge
                    bridge = Bridge(workspace, home, library, lambda: None)
                    bridge.start()
                    stack.callback(bridge.join)
                    stack.callback(bridge.stop)
            if args.action == "apply":
                db.remember(args.targets)
            say("正在统计指定范围内的漫画文件…")
            paths = selection(library, args.targets, progress=progress, stop=stop)
            if not paths:
                say("范围内没有支持的漫画文件")
                if args.action == "apply":
                    db.remember([])
                return 0
            log = None
            try:
                if args.action != "status":
                    reports = state / "运行报告"
                    reports.mkdir(exist_ok=True)
                    destination = reports / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + args.action + ".jsonl")
                    log = destination.open("x", encoding="utf-8")
                    say(f"明细 {destination}")
                say(f"进度库 {state / 'records.sqlite3'}")
                result = run(args, db, paths, log, home, backups or state / "原件备份",
                             workspace, stop, progress, say, detector_factory or Detector, library=library)
                if args.action == "apply" and not result and not args.limit:
                    db.remember([])
                return result
            finally:
                if log:
                    log.close()
    except PreviewStopped:
        say("已安全停止，已完成的文件和已核验的页面已保存。")
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main(workspace=Workspace(PROJECT, precheck=True)))
    except KeyboardInterrupt:
        sys.exit("任务中断，下次执行同一范围即可续跑")
    except Exception as exc:
        sys.exit(f"无法继续，{type(exc).__name__} {exc}")
