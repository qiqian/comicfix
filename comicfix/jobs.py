"""持久化手工调整。前台只登记请求，后台按书合并写回。"""

import json
from pathlib import Path
from threading import Condition, Thread
from time import monotonic

from . import history
from .engine import Engine, _link, _unchanged, selection
from .ledger import key, now, serialized, stamp
from .pages import PACKAGES, Report
from .vision import digest


# 旧版可能留有 PDF 操作。保留队列原记录，启动和重试均不执行。
_ACTIVE = "lower(substr(path,-4)) <> '.pdf'"


@serialized
def enqueue(db, edit_id, angle, *, accept_after=False):
    """仅核对库内记录。实际原书由后台写回时核对。"""
    with db.conn:
        return _queue_rotation(db, edit_id, angle, accept_after)


@serialized
def enqueue_pair_turn(db, preview, angle):
    """一次提交否决配对、释放另一页并只旋转选中页。失败则保留原待办。"""
    from . import pairscan

    if (not preview.get("pair") or preview["id"] >= 0 or type(angle) is not int
            or angle not in (90, 180, 270)):
        raise ValueError("请先试转配对中的当前页")
    pk, name = preview["path_key"], preview["name"]
    first, second = preview["pair"]["first"], preview["pair"]["second"]
    if {name, preview["partner"]} != {first, second}:
        raise ValueError("所选页面与配对不符，请刷新")
    with db.conn as conn:
        source = history._neighbor_record(db, Path(preview["path"]), name)
        if any(source[k] != preview[k] for k in ("path_key", "current_stamp", "current_sha")):
            raise ValueError("书的版本已变化，请重新预览")
        if db.pending(Path(preview["path"])):
            raise ValueError("本书正在写回，请稍后再试")
        pair = conn.execute("""SELECT id FROM questions WHERE id=? AND path_key=?
            AND pair_anchor=? AND partner=? AND confirmed_at IS NULL""",
            (-preview.get("source_id", preview["id"]), pk, first, second)).fetchone()
        if pair:
            # 选中页即将改变方向，旧角度的候补接缝不能再占用它。另一页仍可参与递补。
            conn.execute("DELETE FROM pair_alternatives WHERE path_key=? AND ? IN (first,second)", (pk, name))
            pairscan.dismiss(db, pair["id"])
        elif not conn.execute("SELECT 1 FROM pair_rejections WHERE path_key=? AND first=? AND second=?",
                              (pk, first, second)).fetchone():
            raise ValueError("配对已变化，请刷新")
        # AI 恰好在试转期间放行这对时，仍允许提交，前提是选中页没有新的配对。
        if conn.execute("SELECT 1 FROM questions WHERE path_key=? AND ? IN (pair_anchor,partner)",
                        (pk, name)).fetchone():
            raise ValueError("此页已有新配对，请刷新")
        return _queue_page_turn(db, pk, name, angle)


@serialized
def enqueue_neighbor_turn(db, path, name, signature, angle):
    """只确认预览中的一页，不能借邻页操作取消另一组配对。"""
    if not name or type(angle) is not int or angle not in (90, 180, 270):
        raise ValueError("请先试转要确认的页面")
    with db.conn as conn:
        row = history._neighbor_record(db, path, name)
        if row["current_stamp"] != signature:
            raise ValueError("书的版本已变化，请重新预览")
        if db.pending(path):
            raise ValueError("本书正在写回，请稍后再试")
        pk = row["path_key"]
        if conn.execute("SELECT 1 FROM questions WHERE path_key=? AND ? IN (pair_anchor,partner)",
                        (pk, name)).fetchone():
            raise ValueError("此页另有配对，请在待处理中打开该配对再确认转向")
        return _queue_page_turn(db, pk, name, angle)


def _queue_page_turn(db, pk, name, angle):
    # 优先沿用已有修改链。没有独立记录的漏检页在同一事务中补建单页记录。
    conn = db.conn
    current = conn.execute("""SELECT id FROM edits WHERE path_key=? AND name=?
        AND replaced_by IS NULL ORDER BY id DESC LIMIT 1""", (pk, name)).fetchone()
    if current:
        edit_id = current["id"]
    else:
        conn.execute("""INSERT OR IGNORE INTO questions
            (path_key,name,guess,score,model,opened_at,priority,suggestion,precheck)
            VALUES(?,?,?,1,'manual',?,1,?,'manual')""", (pk, name, angle, now(), angle))
        edit_id = -conn.execute("SELECT id FROM questions WHERE path_key=? AND name=?",
                                (pk, name)).fetchone()["id"]
    return _queue_rotation(db, edit_id, angle, True)


def change_turn(workspace, path, name, signature, queued, angle):
    """改正尚未写回的转向。queued 是预览时已排队的角度，angle 是改正后的角度，均相对现书，0 表示不转了、保留原向。"""
    if (type(queued) is not int or queued not in (90, 180, 270) or type(angle) is not int
            or angle not in (0, 90, 180, 270) or angle == queued):
        raise ValueError("请先试转要改正的页面")
    # 写回按任务编号移除队列，不再核对角度。先取书锁，改动就不会落在正在写回的旧角度后面。
    lock = workspace.book(path)
    if not lock.acquire(timeout=5):
        raise ValueError("书正在处理，请稍后再试")
    try:
        with workspace.use() as db, db.guard, db.conn as conn:
            row = history._neighbor_record(db, path, name)
            if row["current_stamp"] != signature:
                raise ValueError("书的版本已变化，请重新预览")
            if db.pending(path):
                raise ValueError("本书正在写回，请稍后再试")
            job = conn.execute("""SELECT id,edit_id,angle FROM repair_queue WHERE path_key=? AND name=?
                AND join_info IS NULL AND error IS NULL""", (row["path_key"], name)).fetchone()
            # 旧的恢复操作存为 0°，实际角度由现书累计方向得出。
            if not job or (job["angle"] or -row["total"] % 360) != queued:
                raise ValueError("这一页的排队转向已变化，请重新预览")
            if angle:
                conn.execute("UPDATE repair_queue SET angle=?,accept_after=1,created_at=? WHERE id=?",
                             (angle, now(), job["id"]))
                return
            conn.execute("DELETE FROM repair_queue WHERE id=?", (job["id"],))
            # 漏检页的记录是排队时补建的，其中的角度就是刚撤下的转向，不能再当作建议。
            conn.execute("UPDATE questions SET guess=0,suggestion=0 WHERE id=? AND model='manual'",
                         (-job["edit_id"],))
            # 转回现书方向等同于接受中图的原向。接受失败时连同撤下的任务一起回滚。
            history.accept(db, job["edit_id"])
    finally:
        lock.release()


def _queue_rotation(db, edit_id, angle, accept_after):
    if type(edit_id) is not int or not 0 < abs(edit_id) < 2**63 or type(angle) is not int:
        raise ValueError("页面记录或旋转角度无效")
    row = history._repair_record(db, edit_id, angle)
    path = Path(row["path"])
    if key(path) != row["path_key"] or not row["current_sha"]:
        raise ValueError("本书已被移走或替换，请刷新记录")
    if db.conn.execute("SELECT 1 FROM repair_queue WHERE path_key=? AND join_info IS NOT NULL AND ? IN (name,partner)",
                       (row["path_key"], row["name"])).fetchone():
        raise ValueError("这一页已加入拼接队列")
    history._check_history(db, path, [row], row["current_sha"])
    pending = db.pending(path)
    if pending:
        manual = json.loads(pending["report"]).get("manual")
        items = manual.get("items") if isinstance(manual, dict) else None
        if (not isinstance(items, list) or not items
                or not all(isinstance(i, dict) and i.get("job_id") for i in items)):
            raise ValueError("本书有其他未完成的写回，请稍后刷新记录再试")
    saved = db.conn.execute("""
        INSERT INTO repair_queue(edit_id,path_key,path,name,angle,created_at,accept_after)
        VALUES(?,?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
        (edit_id, row["path_key"], row["path"], row["name"], angle, now(), int(accept_after)))
    if not saved.rowcount:
        raise ValueError("这一页已经排队，请勿重复提交")
    # 包括已写回页临时关联的拼接回查。人工先操作时，撤销所有在途令牌。
    db.conn.execute("""UPDATE questions SET precheck='manual',review_token=NULL,review_until=0,review_sending=0
                       WHERE path_key=? AND name=?""", (row["path_key"], row["name"]))
    return saved.lastrowid


@serialized
def enqueue_join(db, edit_id, join_spec):
    """确认后原子保留两页。只查登记库，读原书、核对相邻关系、合成均由后台进行。"""
    from .spread import validate
    validate(join_spec)
    if type(edit_id) is not int or not 0 < abs(edit_id) < 2**63:
        raise ValueError("拼接页面记录无效")
    row = history._repair_record(db, edit_id, 0, joining=True)
    if edit_id < 0 and row["pair_info"]:
        # 配对基于书中当前图，沿用邻页拼接的累计方向与校验机制。
        row = history._neighbor_record(db, Path(row["path"]), row["name"])
        edit_id = None
    return _queue_pair(db, edit_id, row, join_spec)


@serialized
def enqueue_neighbor_join(db, path, center_name, spec):
    """移到邻页后只占用实际选中的两张图。新中间页可以从未进过待处理。"""
    from .spread import validate
    validate(spec)
    if center_name not in spec["names"]:
        raise ValueError("拼接页与当前中间页不符，请重新预览")
    row = history._neighbor_record(db, Path(path), center_name)
    return _queue_pair(db, None, row, spec)


def _queue_pair(db, edit_id, row, join_spec):
    path = Path(row["path"])
    names = join_spec["names"]
    pk = row["path_key"]
    if (path.suffix.lower() not in PACKAGES or key(path) != pk or not row["current_sha"]
            or join_spec["stamp"] != row["current_stamp"] or row["name"] not in names):
        raise ValueError("拼接预览与当前记录不符，请重新打开前后页")
    history._check_history(db, path, [row], row["current_sha"])
    history._check_joinable(db, pk, names)
    if db.pending(path):
        raise ValueError("这本书正在写回，请稍后重新打开前后页")
    partner = next(n for n in names if n != row["name"])
    with db.conn:
        if db.conn.execute("""SELECT 1 FROM repair_queue WHERE path_key=?
                            AND (name IN (?,?) OR partner IN (?,?))""", (pk, *names, *names)).fetchone():
            raise ValueError("所选页面已排队，不能重复拼接或旋转")
        saved = db.conn.execute("""INSERT INTO repair_queue
            (edit_id,path_key,path,name,angle,created_at,accept_after,partner,join_info)
            VALUES(?,?,?,?,0,?,1,?,?)""",
            (edit_id, pk, row["path"], row["name"], now(), partner, json.dumps(join_spec, ensure_ascii=False)))
        # 排队期间由 repair_queue 屏蔽两页及关联配对。保留原复核状态，撤回后自动恢复，
        # 但已在传输或判断中的旧令牌不能再次生效。
        db.conn.execute("""UPDATE questions SET review_token=NULL,review_until=0,review_sending=0
                           WHERE path_key=? AND (name IN (?,?) OR pair_anchor IN (?,?) OR partner IN (?,?))""",
                        (pk, *names, *names, *names))
        return saved.lastrowid


@serialized
def enqueue_trim(db, edit_id, trim_spec):
    """把已拼接页的接缝调整交给拼接队列。没有第二个成员，不再合并页面。"""
    row = history._trim_source(db, edit_id, trim_spec)
    if db.pending(Path(row["path"])):
        raise ValueError("本书正在写回，请稍后重新预览去白边效果")
    with db.conn:
        if row["trim_pending"] or db.conn.execute("SELECT 1 FROM repair_queue WHERE path_key=? AND partner=?",
                                                (row["path_key"], row["name"])).fetchone():
            raise ValueError("拼接页已有排队操作，请勿重复提交")
        saved = db.conn.execute("""INSERT INTO repair_queue
            (edit_id,path_key,path,name,angle,created_at,accept_after,join_info)
            VALUES(?,?,?,?,0,?,1,?)""",
            (edit_id, row["path_key"], row["path"], row["name"], now(), json.dumps(trim_spec)))
        return saved.lastrowid


# 暂存事务可能已经替换了原书，绝不能撤回或跳过恢复。
_CAN_CANCEL = """join_info IS NOT NULL AND error IS NOT NULL AND NOT EXISTS (
                 SELECT 1 FROM pending WHERE pending.path_key=repair_queue.path_key)"""


@serialized
def failed_joins(db):
    return db.conn.execute(f"""SELECT id,path,name,partner,error FROM repair_queue
                               WHERE {_CAN_CANCEL} ORDER BY id""").fetchall()


@serialized
def cancel_failed_join(db, job_id):
    """只释放指定任务。重新排队、已完成或出现暂存事务时不做修改。"""
    if type(job_id) is not int or not 0 < job_id < 2**63:
        raise ValueError("请选择一项失败的拼接或去白边任务")
    with db.conn:
        return db.conn.execute(f"DELETE FROM repair_queue WHERE id=? AND {_CAN_CANCEL}", (job_id,)).rowcount


@serialized
def status(db):
    queued, failed = db.conn.execute(
        f"SELECT COUNT(*)-COUNT(error),COUNT(error) FROM repair_queue WHERE {_ACTIVE}").fetchone()
    error = db.conn.execute(
        f"SELECT error FROM repair_queue WHERE {_ACTIVE} AND error IS NOT NULL ORDER BY id LIMIT 1").fetchone()
    return queued, failed, error[0] if error else ""


def _queued_books(db):
    return db.conn.execute(f"""
        SELECT path,path_key,COUNT(*) AS tasks FROM repair_queue
        WHERE {_ACTIVE} AND error IS NULL GROUP BY path_key ORDER BY MIN(id)""").fetchall()


def _deferred(db, pk):
    """复用整本书未筛选的待处理条件。已排队的两页不再算待办，等 AI 的仍算。"""
    # 替换前后若中断，必须先核对现书并恢复事务，否则其余页面也可能无法查看。
    if db.conn.execute("SELECT 1 FROM pending WHERE path_key=?", (pk,)).fetchone():
        return False
    for source, mode in ((history._QUESTIONS, "review"), (history._EDITS, "pending")):
        where, _ = history._filter(mode, "")
        if db.conn.execute("SELECT 1" + source + "WHERE e.path_key=? AND " + where + " LIMIT 1",
                           (pk,)).fetchone():
            return True
    return False


@serialized
def deferred_count(db):
    """等待同书待办清空的操作数，与 status 相同，拼接一对计一项。"""
    return sum(book["tasks"] for book in _queued_books(db) if _deferred(db, book["path_key"]))


@serialized
def retry(db):
    with db.conn:
        return db.conn.execute(f"UPDATE repair_queue SET error=NULL WHERE {_ACTIVE} AND error IS NOT NULL").rowcount


@serialized
def _fail(db, jobs, message):
    # 只标记这次尝试过、且没有随改动提交的请求。用户可能已追加同书的新页。
    with db.conn:
        db.conn.executemany("UPDATE repair_queue SET error=? WHERE id=?",
                            [(message, job["id"]) for job in jobs])


def _check_batch(db, path, jobs, pending, report):
    """崩溃前的批次可以是当前队列的子集，不能仅凭书名认领别的操作。"""
    items = (report.manual or {}).get("items")
    if not items or pending["path"] != str(path) or pending["original"] == pending["expected"]:
        raise ValueError("这本书另有未完成的操作，保留原件和暂存记录")
    remaining = {job["id"]: job for job in jobs}
    rows = []
    joined = set()
    for item in items:
        job = remaining.pop(item.get("job_id"), None)
        if (job and job.get("join_info")) or item.get("join_info"):
            if not job or not job.get("join_info") or rows or pending["backup"]:
                raise ValueError("暂存拼接与当前队列不一致")
            row, spec = history._join_record(db, path, job)
            details = item.get("join_details") or {}
            if (pending["original"] != row["current_sha"] or pending["path_key"] != row["path_key"]
                    or item.get("join_info") != job["join_info"] or item.get("source_name") != job["name"]
                    or item["angle"] != 0):
                raise ValueError("暂存拼接的队列或原书版本不符")
            if job["partner"] is None:
                if len(items) != 1:
                    raise ValueError("去白边操作必须单独恢复")
                history._check_trim_result(row, spec, details)
                previous = Report(**json.loads(db.conn.execute(
                    "SELECT report FROM results WHERE sha256=?", (row["current_sha"],)).fetchone()[0]))
                if (item.get("trim_edit") != row["id"] or item["name"] != row["name"] or "removed" in item
                        or item["total"] != row["current_total"]
                        or report.turned.get(row["name"], {}).get("angle", 0) != item["total"]
                        or report.pages != previous.pages or report.turned != previous.turned
                        or report.review != previous.review or report.model != previous.model):
                    raise ValueError("暂存去白边记录与原拼接页不符")
                return
            from .spread import check_details
            check_details(details, item["name"])
            if ("trim_edit" in item or joined.intersection(spec["names"])
                    or {item["name"], item["removed"]} != set(spec["names"])
                    or any(details.get(k) != v for k, v in spec.items())
                    or details.get("retained") != item["name"]
                    or item["total"] != 0
                    or any(n in report.turned or n in report.review for n in spec["names"])):
                raise ValueError("暂存拼接的页面、角度或原书记录不符")
            joined.update(spec["names"])
            continue
        if (joined or not job or job["name"] != item["name"] or job["path_key"] != pending["path_key"]
                or key(job["path"]) != job["path_key"]):
            raise ValueError("暂存记录与本次修复队列不一致")
        row = history._repair_record(db, job["edit_id"], job["angle"])
        rows.append(row)
        delta = job["angle"] or (-row["total"]) % 360
        if (row["current_sha"] != pending["original"] or row["path_key"] != job["path_key"]
                or row["name"] != job["name"] or item["angle"] != delta
                or item.get("basis_sha") != (row["basis_sha"] if job["edit_id"] > 0 else None)
                or item.get("basis") != ((row["basis"] if pending["backup"] else "")
                                         if job["edit_id"] > 0 else None)
                or item["total"] != (row["total"] + delta) % 360
                or report.turned.get(job["name"], {}).get("angle", 0) != item["total"]):
            raise ValueError("暂存修复与原书记录或旋转角度不一致")
    if joined:
        previous = Report(**json.loads(db.conn.execute(
            "SELECT report FROM results WHERE sha256=?", (pending["original"],)).fetchone()[0]))
        for name in joined:
            previous.turned.pop(name, None)
            previous.review.pop(name, None)
        if (report.pages != previous.pages - len(items) or report.turned != previous.turned
                or report.review != previous.review or report.model != previous.model):
            raise ValueError("暂存拼接后的页数或其余页面记录不符")
        return
    history._check_history(db, path, rows, pending["original"])


def _recover(db, library, path, jobs):
    pending = db.pending(path)
    if not pending:
        return False
    report = Report(**json.loads(pending["report"]))
    with db.guard:
        _check_batch(db, path, jobs, pending, report)
    if not path.is_file() or selection(library, [str(path)]) != [path]:
        raise ValueError("未找到待恢复的原书")
    signature = stamp(path)
    actual = digest(path)
    if actual not in (pending["original"], pending["expected"]):
        raise ValueError("修复中断后文件被其他程序修改，保留原件和暂存记录")
    backup = pending["backup"]
    if backup:
        legacy = Path(backup)
        if _link(legacy) or not legacy.is_file() or digest(legacy) != pending["original"]:
            raise ValueError("修复中断后原件备份缺失或已变化")
    _unchanged(path, signature)
    with db.guard:
        if db.pending(path) != pending:
            raise ValueError("暂存记录已变化，不能恢复本次写入")
        if actual == pending["expected"]:
            # 替换已经落盘。finish 在同一事务内创建修改记录、移除所属队列项。
            db.finish(path, signature, actual, "recovered", report, pending["original"], backup)
            return True
        current = db.current(path, signature)
        if not current or current["sha256"] != actual:
            raise ValueError("修复中断后原书的文件信息发生变化，请先核验")
        # 原件仍是写回前的同一份文件。请求继续留在队列，重新合并并写回。
        with db.conn:
            db.conn.execute("DELETE FROM pending WHERE path_key=?", (pending["path_key"],))
    return False


class RepairWorker(Thread):
    """启动时接续队列。关闭时不再取新书，已经开始的一册正常提交。"""

    QUIET_SECONDS = 2.0
    MAX_WAIT = 8.0
    INBOX_POLL = .5

    def __init__(self, workspace, home, library, notify, *, defer_inbox=False):
        super().__init__(name="comicfix-repairs", daemon=False)
        self.workspace, self.home, self.library = workspace, home, library
        self.notify = notify
        self.defer_inbox = defer_inbox
        self.last_error = ""
        self._condition = Condition()
        self._closing = False
        self._flush = False
        self._first = None
        self.wake()

    def wake(self):
        with self._condition:
            t = monotonic()
            if self._first is None:
                self._first = t
            # 桌面已按整本待办合批，无需让另一本已完成的书等待再次点击。
            self._due = t if self.defer_inbox or self._flush else min(self._first + self.MAX_WAIT,
                                                                     t + self.QUIET_SECONDS)
            self._condition.notify()

    def flush(self):
        """安全停止时一次性执行所有已入队的操作，不确认未处理页，也不重试失败项。"""
        with self._condition:
            if not self._closing:
                self._flush = True
                self.wake()

    def flushing(self):
        with self._condition:
            return self._flush

    def stop(self):
        with self._condition:
            self._closing = True
            self._flush = False
            self._condition.notify()

    def _ready(self):
        with self._condition:
            while not self._closing:
                if self._first is None:
                    self._condition.wait()
                elif (delay := self._due - monotonic()) > 0:
                    self._condition.wait(delay)
                else:
                    self._first = None
                    return True
        return False

    def _pause(self):
        return self._closing or self._first is not None

    def _notify(self):
        try:
            self.notify()
        except Exception as exc:
            self.last_error = f"通知窗口失败，{exc}"

    def _wait_for_change(self, db, changes):
        # 保留原图、否决配对、AI 复核都能清空一本书的待办，却不会入队。
        # 所有线程共用一个连接。闲时只比较内存计数，不轮询网络盘，也不持有书锁。
        while True:
            with self._condition:
                if self._condition.wait_for(self._pause, timeout=self.INBOX_POLL):
                    return False
            with db.guard:
                if db.conn.total_changes != changes:
                    return True

    def _drain(self, db):
        engine = Engine(db, self.home, self.workspace.state / "原件备份", None)
        started = False
        while True:
            defer = self.defer_inbox and not self.flushing()
            with db.guard:
                books = _queued_books(db)
                if not books:
                    return
                changes = db.conn.total_changes
                if defer:
                    books = [book for book in books if not _deferred(db, book["path_key"])]
            if not books:
                if not self._wait_for_change(db, changes):
                    return
                continue
            busy = False
            for book in books:
                path = Path(book["path"])
                lock = self.workspace.book(path)
                if not lock.acquire(blocking=False):
                    busy = True
                    continue
                try:
                    with db.guard:
                        jobs = [dict(r) for r in db.conn.execute("""
                            SELECT * FROM repair_queue WHERE path_key=? AND error IS NULL ORDER BY id""",
                            (book["path_key"],))]
                    if not jobs:
                        continue
                    with self._condition:
                        # 合并期限已到时至少启动一册，避免持续点击让已有请求一直等待。
                        if self._closing or (started and self._first is not None):
                            return
                        started = True
                    try:
                        if key(path) != book["path_key"]:
                            raise ValueError("队列中的原书路径不一致")
                        if not _recover(db, self.library, path, jobs):
                            # 等候期间可能新增待办，或刚核对完替换前中断的原书。
                            with db.guard:
                                if defer and db.conn.total_changes != changes and _deferred(db, book["path_key"]):
                                    continue
                            # 互不重叠的拼接共享一次打包。去白边仍单项校验，旋转另行合批。
                            if jobs[0]["partner"] is not None:
                                jobs = [j for j in jobs if j["partner"] is not None]
                            elif jobs[0]["join_info"]:
                                jobs = jobs[:1]
                            else:
                                jobs = [j for j in jobs if not j["join_info"]]
                            history.repair_batch(engine, self.library, jobs)
                    except Exception as exc:
                        _fail(db, jobs, f"{path.name} · {str(exc) or type(exc).__name__}")
                finally:
                    lock.release()
                self._notify()
                with self._condition:
                    if self._pause():
                        return
            with self._condition:
                if busy:
                    self._condition.wait_for(self._pause, timeout=.25)
                if self._pause():
                    return

    def run(self):
        while self._ready():
            try:
                self.last_error = ""
                with self.workspace.use() as db:
                    self._drain(db)
            except Exception as exc:
                # 打开登记库等基础操作失败时保留队列，等待下次唤醒，避免循环重试。
                self.last_error = str(exc) or type(exc).__name__
            with self._condition:
                # 唤醒可能恰好发生在本次查询后，下一轮继续清空，不提前报告完成。
                finished = self._flush and self._first is None
                if finished:
                    self._flush = False
            if finished or self.last_error:
                self._notify()
