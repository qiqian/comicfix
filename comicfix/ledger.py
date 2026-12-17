"""完成记录按输出内容去重。待提交记录覆盖文件替换与数据库提交之间的中断窗口。"""

from contextlib import contextmanager, ExitStack
from dataclasses import asdict, replace
from functools import wraps
from threading import RLock, Lock
import json
import os
from pathlib import Path
import secrets
import sqlite3
from datetime import datetime, timezone

from . import inbox_order, pairscan
from .pages import Report
from .vision import MODEL_VERSION, Decision, advice


def stamp(path: Path):
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}:{stat.st_ino}"


def key(path: Path):
    return os.path.normcase(os.path.abspath(path))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Busy(RuntimeError):
    """另一进程正持有登记库。"""


@contextmanager
def single_writer(home: Path):
    """进程退出时系统自动释放锁。"""
    home.mkdir(parents=True, exist_ok=True)
    with (home / "run.lock").open("a+b") as fp:
        fp.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Busy("记录库正被另一个窗口、校正任务或复核服务使用，请稍后重试") from exc
        yield


class Workspace:
    """同一窗口内的工作线程借用一份登记库，仍阻止其他进程同时写入。"""
    def __init__(self, state: Path, *, precheck=False):
        self.state = state
        self.precheck = precheck
        self.scanning = False
        self._lock = RLock()
        self._clients = 0
        self._files = {}

    @contextmanager
    def use(self):
        with self._lock:
            if not self._clients:
                with ExitStack() as stack:
                    stack.enter_context(single_writer(self.state))
                    self._ledger = Ledger(self.state / "records.sqlite3")
                    self._ledger.precheck_enabled = self.precheck
                    stack.callback(self._ledger.close)
                    self._resources = stack.pop_all()
            self._clients += 1
        try:
            yield self._ledger
        finally:
            with self._lock:
                self._clients -= 1
                if not self._clients:
                    self._resources.close()

    def book(self, path):
        with self._lock:
            return self._files.setdefault(key(path), Lock())

    def begin_scan(self):
        # 轮次跨调用持久化。运行标志只在持有工作区的窗口内有效，崩溃不会永远显示扫描中。
        with self.use() as db, db.guard:
            with db.conn:
                db.conn.execute("UPDATE review_scan SET scan_id=? WHERE id=1", (secrets.token_hex(16),))
                db.conn.execute("DELETE FROM review_undo")
                # 上轮的令牌已无法提交。只释放未交回的领取，人工待办和已保留页不再参与。
                db.conn.execute("""UPDATE questions SET review_token=NULL,review_until=0,review_sending=0
                                   WHERE review_token IS NOT NULL""")
            self.scanning = True

    def end_scan(self):
        self.scanning = False


def serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self.guard:
            return method(self, *args, **kwargs)
    return call


# 普通修改仍绑定正/负记录 ID。移位拼接没有对应的待办，用书籍和两页名保留操作。
_REPAIR_QUEUE = """
    CREATE TABLE IF NOT EXISTS repair_queue(
        id INTEGER PRIMARY KEY AUTOINCREMENT, edit_id INTEGER UNIQUE,
        path_key TEXT NOT NULL, path TEXT NOT NULL, name TEXT NOT NULL,
        angle INTEGER NOT NULL CHECK(angle IN (0,90,180,270)),
        created_at TEXT NOT NULL, error TEXT, accept_after INTEGER NOT NULL DEFAULT 0,
        partner TEXT, join_info TEXT,
        CHECK(edit_id IS NOT NULL OR (partner IS NOT NULL AND join_info IS NOT NULL AND angle=0)),
        UNIQUE(path_key,name)
    )"""


def _upgrade_queue(conn):
    """旧表 edit_id 带 NOT NULL。只重建队列表，保持暂存报告中的任务 ID 和自增序号。"""
    columns = {c["name"]: c for c in conn.execute("PRAGMA table_info(repair_queue)")}
    if not columns["edit_id"]["notnull"]:
        return
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ALTER TABLE repair_queue RENAME TO repair_queue_old")
        conn.execute(_REPAIR_QUEUE)
        fields = "id,edit_id,path_key,path,name,angle,created_at,error,accept_after,partner,join_info"
        if set(columns) != set(fields.split(",")):
            raise ValueError("旧修复队列含未知列，已保留原队列")
        conn.execute(f"INSERT INTO repair_queue({fields}) SELECT {fields} FROM repair_queue_old")
        conn.execute("""UPDATE sqlite_sequence SET seq=MAX(seq, COALESCE(
            (SELECT seq FROM sqlite_sequence WHERE name='repair_queue_old'), 0))
            WHERE name='repair_queue'""")
        conn.execute("DROP TABLE repair_queue_old")


class Ledger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.precheck_enabled = False
        self.guard = RLock()
        self.conn = sqlite3.connect(path, timeout=15, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
            PRAGMA journal_mode=DELETE;
            PRAGMA synchronous=EXTRA;
            PRAGMA locking_mode=EXCLUSIVE;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS results(
                sha256 TEXT PRIMARY KEY, pages INTEGER NOT NULL, turned INTEGER NOT NULL,
                review INTEGER NOT NULL, report TEXT NOT NULL, finished_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS files(
                path_key TEXT PRIMARY KEY, path TEXT NOT NULL, stamp TEXT NOT NULL,
                sha256 TEXT NOT NULL REFERENCES results(sha256), updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pending(
                path_key TEXT PRIMARY KEY, path TEXT NOT NULL, original TEXT NOT NULL,
                expected TEXT NOT NULL, backup TEXT NOT NULL, report TEXT NOT NULL,
                started_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS history(
                id INTEGER PRIMARY KEY, path TEXT NOT NULL, action TEXT NOT NULL,
                original TEXT, output TEXT, backup TEXT, message TEXT, recorded_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS history_source ON history(original, action);
            CREATE INDEX IF NOT EXISTS history_file ON history(path COLLATE NOCASE,id);
            CREATE TABLE IF NOT EXISTS edits(
                id INTEGER PRIMARY KEY, event INTEGER NOT NULL REFERENCES history(id),
                path_key TEXT NOT NULL, name TEXT NOT NULL, angle INTEGER NOT NULL,
                total INTEGER NOT NULL, basis TEXT NOT NULL, basis_sha TEXT NOT NULL,
                score REAL, accepted_at TEXT, replaced_by INTEGER REFERENCES edits(id)
            );
            CREATE INDEX IF NOT EXISTS edits_queue ON edits(accepted_at,replaced_by,id);
            CREATE INDEX IF NOT EXISTS edits_page ON edits(path_key,name,id);
            CREATE TABLE IF NOT EXISTS partial_pages(
                sha256 TEXT NOT NULL, model TEXT NOT NULL, name TEXT NOT NULL, decision TEXT NOT NULL,
                PRIMARY KEY(sha256, model, name)
            );
            CREATE TABLE IF NOT EXISTS rescan_pages(
                path_key TEXT NOT NULL, name TEXT NOT NULL, PRIMARY KEY(path_key,name)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS last_task(
                id INTEGER PRIMARY KEY CHECK(id=1), targets TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS questions(
                id INTEGER PRIMARY KEY AUTOINCREMENT, path_key TEXT NOT NULL, name TEXT NOT NULL,
                guess INTEGER NOT NULL, score REAL NOT NULL, model TEXT NOT NULL,
                opened_at TEXT NOT NULL, confirmed_at TEXT,
                priority INTEGER NOT NULL DEFAULT 0, suggestion INTEGER NOT NULL DEFAULT 0,
                UNIQUE(path_key,name)
            );
            CREATE INDEX IF NOT EXISTS questions_queue ON questions(confirmed_at,id);
            CREATE TABLE IF NOT EXISTS review_scan(
                id INTEGER PRIMARY KEY CHECK(id=1), scan_id TEXT NOT NULL
            );
            INSERT OR IGNORE INTO review_scan VALUES(1,lower(hex(randomblob(16))));
            CREATE TABLE IF NOT EXISTS review_undo(
                question_id INTEGER PRIMARY KEY, receipt TEXT UNIQUE NOT NULL, path_key TEXT NOT NULL,
                sha256 TEXT NOT NULL, stamp TEXT NOT NULL, original TEXT NOT NULL, submitted TEXT NOT NULL,
                decision TEXT NOT NULL
            );
        """)
        self.conn.execute(_REPAIR_QUEUE)
        # 原有待处理页仍能在窗口中看到，只有用户触发复核才会把它们交给 AI。
        if "precheck" not in {c[1] for c in self.conn.execute("PRAGMA table_info(questions)")}:
            with self.conn:
                self.conn.execute("BEGIN IMMEDIATE")
                self.conn.execute("ALTER TABLE questions ADD COLUMN precheck TEXT NOT NULL DEFAULT 'manual'")
                self.conn.execute("ALTER TABLE questions ADD COLUMN review_token TEXT")
                self.conn.execute("ALTER TABLE questions ADD COLUMN review_reason TEXT NOT NULL DEFAULT ''")
                self.conn.execute("""UPDATE questions SET precheck='waiting' WHERE confirmed_at IS NULL
                    AND lower(substr(path_key,-4))<>'.pdf' AND lower(substr(name,-4))<>'.pdf'
                    AND NOT EXISTS (SELECT 1 FROM repair_queue j WHERE j.edit_id=-questions.id)""")
        if "review_until" not in {c[1] for c in self.conn.execute("PRAGMA table_info(questions)")}:
            self.conn.execute("ALTER TABLE questions ADD COLUMN review_until INTEGER NOT NULL DEFAULT 0")
        if "review_sending" not in {c[1] for c in self.conn.execute("PRAGMA table_info(questions)")}:
            # 老客户端已取的图片继续沿用原截止时间，不提前重发。
            self.conn.execute("ALTER TABLE questions ADD COLUMN review_sending INTEGER NOT NULL DEFAULT 0")
        # NULL 为普通候选，0 为已保留页的拼接回查，正数关联已写回的编辑。
        # 兼容旧版留下的回查，升级和启动均不再撤销已有确认。
        if "spread_edit" not in {c[1] for c in self.conn.execute("PRAGMA table_info(questions)")}:
            self.conn.execute("ALTER TABLE questions ADD COLUMN spread_edit INTEGER")
        self.conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS spread_link ON questions(spread_edit)"
                          " WHERE spread_edit>0")
        self.conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS review_token_idx ON questions(review_token)"
                          " WHERE review_token IS NOT NULL")
        self.conn.execute("CREATE INDEX IF NOT EXISTS review_wait_idx ON questions(confirmed_at,precheck,id)")
        # 旧窗口已经排队的操作仍按原规则待确认。仅新窗口明确接受的写回跳过二次确认。
        if "accept_after" not in {c[1] for c in self.conn.execute("PRAGMA table_info(repair_queue)")}:
            self.conn.execute("ALTER TABLE repair_queue ADD COLUMN accept_after INTEGER NOT NULL DEFAULT 0")
        # 每个拼接任务同时保留当前页和一张相邻页，防止被另一项旋转或 AI 复核抢占。
        columns = {c[1] for c in self.conn.execute("PRAGMA table_info(repair_queue)")}
        for col in ("partner", "join_info"):
            if col not in columns:
                self.conn.execute(f"ALTER TABLE repair_queue ADD COLUMN {col} TEXT")
        _upgrade_queue(self.conn)
        if "join_info" not in {c[1] for c in self.conn.execute("PRAGMA table_info(edits)")}:
            self.conn.execute("ALTER TABLE edits ADD COLUMN join_info TEXT")
        self.conn.execute("CREATE INDEX IF NOT EXISTS book_joins ON edits(path_key,id) WHERE join_info IS NOT NULL")
        self.conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS queued_partner"
                          " ON repair_queue(path_key,partner) WHERE partner IS NOT NULL")
        # 只从原报告计算显示优先级，不改变人工选择、原判断或去重指纹。
        if "priority" not in {c[1] for c in self.conn.execute("PRAGMA table_info(questions)")}:
            with self.conn:
                self.conn.execute("BEGIN IMMEDIATE")
                self.conn.execute("ALTER TABLE questions ADD COLUMN priority INTEGER NOT NULL DEFAULT 0")
                self.conn.execute("ALTER TABLE questions ADD COLUMN suggestion INTEGER NOT NULL DEFAULT 0")
                for pk, payload in self.conn.execute("""SELECT path_key,report FROM files JOIN results USING(sha256)
                        WHERE EXISTS(SELECT 1 FROM questions q WHERE q.path_key=files.path_key)"""):
                    report = json.loads(payload)
                    updates = []
                    for row in self.conn.execute("SELECT * FROM questions WHERE path_key=?", (pk,)):
                        entry = report["review"].get(row["name"], {})
                        if entry.get("model", report.get("model")) != row["model"]:
                            entry = {}
                        entry.update(guess=row["guess"], score=row["score"])
                        updates.append((*advice(entry), row["id"]))
                    self.conn.executemany("UPDATE questions SET priority=?,suggestion=? WHERE id=?", updates)
        self.conn.execute("""CREATE INDEX IF NOT EXISTS question_priority
            ON questions(confirmed_at,priority,id)""")
        # 旧版只在整本报告中保留存疑页面。首次升级事务可以在中断后重试。
        if self.conn.execute("PRAGMA user_version").fetchone()[0] < 1:
            with self.conn:
                self.conn.execute("BEGIN IMMEDIATE")
                for row in self.conn.execute("""SELECT f.path_key,r.report,r.finished_at
                        FROM files f JOIN results r USING(sha256) WHERE r.review>0"""):
                    old = json.loads(row["report"])
                    self._questions(row["path_key"], old["review"], old.get("model","legacy"),
                                    row["finished_at"])
                self.conn.execute("PRAGMA user_version=1")

        pairscan.install(self.conn)
        inbox_order.install(self.conn)

    def close(self):
        self.conn.close()

    @serialized
    def remember(self, targets):
        with self.conn:
            if targets:
                self.conn.execute("INSERT OR REPLACE INTO last_task VALUES(1, ?)",
                                  (json.dumps(targets, ensure_ascii=False),))
            else:
                self.conn.execute("DELETE FROM last_task")

    @serialized
    def resume(self):
        row = self.conn.execute("SELECT targets FROM last_task WHERE id=1").fetchone()
        return json.loads(row[0]) if row else []

    @serialized
    def partial(self, original):
        return {row["name"]: Decision(**json.loads(row["decision"])) for row in
                self.conn.execute("SELECT name,decision FROM partial_pages WHERE sha256=? AND model=?",
                                  (original, MODEL_VERSION))}

    @serialized
    def checkpoint(self, original, entries):
        with self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO partial_pages VALUES(?,?,?,?)",
                                  [(original, MODEL_VERSION, name, json.dumps(asdict(decision)))
                                   for name, decision in entries.items()])

    @serialized
    def current(self, path, signature):
        return self.conn.execute(
            "SELECT sha256 FROM files WHERE path_key=? AND stamp=?",
            (key(path), signature)).fetchone()

    @serialized
    def rescan_pages(self, path, sha):
        # 只存本书中需重新检测的页名，不进入待办和 MCP。文件替换或手动写回时同步清理。
        return {r[0] for r in self.conn.execute("""
            SELECT p.name FROM rescan_pages p JOIN files f USING(path_key)
            WHERE p.path_key=? AND f.sha256=?""", (key(path), sha))}

    @serialized
    def recheck(self, path, sha):
        return self.rescan_pages(path, sha) | {r[0] for r in self.conn.execute("""
            SELECT q.name FROM questions q JOIN files f USING(path_key)
            WHERE q.path_key=? AND f.sha256=? AND q.confirmed_at IS NULL AND q.model<>?
            AND q.spread_edit IS NULL AND q.pair_info IS NULL
            AND q.review_reason='' AND (?=0 OR (q.precheck='waiting'
                AND q.review_until<=unixepoch()))
            AND NOT EXISTS(SELECT 1 FROM repair_queue j WHERE j.edit_id=-q.id
                OR (j.path_key=q.path_key AND q.name IN (j.name,j.partner)))""",
            (key(path), sha, MODEL_VERSION, self.precheck_enabled))}

    @serialized
    def queued(self, path):
        return self.conn.execute("SELECT 1 FROM repair_queue WHERE path_key=? LIMIT 1",
                                 (key(path),)).fetchone() is not None

    @serialized
    def earlier_turns(self, sha):
        """只读同一版本内已有的强证据，复核时不重复识别或改动这些页。"""
        row = self.conn.execute("SELECT report FROM results WHERE sha256=?", (sha,)).fetchone()
        return {name for name, d in json.loads(row[0])["turned"].items()
                if d.get("angle") == 90 and d.get("guess") == 90 and d.get("score", 0) >= .75
                and not d.get("manual") and "hint" not in d}

    def _questions(self, path_key, review, model, time):
        def make_row(name, info):
            priority, suggestion = advice(info)
            # 本地旋转建议仅用于预览，和未判定方向的页一样可交由聊天复核。
            stage = "waiting" if self.precheck_enabled else "manual"
            return (path_key, name, info.get("guess", 0), info.get("score", 0),
                    info.get("model", model), time, priority, suggestion, stage)

        self.conn.executemany("""INSERT OR IGNORE INTO questions
            (path_key,name,guess,score,model,opened_at,priority,suggestion,precheck) VALUES(?,?,?,?,?,?,?,?,?)""",
            (make_row(name, info) for name, info in review.items()))

    @serialized
    def known(self, sha):
        return self.conn.execute("SELECT 1 FROM results WHERE sha256=?", (sha,)).fetchone()

    @serialized
    def reused_report(self, original):
        # 重新下载的是旧原件时，复用旧指令重建输出，绝不误标旧原件为已校正。
        row = self.conn.execute("""
            SELECT r.report FROM history h JOIN results r ON r.sha256=h.output
            WHERE h.original=? AND h.action IN ('corrected','recovered')
            ORDER BY h.id DESC LIMIT 1""", (original,)).fetchone()
        return Report(**json.loads(row[0])) if row else None

    @serialized
    def pending(self, path):
        return self.conn.execute("SELECT * FROM pending WHERE path_key=?", (key(path),)).fetchone()

    @serialized
    def stage(self, path, original, expected, backup, report):
        with self.conn:
            self._check_review_jobs(key(path), report)
            self.conn.execute("INSERT OR REPLACE INTO pending VALUES (?,?,?,?,?,?,?)",
                              (key(path), str(path), original, expected, str(backup),
                               json.dumps(asdict(report), ensure_ascii=False), now()))

    def _check_review_jobs(self, pk, report):
        if not report or report.manual or report.rechecked is None:
            return
        rows = self.conn.execute("""SELECT name FROM repair_queue WHERE path_key=?
            UNION ALL SELECT partner FROM repair_queue WHERE path_key=? AND partner IS NOT NULL
            UNION ALL SELECT name FROM questions WHERE path_key=? AND confirmed_at IS NOT NULL""", (pk, pk, pk))
        if set(report.rechecked).intersection(r[0] for r in rows):
            raise ValueError("本书复核期间收到手动操作，先完成手动写回，再重查其余页")

    @serialized
    def finish(self, path, signature, sha, action, report=None, original=None, backup=None, *, pairs=None):
        time = now()
        pk = key(path)
        with self.conn:
            prior = self.conn.execute("SELECT sha256,stamp FROM files WHERE path_key=?", (pk,)).fetchone()
            # 同一册只缺拼接结果时，与普通扫描共用完成标记，无需重建单页进度或新增操作记录。
            if (action == "matched" and pairs is not None and prior and prior[0] == sha
                    and prior[1] == signature and not self.pending(path)):
                pairscan.supplement(self, path, signature, pairs)
                return
            manual = report.manual if report else None
            saved = report
            same_hash_recheck = False
            confirmed = set()
            if manual:
                items = manual.get("items", [manual])
                if not items or len({i["name"] for i in items}) != len(items) or backup is None:
                    raise ValueError("手动修复批次为空、页名重复或缺少提交信息")
                if any(item.get("join_info") for item in items):
                    # 拼接参数只在操作记录保存一份，去重报告不保留已删除的两页或队列明细。
                    saved = replace(report, manual=None)
                for item in items:
                    if item.get("removed") and item.get("join_info"):
                        # 合并后只保留最终页。原页曾被确认保留的时间、来源随拼接记录保存。
                        kept = [dict(row) for row in self.conn.execute("""SELECT name,confirmed_at,precheck
                            FROM questions WHERE path_key=? AND name IN (?,?) AND confirmed_at IS NOT NULL
                            AND pair_info IS NULL""", (pk, item["name"], item["removed"]))]
                        if kept:
                            item["join_details"]["prior_kept"] = kept
                    self.conn.execute("DELETE FROM rescan_pages WHERE path_key=? AND name IN (?,?)",
                                      (pk, item["name"], item.get("removed")))
                    pairscan.invalidate_page(self.conn, pk, item["name"])
                    if item.get("removed"):
                        pairscan.invalidate_page(self.conn, pk, item["removed"])
                        # 正文保留较早页。其余页的相对位置不变，排序用的序号允许有空隙。
                        self.conn.execute("DELETE FROM page_order WHERE path_key=? AND name=?",
                                          (pk, item["removed"]))
                    if "trim_edit" not in item:
                        self.conn.execute("DELETE FROM questions WHERE path_key=? AND name=?", (pk, item["name"]))
                        if item.get("join_info"):
                            self.conn.execute("DELETE FROM questions WHERE path_key=? AND name=?", (pk, item["removed"]))
                    if "job_id" in item:
                        deleted = self.conn.execute(
                            "DELETE FROM repair_queue WHERE id=? AND path_key=? AND name=?"
                            " RETURNING accept_after,join_info,edit_id,partner",
                            (item["job_id"], pk, item.get("source_name", item["name"]))).fetchone()
                        if deleted is None or deleted["join_info"] != item.get("join_info"):
                            raise ValueError("写回批次与已保存的操作不一致，保留中断记录")
                        if "trim_edit" in item and (not deleted["join_info"] or deleted["partner"] is not None
                                                    or deleted["edit_id"] != item["trim_edit"]):
                            raise ValueError("去白边操作与已保存的拼接记录不符")
                        if deleted["accept_after"]:
                            confirmed.add(item["name"])
            elif report and report.rechecked is not None:
                self._check_review_jobs(pk, report)
                if not prior or prior[0] != (original or sha):
                    raise ValueError("自动复核时原书记录发生变化")
                action = "rechecked"
                # 写回只应用本次增量，后续手动修复仍需知道先前各页的累计方向。
                saved = Report(**json.loads(self.conn.execute(
                    "SELECT report FROM results WHERE sha256=?", (prior[0],)).fetchone()[0]))
                same_hash_recheck = prior[0] == sha
                # 不同路径可以各自选择保持原样。整本模型升级时，未重新判断的页仍沿用原版本。
                versions = dict(self.conn.execute("SELECT name,model FROM questions WHERE path_key=?", (pk,)))
                for name, entry in saved.review.items():
                    entry.setdefault("model", versions.get(name, saved.model))
                saved.manual = saved.rechecked = None
                saved.model = report.model
                saved.turned.update(report.turned)
                # 与新结果在同一事务完成。中途停止或回滚会保留重扫清单。
                self.conn.executemany("DELETE FROM rescan_pages WHERE path_key=? AND name=?",
                                      ((pk, name) for name in report.rechecked))
                for name in report.rechecked:
                    saved.review.pop(name, None)
                    self.conn.execute("DELETE FROM questions WHERE path_key=? AND name=?", (pk, name))
                saved.review.update({name: dict(entry, model=report.model)
                                     for name, entry in report.review.items()})
                self._questions(pk, report.review, report.model, time)
            elif not prior or prior[0] != sha:
                self.conn.execute("DELETE FROM pair_scans WHERE path_key=?", (pk,))
                for table in ("pair_rejections", "pair_alternatives", "pair_unchecked", "rescan_pages", "page_order"):
                    self.conn.execute(f"DELETE FROM {table} WHERE path_key=?", (pk,))
                self.conn.execute("DELETE FROM questions WHERE path_key=?", (pk,))
                if report:
                    self._questions(pk, report.review, report.model, time)
                else:
                    found = json.loads(self.conn.execute(
                        "SELECT report FROM results WHERE sha256=?", (sha,)).fetchone()[0])
                    self._questions(pk, found["review"], found.get("model","legacy"), time)
            if report is not None:
                payload = json.dumps(asdict(saved), ensure_ascii=False)
                if same_hash_recheck:
                    # 复核确认原向时文件哈希不变。新路径匹配这个哈希也应拿到更新后的复核清单。
                    self.conn.execute("UPDATE results SET review=?, report=? WHERE sha256=?",
                                      (len(saved.review), payload, sha))
                else:
                    self.conn.execute("INSERT OR IGNORE INTO results VALUES (?,?,?,?,?,?)",
                                      (sha, saved.pages, len(saved.turned), len(saved.review), payload, time))
            self.conn.execute("INSERT OR REPLACE INTO files VALUES (?,?,?,?,?)",
                              (key(path), str(path), signature, sha, time))
            if manual:
                self.conn.execute("UPDATE pair_scans SET sha256=? WHERE path_key=? AND sha256=?",
                                  (sha, pk, original))
                if any(not item.get("join_info") and "trim_edit" not in item for item in items):
                    # 单页旋转会改变实际接边，下次选中这本书时补查。
                    self.conn.execute("UPDATE pair_scans SET version='' WHERE path_key=?", (pk,))
            if pairs is not None:
                pairscan.publish(self, pk, pairs, preserve=bool(prior and prior[0] == sha))
            event = self.conn.execute("INSERT INTO history(path,action,original,output,backup,recorded_at) "
                                      "VALUES (?,?,?,?,?,?)",
                                      (str(path), "manual" if manual else action, original or sha, sha,
                                       str(backup) if backup else None, time)).lastrowid
            self.conn.execute("INSERT OR IGNORE INTO book_order VALUES(?,?)", (pk, event))
            # 无持久备份的提交也必须登记每页的增量和相对首次原向的累计角度。
            if backup is not None and report:
                details = {item["name"]: item for item in items} if manual else report.turned
                for name, entry in details.items():
                    if "trim_edit" in entry:
                        # 去白边只是收紧现有拼接框。保留原操作和后续旋转记录，文件哈希链仍新增一项。
                        updated = self.conn.execute("""UPDATE edits SET join_info=?
                            WHERE id=? AND path_key=? AND name=? AND join_info IS NOT NULL""",
                            (json.dumps(entry["join_details"], ensure_ascii=False), entry["trim_edit"], pk, name))
                        if updated.rowcount != 1:
                            raise ValueError("去白边所需的原拼接记录已失效")
                        continue
                    edit = self.conn.execute("""
                        INSERT INTO edits(event,path_key,name,angle,total,basis,basis_sha,score,accepted_at,join_info)
                        VALUES (?,?,?,?,?,?,?,?,?,?)""",
                        (event, key(path), name, entry["angle"], entry.get("total", entry["angle"]),
                         entry.get("basis", str(backup)), entry.get("basis_sha", original),
                         entry.get("score"), time if name in confirmed else None,
                         json.dumps(entry["join_details"], ensure_ascii=False) if entry.get("join_info") else None)
                    ).lastrowid
                    self.conn.execute("UPDATE edits SET replaced_by=? WHERE path_key=? AND name=? "
                                      "AND replaced_by IS NULL AND id<?", (edit, key(path), name, edit))
                    if entry.get("join_info"):
                        self.conn.execute("UPDATE edits SET replaced_by=? WHERE path_key=? AND name=? "
                                          "AND replaced_by IS NULL AND id<?", (edit, pk, entry["removed"], edit))
            # 同卷其它操作只修改各自保留的页。把其余拼接请求的版本推进到本次提交后的文件。
            if prior and prior[0] == original and (manual or action == "rechecked"):
                self.conn.execute("""UPDATE repair_queue SET join_info=json_set(join_info,'$.stamp',?)
                    WHERE path_key=? AND join_info IS NOT NULL AND json_extract(join_info,'$.stamp')=?""",
                    (signature, pk, prior["stamp"]))
            self.conn.execute("DELETE FROM pending WHERE path_key=?", (key(path),))
            self.conn.execute("DELETE FROM partial_pages WHERE sha256=?", (original or sha,))

    @serialized
    def error(self, path, message):
        with self.conn:
            self.conn.execute("INSERT INTO history(path,action,message,recorded_at) VALUES (?,?,?,?)",
                              (str(path), "error", message, now()))

    @serialized
    def details(self, path, signature, *, visible=False):
        row = self.conn.execute("""
            SELECT f.path, f.sha256, r.report, r.pages, r.turned, r.review
            FROM files f JOIN results r USING(sha256) WHERE f.path_key=? AND f.stamp=?""",
            (key(path), signature)).fetchone()
        if not row:
            return None
        details = dict(row)
        report = json.loads(row["report"])
        active = {}
        for item in self.conn.execute("""SELECT name,guess,score,model,priority,suggestion FROM questions
                WHERE path_key=? AND pair_info IS NULL AND confirmed_at IS NULL AND COALESCE(spread_edit,0)=0 AND NOT EXISTS
                (SELECT 1 FROM repair_queue j WHERE j.edit_id=-questions.id
                 OR (j.path_key=questions.path_key AND questions.name IN (j.name,j.partner)))""", (key(path),)):
            name = item["name"]
            entry = report["review"].get(name, {})
            if entry.get("model", report.get("model")) != item["model"]:
                entry = {}
            active[name] = dict(entry, raw_guess=item["guess"], guess=item["suggestion"],
                                suggestion=item["suggestion"], priority=bool(item["priority"]),
                                score=item["score"], review=True, angle=0, model=item["model"])
        if visible:
            # 对外导出按待办计数。内部写回仍需保留被配对临时覆盖的单页详情。
            shown = {}
            for q in self.conn.execute("""SELECT name,pair_info,anchor_turn,partner_turn,partner FROM page_candidates e
                    WHERE path_key=? AND confirmed_at IS NULL AND COALESCE(spread_edit,0)=0
                    AND NOT EXISTS(SELECT 1 FROM repair_queue j WHERE j.path_key=e.path_key
                        AND (e.name IN (j.name,j.partner) OR e.partner IN (j.name,j.partner)))""", (key(path),)):
                if q["pair_info"]:
                    name = q["partner"] if q["partner_turn"] and not q["anchor_turn"] else q["name"]
                    shown[name] = {"pair": json.loads(q["pair_info"])}
                    if q["anchor_turn"] or q["partner_turn"]:
                        shown[name].update(active[name])
                elif q["name"] in active:
                    shown[q["name"]] = active[q["name"]]
            active = shown
        report["review"] = active
        details.update(review=len(active), report=json.dumps(report, ensure_ascii=False))
        return details
