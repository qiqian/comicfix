"""聊天按需复核。只允许读候选单页、确认原向或把建议转给人，不能写漫画。"""

import base64
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import secrets
from zipfile import BadZipFile

from comic_review_mcp import JOINS, LAYOUTS
from . import history
from .engine import selection
from .ledger import now, serialized
from .pages import PACKAGES
from .viewer import read_page


_ANGLE = {"keep": 0, "manual": 0, "right": 90, "left": 270, "flip": 180}
DELIVERY_SECONDS = 60
LEASE_SECONDS = 600
# 以实际 Base64 字节数计，给 1 MiB 的客户端留足 JSON、工具响应和令牌空间。
MAX_IMAGE_BYTES = 900 * 1024
_ELIGIBLE = """
    FROM questions q JOIN files f USING(path_key)
    WHERE q.confirmed_at IS NULL AND q.precheck='waiting'
      AND lower(substr(f.path,-4))<>'.pdf' AND lower(substr(q.name,-4))<>'.pdf'
      AND NOT EXISTS(SELECT 1 FROM repair_queue j WHERE j.path_key=q.path_key
                     AND q.name IN (j.name,j.partner))
"""
_CANDIDATES = """
    SELECT q.id,q.name,q.path_key,q.review_token,q.spread_edit,f.path,f.stamp AS current_stamp,
           f.sha256 AS current_sha
""" + _ELIGIBLE


@serialized
def reopen_spreads_once(db):
    """只由桌面启动调用。回查和完成标记一起提交，不读漫画、不重置未提交的 AI 令牌。"""
    con = db.conn
    if con.execute("PRAGMA user_version").fetchone()[0] >= 2:
        return 0
    with con:
        con.execute("BEGIN IMMEDIATE")
        # 已拼接后又旋转整页时，最新编辑本身已不含 join_info。检查整条现书历史。
        joined = set()
        for row in con.execute(history._SELECT + " WHERE e.join_info IS NOT NULL"):
            if not row["other_book"]:
                joined.update((row["path_key"], name) for name in json.loads(row["join_info"])["names"])
        queued = {(r["path_key"], name) for r in con.execute("SELECT path_key,name,partner FROM repair_queue")
                  for name in (r["name"], r["partner"]) if name}
        pending = {r[0] for r in con.execute("SELECT path_key FROM pending")}

        def eligible(row):
            page = row["path_key"], row["name"]
            return (Path(row["path"]).suffix.lower() in PACKAGES and not row["name"].lower().endswith(".pdf")
                    and page not in joined and page not in queued and row["path_key"] not in pending)

        kept = [(r["id"],) for r in con.execute("""SELECT q.id,q.path_key,q.name,f.path
            FROM questions q JOIN files f USING(path_key) WHERE q.confirmed_at IS NOT NULL""") if eligible(r)]
        con.executemany("""UPDATE questions SET confirmed_at=NULL,precheck='waiting',spread_edit=0,
            priority=0,suggestion=0,review_token=NULL,review_until=0,review_sending=0,review_reason=''
            WHERE id=?""", kept)
        # 只关联仍生效的编辑，原接受时间、增量及累计角度不变。另一份书的同名页不能混用。
        edits = []
        for row in con.execute(history._SELECT + """ WHERE e.accepted_at IS NOT NULL
                AND e.replaced_by IS NULL AND e.join_info IS NULL AND f.sha256 IS NOT NULL"""):
            if row["other_book"] or row["absorbed"] or not eligible(row):
                continue
            try:
                history._check_history(db, Path(row["path"]), [row], row["current_sha"])
            except ValueError:
                continue
            edits.append((row["path_key"], row["name"], row["recorded_at"], row["id"]))
        added = con.executemany("""INSERT INTO questions
            (path_key,name,opened_at,spread_edit,guess,score,model,precheck)
            VALUES(?,?,?,?,0,0,'spread','waiting') ON CONFLICT(path_key,name) DO NOTHING""", edits)
        con.execute("PRAGMA user_version=2")
        return len(kept) + added.rowcount


@serialized
def waiting(db):
    """待处理中仍可由 AI 处理的子集，含已领未交的页。"""
    return db.conn.execute("SELECT count(*)" + _ELIGIBLE).fetchone()[0]


@serialized
def release(db):
    """用户主动接管时撤销已发出的令牌。不修改确认记录和已排队操作。"""
    with db.conn:
        return db.conn.execute("UPDATE questions SET precheck='manual',review_token=NULL,review_until=0,review_sending=0 "
                               "WHERE id IN (SELECT q.id" + _ELIGIBLE + ")").rowcount


def _scan_id(db):
    return db.conn.execute("SELECT scan_id FROM review_scan WHERE id=1").fetchone()[0]


def _check_scan(db, scan_id):
    if scan_id != _scan_id(db):
        raise ValueError("扫描轮次已变化，请停止本轮复核")


def _status(db, workspace):
    with db.guard:
        total, taken, sending = db.conn.execute("""
            SELECT count(*), count(*) FILTER(WHERE q.review_until>unixepoch()),
                   count(*) FILTER(WHERE q.review_sending AND q.review_until>unixepoch())
        """ + _ELIGIBLE).fetchone()
        inbox = history.count(db, "inbox")
        return {
            "scan_id": _scan_id(db),
            "scanning": workspace.scanning,
            "pending": total - taken,
            "in_flight": taken,
            "sending": sending,
            "manual": inbox - total,
            "inbox": inbox,
            "kept": db.conn.execute("""SELECT count(*) FROM questions WHERE precheck='kept'
                                    AND confirmed_at IS NOT NULL""").fetchone()[0],
        }


def _token(row, scan_id, nonce):
    # 更换书或重判本页会删除旧的自增 ID。同卷其他页写回保留本页 ID。
    # 验证文件时仍须在书锁内比对最新登记的签名，不能凭令牌跳过。
    fields = (nonce, scan_id, row["id"], row["path_key"], row["name"])
    return nonce + sha256(json.dumps(fields).encode()).hexdigest()[:32]


def _source(row, library):
    path = history._question_file(row)
    if not path.is_absolute() or selection(library, [str(path)]) != [path]:
        raise ValueError("候选页不在允许范围内")
    return path


def _thumbnail(path, name):
    # read_page 使用 ZIP 目录定位唯一成员，不枚举/解码其他图片。内存副本重编码，移除元数据。
    with read_page(path, name, max_side=960) as image, BytesIO() as buf:
        image.info.clear()
        for quality in (86, 80, 72, 60, 45, 30):
            buf.seek(0)
            buf.truncate()
            image.save(buf, "JPEG", quality=quality)
            if 4 * ((buf.tell() + 2) // 3) <= MAX_IMAGE_BYTES:
                return base64.b64encode(buf.getvalue()).decode("ascii")
        raise ValueError("单页缩略图超出传输上限")


def _candidate(db, row_id, token):
    return db.conn.execute(_CANDIDATES + " AND q.id=? AND q.review_token=? AND q.review_until>unixepoch()",
                           (row_id, token)).fetchone()


def _same_page(old, fresh):
    return fresh is not None and all(old[k] == fresh[k] for k in old.keys() if k != "review_token")


def _release_unsent(db, rows):
    # 仅释放本次尚未发出的领取，不能影响用户的接管和其他客户端的领取。
    with db.guard, db.conn:
        db.conn.executemany("""UPDATE questions SET review_token=NULL,review_until=0,review_sending=0
                               WHERE review_token=? AND review_sending=1""",
                            [(token,) for _, token in rows])


def _claim(db, workspace, scan_id, limit, locks):
    # 对可读页计数。正在扫描或写回的卷仍留在原位，不领令牌、不更改顺序。
    with db.guard, db.conn:
        _check_scan(db, scan_id)
        available = {}
        blocked = None
        batch = []
        for row in db.conn.execute(_CANDIDATES + " AND q.review_until<=unixepoch() ORDER BY q.id"):
            key = row["path_key"]
            if key not in available:
                lock = workspace.book(Path(row["path"]))
                # 在库锁内绝不等待书锁；同卷即使有几百条也只尝试一次。
                available[key] = lock.acquire(blocking=False)
                if available[key]:
                    locks.callback(lock.release)
                else:
                    blocked = lock
            if available[key]:
                batch.append((row, _token(row, scan_id, secrets.token_hex(16))))
                if len(batch) == limit:
                    break
        db.conn.executemany("""UPDATE questions SET review_token=?,review_until=unixepoch()+?,
                               review_sending=1 WHERE id=?""",
                            [(token, DELIVERY_SECONDS, row["id"]) for row, token in batch])
        return batch, blocked


def _next(db, workspace, library, scan_id, limit=4):
    if type(limit) is not int or not 1 <= limit <= 6:
        raise ValueError("每批只能取 1 至 6 页")
    with ExitStack() as locks:
        batch, blocked = _claim(db, workspace, scan_id, limit, locks)
        # 没有其他卷可读时，给并发取图的另一客户端短暂的释放机会。等待时不占用库锁。
        if not batch and blocked is not None:
            with db.guard:
                sending = db.conn.execute("""SELECT 1 FROM questions WHERE review_sending=1
                    AND review_until>unixepoch() LIMIT 1""").fetchone()
            if sending and blocked.acquire(timeout=.25):
                blocked.release()
                batch, blocked = _claim(db, workspace, scan_id, limit, locks)
        return _deliver(db, workspace, library, scan_id, batch, busy=not batch and blocked is not None)


def _deliver(db, workspace, library, scan_id, batch, *, busy):
    # 只有已独占书锁并登记领取的页面才可读取。发送结束或异常退出时由调用方释放书锁。
    items = []
    used = 0
    forwarded = 0
    for index, (row, token) in enumerate(batch):
        if used == MAX_IMAGE_BYTES:
            _release_unsent(db, batch[index:])
            break
        with db.guard:
            _check_scan(db, scan_id)
            row = _candidate(db, row["id"], token)
            if row is None or token != _token(row, scan_id, token[:32]):
                continue
            pending_write = db.pending(Path(row["path"]))
        try:
            if pending_write:
                raise ValueError("书有未完成的写回")
            path = _source(row, library)
            jpeg = _thumbnail(path, row["name"])
            history._question_file(row)
            if len(jpeg) > MAX_IMAGE_BYTES:
                raise ValueError("单页缩略图超出传输上限")
        except (ValueError, KeyError, OSError, BadZipFile, RuntimeError, EOFError):
            # 无法取图也必须让人看见。绝不能因为这里失败而自动保留或跳过。
            with db.guard, db.conn:
                _check_scan(db, scan_id)
                if _same_page(row, _candidate(db, row["id"], token)):
                    db.conn.execute("""UPDATE questions SET precheck='manual',review_token=NULL,review_until=0,review_sending=0,
                        review_reason='无法核验原书或读取缩略图，请检查文件。',suggestion=0
                        WHERE id=?""", (row["id"],))
                    forwarded += 1
            continue
        with db.guard:
            _check_scan(db, scan_id)
            if not _same_page(row, _candidate(db, row["id"], token)):
                continue
            if used + len(jpeg) > MAX_IMAGE_BYTES:
                _release_unsent(db, batch[index:])
                break
            used += len(jpeg)
            item = {"token": token, "jpeg": jpeg}
            if row["spread_edit"] is not None:
                item["layout_only"] = True
            items.append(item)
    with db.guard:
        _check_scan(db, scan_id)
        items = [item for item in items if db.conn.execute(_CANDIDATES +
                 " AND q.review_token=? AND q.review_until>unixepoch()", (item["token"],)).fetchone()]
        return dict(_status(db, workspace), items=items, forwarded=forwarded, busy=busy)


def _valid_token(token):
    return type(token) is str and re.fullmatch(r"[a-f0-9]{64}", token) is not None


def _received(db, workspace, scan_id, tokens):
    """客户端确认收到了完整图片，才占用较长的判断时间。重复回执不会续期。"""
    if (type(tokens) is not list or not 1 <= len(tokens) <= 6
            or not all(_valid_token(t) for t in tokens) or len(set(tokens)) != len(tokens)):
        raise ValueError("请确认本批 1 至 6 个互不重复的图片令牌")
    with db.guard, db.conn:
        _check_scan(db, scan_id)
        received = 0
        for token in tokens:
            row = db.conn.execute(_CANDIDATES + """ AND q.review_token=? AND q.review_sending=1
                AND q.review_until>unixepoch()""", (token,)).fetchone()
            if row and token == _token(row, scan_id, token[:32]):
                received += db.conn.execute("""UPDATE questions SET review_sending=0,review_until=unixepoch()+?
                    WHERE review_token=? AND review_sending=1 AND review_until>unixepoch()""",
                    (LEASE_SECONDS, token)).rowcount
        return dict(_status(db, workspace), received=received, stale=len(tokens)-received)


def _validate_decisions(decisions):
    if type(decisions) is not list or not 1 <= len(decisions) <= 6:
        raise ValueError("每批只能提交 1 至 6 页")
    seen = set()
    for d in decisions:
        if (not isinstance(d, dict) or d.keys() - {"layout", "join"} != {"token", "decision", "reason"}
                or ("layout" in d and (type(d["layout"]) is not str or d["layout"] not in LAYOUTS))
                or ("join" in d and (type(d["join"]) is not str or d["join"] not in JOINS))):
            raise ValueError("无效的复核字段")
        token, reason = d["token"], d["reason"]
        if (not _valid_token(token) or token in seen
                or type(d["decision"]) is not str or d["decision"] not in _ANGLE
                or type(reason) is not str or not 1 <= len(reason) <= 100
                or not reason.isprintable() or not re.search(r"[\u3400-\u9fff]", reason)):
            raise ValueError("复核内容无效")
        seen.add(token)


def _recommendation(d, layout_only):
    # 两项独立检查。即使有分镜，任一方向可能与邻页相接也不能自动保留。
    layout = d.get("layout", "unclear")
    join = d.get("join", "unclear")
    suspect = layout not in ("panels", "blank") or join != "none"
    keep = d["decision"] == "keep" and not suspect
    angle = 0 if layout_only else _ANGLE[d["decision"]]
    reason = d["reason"]
    if suspect and ("layout" in d or "join" in d or d["decision"] == "keep" or layout_only):
        details = [JOINS[join]] if join != "none" else []
        if layout not in ("panels", "blank"):
            details.append(LAYOUTS[layout])
        reason = ("检查拼接 · " + "，".join([*details, reason]))[:100].rstrip()
    return keep, angle, reason


def _submit(db, workspace, library, scan_id, decisions):
    _validate_decisions(decisions)
    with db.guard:
        _check_scan(db, scan_id)
        rows = [db.conn.execute(_CANDIDATES + " AND q.review_token=? AND q.review_until>unixepoch()",
                                (d["token"],)).fetchone()
                for d in decisions]
    # 与手动写回和扫描串行化。等待书锁期间不占用 SQLite，整批预检通过再提交。
    locks = []
    try:
        for path in sorted({Path(row["path"]) for row in rows if row}):
            lock = workspace.book(path)
            if not lock.acquire(timeout=5):
                raise ValueError("书正在处理，请稍后再试")
            locks.append(lock)
        with db.guard:
            _check_scan(db, scan_id)
            rows = [_candidate(db, row["id"], d["token"]) if row else None
                    for row, d in zip(rows, decisions)]
        for row in rows:
            if row:
                _source(row, library)
        with db.guard, db.conn:
            _check_scan(db, scan_id)
            submitted = 0
            for row, d in zip(rows, decisions):
                token = d["token"]
                fresh = _candidate(db, row["id"], token) if row else None
                if not fresh:
                    continue  # 人工操作或其他客户端已先提交，旧答复不再生效。
                if (not _same_page(row, fresh) or token != _token(fresh, scan_id, token[:32])
                        or db.pending(Path(row["path"]))):
                    raise ValueError("原书或复核状态已经变化")
                keep, angle, reason = _recommendation(d, row["spread_edit"] is not None)
                if keep and row["spread_edit"]:
                    # 恢复原已接受记录，既不重新写回，也不把已转正页算作「已保留原图」。
                    db.conn.execute("DELETE FROM questions WHERE id=?", (row["id"],))
                    submitted += 1
                    continue
                db.conn.execute("""UPDATE questions SET precheck=?,review_token=NULL,review_until=0,review_sending=0,review_reason=?,
                    confirmed_at=?,suggestion=?,priority=?,spread_edit=? WHERE id=?""",
                    ("kept" if keep else "manual", reason, now() if keep else None,
                     angle, int(bool(angle)), None if keep else row["spread_edit"], row["id"]))
                submitted += 1
            return dict(_status(db, workspace), submitted=submitted, stale=len(rows)-submitted)
    finally:
        for lock in reversed(locks):
            lock.release()


def dispatch(workspace, library, method, params):
    with workspace.use() as db:
        if method == "status" and not params:
            return _status(db, workspace)
        if method == "next":
            return _next(db, workspace, library, **params)
        if method == "received":
            return _received(db, workspace, **params)
        if method == "submit":
            return _submit(db, workspace, library, **params)
        raise ValueError("无效的复核请求")
