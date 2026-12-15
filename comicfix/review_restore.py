"""本轮 MCP 误判更正及否决配对的人工重提。只处理复核队列，不执行书籍编辑。"""

from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

from . import history, precheck
from .vision import advice


def _digest(text):
    return sha256(text.encode()).hexdigest()


def _questions(conn, pk, a, b):
    # 配对可能同时将两条弱单页确认为原向，也可能让另一组备选进入待办。
    return [dict(r) for r in conn.execute("""SELECT * FROM questions WHERE path_key=?
        AND (name IN (?,?) OR pair_anchor IN (?,?) OR partner IN (?,?)) ORDER BY id""",
        (pk, a, b, a, b, a, b))]


def _state(conn, original):
    pk = original["path_key"]
    a, b = original["pair_anchor"] or original["name"], original["partner"]
    # 旧版的快照只存了 rowid。新记录使用独立的递增编号，防止撤销命中重新否决的同一组页。
    rejected = conn.execute("""SELECT coalesce(-d.id,e.rowid) FROM pair_rejections e
        LEFT JOIN pair_rejection_details d USING(path_key,first,second)
        WHERE e.path_key=? AND e.first=? AND e.second=?""", (pk, a, b)).fetchone()
    edit = conn.execute("SELECT accepted_at,replaced_by FROM edits WHERE id=? AND path_key=?",
                        (original["spread_edit"], pk)).fetchone()
    layout = conn.execute("""SELECT version,rtl,available,EXISTS(SELECT 1 FROM pair_unchecked
        WHERE path_key=? AND name=?) FROM pair_scans WHERE path_key=?""", (pk, a, pk)).fetchone()
    return _digest(json.dumps([_questions(conn, pk, a, b), list(rejected or ()), list(edit or ()),
                               list(layout or ())], sort_keys=True))


@contextmanager
def record(conn, row, decision):
    """与提交共用事务。只存本轮每个问题最后一次判断，原令牌不落入撤销记录。"""
    before = _questions(conn, row["path_key"], row["name"], row["partner"])
    original = next(q for q in before if q["id"] == row["id"])
    original.update(review_token=None, review_until=0, review_sending=0)
    yield
    conn.execute("""INSERT OR REPLACE INTO review_undo
        (question_id,receipt,path_key,sha256,stamp,original,submitted,decision) VALUES(?,?,?,?,?,?,?,?)""",
        (row["id"], _digest(decision["token"]), row["path_key"], row["current_sha"], row["current_stamp"],
         json.dumps(before, ensure_ascii=False), _state(conn, original),
         json.dumps({k: v for k, v in decision.items() if k != "token"}, ensure_ascii=False)))


def _legacy_reasons(reason):
    # 旧版转人工时可能在提交理由前加拼接提示。只接受完整原文，不能模糊匹配截断理由。
    yield reason
    for join in [""] + list(precheck.JOINS.values()):
        for layout in [""] + list(precheck.LAYOUTS.values()):
            if join or layout:
                yield "检查拼接 · " + "，".join(filter(None, (join, layout, reason)))


def _lookup(db, scan_id, token, reason):
    # 新版仅接受最后一次有效提交的凭据。开始新一轮时与 scan_id 一起清空。
    saved = db.conn.execute("""SELECT u.*,f.path,f.stamp AS current_stamp FROM review_undo u
        JOIN files f USING(path_key) WHERE u.receipt=? AND u.sha256=f.sha256 AND u.stamp=f.stamp""",
        (_digest(token),)).fetchone()
    if saved:
        return dict(saved)
    if not reason:
        return None
    # 升级前的提交没有快照。只接受原记录还在、原令牌和 AI 提交理由都吻合的条目。
    rows = db.conn.execute(precheck._FIELDS + """ FROM review_candidates q JOIN files f USING(path_key)
        WHERE ((q.precheck='kept' AND q.confirmed_at IS NOT NULL)
               OR (q.precheck='manual' AND q.confirmed_at IS NULL))
          AND q.spread_edit IS NULL AND q.review_token IS NULL AND q.review_reason<>''
          AND q.review_reason NOT IN ('AI 复核两页正立，无需拼接','无法核验原书或读取缩略图，请检查文件。')
          AND q.review_reason IN (SELECT value FROM json_each(?))
          AND NOT EXISTS(SELECT 1 FROM review_undo WHERE question_id=q.id)""",
        (json.dumps(list(_legacy_reasons(reason))),))
    matches = [r for r in rows if precheck._token(r, scan_id, token[:32]) == token]
    if len(matches) != 1:
        return None
    row, = matches
    before = _questions(db.conn, row["path_key"], row["name"], row["partner"])
    if any(q["pair_info"] and q["id"] != row["id"] for q in before):
        return None
    original = next(q for q in before if q["id"] == row["id"])
    if not row["pair_info"]:
        report = db.conn.execute("SELECT report FROM results WHERE sha256=?", (row["current_sha"],)).fetchone()
        priority, suggestion = advice(json.loads(report[0])["review"].get(row["name"], {}))
        original.update(priority=int(priority), suggestion=suggestion)
    original.update(confirmed_at=None, precheck="waiting", review_reason="", review_until=0, review_sending=0)
    return dict(row, question_id=row["id"], original=json.dumps(before), submitted=_state(db.conn, original))


def _reopen(db, saved, target):
    conn = db.conn
    before = json.loads(saved["original"])
    qid, pk = saved["question_id"], saved["path_key"]
    original = next(q for q in before if q["id"] == qid)
    a, b = original["pair_anchor"] or original["name"], original["partner"]
    if (_state(conn, original) != saved["submitted"] or db.pending(Path(saved["path"]))
            or conn.execute("""SELECT 1 FROM repair_queue WHERE path_key=?
                AND (name IN (?,?) OR partner IN (?,?))""", (pk, a, b, a, b)).fetchone()):
        return False
    # 否决原配对可能使备选立即递补。只有仍保持提交后原状且无人领取时才退回备选。
    current = _questions(conn, pk, a, b)
    promoted = [q for q in current if q["pair_info"] and q["id"] != qid]
    if any(not b or q["precheck"] != "waiting" or q["review_token"] or q["review_reason"]
           or q["confirmed_at"] or q in before for q in promoted):
        return False
    for pair in promoted:
        conn.execute("INSERT INTO pair_alternatives VALUES(?,?,?,?)",
                     (pk, pair["pair_anchor"], pair["partner"], pair["pair_info"]))
        conn.execute("DELETE FROM questions WHERE id=?", (pair["id"],))
    if b and not any(q["id"] == qid for q in current):
        conn.execute("DELETE FROM pair_rejections WHERE path_key=? AND first=? AND second=?", (pk, a, b))
    original["precheck"] = target
    # 单页和人工建议只改判定字段；被撤下的配对和拼接回查按原 ID 放回。
    for q in before:
        if q in current:
            continue
        conn.execute("""INSERT INTO questions(id,path_key,name,guess,score,model,opened_at,confirmed_at,
            priority,suggestion,precheck,review_reason,spread_edit,pair_anchor,partner,pair_info)
            VALUES(:id,:path_key,:name,:guess,:score,:model,:opened_at,:confirmed_at,
            :priority,:suggestion,:precheck,:review_reason,:spread_edit,:pair_anchor,:partner,:pair_info)
            ON CONFLICT(id) DO UPDATE SET confirmed_at=excluded.confirmed_at,priority=excluded.priority,
            suggestion=excluded.suggestion,precheck=excluded.precheck,review_reason=excluded.review_reason,
            spread_edit=excluded.spread_edit,review_token=NULL,review_until=0,review_sending=0""", q)
    conn.execute("DELETE FROM review_undo WHERE question_id=?", (qid,))
    return True


def _change(db, workspace, library, scan_id, tokens, target, legacy_reasons, decisions=None):
    if (type(tokens) is not list or not 1 <= len(tokens) <= 6 or not all(map(precheck._valid_token, tokens))
            or len(set(tokens)) != len(tokens) or target not in ("waiting", "manual")):
        raise ValueError("请传入有效的恢复目标和 1 至 6 个不同的原令牌")
    if legacy_reasons is not None and (
            type(legacy_reasons) is not list or len(legacy_reasons) != len(tokens)
            or any(type(s) is not str or not 1 <= len(s) <= 100 or not s.isprintable()
                   or not re.search(r"[\u3400-\u9fff]", s) for s in legacy_reasons)):
        raise ValueError("旧版判断请逐条提供提交时的中文理由")
    reasons = legacy_reasons or [None]*len(tokens)
    with db.guard:
        precheck._check_scan(db, scan_id)
        records = [_lookup(db, scan_id, t, reason) for t, reason in zip(tokens, reasons)]
    changed = []
    # 等书锁及核对文件期间释放库锁。落库前再核对轮次、提交凭据和相关页的全部状态。
    with ExitStack() as locks:
        for path in sorted({Path(r["path"]) for r in records if r}):
            lock = workspace.book(path)
            if not lock.acquire(timeout=5):
                raise ValueError("书正在处理，请稍后再试")
            locks.callback(lock.release)
        for i, saved in enumerate(records):
            if saved:
                try:
                    precheck._source(saved, library)
                except (ValueError, OSError):
                    records[i] = None
        with db.guard, db.conn:
            precheck._check_scan(db, scan_id)
            for i, saved in enumerate(records):
                if not saved or saved != _lookup(db, scan_id, tokens[i], reasons[i]):
                    continue
                if not _reopen(db, saved, target):
                    continue
                if decisions is not None:
                    row = db.conn.execute(precheck._CANDIDATES + " AND q.id=?", (saved["question_id"],)).fetchone()
                    if not row:
                        raise ValueError("待更正的复核状态已经变化")
                    with record(db.conn, row, decisions[i]):
                        precheck._apply_decision(db, row, decisions[i])
                changed.append(i)
            field = "corrected" if decisions is not None else "restored"
            return {**precheck._status(db, workspace), field: len(changed), field+"_indices": changed,
                    "stale": len(tokens)-len(changed)}


def restore(db, workspace, library, scan_id, tokens, target="waiting", legacy_reasons=None):
    return _change(db, workspace, library, scan_id, tokens, target, legacy_reasons)


def correct(db, workspace, library, scan_id, decisions, legacy_reasons=None):
    precheck._validate_decisions(decisions)
    if any("layout" not in d or "join" not in d for d in decisions):
        raise ValueError("更正必须同时给出版式和拼接判断")
    return _change(db, workspace, library, scan_id, [d["token"] for d in decisions],
                   "waiting", legacy_reasons, decisions)


def _rejected_pair(conn, book, names):
    # 旧版否决没有保留问题 ID、拼法或判定人。只认明确指定的卷和原来那条邻页边。
    rows = [r for r in conn.execute(history._REJECTED_SELECT + """
        JOIN pair_scans s ON s.path_key=h.path_key AND s.sha256=h.sha256 AND s.available=1
        WHERE (e.first=? AND e.second=?) OR (e.first=? AND e.second=?)""",
        (*names, *reversed(names))) if Path(r["path"]).name == book]
    return history._rejected_record(rows[0]) if len(rows) == 1 else None


def reopen_pair(db, workspace, library, scan_id, book, names, angles, join, reason):
    """按用户指定的已否决邻页重新提出人工试拼，不把旧否决推定为 AI 决定。"""
    from comic_review_mcp import validate_reopen_pair
    validate_reopen_pair(book, names, angles, join, reason)
    with db.guard:
        precheck._check_scan(db, scan_id)
        row = _rejected_pair(db.conn, book, names)
    done = 0
    if row:
        pair = dict(first=row["name"], second=row["partner"], names=names, angles=angles,
                    vertical=join == "vertical", score=0., reason=reason)
        note = ("检查拼接 · " + precheck.JOINS[join] + "，" + reason)[:100].rstrip()
        done = int(requeue_pair(db, workspace, row, pair, note, library=library, scan_id=scan_id))
    with db.guard:
        precheck._check_scan(db, scan_id)
        return dict(precheck._status(db, workspace), reopened=done, stale=1-done)


def requeue_pair(db, workspace, row, pair, note="", *, library=None, scan_id=None):
    """桌面按原记录重提，MCP 还需核对库范围、轮次和卷名唯一性。等待书锁时不占用库锁。"""
    from . import pairscan, spread
    from .ledger import now, stamp
    from .vision import digest

    pk, a, b = row["path_key"], row["name"], row["partner"]
    names, angles = pair["names"], pair["angles"]
    spread.validate(dict(names=names, angles=angles, vertical=pair["vertical"], stamp=row["current_stamp"]))
    if (pair["first"], pair["second"]) != (a, b) or set(names) != {a, b}:
        return False
    path = Path(row["path"])
    lock = workspace.book(path)
    if not lock.acquire(timeout=5):
        raise ValueError("书正在处理，请稍后再试")
    try:
        try:
            if library is None:
                history._question_file(row)
            else:
                precheck._source(row, library)
            if path.suffix.lower() not in precheck.PACKAGES or digest(path) != row["current_sha"]:
                return False
            with ZipFile(path) as z:
                order = spread._order(z, path.suffix.lower() == ".epub")
            if (order.count(a) != 1 or order.count(b) != 1 or order.index(b) != order.index(a)+1
                    or stamp(path) != row["current_stamp"]):
                return False
        except (OSError, ValueError, BadZipFile):
            return False

        with db.guard, db.conn:
            if scan_id is not None:
                precheck._check_scan(db, scan_id)
                if row != _rejected_pair(db.conn, path.name, names):
                    return False
            elif (not history._current_rejection(db, row) or not db.conn.execute(
                    "SELECT 1 FROM pair_scans WHERE path_key=? AND sha256=? AND available=1",
                    (pk, row["current_sha"])).fetchone()):
                return False
            if (db.pending(path)
                    or db.conn.execute("""SELECT 1 FROM repair_queue WHERE path_key=?
                        AND (name IN (?,?) OR partner IN (?,?))""", (pk, a, b, a, b)).fetchone()):
                return False
            # 已接受的旋转已经写入现书。与扫描时一样，允许按现方向试拼，不能再次试转。
            edits = db.conn.execute(history._SELECT + """ WHERE e.path_key=? AND e.replaced_by IS NULL
                AND e.name IN (?,?)""", (pk, a, b)).fetchall()
            if any(not e["accepted_at"] or angles[names.index(e["name"])] for e in edits):
                return False
            try:
                history._check_history(db, path, edits, row["current_sha"])
                history._check_joinable(db, pk, names)
            except ValueError:
                return False
            # 独立保留的单页也只能按现方向提议拼接，不接管新待办。
            for q in _questions(db.conn, pk, a, b):
                if q["pair_info"] or not q["confirmed_at"] or angles[names.index(q["name"])]:
                    return False
            db.conn.execute("DELETE FROM pair_rejections WHERE path_key=? AND first=? AND second=?", (pk, a, b))
            db.conn.execute("""INSERT INTO questions(path_key,name,guess,score,model,opened_at,priority,
                precheck,pair_anchor,partner,pair_info,review_reason)
                VALUES(?,?,0,?,?,?,1,'manual',?,?,?,?)""",
                (pk, "\0pair:" + a, float(pair["score"]), pairscan.VERSION, now(), a, b,
                 json.dumps(pair, ensure_ascii=False), note))
            db.conn.executemany("INSERT OR REPLACE INTO page_order VALUES(?,?,?)",
                                [(pk, n, order.index(n)+1) for n in names])
            return True
    finally:
        lock.release()
