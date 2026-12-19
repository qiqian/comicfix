"""待查看列表和单页修复。接受只改变查看状态，不影响内容去重。"""

from bisect import bisect_left
from datetime import datetime
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

from .engine import Engine, _copy, _link, _unchanged, selection
from .ledger import Ledger, now, stamp, key, serialized
from .pages import PACKAGES, Report, render
from .viewer import read_page


_QUESTION_MODES = {"review", "kept", "important", "optional"}
_INBOX_MODES = {"inbox", "focus"}  # 兼容旧版调用，所有未确认页均进入同一待处理列表。
_EDITS = """ FROM edits e JOIN history h ON h.id=e.event
    LEFT JOIN questions link ON link.spread_edit=e.id AND link.spread_edit>0 """
_QUESTIONS = " FROM page_candidates e JOIN files h ON h.path_key=e.path_key "


def _filter(mode, search):
    if mode in ("important", "optional"):
        condition, args = _filter("review", search)
        return condition + " AND e.priority=?", (*args, int(mode == "important"))
    clause = {
        "pending": ("(e.accepted_at IS NULL OR link.id IS NOT NULL) AND e.replaced_by IS NULL AND "
                    "NOT EXISTS (SELECT 1 FROM repair_queue q WHERE q.edit_id=e.id)"),
        "accepted": "e.accepted_at IS NOT NULL AND link.id IS NULL",
        "joined": "e.join_info IS NOT NULL",
        "all": "1",
        "review": ("e.confirmed_at IS NULL AND COALESCE(e.spread_edit,0)=0 AND "
                   "NOT EXISTS (SELECT 1 FROM repair_queue q WHERE q.edit_id=-e.id)"),
        "kept": "e.confirmed_at IS NOT NULL",
    }[mode]
    if mode in ("pending", "review"):
        # 保留历史明细，旧版遗留的 PDF 不再要求确认。
        clause += " AND lower(substr(h.path,-4)) <> '.pdf'"
        clause += (" AND NOT EXISTS (SELECT 1 FROM repair_queue q WHERE q.path_key=e.path_key "
                   "AND (q.partner=e.name OR (q.join_info IS NOT NULL AND q.name=e.name)))")
    if mode == "review":
        clause += """ AND NOT EXISTS (SELECT 1 FROM repair_queue j WHERE j.path_key=e.path_key
                   AND (e.name IN (j.name,j.partner) OR e.partner IN (j.name,j.partner)))"""
    values = ()
    if search.strip():
        clause += " AND (instr(lower(h.path),lower(?)) OR instr(lower(e.name),lower(?))"
        values = (search.strip(), search.strip())
        if mode == "review":
            clause += " OR (NOT e.separate_turns AND instr(lower(e.partner),lower(?)))"
            values += (search.strip(),)
        if mode in ("accepted", "joined", "all"):
            clause += (" OR instr(lower(json_extract(e.join_info,'$.names[0]')),lower(?))"
                       " OR instr(lower(json_extract(e.join_info,'$.names[1]')),lower(?))")
            values += values
        clause += ")"
    return clause, values


@serialized
def count(db, mode="pending", search=""):
    if mode in _INBOX_MODES:
        return count(db, "pending", search) + count(db, "review", search)
    if mode == "noop":
        source, args = _noop_source(search)
        return db.conn.execute("SELECT count(*)" + source, args).fetchone()[0]
    where, values = _filter(mode, search)
    source = _QUESTIONS if mode in _QUESTION_MODES else _EDITS
    return db.conn.execute("SELECT COUNT(*)" + source + "WHERE " + where, values).fetchone()[0]


@serialized
def position(db, edit_id, mode="pending", search=""):
    if mode == "noop":
        source, args = _noop_source(search)
        query = f"SELECT pos FROM (SELECT e.id,row_number() OVER ({_NOOP_ORDER})-1 AS pos {source}) WHERE id=?"
        row = db.conn.execute(query, (*args, edit_id)).fetchone()
        return row[0] if row else 0
    if mode in _INBOX_MODES:
        # 已移除的记录仍按原 ID 找到插入点，调用方将页码限制在最新的总页数内。
        if not edit_id:
            return 0
        if edit_id > 0:
            return position(db, edit_id, "pending", search)
        return count(db, "pending", search) + position(db, edit_id, "review", search)
    where, values = _filter(mode, search)
    question = mode in _QUESTION_MODES
    source = _QUESTIONS if question else _EDITS
    return db.conn.execute("SELECT COUNT(*)" + source + "WHERE e.id>? AND " + where,
                           (-edit_id if question else edit_id, *values)).fetchone()[0]


def _review_fields(alias):
    return f"""{alias}.spread_edit IS NOT NULL AS layout_only, {alias}.review_reason,
           {alias}.review_until,
           CASE WHEN {alias}.precheck='waiting' AND {alias}.review_until>unixepoch()
                THEN CASE WHEN {alias}.review_sending THEN 'sending' ELSE 'in_flight' END
                ELSE {alias}.precheck END AS review_stage"""


# 回查只暂时改变显示状态。既有修改仍用正 ID、原始角度和同一条操作历史。
_DIRECTION = """COALESCE((SELECT rtl FROM reading_preferences WHERE path_key=e.path_key),
                       (SELECT rtl FROM pair_scans WHERE path_key=e.path_key)) AS reading_rtl"""
_SELECT = f"""
    SELECT {_DIRECTION},e.id,e.event,e.path_key,e.name,e.angle,e.total,e.basis,e.basis_sha,e.score,
           CASE WHEN link.id IS NULL THEN e.accepted_at END AS accepted_at,
           e.replaced_by,e.join_info,{_review_fields("link")},
           h.path,h.action,h.original,h.output,h.backup,h.recorded_at,
           f.sha256 AS current_sha,f.stamp AS current_stamp,
           e.join_info IS NOT NULL AND EXISTS(
               SELECT 1 FROM repair_queue j WHERE j.path_key=e.path_key AND j.name=e.name) AS trim_pending,
           EXISTS(SELECT 1 FROM edits m WHERE m.path_key=e.path_key AND m.id>e.id AND m.join_info IS NOT NULL
                  AND e.name IN (json_extract(m.join_info,'$.names[0]'), json_extract(m.join_info,'$.names[1]')))
                  AS absorbed,
           (SELECT x.total FROM edits x WHERE x.path_key=e.path_key AND x.name=e.name
              AND x.replaced_by IS NULL ORDER BY x.id DESC LIMIT 1) AS current_total,
           EXISTS(SELECT 1 FROM history n WHERE n.path=h.path COLLATE NOCASE AND n.id>h.id
              AND (n.action NOT IN ('error','manual','matched','rechecked') OR
                   (n.action='matched' AND n.output IS NOT
                       (SELECT prev.output FROM history prev
                        WHERE prev.path=n.path COLLATE NOCASE AND prev.id<n.id
                        AND prev.action!='error' ORDER BY prev.id DESC LIMIT 1)))) AS other_book
""" + _EDITS + "LEFT JOIN files f ON f.path_key=e.path_key"

# 负数 ID 与已发生的修改区分。待复核页还未写回，页码和对照图都取自当前文件。
_QUESTION_SELECT = f"""
    SELECT {_DIRECTION},e.pair_info,e.partner,-e.id AS id, NULL AS event, e.path_key, e.name, e.guess, e.score, e.model,
           -e.source_id AS source_id, e.anchor_turn, e.partner_turn,
           e.guess AS raw_guess, e.priority, e.suggestion, {_review_fields("e")},
           0 AS angle, 0 AS total, e.confirmed_at AS accepted_at, NULL AS replaced_by,
           h.path, 'question' AS action, e.opened_at AS recorded_at, h.path AS backup,
           h.path AS basis, h.sha256 AS basis_sha, h.sha256 AS original, h.sha256 AS output,
           h.sha256 AS current_sha, h.stamp AS current_stamp
""" + _QUESTIONS


# 保留决定与否决配对是两种独立记录。单页继续使用负 ID，配对使用单独的字符串标识。
# 升级前只有配对的两个页名，时间未知的旧记录排在已知记录之后。
_REJECTION_ID = "'pair:' || coalesce(d.id, -e.rowid)"
_REJECTIONS = " FROM pair_rejections e LEFT JOIN pair_rejection_details d USING(path_key,first,second) "
_REJECTED_SELECT = f"""
    SELECT {_REJECTION_ID} AS id, e.rowid AS rejection_id, e.path_key, e.first AS name, e.second AS partner,
           d.decided_at AS accepted_at, d.ai, d.reason AS review_reason, d.pair_info AS saved_pair,
           h.path,h.stamp AS current_stamp,h.sha256 AS current_sha,{_DIRECTION}
    {_REJECTIONS} JOIN files h ON h.path_key=e.path_key """
_NOOP_ORDER = "ORDER BY e.decided_at DESC, e.seq DESC, e.id"


# 配对中接受一页时，队列和防止重复配对的否决同时保存，写回成功时一起清理。
# 包括失败待重试的转向。未确认的旧请求、恢复原图和拼接仍按原规则显示。
_CONFIRMED_TURN = "j.accept_after=1 AND j.join_info IS NULL AND j.angle<>0"
_TURN_SELECT = f"""
    SELECT 'turn:' || j.id AS id, j.id AS job_id, j.path_key, j.path, j.name, j.angle,
           j.created_at AS recorded_at, j.error, 'queued_turn' AS action,
           f.stamp AS current_stamp, f.sha256 AS current_sha
    FROM repair_queue j LEFT JOIN files f ON f.path_key=j.path_key
    WHERE {_CONFIRMED_TURN}"""


@serialized
def accepted_page(db, search="", limit=100, focus=None):
    """桌面「已接受」先列已确认的转向队列。底层 accepted 仍只统计实际写回的修改。"""
    term = search.strip()
    query = _TURN_SELECT
    if term:
        query += " AND (instr(lower(j.path),lower(?)) OR instr(lower(j.name),lower(?)))"
    turns = db.conn.execute(query + " ORDER BY j.id DESC", (term, term) if term else ()).fetchall()
    total = len(turns) + count(db, "accepted", term)
    full = total
    if term:
        queued = db.conn.execute(f"SELECT count(*) FROM repair_queue j WHERE {_CONFIRMED_TURN}").fetchone()[0]
        full = queued + count(db, "accepted")
    if limit < 0:
        limit = total
    if focus is not None and total > limit:
        if isinstance(focus, str):
            index = next((i for i, row in enumerate(turns) if row["id"] == focus), 0)
        else:
            index = len(turns) + position(db, focus, "accepted", term)
        limit = max(limit, index + 1)
    rows = [_decode(row, "queued_turn") for row in turns[:limit]]
    if limit > len(rows):
        rows.extend(records(db, "accepted", term, limit - len(rows)))
    return rows, total, full


def _noop_source(search):
    source = f""" FROM (
        SELECT -id AS id, path_key, name, NULL AS partner, confirmed_at AS decided_at, id AS seq
        FROM questions WHERE confirmed_at IS NOT NULL AND pair_info IS NULL
        UNION ALL
        SELECT {_REJECTION_ID},e.path_key,e.first,e.second,d.decided_at,coalesce(d.id,e.rowid)
        {_REJECTIONS}) e JOIN files h ON e.path_key=h.path_key
        WHERE NOT EXISTS (SELECT 1 FROM repair_queue j WHERE {_CONFIRMED_TURN}
                          AND j.path_key=e.path_key AND j.name IN (e.name,e.partner)) """
    term = search.strip()
    if not term:
        return source, ()
    return source + """ AND (instr(lower(h.path),lower(?)) OR instr(lower(e.name),lower(?))
                        OR instr(lower(e.partner),lower(?))) """, (term, term, term)


def _rejected_record(record):
    row = dict(record)
    pair = json.loads(row["saved_pair"]) if row["saved_pair"] else None
    names = [row["name"], row["partner"]]
    if pair:
        names = pair["names"]
    elif row["reading_rtl"] != 0:
        names.reverse()
    when = row["accepted_at"]
    row.update(action="rejected_pair", display_names=names, angle=0, total=0, guess=0,
               replaced_by=None, pair=None, join_info=None, review_reason=row["review_reason"] or "",
               source_label={None: "", 0: "人工", 1: "AI"}[row["ai"]],
               time=datetime.fromisoformat(when).astimezone().strftime("%Y-%m-%d %H:%M") if when else "")
    return row


def _noop_records(db, search, limit, offset):
    source, args = _noop_source(search)
    ids = [r[0] for r in db.conn.execute("SELECT e.id" + source + _NOOP_ORDER + " LIMIT ? OFFSET ?",
                                        (*args, limit, offset))]
    rows = {}
    singles = [-i for i in ids if isinstance(i, int)]
    if singles:
        query = _QUESTION_SELECT + " WHERE e.id IN (SELECT value FROM json_each(?))"
        for r in db.conn.execute(query, (json.dumps(singles),)):
            row = _decode(r, "kept")
            row["source_label"] = "AI" if row["review_stage"] == "kept" else "人工"
            row["time"] = datetime.fromisoformat(row["accepted_at"]).astimezone().strftime("%Y-%m-%d %H:%M")
            rows[row["id"]] = row
    pairs = [i for i in ids if isinstance(i, str)]
    if pairs:
        query = _REJECTED_SELECT + f" WHERE {_REJECTION_ID} IN (SELECT value FROM json_each(?))"
        for record in db.conn.execute(query, (json.dumps(pairs),)):
            rows[record["id"]] = _rejected_record(record)
    return [rows[i] for i in ids]


def focus_pair(row, name):
    """仅切换配对的显示中心。记录 ID、正文顺序和试拼方案始终以原配对为准。"""
    if not row.get("pair") or name not in (row["name"], row["partner"]):
        raise ValueError("所选页面不在当前配对中")
    if name == row["name"]:
        return row
    return dict(row, name=name, partner=row["name"])


def _decode(record, mode):
    row = dict(record)
    row["pair"] = json.loads(row["pair_info"]) if row.get("pair_info") else None
    if row["pair"]:
        turns = ((row["name"], row.pop("anchor_turn")), (row["partner"], row.pop("partner_turn")))
        row["single_turns"] = {name: angle for name, angle in turns if angle}
    if mode in ("important", "optional", "kept"):
        row["guess"] = row["suggestion"]
    row["time"] = datetime.fromisoformat(row["recorded_at"]).astimezone().strftime("%Y-%m-%d %H:%M")
    return row


def _inbox_question(row, term):
    # review 直接查询保留原始判断。列表只显示已核验的建议角度。
    row["guess"] = row["suggestion"]
    if row["pair"]:
        turns = row["single_turns"]
        # 搜索具体页时优先该页。仅另一页有独立建议时，默认让它居中。
        matches = [n for n in (row["name"], row["partner"]) if term and term in n.casefold()]
        if len(turns) < 2 and len(matches) == 1:
            row = focus_pair(row, matches[0])
        elif row["name"] not in turns and row["partner"] in turns:
            row = focus_pair(row, row["partner"])
        row["guess"] = turns.get(row["name"], 0)
    return row


UNKNOWN_PAGE = 2**63 - 1


def _inbox_index(keys, focus, anchor):
    if focus is not None:
        for i, entry in enumerate(keys):
            if entry[3] == focus:
                return i
    if anchor is None or not keys:
        return 0
    # 解除配对后同页可能恢复为另一个 ID。书内页序未知时才需要用旧 ID 区分各行。
    target = anchor if anchor[2] == UNKNOWN_PAGE else anchor[:3]
    index = bisect_left(keys, target)
    # 最后一条处理完后，从剩余最早的书继续，避免一路倒着翻。
    return index if index < len(keys) else 0


def inbox_index(rows, focus, anchor):
    """定位已加载的界面行，与分页时决定加载范围使用同一套规则。"""
    return _inbox_index([row["inbox_key"] for row in rows], focus, anchor)


@serialized
def inbox(db: Ledger, search="", limit=100, focus=None, anchor=None, *, offset=0):
    """窗口按首次扫描和书内页序混排两类待办，返回当前页及筛选后的总数。"""
    pending, args = _filter("pending", search)
    review, extra = _filter("review", search)
    # 先只取排序键，不让下方包含历史版本、配对、转向等信息的详细查询遍历所有候选。
    # 双转向各按正文位置排序。只有一条的配对仍按原锚点排序，搜索伙伴时也不变。
    query = f"""WITH matches(path_key, name, id) AS (
                    SELECT e.path_key,e.name,e.id {_EDITS} WHERE {pending}
                    UNION ALL
                    SELECT e.path_key,e.name,-e.id {_QUESTIONS} WHERE {review})
                SELECT coalesce(b.first_scan,?),m.path_key,coalesce(p.ordinal,?),m.id,p.path_key IS NULL
                FROM matches m LEFT JOIN book_order b ON b.path_key=m.path_key
                  LEFT JOIN page_order p ON p.path_key=m.path_key AND p.name=m.name
                ORDER BY 1,2,3,4"""
    keys = [tuple(r) for r in db.conn.execute(query, (*args, *extra, UNKNOWN_PAGE, UNKNOWN_PAGE))]
    offset = max(offset, 0)
    end = len(keys) if limit < 0 else offset + limit
    if end < len(keys) and (focus is not None or anchor is not None):
        end = max(end, _inbox_index(keys, focus, anchor) + 1)
    selected = keys[offset:end]
    by_id = {}
    term = search.strip().casefold()
    for question, source in ((False, _SELECT), (True, _QUESTION_SELECT)):
        ids = [abs(k[3]) for k in selected if (k[3] < 0) == question]
        if not ids:
            continue
        # 一次绑定 ID 数组，避免分块查询或过长的 IN 参数列表。
        sql = source + " WHERE e.id IN (SELECT value FROM json_each(?))"
        for record in db.conn.execute(sql, (json.dumps(ids),)):
            row = _decode(record, "review" if question else "pending")
            by_id[row["id"]] = _inbox_question(row, term) if question else row
    rows = []
    for entry in selected:
        row = by_id[entry[3]]
        row["inbox_key"] = entry[:4]
        row["order_missing"] = bool(entry[4]) and Path(row["path"]).suffix.lower() in PACKAGES
        rows.append(row)
    return rows, len(keys)


@serialized
def records(db: Ledger, mode="pending", search="", limit=100, offset=0) -> list[dict]:
    """历史及旧接口保持按记录 ID 倒序，桌面待处理列表使用 inbox。"""
    if mode == "noop":
        return _noop_records(db, search, limit, offset)
    if mode in _INBOX_MODES:
        rows = []
        offset = max(0, offset)
        for part in ("pending", "review"):
            if limit == 0:
                break
            if offset:
                length = count(db, part, search)
                if offset >= length:
                    offset -= length
                    continue
            chunk = records(db, part, search, limit, offset)
            if part == "review":
                term = search.strip().casefold()
                chunk = [_inbox_question(row, term) for row in chunk]
            rows.extend(chunk)
            offset = 0
            if limit > 0:
                limit -= len(chunk)
        return rows
    where, values = _filter(mode, search)
    source = _QUESTION_SELECT if mode in _QUESTION_MODES else _SELECT
    query = source + " WHERE " + where + " ORDER BY e.id DESC LIMIT ? OFFSET ?"
    return [_decode(record, mode) for record in db.conn.execute(query, (*values, limit, offset))]


@serialized
def manual_tuning_samples(db: Ledger) -> list[dict]:
    """只读已确认的拼接。targets 只含手调过的间距、位移和两侧裁量，显式选择的 0 也是有效样本。"""
    from .spread import check_details

    samples = []
    for row in db.conn.execute("""
            SELECT e.id, e.name, e.join_info, h.path, h.original, h.recorded_at
            FROM edits e JOIN history h ON h.id=e.event
            WHERE e.join_info IS NOT NULL AND e.accepted_at IS NOT NULL
              AND (json_extract(e.join_info,'$.tuning.spacing.manual')=1
                OR json_extract(e.join_info,'$.tuning.offset.manual')=1
                OR json_extract(e.join_info,'$.tuning.trim.manual')=1)
            ORDER BY e.id"""):
        details = json.loads(row["join_info"])
        check_details(details, row["name"])
        tuning = details["tuning"]
        targets = {k: tuning[k]["final"] for k in ("spacing", "offset", "trim") if k in tuning and tuning[k]["manual"]}
        samples.append(dict(edit_id=row["id"], path=row["path"], original=row["original"],
                            recorded_at=row["recorded_at"], details=details, targets=targets))
    return samples


def _question_file(row):
    path = Path(row["path"])
    if (key(path) != row["path_key"] or _link(path) or not path.is_file()
            or stamp(path) != row["current_stamp"]):
        raise ValueError("复核的原书已移走或被修改，请先重新核验")
    return path


def _other_page_source(db, row, pending):
    """只有经过核对的同卷其他页正在提交时，才允许沿用当前页。调用方持库锁。"""
    if pending["original"] != row["current_sha"] or pending["path_key"] != row["path_key"]:
        return None
    manual = json.loads(pending["report"]).get("manual") or {}
    items = manual.get("items")
    if not items or any(row["name"] in (item["name"], item.get("removed")) for item in items):
        return None
    active = dict(db.conn.execute("SELECT id,name FROM repair_queue WHERE path_key=? AND error IS NULL",
                                  (row["path_key"],)))
    if any(active.get(item.get("job_id")) != item.get("source_name", item["name"]) for item in items):
        return None
    if not pending["backup"]:
        return Path(row["path"])
    backup = Path(pending["backup"])
    return backup if backup.stem == pending["original"] else None


def _current_rejection(db, row):
    record = db.conn.execute(_REJECTED_SELECT + " WHERE e.path_key=? AND e.first=? AND e.second=?",
                             (row["path_key"], row["name"], row["partner"])).fetchone()
    if record:
        fresh = _rejected_record(record)
        if all(row[k] == fresh[k] for k in ("id", "path", "current_sha", "current_stamp", "display_names")):
            return fresh
    return None


def preview_row(db, row):
    """按不变的记录 ID 刷新预览源，避免同书另一页写回时一直拿着过期的文件时间戳。"""
    if row["action"] == "queued_turn":
        with db.guard:
            current = db.conn.execute(_TURN_SELECT + " AND j.id=?", (row["job_id"],)).fetchone()
            if not current or any(current[k] != row[k] for k in ("path_key", "name", "angle")):
                raise ValueError("转向已写回或队列已变化，请刷新记录")
            return _decode(current, "queued_turn")
    if row["action"] == "rejected_pair":
        with db.guard:
            current = _current_rejection(db, row)
            if current is None:
                raise ValueError("这组不拼接记录已变化，请刷新列表")
            return current
    if row["action"] != "question":
        with db.guard:
            current = db.conn.execute(_SELECT + " WHERE e.id=?", (row["id"],)).fetchone()
            if not current or current["path_key"] != row["path_key"] or current["name"] != row["name"]:
                raise ValueError("这条记录已变化，请刷新")
            _check_history(db, Path(current["path"]), [current], current["current_sha"])
            return dict(row, **dict(current))
    with db.guard:
        fresh = db.conn.execute(_QUESTION_SELECT + " WHERE e.id=?", (-row["id"],)).fetchone()
        if (not fresh or row["path_key"] != fresh["path_key"] or row.get("pair_info") != fresh["pair_info"]
                or row.get("source_id", row["id"]) != fresh["source_id"]
                or {row["name"], row.get("partner")} != {fresh["name"], fresh["partner"]}):
            raise ValueError("此页已有新结果，请刷新记录")
        pending = db.pending(Path(fresh["path"]))
        source = _other_page_source(db, dict(fresh, name=row["name"]), pending) if pending else None
    if source:
        signature = stamp(source)
        if not pending["backup"] and signature != fresh["current_stamp"]:
            from .vision import digest
            if digest(source) != pending["expected"] or stamp(source) != signature:
                raise ValueError("提交期间原书发生变化，请刷新")
        return dict(row, path=str(source), path_key=key(source), current_stamp=signature)
    return dict(row, current_stamp=fresh["current_stamp"], current_sha=fresh["current_sha"])


@serialized
def accept(db, edit_id, accepted=True):
    with db.conn:
        source = "questions" if edit_id < 0 else "edits"
        if db.conn.execute(f"""SELECT 1 FROM repair_queue j WHERE j.edit_id=? OR EXISTS (
                    SELECT 1 FROM {source} e WHERE e.id=? AND j.path_key=e.path_key
                    AND (j.partner=e.name OR (j.join_info IS NOT NULL AND j.name=e.name)))""",
                           (edit_id, abs(edit_id))).fetchone():
            raise ValueError("此页已加入修复队列，请等待写回或重试")
        confirmed = now() if accepted else None
        if edit_id < 0:
            row = db.conn.execute(_QUESTION_SELECT + " WHERE e.id=?", (-edit_id,)).fetchone()
            if not row:
                raise ValueError("此页已修复，请刷新列表")
            if row["pair_info"]:
                raise ValueError("请预览拼接，或选择不拼接后再处理单页")
            if Path(row["path"]).suffix.lower() == ".pdf":
                raise ValueError("PDF 仅保留历史记录")
            pending = db.pending(Path(row["path"]))
            if not pending:
                _question_file(row)
            elif not _other_page_source(db, row, pending):
                raise ValueError("此页已修复或原书有未结束的操作，请刷新列表")
            change = db.conn.execute("""UPDATE questions SET confirmed_at=?,precheck='manual',spread_edit=NULL,
                                      review_token=NULL,review_until=0,review_sending=0,review_reason='' WHERE id=?""",
                                     (confirmed, -edit_id))
        else:
            db.conn.execute("DELETE FROM questions WHERE spread_edit=? AND spread_edit>0", (edit_id,))
            change = db.conn.execute("UPDATE edits SET accepted_at=? WHERE id=? AND replaced_by IS NULL "
                                     "AND lower(substr(path_key,-4)) <> '.pdf'",
                                     (confirmed, edit_id))
        if change.rowcount != 1:
            raise ValueError("这条记录已被后续修复替代，请刷新列表")


def comparison(row, *, original=False):
    """从现书推算方向。左图可取首次原向或该次操作前的方向，右图始终是该次操作结果。"""
    if row["action"] == "rejected_pair":
        path = _question_file(row)
        with ExitStack() as stack:
            images = tuple(stack.enter_context(read_page(path, name)) for name in row["display_names"])
            _question_file(row)
            stack.pop_all()
            return images
    if row["action"] in ("question", "queued_turn"):
        image = read_page(_question_file(row), row["name"])
        _question_file(row)
        angle = row["angle"] if row["action"] == "queued_turn" else row["guess"]
        return image, image.rotate(-angle, expand=True)
    if "absorbed" in row.keys() and row["absorbed"]:
        raise ValueError("此页已拼接，无法从合并图恢复原先的单页")
    if row["other_book"] or row["current_total"] not in (0, 90, 180, 270):
        raise ValueError("原书版本或方向已变化，不能用当前漫画还原此记录")
    image = read_page(_question_file(row), row["name"])
    _question_file(row)
    # total 和 angle 均为顺时针，Pillow 的正角度是逆时针。
    left = 0 if original else (row["total"] - row["angle"]) % 360
    return (image.rotate((row["current_total"]-left) % 360, expand=True),
            image.rotate((row["current_total"]-row["total"]) % 360, expand=True))


def join_comparison(row):
    """按阅读顺序返回两个拼接前的页面和确认时的结果，仅用现书在内存中还原。"""
    from PIL import Image
    from .rotation import MAX_PIXELS
    from .spread import check_details, restore_part

    if not row["join_info"] or row["other_book"] or row["absorbed"] or row["current_total"] not in (0, 90, 180, 270):
        raise ValueError("原书版本或拼接记录已变化，无法还原两页")
    details = json.loads(row["join_info"])
    check_details(details, row["name"])
    # 先撤销用户在本次拼接之后做的整张旋转，再按未缩放的坐标去掉留白、撤销各页试转。
    with ExitStack() as stack:
        merged = stack.enter_context(read_page(_question_file(row), row["name"], max_side=MAX_PIXELS))
        _question_file(row)
        if row["current_total"]:
            merged = stack.enter_context(merged.rotate(row["current_total"], expand=True))
        if list(merged.size) != details["output_size"]:
            raise ValueError("当前图片尺寸与拼接记录不一致")
        originals = []
        for index in sorted(range(2), key=details["positions"].__getitem__):
            original = restore_part(merged, details, index)
            original.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
            originals.append(original)
        merged.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        return (*originals, merged.copy())


def _repair_record(db, edit_id, clockwise, *, joining=False):
    """只读当前数据库记录。调用方持有 db.guard，可用于入队、重试及实际写回。"""
    if clockwise not in (0, 90, 180, 270):
        raise ValueError("无效的旋转角度")
    question = edit_id < 0
    if question and not clockwise and not joining:
        raise ValueError("待复核页尚未旋转，请选择保持原样或指定旋转角度")
    query = _QUESTION_SELECT if question else _SELECT
    row = db.conn.execute(query + " WHERE e.id=?", (abs(edit_id),)).fetchone()
    if not row or row["replaced_by"]:
        raise ValueError("该页已有后续修改，请刷新记录")
    if question and row["pair_info"] and not joining:
        raise ValueError("请先处理配对建议，再旋转单页")
    if Path(row["path"]).suffix.lower() == ".pdf":
        raise ValueError("已跳过 PDF，不再写回此文件")
    if not clockwise and not row["total"] and not joining:
        raise ValueError("这页已经恢复到原始方向")
    return row


def _check_history(db, path, rows, sha):
    """从当前版本回溯到最早的选中修改，同一条历史链只查询一次。"""
    events = {row["event"]: row["output"] for row in rows if row["event"] is not None}
    if not events:
        return
    first = min(events)
    with db.guard:
        later = db.conn.execute("""
            SELECT id,action,original,output FROM history
            WHERE id>? AND path=? COLLATE NOCASE AND action!='error' ORDER BY id DESC""",
            (first, str(path))).fetchall()
    for event in later:
        if event["action"] not in {"manual", "matched", "rechecked"} or event["output"] != sha:
            raise ValueError("此记录属于已被替换的旧版本，不能用于当前文件")
        events.pop(event["id"], None)
        sha = event["original"]
    if events != {first: sha} or any(row["event"] is not None and row["other_book"] for row in rows):
        raise ValueError("此记录与当前文件版本不匹配")


def _repair(engine, library, jobs, *, queued):
    if not jobs:
        raise ValueError("没有待修复的页面")
    db = engine.db
    with db.guard:
        rows = [_repair_record(db, j["edit_id"], j["angle"]) for j in jobs]
        if not queued and db.conn.execute(
                "SELECT 1 FROM repair_queue WHERE edit_id=? OR (path_key=? AND ? IN (partner,name))",
                (jobs[0]["edit_id"], rows[0]["path_key"], rows[0]["name"])).fetchone():
            raise ValueError("此页已加入修复队列")
    path = Path(rows[0]["path"])
    pk = key(path)
    if len({row["name"] for row in rows}) != len(rows):
        raise ValueError("同一批修复不能包含重复页面")
    if queued:
        if len({j["id"] for j in jobs}) != len(jobs):
            raise ValueError("修复队列中有重复任务")
        with db.guard:
            pending = {r["id"]: r for r in db.conn.execute(
                "SELECT id, edit_id, name, angle FROM repair_queue WHERE path_key=? AND join_info IS NULL", (pk,))}
        for job, row in zip(jobs, rows):
            if (job["id"] <= 0 or job["name"] != row["name"] or job["path_key"] != pk
                    or key(job["path"]) != pk or row["path_key"] != pk or key(row["path"]) != pk):
                raise ValueError("修复队列与原书或页面记录不一致")
            task = pending.get(job["id"])
            if not task or any(task[field] != job[field] for field in ("edit_id", "name", "angle")):
                raise ValueError("已保存的修复操作发生变化，请刷新队列")
    if not path.is_file() or selection(library, [str(path)]) != [path]:
        raise ValueError("原书已被移走")
    if db.pending(path):
        raise ValueError("这本书有未结束的操作，请先对本书执行一次自动校正以恢复记录")
    signature = stamp(path)
    current = db.details(path, signature)
    if not current or pk != rows[0]["path_key"]:
        raise ValueError("文件已被其他程序修改，已取消写回")
    _check_history(db, path, rows, current["sha256"])
    report = Report(**json.loads(current["report"]))
    items = []
    for job, row in zip(jobs, rows):
        name = row["name"]
        last = report.turned.get(name, {}).get("angle", 0)
        if last != row["total"] or row["current_sha"] != current["sha256"]:
            raise ValueError("记录与文件的当前方向不一致，请刷新")
        delta = job["angle"] or (-last) % 360
        total = (last + delta) % 360
        item = {"name": name, "angle": delta, "total": total}
        if queued:
            item["job_id"] = job["id"]
        if job["edit_id"] > 0:
            item.update(basis="", basis_sha=row["basis_sha"])
        items.append(item)
        report.review.pop(name, None)
        if total:
            report.turned[name] = {"angle": total, "manual": True}
        else:
            report.turned.pop(name, None)
    report.manual = {"items": items} if queued else items[0]
    engine.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=engine.work) as folder:
        source = Path(folder) / ("current" + path.suffix)
        output = Path(folder) / ("output" + path.suffix)
        original = _copy(path, source)
        _unchanged(path, signature)
        if original != current["sha256"]:
            raise ValueError("原书哈希已变，保留现有文件")
        # 只把本批的角度差作用到当前书，避免其他页按累计角度重复旋转。
        render(source, output, Report(turned={item["name"]: item for item in items}))
        engine.commit(path, signature, original, source, output, report)
    return pk, items


def _check_joinable(db, pk, names):
    # 不把已拼接的画面再合并进第三页，否则首次拼接就无法仅凭当前文件还原。
    previous = db.conn.execute(_SELECT + """ WHERE e.path_key=? AND e.name IN (?,?)
                                 AND e.join_info IS NOT NULL""", (pk, *names))
    if any(not row["other_book"] for row in previous):
        raise ValueError("所选页面已有拼接记录，不能再与第三页拼接")


def _trim_source(db, edit_id, spec):
    """去白边绑定原拼接记录。若后来转过整页，取最新方向，不重置后续旋转。"""
    from .pages import PACKAGES
    from .spread import check_details, validate_trim
    if (type(edit_id) is not int or not 0 < edit_id < 2**63
            or not isinstance(spec, dict) or spec.keys() != {"trim", "stamp"}):
        raise ValueError("去白边操作参数无效")
    row = db.conn.execute(_SELECT + " WHERE e.id=? AND e.join_info IS NOT NULL", (edit_id,)).fetchone()
    if (not row or row["absorbed"] or row["other_book"] or not row["current_sha"]
            or not spec["stamp"] or row["current_stamp"] != spec["stamp"]
            or row["current_total"] not in (0, 90, 180, 270)):
        raise ValueError("拼接页或原书版本已变化，请重新预览去白边效果")
    path = Path(row["path"])
    if path.suffix.lower() not in PACKAGES or key(path) != row["path_key"]:
        raise ValueError("拼接记录与原书路径不符")
    _check_history(db, path, [row], row["current_sha"])
    details = json.loads(row["join_info"])
    check_details(details, row["name"])
    validate_trim(details, spec["trim"])
    return row


def _check_trim_result(row, spec, details):
    """去白边只允许改变接缝裁量和重算后的坐标。"""
    from .spread import check_details
    check_details(details, row["name"])
    expected = dict(json.loads(row["join_info"]), trim=spec["trim"],
                    boxes=details["boxes"], output_size=details["output_size"])
    if "seam" in details and "seam" not in expected:
        # check_details 已核验接缝几何。旧的直缝在首次重裁时可改用分段边界。
        expected["seam"] = details["seam"]
    if expected != details:
        raise ValueError("去白边结果与拼接记录不符")


def _neighbor_record(db, path, name):
    """偏移预览以现书为基准。文件版本来自登记库，正文成员和相邻关系由写回线程核验。"""
    from .pages import PACKAGES
    row = db.conn.execute("""SELECT f.path_key, f.path, f.stamp AS current_stamp, f.sha256 AS current_sha,
                                    r.report FROM files f JOIN results r USING(sha256)
                             WHERE f.path_key=?""", (key(path),)).fetchone()
    if not row or Path(row["path"]) != path or path.suffix.lower() not in PACKAGES:
        raise ValueError("原书已移走或不在校正记录中，请刷新")
    total = json.loads(row["report"])["turned"].get(name, {}).get("angle", 0)
    if type(total) is not int or total not in (0, 90, 180, 270):
        raise ValueError("所选页面当前方向无效")
    return dict(row, name=name, total=total, event=None)


def _join_record(db, path, job):
    """重新核对持久队列、防止用过期的预览或另一页的令牌合并。调用方持有库锁。"""
    from .spread import validate
    saved = db.conn.execute("SELECT * FROM repair_queue WHERE id=?", (job["id"],)).fetchone()
    if not saved or dict(saved) != job or saved["error"] or not saved["accept_after"] or saved["angle"]:
        raise ValueError("拼接操作已变化，请刷新队列")
    spec = json.loads(job["join_info"])
    if job["partner"] is None:
        row = _trim_source(db, job["edit_id"], spec)
        if (str(path) != row["path"] or job["path"] != row["path"]
                or job["path_key"] != row["path_key"] or job["name"] != row["name"]):
            raise ValueError("去白边操作与当前拼接页不符")
        return row, spec
    validate(spec)
    row = (_neighbor_record(db, path, job["name"]) if job["edit_id"] is None
           else _repair_record(db, job["edit_id"], 0, joining=True))
    if (job["path_key"] != key(path) or row["path_key"] != job["path_key"]
            or str(path) != row["path"] or row["path"] != job["path"] or row["name"] != job["name"]
            or set(spec["names"]) != {job["name"], job["partner"]}
            or row["current_stamp"] != spec["stamp"] or not row["current_sha"]):
        raise ValueError("拼接预览与当前页面不符，保留原书")
    _check_history(db, path, [row], row["current_sha"])
    _check_joinable(db, row["path_key"], spec["names"])
    return row, spec


def _join(engine, library, jobs):
    from .spread import render_joins
    db = engine.db
    path = Path(jobs[0]["path"])
    trimming = jobs[0]["partner"] is None
    if len(jobs) > 1 and any(not j.get("join_info") or j["partner"] is None for j in jobs):
        raise ValueError("拼接不能与旋转或去白边混合提交")
    with db.guard:
        if db.pending(path):
            raise ValueError("本书有尚未结束的写回")
        records = [_join_record(db, path, job) for job in jobs]
        signature, sha = records[0][1]["stamp"], records[0][0]["current_sha"]
        payload = db.conn.execute("SELECT report FROM results WHERE sha256=?", (sha,)).fetchone()
        report = Report(**json.loads(payload[0]))
    if not path.is_file() or selection(library, [str(path)]) != [path] or stamp(path) != signature:
        raise ValueError("拼接预览后原书已移动或变化，请重新预览")
    if report.pages < (1 if trimming else 2 * len(jobs)):
        raise ValueError("书中页数与记录不符")
    items = []
    for job, (row, spec) in zip(jobs, records, strict=True):
        total = row["current_total"] if trimming else row["total"]
        if (row["current_sha"] != sha or spec["stamp"] != signature
                or report.turned.get(job["name"], {}).get("angle", 0) != total):
            raise ValueError(f"书中版本或方向与记录不符，{job['name']}")
        items.append({"job_id": job["id"], "source_name": job["name"], "angle": 0,
                      "join_info": job["join_info"]})
    engine.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=engine.work) as folder:
        source = Path(folder) / ("current" + path.suffix)
        output = Path(folder) / ("output" + path.suffix)
        original = _copy(path, source)
        _unchanged(path, signature)
        if original != sha:
            raise ValueError("原书哈希已变，保留现有文件")
        if trimming:
            from .spread import render_trim
            row, spec = records[0]
            total = row["current_total"]
            details = render_trim(source, output, json.loads(row["join_info"]), total, spec["trim"])
            _check_trim_result(row, spec, details)
            items[0].update(trim_edit=row["id"], name=row["name"], total=total, join_details=details)
        else:
            rendered = render_joins(source, output, [spec for _, spec in records])
            for item, (first, second, details) in zip(items, rendered, strict=True):
                for name in (first, second):
                    report.turned.pop(name, None)
                    report.review.pop(name, None)
                # 新图以用户确认的拼接结果为角度基准。
                item.update(name=first, removed=second, total=0, join_details=details)
            report.pages -= len(items)
        report.rechecked = None
        report.manual = {"items": items}
        with db.guard:
            for job in jobs:
                _join_record(db, path, job)
        engine.commit(path, signature, original, source, output, report)


def repair_batch(engine: Engine, library: Path, jobs: list[dict]) -> int:
    """同一本书一次性写回。队列由登记库在成功提交各页修改的事务中移除。"""
    if any(job.get("join_info") for job in jobs):
        _join(engine, library, jobs)
        return len(jobs)
    _, items = _repair(engine, library, jobs, queued=True)
    return len(items)


def repair(engine: Engine, library: Path, edit_id: int, clockwise: int) -> int:
    """相对当前页顺时针调整。0 表示按累计角度逆转，恢复初始阅读方向。"""
    pk, items = _repair(engine, library, [{"edit_id": edit_id, "angle": clockwise}], queued=False)
    db = engine.db
    with db.guard:
        return db.conn.execute("SELECT id FROM edits WHERE path_key=? AND name=? ORDER BY id DESC LIMIT 1",
                               (pk, items[0]["name"])).fetchone()[0]


def reopen_rejected(workspace, row):
    """将否决的两页整组退回人工待处理，不修改书或独立的单页记录。"""
    from .review_restore import requeue_pair
    if row["action"] != "rejected_pair":
        raise ValueError("请选择不拼接记录")
    with workspace.use() as db:
        current = preview_row(db, row)
        if current["saved_pair"]:
            pair = json.loads(current["saved_pair"])
        else:
            pair = dict(first=current["name"], second=current["partner"], names=current["display_names"],
                        angles=[0, 0], vertical=False, score=0., reason="旧记录未保存拼法，请核对两页顺序和方向")
        if not requeue_pair(db, workspace, current, pair):
            raise ValueError("原书或配对已变化，或这两页已有其他待办。请刷新并核对待处理列表。")


@serialized
def dismiss_pair(db, edit_id):
    from . import pairscan
    with db.conn:
        row = db.conn.execute(_QUESTION_SELECT + " WHERE e.id=? AND e.pair_info IS NOT NULL",
                              (-edit_id,)).fetchone()
        if not row:
            raise ValueError("配对已变化，请刷新")
        path = _question_file(row)
        if db.pending(path):
            raise ValueError("这本书正在写回，请稍后再试")
        pairscan.dismiss(db, -row["source_id"])


@serialized
def set_reading_direction(db, path_key, rtl):
    with db.conn:
        db.conn.execute("INSERT OR REPLACE INTO reading_preferences VALUES(?,?)", (path_key, int(bool(rtl))))
        db.conn.execute("UPDATE pair_scans SET version='' WHERE path_key=? AND rtl<>?", (path_key, int(bool(rtl))))
