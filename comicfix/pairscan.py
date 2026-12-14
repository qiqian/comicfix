"""整书定向和邻页检查。配对任务与方向任务分开保存，确认拼接才影响书中内容。"""

from collections import Counter
from dataclasses import dataclass
import json
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from . import inbox_order, pairmodel
from .pages import PACKAGES, regular_size, typical_size
from .vision import advice, is_blank_page


# 旧版检查仍有效。扫目录只补查尚有未领取配对的旧书，点名单本可补查漏检。
PREVIOUS_VERSIONS = ("pairs-1", "pairs-2", "pairs-3")
_PREVIOUS_SQL = ",".join(f"'{version}'" for version in PREVIOUS_VERSIONS)
VERSION = "pairs-4"
STRONG_SEAM = .65


@dataclass
class Result:
    sha256: str
    rtl: bool
    source: str
    matches: list
    checked: int = 0
    unavailable: bool = False
    covered: set | None = None
    quiet: int = 0
    published: int = 0
    combined: int = 0
    order: list[str] | None = None
    isolated: set[str] | None = None
    revisit_isolated: bool = False


def install(conn):
    cols = {r[1] for r in conn.execute("PRAGMA table_info(questions)")}
    with conn:
        for name in ("pair_info", "pair_anchor", "partner"):
            if name not in cols:
                conn.execute(f"ALTER TABLE questions ADD COLUMN {name} TEXT")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS reading_preferences(path_key TEXT PRIMARY KEY, rtl INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS pair_scans(
            path_key TEXT PRIMARY KEY, sha256 TEXT NOT NULL, version TEXT NOT NULL,
            rtl INTEGER NOT NULL, source TEXT NOT NULL, available INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pair_unchecked(
            path_key TEXT NOT NULL, name TEXT NOT NULL, PRIMARY KEY(path_key,name)
        );
        CREATE TABLE IF NOT EXISTS pair_alternatives(
            path_key TEXT NOT NULL, first TEXT NOT NULL, second TEXT NOT NULL, info TEXT NOT NULL,
            PRIMARY KEY(path_key,first,second)
        );
        CREATE TABLE IF NOT EXISTS pair_rejections(
            path_key TEXT NOT NULL, first TEXT NOT NULL, second TEXT NOT NULL,
            PRIMARY KEY(path_key,first,second)
        );
        CREATE TABLE IF NOT EXISTS pair_rejection_details(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path_key TEXT NOT NULL, first TEXT NOT NULL, second TEXT NOT NULL,
            decided_at TEXT NOT NULL, ai INTEGER NOT NULL CHECK(ai IN (0,1)),
            reason TEXT NOT NULL, pair_info TEXT NOT NULL,
            UNIQUE(path_key,first,second),
            FOREIGN KEY(path_key,first,second) REFERENCES pair_rejections(path_key,first,second)
                ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS pair_first ON questions(path_key,pair_anchor) WHERE pair_anchor IS NOT NULL;
        CREATE INDEX IF NOT EXISTS pair_second ON questions(path_key,partner) WHERE partner IS NOT NULL;
    """)
    # 压缩包成员严禁 NUL。配对任务用独立内部键，保留两个原方向任务的 ID、人工决定和审阅理由。
    conn.execute(f"""CREATE TEMP VIEW review_candidates AS SELECT coalesce(q.pair_anchor,q.name) AS name, q.*,
        EXISTS(SELECT 1 FROM pair_scans s JOIN files f USING(path_key)
               WHERE s.path_key=q.path_key AND s.sha256=f.sha256
               AND s.version IN ({_PREVIOUS_SQL},'{VERSION}') AND s.available=1)
        AND NOT EXISTS(SELECT 1 FROM pair_unchecked u WHERE u.path_key=q.path_key AND u.name=q.name)
        AS pair_checked
        FROM questions q WHERE q.confirmed_at IS NOT NULL OR q.pair_info IS NOT NULL OR (
          NOT EXISTS(SELECT 1 FROM questions p WHERE p.path_key=q.path_key AND p.pair_anchor=q.name)
          AND NOT EXISTS(SELECT 1 FROM questions p WHERE p.path_key=q.path_key AND p.partner=q.name))""")
    # AI 仍领一组图。桌面按有独立转向建议的页展开，复用第二页的真实 ID，
    # 两行共用原配对的状态及操作 ID。只为试拼提出的角度不能生成单页待办。
    # 原向试拼时先核对接缝，不把独立的倒置猜测套在其中一页上。
    # 在展开两行之前过滤，避免重复显示同一组。拒绝配对后仍能单独处理方向。
    conn.execute("""CREATE TEMP VIEW page_candidates AS
        SELECT t.id, c.id AS source_id, t.path_key,
               CASE WHEN t.id=c.id THEN c.name ELSE c.partner END AS name,
               CASE WHEN t.id=c.id THEN c.partner ELSE c.name END AS partner,
               CASE WHEN t.id=c.id THEN a.suggestion ELSE b.suggestion END AS anchor_turn,
               CASE WHEN t.id=c.id THEN b.suggestion ELSE a.suggestion END AS partner_turn,
               a.id IS NOT NULL AND b.id IS NOT NULL AS separate_turns,
               c.pair_info,c.guess,c.score,c.model,c.priority,c.suggestion,c.opened_at,
               t.confirmed_at,c.spread_edit,c.precheck,c.review_reason,c.review_until,c.review_sending
        FROM questions t
        LEFT JOIN questions p ON t.suggestion<>0 AND t.confirmed_at IS NULL AND t.spread_edit IS NULL
           AND p.path_key=t.path_key AND p.partner=t.name
        JOIN review_candidates c ON c.id=coalesce(p.id,t.id)
        LEFT JOIN questions a ON c.pair_info IS NOT NULL AND a.path_key=c.path_key AND a.name=c.name
           AND a.confirmed_at IS NULL AND a.spread_edit IS NULL AND a.suggestion<>0
           AND (a.suggestion<>180 OR json_extract(c.pair_info,'$.angles')<>'[0,0]')
        LEFT JOIN questions b ON c.pair_info IS NOT NULL AND b.path_key=c.path_key AND b.name=c.partner
           AND b.confirmed_at IS NULL AND b.spread_edit IS NULL AND b.suggestion<>0
           AND (b.suggestion<>180 OR json_extract(c.pair_info,'$.angles')<>'[0,0]')
        WHERE p.id IS NULL OR (a.id IS NOT NULL AND b.id IS NOT NULL)""")


def _unreviewed_pairs(conn, pk, which=f"model IN ({_PREVIOUS_SQL})"):
    # 上次升级保留原待办 ID 时，配对的 model 可能早于本书的检查版本。
    return conn.execute(f"""SELECT pair_anchor,partner,id,pair_info FROM questions
        WHERE path_key=? AND {which} AND pair_info IS NOT NULL AND confirmed_at IS NULL
          AND precheck='waiting' AND review_reason='' AND review_sending=0
          AND review_until<=unixepoch() AND review_token IS NULL""", (pk,))


def _unchecked_singles(conn, pk):
    # 旧版只有 join=none 才把版式直接放在前缀后。0° 不代表已确认正立，
    # 点名单本复查时仍须重新看图，不解析自由文本来自动接受。
    return conn.execute("""SELECT q.id,q.name,q.precheck FROM review_candidates q
        WHERE q.path_key=? AND q.confirmed_at IS NULL AND q.pair_info IS NULL
          AND q.spread_edit IS NULL AND NOT q.pair_checked
          AND q.review_token IS NULL AND q.review_sending=0 AND q.review_until=0
          AND (q.precheck='waiting' OR (q.precheck='manual' AND q.suggestion=0 AND q.priority=0
              AND (q.review_reason LIKE '检查拼接 · 整页无分镜且未确认已拼好，%'
                OR q.review_reason LIKE '检查拼接 · 约半页是一幅连续大图，%')))
          AND NOT EXISTS(SELECT 1 FROM repair_queue j WHERE j.path_key=q.path_key
                      AND q.name IN (j.name,j.partner))""", (pk,))


def needed(db, path, sha, *, explicit=False):
    from .ledger import key
    if not db.precheck_enabled or path.suffix.lower() not in PACKAGES:
        return False
    with db.guard:
        pk = key(path)
        row = db.conn.execute("SELECT version,available FROM pair_scans WHERE path_key=? AND sha256=?",
                              (pk, sha)).fetchone()
        if row and row[0] in PREVIOUS_VERSIONS:
            return explicit or _unreviewed_pairs(db.conn, pk).fetchone() is not None
        if explicit and row and row[0] == VERSION and row[1]:
            # 旧版的空序号也可能是正文重复引用，只触发补查，不据此断言没有邻页。
            missing = {r[0] for r in db.conn.execute("""SELECT u.name FROM pair_unchecked u
                LEFT JOIN page_order p USING(path_key,name)
                WHERE u.path_key=? AND (p.ordinal IS NULL OR
                    (SELECT pages FROM results WHERE sha256=?)=1)""", (pk, sha))}
            if missing and any(r["name"] in missing for r in _unchecked_singles(db.conn, pk)):
                return True
        return not row or row[0] != VERSION


def invalidate_page(conn, pk, name):
    conn.execute("DELETE FROM questions WHERE path_key=? AND (pair_anchor=? OR partner=?)", (pk, name, name))
    for table in ("pair_alternatives", "pair_rejections"):
        conn.execute(f"DELETE FROM {table} WHERE path_key=? AND (first=? OR second=?)", (pk, name, name))


def supplement(db, path, signature, result):
    """只发布补查结果。调用方持有库锁和事务，书版本变化时不能清空或替换原进度。"""
    from .ledger import key
    pk = key(path)
    current = db.current(path, signature)
    if not current or current["sha256"] != result.sha256 or db.queued(path) or db.pending(path):
        raise ValueError("补查时本书状态已变化")
    return publish(db, pk, result, preserve=True)


def publish(db, pk, result, *, preserve=False):
    """在与 files 同一个事务提交。扫描期间新的人工决定或入队页优先。"""
    conn = db.conn
    pinned = conn.execute("SELECT rtl FROM reading_preferences WHERE path_key=?", (pk,)).fetchone()
    if pinned and pinned[0] != result.rtl:
        return 0  # 检测过程中用户切换方向，下次补查。
    if not conn.execute("SELECT 1 FROM files WHERE path_key=? AND sha256=?", (pk, result.sha256)).fetchone():
        raise ValueError("拼接检测时原书版本已变化")
    if preserve and result.matches:
        # 扫描途中用户可以确认方向。已失效的试转不能覆盖新决定或标成检测完成。
        _, _, joined, _, _, fixed = _context(db, pk, result.sha256)
        for pair in result.matches:
            if any(name in joined or (name in fixed and angle)
                   for name, angle in zip(pair["names"], pair["angles"], strict=True)):
                raise ValueError("检测期间本书出现了新的方向确认或拼接操作，请稍后重新扫描")
    # 明确改选阅读方向时，左右已互换，允许重新比较该接缝。
    if pinned and conn.execute("SELECT 1 FROM pair_scans WHERE path_key=? AND rtl<>?", (pk, result.rtl)).fetchone():
        preserve = False
        conn.execute("DELETE FROM pair_rejections WHERE path_key=?", (pk,))
    isolated = set(result.isolated or ())
    if result.revisit_isolated and isolated and db.precheck_enabled and not result.unavailable:
        # 在更新 pair_checked 之前找旧兜底项。保留原理由，直到下次复核给出新结论。
        retry = [(r["id"],) for r in _unchecked_singles(conn, pk)
                 if r["precheck"] == "manual" and r["name"] in isolated]
        conn.executemany("UPDATE questions SET precheck='waiting' WHERE id=?", retry)
    if isolated:
        # pair_checked 参与令牌校验。旧图在途、或扫目录时保留的人工项，等点名单本再补。
        isolated.difference_update(r[0] for r in conn.execute("""SELECT name FROM review_candidates
            WHERE path_key=? AND NOT pair_checked AND (review_token IS NOT NULL OR precheck='manual')""", (pk,)))
    conn.execute("INSERT OR REPLACE INTO pair_scans VALUES(?,?,?,?,?,?)",
                 (pk, result.sha256, VERSION, result.rtl, result.source, not result.unavailable))
    if result.covered is not None:
        # 无邻页时无需确认拼接，但仍须复核方向，不能进入 reduce_weak。
        checked = result.covered | isolated
        unchecked = [r[0] for r in conn.execute(
            "SELECT name FROM questions WHERE path_key=? AND pair_info IS NULL", (pk,)) if r[0] not in checked]
        conn.execute("DELETE FROM pair_unchecked WHERE path_key=?", (pk,))
        conn.executemany("INSERT INTO pair_unchecked VALUES(?,?)", ((pk, n) for n in unchecked))
    if result.unavailable:
        if result.order is not None:
            inbox_order.publish(conn, pk, result.order)
        return 0
    # 只刷新本书的配对建议。过期的取图令牌不能提交给其他建议。
    if not preserve:
        conn.execute("""DELETE FROM questions WHERE path_key=? AND pair_info IS NOT NULL
            AND precheck='waiting' AND review_until<=unixepoch() AND review_sending=0""", (pk,))
    result.published = _activate(db, pk, result.matches, refresh=preserve)
    if result.order is not None:
        inbox_order.publish(conn, pk, result.order)
    # 合并计数只扣掉被配对替代的单页。双转向时，第二页仍独立显示。
    result.combined = conn.execute('''SELECT count(*) FROM page_candidates p
        JOIN questions q ON q.path_key=p.path_key AND q.name IN (p.name,p.partner)
        WHERE p.path_key=? AND p.pair_info IS NOT NULL AND p.id=p.source_id
          AND q.confirmed_at IS NULL AND (NOT p.separate_turns OR q.name=p.name)
        ''', (pk,)).fetchone()[0]
    return result.published


def _activate(db, pk, matches, *, refresh=False):
    """同一页只出现一次。保留被其他组合占用的相邻边，用户否决时可立即递补。"""
    from .ledger import now
    conn = db.conn
    conn.execute("DELETE FROM pair_alternatives WHERE path_key=?", (pk,))
    occupied = {name for row in conn.execute("SELECT name,partner FROM repair_queue WHERE path_key=?", (pk,))
                for name in row if name}
    active = set(map(tuple, conn.execute("""SELECT pair_anchor,partner FROM questions
        WHERE path_key=? AND pair_info IS NOT NULL""", (pk,))))
    occupied.update(r[0] for r in conn.execute("""SELECT name FROM questions WHERE path_key=?
        AND spread_edit>0""", (pk,)))
    occupied.update(r[0] for r in conn.execute("""SELECT name FROM edits WHERE path_key=?
        AND replaced_by IS NULL AND accepted_at IS NULL""", (pk,)))
    rejected = set(map(tuple, conn.execute("SELECT first,second FROM pair_rejections WHERE path_key=?", (pk,))))
    # 仅让这次仍命中的旧待办参与重排。若胜出则保留原 ID，换边时才转为备选。
    reconsider = {}
    if refresh:
        occupied.update(r[0] for r in conn.execute("""SELECT name FROM questions WHERE path_key=?
            AND (review_until>unixepoch() OR review_sending=1)""", (pk,)))
    if refresh and active:
        # 只剩放大复核还命中时，不算重新检出，原待办照旧占位。
        seen = {(m["first"], m["second"]) for m in matches if m["score"] > pairmodel.RECHECK_SCORE}
        reconsider = {(a, b): qid for a, b, qid, _ in _unreviewed_pairs(conn, pk)
                      if (a, b) in seen and (a, b) not in rejected and not occupied.intersection((a, b))}
    # 已列出的补漏项只要还没人动过，随时给更可靠的组合让位。让位后仍留作备选。
    listed, weak = {(m["first"], m["second"]) for m in matches}, set()
    for a, b, qid, info in _unreviewed_pairs(conn, pk, f"score<={pairmodel.RECHECK_SCORE}").fetchall():
        if occupied.intersection((a, b)):
            continue
        reconsider[a, b] = qid
        weak.add((a, b))
        if (a, b) not in listed:
            matches = [*matches, json.loads(info)]
    active.difference_update(reconsider)
    reserved = {name for pair in active for name in pair}

    def priority(m):
        # 旧版常规配对保留分差容限。补查项仅同分时优先保留已列出的组合，
        # 避免否决无关配对后，先读入的同分备选挤掉原待办。更高分仍可递补。
        pair = m["first"], m["second"]
        score = m["score"] + (.05 if pair in reconsider and pair not in weak else 0.)
        return score, pair in weak

    rows = []
    for item in sorted(matches, key=priority, reverse=True):
        a, b = item["first"], item["second"]
        if a in occupied or b in occupied or (a, b) in rejected or (a, b) in active:
            continue
        if a in reserved or b in reserved:
            if (a, b) in reconsider:
                conn.execute("DELETE FROM questions WHERE id=?", (reconsider[a, b],))
            conn.execute("INSERT OR IGNORE INTO pair_alternatives VALUES(?,?,?,?)",
                         (pk, a, b, json.dumps(item, ensure_ascii=False)))
            continue
        reserved.update((a, b))
        if (a, b) in reconsider:
            if (a, b) in weak and item["score"] > pairmodel.RECHECK_SCORE:
                conn.execute("UPDATE questions SET score=?,pair_info=? WHERE id=?",
                             (float(item["score"]), json.dumps(item, ensure_ascii=False), reconsider[a, b]))
            continue
        conn.execute("""UPDATE questions SET review_token=NULL,review_until=0,review_sending=0
            WHERE path_key=? AND name IN (?,?) AND confirmed_at IS NULL AND review_token IS NOT NULL""", (pk, a, b))
        rows.append((pk, "\0pair:" + a, float(item["score"]), VERSION, now(),
                     "waiting" if db.precheck_enabled else "manual", a, b, json.dumps(item, ensure_ascii=False)))
    conn.executemany("""INSERT INTO questions
        (path_key,name,guess,score,model,opened_at,priority,precheck,pair_anchor,partner,pair_info)
        VALUES(?,?,0,?,?,?,1,?,?,?,?)""", reversed(rows))
    return len(rows)


def dismiss(db, qid, *, ai=False, reason=""):
    """只否决这两页的组合。方向建议仍要由用户确认。调用方持锁和事务。"""
    from .ledger import now
    conn = db.conn
    row = conn.execute("""SELECT path_key,pair_anchor,partner,pair_info FROM questions
        WHERE id=? AND pair_info IS NOT NULL AND confirmed_at IS NULL""", (qid,)).fetchone()
    if not row:
        raise ValueError("配对任务已变化，请刷新")
    pk, a, b, info = row
    if conn.execute("""SELECT 1 FROM repair_queue WHERE path_key=?
            AND (name IN (?,?) OR partner IN (?,?))""", (pk, a, b, a, b)).fetchone():
        raise ValueError("所选页面已排队，请等待写回")
    if ai and any(json.loads(info)["angles"]):
        raise ValueError("配对涉及旋转，请人工判断")
    decided_at = now()
    added = conn.execute("INSERT OR IGNORE INTO pair_rejections VALUES(?,?,?)", (pk, a, b))
    if added.rowcount:
        # 只记录本次新增的否决。旧记录缺少来源和时间，原检测理由也不是人工否决理由。
        conn.execute("""INSERT INTO pair_rejection_details
            (path_key,first,second,decided_at,ai,reason,pair_info) VALUES(?,?,?,?,?,?,?)""",
            (pk, a, b, decided_at, ai, reason if ai else "", info))
    conn.execute("DELETE FROM questions WHERE id=?", (qid,))
    alternatives = [json.loads(r[0]) for r in conn.execute(
        "SELECT info FROM pair_alternatives WHERE path_key=?", (pk,))]
    if alternatives:
        _activate(db, pk, alternatives)
    if ai:
        conn.execute("""UPDATE questions SET confirmed_at=?, precheck='kept', review_token=NULL,
            review_until=0,review_sending=0,review_reason='AI 复核两页正立，无需拼接'
            WHERE path_key=? AND name IN (?,?) AND confirmed_at IS NULL AND priority=0 AND suggestion=0
              AND spread_edit IS NULL AND precheck='waiting' AND review_reason=''""", (decided_at, pk, a, b))



def _comic_direction(z):
    names = [n for n in z.namelist() if n.casefold() == "comicinfo.xml"]
    if len(names) != 1 or z.getinfo(names[0]).file_size > 1024**2:
        return None
    data = z.read(names[0])
    if b"<!DOCTYPE" in data.upper():
        return None
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return None
    fields = {el.tag.split("}")[-1].lower(): (el.text or "").strip().lower() for el in root}
    direction = fields.get("readingdirection", "").replace("-", "").replace(" ", "")
    if direction in ("rtl", "righttoleft", "ltr", "lefttoright"):
        return direction in ("rtl", "righttoleft")
    if fields.get("manga") == "yesandrighttoleft":
        return True
    return None


def _context(db, pk, sha):
    from .history import _SELECT
    with db.guard:
        conn = db.conn
        pin = conn.execute("SELECT rtl FROM reading_preferences WHERE path_key=?", (pk,)).fetchone()
        pinned = None if not pin else bool(pin[0])
        saved = conn.execute("SELECT report FROM results WHERE sha256=?", (sha,)).fetchone()
        evidence = json.loads(saved["report"])["review"] if saved else {}
        if not conn.execute("SELECT 1 FROM files WHERE path_key=? AND sha256=?", (pk, sha)).fetchone():
            return pinned, {n: advice(d)[1] for n, d in evidence.items()}, set(), [], evidence, set()
        angles = dict(conn.execute("""SELECT name,suggestion FROM questions WHERE path_key=?
                      AND pair_info IS NULL AND confirmed_at IS NULL AND suggestion<>0""", (pk,)))
        # 已保留、已接受或恢复的方向以现书为准，仍可与相邻页组成跨页。
        fixed = {r[0] for r in conn.execute("""SELECT name FROM questions WHERE path_key=?
                 AND pair_info IS NULL AND (confirmed_at IS NOT NULL OR spread_edit IS NOT NULL)""", (pk,))}
        joined, previous = set(), []
        for row in conn.execute(_SELECT + """ WHERE e.path_key=?
                AND (e.join_info IS NOT NULL OR e.replaced_by IS NULL)""", (pk,)):
            if row["other_book"]:
                continue
            if row["accepted_at"] is not None and row["replaced_by"] is None:
                fixed.add(row["name"])
            if row["join_info"]:
                joined.add(row["name"])
                detail = json.loads(row["join_info"])
                if not detail["vertical"] and row["accepted_at"]:
                    a, b = detail["positions"]
                    previous.append(a > b)
        for name in fixed:
            angles.pop(name, None)
            evidence.pop(name, None)
        return pinned, angles, joined, previous, evidence, fixed


def _direction(pinned, declared, previous, edges, compare):
    """只在没有声明也没有本书拼接先例时抽样一次。竖拼不投票。"""
    if pinned is not None:
        return pinned, "手动指定"
    if declared is not None:
        return declared, "书内标记"
    if previous and len(set(previous)) == 1:
        return previous[0], "本书拼接记录"
    votes = Counter()
    samples = min(32, len(edges))
    for i in range(samples):
        edge = edges[(2*i+1) * len(edges) // (2*samples)]
        match = compare(edge, None)
        if match and not match["vertical"] and match["score"] >= .85:
            votes[bool(match["reverse"])] += 1
    if votes:
        winner, count = votes.most_common(1)[0]
        if count >= 2 and count >= 3 * votes[not winner]:
            return winner, "整书抽样"
    return True, "默认"


def capture(cache, name, image):
    # 上限约 140 MiB。超长合订本未缓存部分直接从本地临时副本逐页读。
    if cache is not None and len(cache) < 1536:
        cache[name] = None if image is None else pairmodel.features(image)


def _upright(z, a, b, match, evidence, detect):
    """接缝不能区分原向横拼和整体转正后的竖拼。用合成后的完整画面再核对侧画。"""
    from contextlib import ExitStack
    from .neighbors import spread_preview
    from .viewer import _package_image

    if match["vertical"] or not detect:
        return match
    angles = match["angles"]
    hints = [evidence.get(n, {}) for n in (a, b)]
    # 一侧有明确侧向证据，或两侧都像横放，才值得多跑一次整图推理。
    votes = [(int(d.get("guess", 0)) - angle) % 360 for d, angle in zip(hints, angles)]
    sideways = [v for v in votes if v in (90, 270)]
    if not sideways or (len(sideways) < 2 and not any(angles)
                        and not any(advice(d)[1] in (90, 270) for d in hints)):
        return match
    with ExitStack() as stack:
        images = []
        for name, angle in zip((a, b), angles):
            with _package_image(z, name) as page:
                page.thumbnail((1550, 1550))
                images.append(stack.enter_context(page.rotate(-angle, expand=True)))
        # 仅一页有侧转建议时，整图得分可能被这一页主导。对另一页单独核对，
        # 避免把正立的邻页一起转倒。单页方向记录仍由正常的复核路径处理。
        if (not any(angles) and len(sideways) == 1
                and any(advice(d)[1] == sideways[0] for d in hints)):
            other = 1 - votes.index(sideways[0])
            alone = detect(images[other])
            upright_text = (alone.lettering or {}).get("angle") == 0
            if (not alone.angle and not alone.guess and
                    (upright_text or (not alone.review and alone.score >= .90))):
                return None
        if match["reverse"]:
            images.reverse()
        trial, _ = spread_preview(images, [im.size for im in images], False, max_side=1550)
        with trial:
            result = detect(trial)
    turn = result.angle or result.guess
    if turn not in (90, 270):
        return match
    text = result.lettering or {}
    if text and text.get("angle") == 0:
        return match
    doc = result.document or (0, 0, 0, 0)
    consensus = (votes == [turn, turn] and min(d.get("score", 0) for d in hints) >= .70
                 and result.score >= .50 and doc[0] < .30)
    supported = (result.angle or consensus or (text.get("angle") == turn and doc[(-turn // 90) % 4] >= .40)
                 or (result.score >= .78 and turn in sideways and doc[0] < .38))
    if not supported:
        return match
    return dict(match, angles=[(angle + turn) % 360 for angle in angles], vertical=True,
                reverse=bool(match["reverse"]) ^ (turn == 270),
                reason="邻页拼合后画面横放，建议整体转正并纵向拼接")


def _unsupported_shared_turn(a, b, match, angles, evidence):
    """弱接缝不能靠一张横放的单页，把另一张也带着转。按正文顺序核对，先于左右交换。"""
    first, second = match["angles"]
    if match["score"] >= STRONG_SEAM or first != second or first not in (90, 270):
        return False
    singles = (angles.get(a, 0), angles.get(b, 0))
    if singles.count(0) != 1 or not any(t in (90, 270) for t in singles):
        return False
    # 另一半即使未达到单页建议门槛，也可能有与合图一致的独立方向证据。
    other = evidence.get((a, b)[singles.index(0)], {})
    return not (first in singles and other.get("guess") == first and other.get("score", 0) >= .70)


def _spread_size(size, angle, reference):
    """有些书把完整双页缩小后侧放。按转正后的比例判断，排除只有半页高的横条。"""
    if not reference:
        return False
    w, h = size[::-1] if angle % 180 else size
    single_w, single_h = reference
    return w > h >= .70 * single_h and abs((w / h) / (2 * single_w / single_h) - 1) < .10


def scan(db, path, source, sha, report, cache, stage, checkpoint, *, detect=None):
    """扫描所有有效相邻边，不要求任一页先被方向检测器选中。"""
    from .ledger import key
    from .rotation import prepare_image
    from .spread import _order

    pinned, angles, joined, previous, evidence, fixed = _context(db, key(path), sha)
    if report:
        for name in report.rechecked or ():
            evidence.pop(name, None)
            angles.pop(name, None)
        evidence.update(report.review)
        angles.update({n: advice(d)[1] for n, d in report.review.items()})
    with ZipFile(source) as z:
        epub = path.suffix.lower() == ".epub"
        metadata = {}
        stage("正在确定整本书的阅读顺序和方向")
        checkpoint()
        try:
            order = _order(z, epub, metadata=metadata)
        except (ET.ParseError, UnicodeError, ValueError) as exc:
            stage(f"无法核实正文页序，跳过拼接检测，保留方向候选。{exc}")
            return Result(sha, True if pinned is None else pinned, "页序不可用", [], unavailable=True, order=[])
        declared = ({"rtl": True, "ltr": False}.get(metadata.get("direction")) if epub
                    else _comic_direction(z))
        counts = Counter(order)
        valid = {n for n, count in counts.items() if count == 1 and n not in joined}
        edges = [(a, b) for a, b in zip(order, order[1:]) if a in valid and b in valid]
        # 定向抽样和遍历共享小图。超长书使用额外的小型滑动窗口，不在文件系统落图。
        from functools import lru_cache

        @lru_cache(maxsize=1)
        def reference_size():
            # 初扫缓存已有尺寸标记。只补查拼接或恢复中断的书时按需抽样一次图片头。
            return typical_size(z, z.infolist())

        @lru_cache(maxsize=72)
        def feature(name):
            if name in cache:
                return cache[name]
            with prepare_image(z.read(name)) as page:
                if is_blank_page(page):
                    return None
                if page.width > page.height:
                    page.info["_comic_regular"] = regular_size(page.size, reference_size())
                return pairmodel.features(page)

        unscored = set()

        def compare(edge, rtl):
            checkpoint()
            a, b = edge
            x, y = feature(a), feature(b)
            if x is None or y is None:
                unscored.add(edge)
                return None
            turns = angles.get(a, 0), angles.get(b, 0)
            # 两页均有侧画线索，且已有可靠角度时，另一个半页也按该方向试拼。
            # 一横一竖的拼接仍由模型独立尝试只转其中一页。
            if ((x.shape[0] > x.shape[1]) == (y.shape[0] > y.shape[1])
                    and all(evidence.get(n, {}).get("guess") == sum(turns) for n in edge)
                    and 0 in turns and sum(turns) in (90, 270)):
                turns = (sum(turns),) * 2
            if a in fixed or b in fixed:
                return pairmodel.match(x, y, turns, rtl=rtl, fixed=(a in fixed, b in fixed))
            return pairmodel.match(x, y, turns, rtl=rtl)

        def recheck(i, rtl):
            """补查一组漏掉的邻页。装订线孔、统一页框在全书各页都接得上，用隔开的页对照后排除。"""
            a, b = order[i:i+2]
            match = pairmodel.recheck(feature(a), feature(b), rtl)
            if not match:
                return None
            for step in (2, 4):
                for j, k in ((i-step, i+1), (i, i+1+step)):
                    if 0 <= j and k < len(order) and order[j] in valid and order[k] in valid:
                        checkpoint()
                        x, y = feature(order[j]), feature(order[k])
                        if x is not None and y is not None and pairmodel.recheck(x, y, rtl):
                            return None
            return match

        rtl, why = _direction(pinned, declared, previous, edges, compare)
        label = "从右往左" if rtl else "从左往右"
        result = Result(sha, rtl, why, [], unavailable=not order, order=order)
        if order:
            # 严格书脊之外的图片、单页书没有可拼对象。重复引用、已合页、
            # 预览特征不可用等造成的缺边均不能视为没有邻页。
            result.isolated = {n for n in evidence if n in z.NameToInfo and
                               ((epub and n not in counts) or (len(order) == 1 and n == order[0]))}
        result.covered = {n for i, n in enumerate(order) if n in valid and len(order) >= 2
                          and (i == 0 or order[i-1] in valid)
                          and (i+1 == len(order) or order[i+1] in valid)}
        stage(f"整本{label}（{why}），正在检查 {len(edges)} 组邻页")
        try:
            for index, (a, b) in enumerate(edges, 1):
                match = compare((a, b), rtl)
                if index % 100 == 0:
                    stage(f"整本{label}，已检查相邻页 {index}/{len(edges)}")
                if (a, b) in unscored:
                    continue
                result.checked += 1
                # 方向完全明确的两页也检查。没有任何单页疑点时，要求更强的连续证据。
                if match and a not in evidence and b not in evidence and match["score"] < STRONG_SEAM:
                    match = None
                # 只补漏。已有结果的、有转向建议的组合都按原来的判断走。
                if not match and not (angles.get(a) or angles.get(b)):
                    match = recheck(order.index(a), rtl)
                if match:
                    if a not in fixed and b not in fixed:
                        match = _upright(z, a, b, match, evidence, detect)
                        if not match or _unsupported_shared_turn(a, b, match, angles, evidence):
                            continue
                    # 两张完整横图叠起来仍像一张竖页。单页方向一致不能作为纵拼依据。
                    if (match["vertical"] and match["score"] < STRONG_SEAM
                            and all(_spread_size(feature(n).shape, angle, reference_size())
                                    for n, angle in zip((a, b), match["angles"], strict=True))):
                        continue
                    names, turns = [a, b], list(match["angles"])
                    if match["reverse"]:
                        names.reverse()
                        turns.reverse()
                    result.matches.append(dict(first=a, second=b, names=names, angles=turns,
                                               vertical=bool(match["vertical"]), score=float(match["score"]),
                                               reason=match["reason"]))
            for edge in unscored:
                result.covered.difference_update(edge)
            checkpoint()
        finally:
            feature.cache_clear()
            cache.clear()
        return result


def reduce_weak(report, result, fresh=None):
    """邻页检查后过滤新生成的弱提示。已有待办和有转向依据的单页保留。"""
    if result.unavailable or not result.covered:
        return
    for name, d in list(report.review.items()):
        if fresh is not None and name not in fresh:
            continue
        if (name not in result.covered or not d.get("regular")
                or d.get("swapped") or d.get("lettering") or "hint" in d or advice(d)[0]):
            continue
        doc = d.get("document")
        if not doc or max(doc[1:]) >= .48:
            continue
        if d["guess"] == 0 or d["score"] < .68 or doc[0] > .50:
            del report.review[name]
            result.quiet += 1
