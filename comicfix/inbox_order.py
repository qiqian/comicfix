"""待办用的稳定书序和正文位置。页序只记录候选相关的名称，不缓存图片。"""

from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from .pages import PACKAGES


def install(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS book_order(
            path_key TEXT PRIMARY KEY, first_scan INTEGER NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS page_order(
            path_key TEXT NOT NULL, name TEXT NOT NULL, ordinal INTEGER,
            PRIMARY KEY(path_key,name)
        ) WITHOUT ROWID;
    """)
    # 只有旧库需要从历史还原。未保留历史的老书按登记时间固定在有流水的书之前。
    missing = " FROM files f WHERE NOT EXISTS (SELECT 1 FROM book_order b WHERE b.path_key=f.path_key)"
    if not conn.execute("SELECT 1" + missing + " LIMIT 1").fetchone():
        return
    with conn:
        conn.execute("""INSERT INTO book_order(path_key,first_scan)
            SELECT f.path_key, COALESCE(
                (SELECT h.id FROM history h WHERE h.path=f.path COLLATE NOCASE
                 AND h.action<>'error' ORDER BY h.id LIMIT 1),
                -row_number() OVER (ORDER BY f.updated_at DESC,f.path_key DESC))
            """ + missing)


def publish(conn, pk, order):
    """与扫描提交在同一事务。保留被配对遮住的单页和可能递补的配对。"""
    names = {r[0]: None for r in conn.execute("""
        SELECT coalesce(pair_anchor,name) FROM questions WHERE path_key=:pk
        UNION ALL SELECT partner FROM questions WHERE path_key=:pk AND partner IS NOT NULL
        UNION ALL SELECT name FROM edits WHERE path_key=:pk AND replaced_by IS NULL
        UNION ALL SELECT first FROM pair_alternatives WHERE path_key=:pk
        UNION ALL SELECT second FROM pair_alternatives WHERE path_key=:pk""", {"pk": pk})}
    # 同一张图被多个正文位置重复使用时不能唯一定位。NULL 表示已查过但无可靠位置。
    seen = set()
    for i, name in enumerate(order, 1):
        if name in names:
            names[name] = None if name in seen else i
            seen.add(name)
    conn.execute("DELETE FROM page_order WHERE path_key=?", (pk,))
    conn.executemany("INSERT INTO page_order VALUES(?,?,?)",
                     ((pk, name, i) for name, i in names.items()))


_MISSING = """
    SELECT DISTINCT f.path_key, f.path, f.stamp, f.sha256, b.first_scan
    FROM (
        SELECT path_key, coalesce(pair_anchor,name) AS name FROM questions WHERE confirmed_at IS NULL
        UNION ALL SELECT path_key,name FROM edits WHERE accepted_at IS NULL AND replaced_by IS NULL
    ) q JOIN files f USING(path_key) JOIN book_order b USING(path_key)
    LEFT JOIN page_order p ON p.path_key=q.path_key AND p.name=q.name
    WHERE p.name IS NULL AND
        (lower(substr(f.path,-4)) IN ('.cbz','.zip') OR lower(substr(f.path,-5))='.epub')
"""


def needed(db):
    with db.guard:
        return db.conn.execute(_MISSING + " LIMIT 1").fetchone() is not None


def _fill(db, book, stopped, book_lock):
    from .engine import _link
    from .ledger import key, stamp
    from .spread import _order

    pk, filename, version, sha, _ = book
    path = Path(filename)
    suffix = path.suffix.lower()
    if suffix not in PACKAGES or key(path) != pk:
        return False
    lock = book_lock(path) if book_lock else None
    if lock and not lock.acquire(blocking=False):
        return False
    try:
        try:
            if _link(path) or stamp(path) != version:
                return False
            with ZipFile(path) as archive:
                try:
                    order = _order(archive, suffix == ".epub")
                except (ET.ParseError, UnicodeError, ValueError, LookupError):
                    order = []  # EPUB 正文不明确时绝不猜测文件名顺序。
            if stopped() or stamp(path) != version:
                return False
        except (OSError, BadZipFile, RuntimeError, EOFError):
            return False
        with db.guard:
            current = db.current(path, version)
            if not current or current["sha256"] != sha or db.pending(path):
                return False
            with db.conn:
                publish(db.conn, pk, order)
        return True
    finally:
        if lock:
            lock.release()


def backfill(db, *, stopped=lambda: False, on_book=None, book_lock=None, on_skip=None):
    """旧库仅补有待办的卷，库锁外解析包目录和正文文档，不运行检测或改变复核进度。"""
    with db.guard:
        books = db.conn.execute(_MISSING + " ORDER BY b.first_scan,f.path_key").fetchall()
    updated = 0
    for book in books:
        if stopped():
            break
        if _fill(db, book, stopped, book_lock):
            updated += 1
            if on_book:
                on_book()
        elif on_skip:
            on_skip(book["path_key"])
    return updated
