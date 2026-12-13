"""私聊索引和消息投影。Harness transcript 是执行账本，绝不将 Web 历史反灌给模型。"""

import json
import sqlite3
import time
from uuid import uuid4

from .models import BOT, Message


def now() -> int:
    return time.time_ns() // 1_000_000


def initialize(db: sqlite3.Connection, key: str) -> sqlite3.Row:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:
        db.executescript("""
            BEGIN;
            CREATE TABLE threads (
                id TEXT PRIMARY KEY, bot_id TEXT UNIQUE NOT NULL, workspace_key TEXT NOT NULL,
                session_id TEXT, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
            );
            CREATE TABLE turns (
                id TEXT PRIMARY KEY, thread_id TEXT NOT NULL REFERENCES threads(id),
                user_message_id TEXT UNIQUE NOT NULL, session_id TEXT NOT NULL, status TEXT NOT NULL,
                stop_reason TEXT, final_message_id TEXT UNIQUE, usage_json TEXT,
                created_at INTEGER NOT NULL, finished_at INTEGER
            );
            CREATE UNIQUE INDEX one_active ON turns(thread_id) WHERE finished_at IS NULL;
            CREATE TABLE messages (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL,
                thread_id TEXT NOT NULL REFERENCES threads(id), turn_id TEXT NOT NULL REFERENCES turns(id),
                role TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL, at INTEGER NOT NULL,
                send_id TEXT, fingerprint TEXT, reply_to_id TEXT REFERENCES messages(id), reply_excerpt TEXT,
                item_id TEXT, request_id TEXT, status TEXT,
                UNIQUE(thread_id,send_id), UNIQUE(turn_id,item_id)
            );
            CREATE INDEX history ON messages(thread_id,seq);
            CREATE INDEX turn_messages ON messages(turn_id);
            PRAGMA user_version=1;
        """)
        version = 1
    if version == 1:
        # v1 把唯一性放在 bot_id 上。保留所有主键与外键，只让当前私聊唯一。
        db.executescript("""
            PRAGMA foreign_keys=OFF;
            BEGIN;
            CREATE TABLE conversations (
                id TEXT PRIMARY KEY, bot_id TEXT NOT NULL, workspace_key TEXT NOT NULL,
                session_id TEXT, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
                title TEXT NOT NULL DEFAULT '', selected INTEGER NOT NULL DEFAULT 1, goal_message_id TEXT
            );
            INSERT INTO conversations SELECT *, '', 1, NULL FROM threads;
            DROP TABLE threads;
            ALTER TABLE conversations RENAME TO threads;
            CREATE UNIQUE INDEX selected_thread ON threads(bot_id) WHERE selected=1;
            PRAGMA user_version=2;
            COMMIT;
            PRAGMA foreign_keys=ON;
        """)
    elif version != 2:
        raise RuntimeError("聊天数据库版本不受支持")
    db.execute("INSERT OR IGNORE INTO threads(id,bot_id,workspace_key,created_at,updated_at) VALUES(?,?,?,?,?)",
               (uuid4().hex, BOT["id"], key, now(), now()))
    thread = db.execute("SELECT * FROM threads WHERE bot_id=? AND selected=1", (BOT["id"],)).fetchone()
    if thread["workspace_key"] != key:
        raise RuntimeError("聊天数据库所属工作区不匹配")
    return thread


def bind(db, thread_id, sid):
    db.execute("UPDATE threads SET session_id=? WHERE id=?", (sid, thread_id))


def rename(db, thread_id, title):
    db.execute("UPDATE threads SET title=?, updated_at=? WHERE id=?", (title, now(), thread_id))


def recent(db, key):
    return db.execute("""SELECT id, updated_at, COALESCE(NULLIF(title,''), (
        SELECT substr(text,1,48) FROM messages WHERE thread_id=threads.id AND role='user'
        ORDER BY seq LIMIT 1), '空白对话') AS label FROM threads
        WHERE workspace_key=? AND bot_id=? AND selected=0 ORDER BY updated_at DESC""", (key, BOT["id"])).fetchall()


def select_thread(db, key, target):
    params = (BOT["id"], key)
    db.execute("UPDATE threads SET selected=0 WHERE bot_id=? AND workspace_key=? AND selected=1", params)
    if target:
        changed = db.execute("UPDATE threads SET selected=1,updated_at=? WHERE id=? AND bot_id=? AND workspace_key=?",
                             (now(), target, *params))
        if not changed.rowcount:
            raise LookupError()
    else:
        target = uuid4().hex
        db.execute("INSERT INTO threads(id,bot_id,workspace_key,created_at,updated_at) VALUES(?,?,?,?,?)",
                   (target, *params, now(), now()))
    return db.execute("SELECT * FROM threads WHERE id=?", (target,)).fetchone()


def usage(db, thread_id):
    totals = dict(input_tokens=0, output_tokens=0, model_calls=0, tool_steps=0)
    unknown = 0
    for row in db.execute("SELECT usage_json FROM turns WHERE thread_id=? AND finished_at IS NOT NULL", (thread_id,)):
        data = json.loads(row[0] or "{}")
        unknown += not data.get("usage_known")
        for key in totals:
            totals[key] += data.get(key, 0)
    return totals, unknown


def active(db, thread_id):
    return db.execute("SELECT * FROM turns WHERE thread_id=? AND finished_at IS NULL", (thread_id,)).fetchone()


def message(row) -> Message:
    return Message(**{key: row[key] for key in Message.model_fields})


def receipt(db, thread_id, send_id):
    row = db.execute("SELECT * FROM messages WHERE thread_id=? AND send_id=?", (thread_id, send_id)).fetchone()
    return (message(row), row["fingerprint"]) if row else None


def quote(db, thread_id, message_id):
    row = db.execute("SELECT text FROM messages WHERE thread_id=? AND id=? AND kind='text'",
                     (thread_id, message_id)).fetchone()
    return row["text"][:512] if row else None


def page(db, thread_id, before, limit) -> dict:
    rows = db.execute("""SELECT * FROM messages WHERE thread_id=? AND seq<?
                         ORDER BY seq DESC LIMIT ?""", (thread_id, before or 2**63 - 1, limit + 1)).fetchall()
    more = len(rows) > limit
    messages = [message(row).wire() for row in reversed(rows[:limit])]
    return {"messages": messages, "hasMore": more, "nextBefore": messages[0]["seq"] if more else None}


def insert(db, thread_id, msg, fingerprint=None) -> Message:
    cursor = db.execute("""INSERT INTO messages
        (id, thread_id, turn_id, role, kind, text, at, send_id, fingerprint, reply_to_id,
         reply_excerpt, item_id, request_id, status)
        VALUES (:id,:thread,:turn_id,:role,:kind,:text,:at,:send_id,:fingerprint,:reply_to_id,
                :reply_excerpt,:item_id,:request_id,:status)""",
        dict(msg.model_dump(), thread=thread_id, fingerprint=fingerprint))
    return msg.model_copy(update={"seq": cursor.lastrowid})


def goal(db, thread_id):
    row = db.execute("""SELECT m.text FROM threads t JOIN messages m ON m.id=t.goal_message_id
                        WHERE t.id=? AND m.thread_id=t.id""", (thread_id,)).fetchone()
    return row["text"].split(maxsplit=1)[1] if row else None


def clear_goal(db, thread_id):
    db.execute("UPDATE threads SET goal_message_id=NULL WHERE id=?", (thread_id,))


def accept(db, thread_id, session_id, msg, fingerprint, set_goal=False) -> Message:
    db.execute("UPDATE threads SET session_id=?, updated_at=? WHERE id=?", (session_id, now(), thread_id))
    db.execute("""INSERT INTO turns(id,thread_id,user_message_id,session_id,status,created_at)
                  VALUES(?,?,?,?,'starting',?)""", (msg.turn_id, thread_id, msg.id, session_id, msg.at))
    saved = insert(db, thread_id, msg, fingerprint)
    if set_goal:
        db.execute("UPDATE threads SET goal_message_id=? WHERE id=?", (msg.id, thread_id))
    return saved


def state(db, turn_id, status):
    db.execute("UPDATE turns SET status=? WHERE id=? AND finished_at IS NULL", (status, turn_id))


def card(db, thread_id, msg, status):
    state(db, msg.turn_id, status)
    row = db.execute("SELECT * FROM messages WHERE turn_id=? AND item_id=?", (msg.turn_id, msg.item_id)).fetchone()
    if not row:
        return "message", insert(db, thread_id, msg)
    db.execute("UPDATE messages SET status=? WHERE id=?", (msg.status, row["id"]))
    return "message.patch", message(row).model_copy(update={"status": msg.status})


def finish(db, thread_id, msg, status, reason, usage):
    cursor = db.execute("""UPDATE turns SET status=?, stop_reason=?, final_message_id=?, usage_json=?, finished_at=?
                           WHERE thread_id=? AND id=? AND finished_at IS NULL""",
                        (status, reason, msg.id, json.dumps(usage), now(), thread_id, msg.turn_id))
    if not cursor.rowcount:
        raise RuntimeError("轮次已经结束")
    db.execute("UPDATE threads SET updated_at=? WHERE id=?", (now(), thread_id))
    patches = []
    for row in db.execute("""SELECT * FROM messages WHERE turn_id=? AND kind IN ('approval','activity')
                             AND status IN ('pending','requested','running')""", (msg.turn_id,)).fetchall():
        closed = "expired" if row["kind"] == "approval" else "interrupted"
        db.execute("UPDATE messages SET status=? WHERE id=?", (closed, row["id"]))
        patches.append(message(row).model_copy(update={"status": closed}))
    return patches, insert(db, thread_id, msg)
