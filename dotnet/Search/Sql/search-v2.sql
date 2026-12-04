-- unicode61 keeps identifiers whole and matches case-insensitively.
CREATE TABLE IF NOT EXISTS memory_rows
(
    id   INTEGER PRIMARY KEY,
    file TEXT    NOT NULL,
    line INTEGER NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5
(
    title,
    body,
    content='',
    contentless_delete=1,
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS chat_files
(
    path       TEXT PRIMARY KEY,
    length     INTEGER NOT NULL,
    lines      INTEGER NOT NULL,
    last_write TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_rows
(
    id      INTEGER PRIMARY KEY,
    file    TEXT    NOT NULL,
    line    INTEGER NOT NULL,
    chunk   INTEGER NOT NULL,
    source  TEXT    NOT NULL,
    session TEXT    NOT NULL,
    cwd     TEXT    NOT NULL,
    role    TEXT    NOT NULL,
    ts      TEXT    NOT NULL,
    uuid    TEXT    NOT NULL,
    preview TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_rows_file ON chat_rows (file);
CREATE VIRTUAL TABLE IF NOT EXISTS chat_fts USING fts5
(
    text,
    content='',
    contentless_delete=1,
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS collections
(
    name  TEXT PRIMARY KEY,
    root  TEXT NOT NULL,
    added TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS doc_files
(
    id           INTEGER PRIMARY KEY,
    collection   TEXT    NOT NULL,
    path         TEXT    NOT NULL,
    length       INTEGER NOT NULL,
    last_write   TEXT    NOT NULL,
    sha256       TEXT    NOT NULL,
    title        TEXT    NOT NULL,
    publisher    TEXT    NOT NULL,
    source_url   TEXT    NOT NULL,
    captured     TEXT    NOT NULL,
    last_updated TEXT    NOT NULL,
    source_page  TEXT    NOT NULL,
    source_file  TEXT    NOT NULL,
    topic        TEXT    NOT NULL,
    UNIQUE (collection, path)
);
CREATE TABLE IF NOT EXISTS doc_passages
(
    id         INTEGER PRIMARY KEY,
    file_id    INTEGER NOT NULL,
    collection TEXT    NOT NULL,
    line_from  INTEGER NOT NULL,
    line_to    INTEGER NOT NULL,
    heading    TEXT    NOT NULL,
    text       TEXT    NOT NULL,
    hash       TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS doc_passages_file ON doc_passages (file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS doc_fts USING fts5
(
    heading,
    text,
    content='doc_passages',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
-- A rowid table keeps a 3 KB vector on its leaf page; as the key of a WITHOUT ROWID table it spilled
-- into overflow pages and the file grew 2.7 times its data.
CREATE TABLE IF NOT EXISTS doc_vec
(
    id         INTEGER PRIMARY KEY,
    model      TEXT    NOT NULL,
    passage_id INTEGER NOT NULL,
    v          BLOB    NOT NULL,
    UNIQUE (model, passage_id)
);
CREATE INDEX IF NOT EXISTS doc_vec_passage ON doc_vec (passage_id);

CREATE TABLE IF NOT EXISTS settings
(
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

PRAGMA user_version = 2;
