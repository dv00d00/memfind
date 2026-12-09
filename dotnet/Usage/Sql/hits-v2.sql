CREATE TABLE IF NOT EXISTS transcripts
(
    path      TEXT PRIMARY KEY,
    length    INTEGER NOT NULL,
    lines     INTEGER NOT NULL,
    file_size INTEGER NOT NULL,
    tail_hash BLOB    NOT NULL
);
PRAGMA user_version = 2;
