CREATE TABLE IF NOT EXISTS events
(
    id           INTEGER PRIMARY KEY,
    event_key    BLOB    NOT NULL UNIQUE,
    at_utc_ticks INTEGER NOT NULL,
    action       TEXT    NOT NULL,
    session      TEXT,
    provider     TEXT,
    turn         TEXT
);
CREATE TABLE IF NOT EXISTS sources
(
    id     INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    file   TEXT NOT NULL,
    UNIQUE (source, file)
);
CREATE TABLE IF NOT EXISTS hits
(
    event_id      INTEGER NOT NULL REFERENCES events (id),
    position      INTEGER NOT NULL,
    source_id     INTEGER NOT NULL REFERENCES sources (id),
    line          INTEGER NOT NULL,
    chunk         INTEGER,
    note_type     TEXT,
    display_score REAL,
    PRIMARY KEY (event_id, position)
) WITHOUT ROWID;
PRAGMA user_version = 1;
