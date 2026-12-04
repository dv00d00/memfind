CREATE TABLE IF NOT EXISTS chat_vector_models
(
    model          TEXT    PRIMARY KEY,
    dim            INTEGER NOT NULL CHECK (dim > 0),
    include_agents INTEGER NOT NULL,
    sources        INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_vector_files
(
    id          INTEGER PRIMARY KEY,
    model       TEXT    NOT NULL REFERENCES chat_vector_models(model),
    path        TEXT    NOT NULL,
    file_size   INTEGER NOT NULL,
    length      INTEGER NOT NULL,
    lines       INTEGER NOT NULL,
    last_write  TEXT    NOT NULL,
    prefix_hash BLOB    NOT NULL,
    items_count INTEGER NOT NULL,
    UNIQUE (model, path)
);

CREATE TABLE IF NOT EXISTS chat_vectors
(
    id      INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES chat_vector_files(id),
    line    INTEGER NOT NULL,
    chunk   INTEGER NOT NULL,
    source  TEXT    NOT NULL DEFAULT '',
    session TEXT    NOT NULL DEFAULT '',
    cwd     TEXT    NOT NULL DEFAULT '',
    role    TEXT    NOT NULL DEFAULT '',
    ts      TEXT    NOT NULL DEFAULT '',
    uuid    TEXT    NOT NULL DEFAULT '',
    preview TEXT    NOT NULL DEFAULT '',
    vec     BLOB    NOT NULL,
    UNIQUE (file_id, line, chunk)
);
