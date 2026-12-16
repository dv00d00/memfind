using MemFind;
using MemFind.Search;
using MemFind.Usage;
using Microsoft.Data.Sqlite;

namespace HookContracts;

internal static class SchemaContracts
{
    public static void Run(string root)
    {
        var path = Path.Combine(root, "schema-contract.db");
        using var db = new SqliteConnection(new SqliteConnectionStringBuilder { DataSource = path, Pooling = false }.ToString());
        db.Open();
        Db.Exec(
            db,
            """
            CREATE TABLE events(id INTEGER PRIMARY KEY, event_key BLOB NOT NULL UNIQUE,
                                at_utc_ticks INTEGER NOT NULL, action TEXT NOT NULL, session TEXT);
            INSERT INTO events VALUES(1, X'01', 17, 'opened', 'session');
            """
        );
        HitLog.PrepareSchema(db);
        HitLog.PrepareSchema(db);
        if (
            Db.Scalar(db, "SELECT action FROM events WHERE provider IS NULL AND turn IS NULL AND at_utc_ticks = 17") as string != "opened"
            || Db.Scalar(db, "PRAGMA user_version") is not 2L
        )
        {
            throw new InvalidDataException("Upgrading the unversioned hit log lost the observation or version.");
        }

        using (var v1 = new SqliteConnection("Data Source=:memory:"))
        {
            v1.Open();
            SqliteSchema.Apply(v1, "hits-v1");
            Db.Exec(v1, "INSERT INTO events(event_key, at_utc_ticks, action) VALUES(X'02', 18, 'shown')");
            HitLog.PrepareSchema(v1);
            if (
                Db.Scalar(v1, "SELECT action FROM events WHERE at_utc_ticks = 18") as string != "shown"
                || Db.Scalar(v1, "PRAGMA user_version") is not 2L
                || Db.Scalar(v1, "SELECT count(*) FROM transcripts") is not 0L
            )
            {
                throw new InvalidDataException("Upgrading hit log v1 lost the observation or missed the resume table.");
            }
        }

        using (var search = new SqliteConnection("Data Source=:memory:"))
        {
            search.Open();
            SearchDatabase.PrepareSchema(search);
            Db.Exec(search, "INSERT INTO collections VALUES('guides', '/manuals', '2026-01-01'); PRAGMA user_version = 1");
            SearchDatabase.PrepareSchema(search);
            if (Db.Scalar(search, "SELECT root FROM collections WHERE name = 'guides'") as string != "/manuals")
            {
                throw new InvalidDataException("Rebuilding derived tables must preserve registered collection roots.");
            }
        }

        using (var search = new SqliteConnection("Data Source=:memory:"))
        {
            search.Open();
            Db.Exec(
                search,
                """
                CREATE TABLE collections(name TEXT PRIMARY KEY, root TEXT NOT NULL, added TEXT NOT NULL);
                CREATE TABLE doc_vec(id INTEGER PRIMARY KEY, model TEXT NOT NULL, passage_id INTEGER NOT NULL, v BLOB NOT NULL);
                INSERT INTO collections VALUES('existing','/old-root','2026-01-01');
                INSERT INTO doc_vec(model,passage_id,v) VALUES('legacy-model',5,X'0000803F000080BE');
                PRAGMA user_version = 2;
                """
            );
            SearchDatabase.PrepareSchema(search);
            if (
                !SearchDatabase.Ready(search)
                || Db.Scalar(search, "SELECT count(*) FROM doc_vec") is not 0L
                || Db.Scalar(search, "SELECT root FROM collections WHERE name='existing'") as string != "/old-root"
                || Db.Scalar(search, "SELECT sqlite_version()") as string != "3.55.0"
                || Db.Scalar(search, "SELECT vector_version()") as string != "1.2.0"
            )
            {
                throw new InvalidDataException("v2 upgrade must rebuild derived tables, retain registrations and load the pinned vector runtime.");
            }
        }

        foreach (var version in new[] { 3, 4 })
        {
            using var search = new SqliteConnection("Data Source=:memory:");
            search.Open();
            // Schemas 3 and 4 differ in vector encoding. Both fixtures include another model
            // and a transcript (b.jsonl) whose full text and vectors disagree.
            var vector = new byte[ModelSpec.Gemma.Dim];
            vector[0] = 127;
            vector[^1] = 129; // -127 as int8
            Db.Exec(
                search,
                """
                CREATE TABLE memory_rows(id INTEGER PRIMARY KEY, file TEXT NOT NULL, line INTEGER NOT NULL);
                CREATE VIRTUAL TABLE memory_fts USING fts5(title, body, content='', contentless_delete=1, tokenize='unicode61 remove_diacritics 2');
                CREATE TABLE chat_files(path TEXT PRIMARY KEY, length INTEGER NOT NULL, lines INTEGER NOT NULL, last_write TEXT NOT NULL);
                CREATE TABLE chat_rows(id INTEGER PRIMARY KEY, file TEXT NOT NULL, line INTEGER NOT NULL, chunk INTEGER NOT NULL,
                    source TEXT NOT NULL, session TEXT NOT NULL, cwd TEXT NOT NULL, role TEXT NOT NULL, ts TEXT NOT NULL,
                    uuid TEXT NOT NULL, preview TEXT NOT NULL);
                CREATE INDEX chat_rows_file ON chat_rows(file);
                CREATE VIRTUAL TABLE chat_fts USING fts5(text, content='', contentless_delete=1, tokenize='unicode61 remove_diacritics 2');
                CREATE TABLE collections(name TEXT PRIMARY KEY, root TEXT NOT NULL, added TEXT NOT NULL);
                CREATE TABLE doc_files(id INTEGER PRIMARY KEY, collection TEXT NOT NULL, path TEXT NOT NULL, length INTEGER NOT NULL,
                    last_write TEXT NOT NULL, sha256 TEXT NOT NULL, title TEXT NOT NULL, publisher TEXT NOT NULL,
                    source_url TEXT NOT NULL, captured TEXT NOT NULL, last_updated TEXT NOT NULL, source_page TEXT NOT NULL,
                    source_file TEXT NOT NULL, topic TEXT NOT NULL, UNIQUE (collection, path));
                CREATE TABLE doc_passages(id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, collection TEXT NOT NULL,
                    line_from INTEGER NOT NULL, line_to INTEGER NOT NULL, heading TEXT NOT NULL, text TEXT NOT NULL, hash TEXT NOT NULL);
                CREATE INDEX doc_passages_file ON doc_passages(file_id);
                CREATE VIRTUAL TABLE doc_fts USING fts5(heading, text, content='doc_passages', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
                CREATE TABLE doc_vec(id INTEGER PRIMARY KEY, model TEXT NOT NULL, passage_id INTEGER NOT NULL, v BLOB NOT NULL, UNIQUE(model, passage_id));
                CREATE INDEX doc_vec_passage ON doc_vec(passage_id);
                CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE memory_vector_models(model TEXT PRIMARY KEY, dimensions INTEGER NOT NULL, built_at TEXT NOT NULL);
                CREATE TABLE memory_vectors(id INTEGER PRIMARY KEY, model TEXT NOT NULL, file TEXT NOT NULL, line INTEGER NOT NULL,
                    ts TEXT, theme TEXT NOT NULL, title TEXT NOT NULL, description TEXT NOT NULL, text_hash TEXT NOT NULL, vec BLOB NOT NULL);
                CREATE INDEX memory_vectors_model ON memory_vectors(model);
                CREATE INDEX memory_vectors_anchor ON memory_vectors(model, file, line);
                CREATE TABLE chat_vector_models(model TEXT PRIMARY KEY, dim INTEGER NOT NULL CHECK (dim > 0),
                    include_agents INTEGER NOT NULL, sources INTEGER NOT NULL);
                CREATE TABLE chat_vector_files(id INTEGER PRIMARY KEY, model TEXT NOT NULL REFERENCES chat_vector_models(model),
                    path TEXT NOT NULL, file_size INTEGER NOT NULL, length INTEGER NOT NULL, lines INTEGER NOT NULL,
                    last_write TEXT NOT NULL, prefix_hash BLOB NOT NULL, items_count INTEGER NOT NULL, UNIQUE (model, path));
                CREATE TABLE chat_vectors(id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL REFERENCES chat_vector_files(id),
                    line INTEGER NOT NULL, chunk INTEGER NOT NULL, source TEXT NOT NULL DEFAULT '', session TEXT NOT NULL DEFAULT '',
                    cwd TEXT NOT NULL DEFAULT '', role TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL DEFAULT '',
                    uuid TEXT NOT NULL DEFAULT '', preview TEXT NOT NULL DEFAULT '', vec BLOB NOT NULL, UNIQUE (file_id, line, chunk));

                INSERT INTO settings VALUES('chats', 'agents=False;sources=1');
                INSERT INTO chat_vector_models VALUES($model, $dim, 0, 1), ('other', 4, 1, 3);
                INSERT INTO chat_vector_files VALUES(7, $model, 'a.jsonl', 9, 9, 2, 'w', X'01', 2), (8, $model, 'b.jsonl', 9, 9, 2, 'w', X'02', 1),
                    (9, 'other', 'a.jsonl', 9, 9, 2, 'w', X'03', 1);
                INSERT INTO chat_vectors(id, file_id, line, chunk, preview, vec) VALUES(1, 7, 1, 0, 'alpha', $v), (2, 7, 2, 0, 'gamma', $v),
                    (3, 8, 1, 0, 'beta', $v), (4, 9, 1, 0, 'other', X'01020304');
                INSERT INTO chat_rows VALUES(10, 'a.jsonl', 1, 0, '', '', '', '', '', '', 'alpha'), (11, 'a.jsonl', 2, 0, '', '', '', '', '', '', 'gamma'),
                    (12, 'b.jsonl', 1, 0, '', '', '', '', '', '', 'beta'), (13, 'b.jsonl', 2, 0, '', '', '', '', '', '', 'delta');
                INSERT INTO chat_fts(rowid, text) VALUES(10, 'alpha'), (11, 'gamma'), (12, 'beta'), (13, 'delta');
                INSERT INTO chat_files VALUES('a.jsonl', 9, 2, 'w'), ('b.jsonl', 9, 2, 'w');
                INSERT INTO memory_vector_models VALUES($model, $dim, 'built'), ('other', 4, 'other built');
                INSERT INTO memory_vectors VALUES(1, 'other', 'm.md', 0, NULL, '', '', '', 'h', X'01020304'),
                    (2, $model, 'm.md', 0, NULL, 't', 'title', 'd', 'h', $v);
                INSERT INTO memory_rows VALUES(5, 'm.md', 0);
                INSERT INTO memory_fts(rowid, title, body) VALUES(5, 'title', 'membody');
                INSERT INTO collections VALUES('existing', '/old-root', '2026-01-01');
                INSERT INTO doc_vec(model, passage_id, v) VALUES('other', 3, X'01020304'), ($model, 3, $v);
                """,
                ("$model", ModelSpec.Gemma.Name),
                ("$dim", ModelSpec.Gemma.Dim),
                ("$v", version == 3 ? System.Runtime.InteropServices.MemoryMarshal.AsBytes(SqliteVectors.Widen(vector).AsSpan()).ToArray() : vector)
            );
            Db.Exec(search, $"PRAGMA user_version = {version}");
            SearchDatabase.PrepareSchema(search);
            string? Rows(string sql) => Db.Scalar(search, sql)?.ToString();
            var checks = new (string Sql, string Expected)[]
            {
                ("PRAGMA user_version", "6"),
                (
                    "SELECT group_concat(name) FROM (SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE '%fts_%' AND name NOT LIKE '!_%' ESCAPE '!' ORDER BY name)",
                    "chat_files,chat_fts,chat_prefix,chats,collections,doc_files,doc_fts,doc_passages,doc_vec,memories,memory_fts,settings"
                ),
                (
                    "SELECT group_concat(key || '=' || value) FROM (SELECT * FROM settings WHERE key <> 'chat_vec_version' ORDER BY key)",
                    $"built_at=built,dim={ModelSpec.Gemma.Dim},include_agents=0,model={ModelSpec.Gemma.Name},sources=1"
                ),
                ("SELECT group_concat(id || ':' || path) FROM chat_files", "7:a.jsonl"),
                (
                    "SELECT group_concat(id || ':' || file_id || ':' || preview || ':' || length(vec)) FROM chats",
                    $"10:7:alpha:{ModelSpec.Gemma.Dim},11:7:gamma:{ModelSpec.Gemma.Dim}"
                ),
                ("SELECT group_concat(rowid) FROM chat_fts WHERE chat_fts MATCH 'alpha OR gamma OR beta OR delta'", "10,11"),
                ("SELECT count(*) FROM settings WHERE key = 'chat_vec_version' AND CAST(value AS INTEGER) >= 0", "1"),
                ("SELECT group_concat(id || ':' || length(vec)) FROM chat_prefix", $"10:{SearchDatabase.ChatPrefix},11:{SearchDatabase.ChatPrefix}"),
                ("SELECT count(*) FROM chats WHERE hex(substr(vec,1,1))='7F' AND hex(substr(vec,-1))='81'", "2"),
                ("SELECT group_concat(id || ':' || file || ':' || title || ':' || length(vec)) FROM memories", $"5:m.md:title:{ModelSpec.Gemma.Dim}"),
                ("SELECT group_concat(rowid) FROM memory_fts WHERE memory_fts MATCH 'membody'", "5"),
                ("SELECT group_concat(passage_id || ':' || length(v)) FROM doc_vec", $"3:{ModelSpec.Gemma.Dim}"),
                ("SELECT root FROM collections", "/old-root"),
            };
            foreach (var (sql, expected) in checks)
            {
                if (Rows(sql) != expected)
                {
                    throw new InvalidDataException($"v{version} migration: {sql} gave {Rows(sql)}, expected {expected}");
                }
            }

            // Schema 5 has the same full vectors, without the prefix table or its version stamp.
            Db.Exec(search, "DROP TABLE chat_prefix; DELETE FROM settings WHERE key='chat_vec_version'; PRAGMA user_version = 5");
            SearchDatabase.PrepareSchema(search);
            if (
                !SearchDatabase.Ready(search)
                || SearchDatabase.ChatStamp(search) is null
                || Db.Scalar(
                    search,
                    "SELECT count(*) FROM chats JOIN chat_prefix USING(id) WHERE chats.vec=$v AND chat_prefix.vec=substr(chats.vec,1,$n)",
                    ("$v", vector),
                    ("$n", SearchDatabase.ChatPrefix)
                )
                    is not 2L
            )
            {
                throw new InvalidDataException("v5 migration must preserve full vectors and derive matching prefixes.");
            }
        }
        Db.Exec(db, "PRAGMA user_version = 100");
        foreach (var prepare in new[] { HitLog.PrepareSchema, SearchDatabase.PrepareSchema })
        {
            try
            {
                prepare(db);
            }
            catch (InvalidDataException)
            {
                continue;
            }

            throw new InvalidOperationException("Accepted an unsupported schema version.");
        }

        if (Db.Scalar(db, "PRAGMA user_version") is not 100L || Db.Scalar(db, "SELECT COUNT(*) FROM events") is not 1L)
        {
            throw new InvalidOperationException("Changed a newer database.");
        }
    }
}
