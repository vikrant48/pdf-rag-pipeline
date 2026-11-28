import os
import sqlite3
import logging
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

DB_URL = os.getenv("SUPABASE_DB_URL")

def get_connection():
    """Returns a database connection (psycopg2 for PostgreSQL or sqlite3 for SQLite fallback)."""
    if DB_URL:
        try:
            import psycopg2
            conn = psycopg2.connect(DB_URL)
            logger.info("Connected to Supabase PostgreSQL database.")
            return conn
        except Exception as e:
            logger.warning(f"Failed to connect to Supabase PostgreSQL: {e}. Falling back to SQLite.")
    
    # Fallback to local SQLite
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect("data/db.sqlite")
    # For SQLite, return sqlite3.Row objects to emulate dict keys
    conn.row_factory = sqlite3.Row
    return conn

def is_postgres_conn(conn) -> bool:
    """Checks if the connection is PostgreSQL."""
    return type(conn).__module__.startswith("psycopg2")

# A document (doc_id = content hash) may belong to several sessions
_SQLITE_UPLOADED_PDFS_DDL = """
    CREATE TABLE IF NOT EXISTS {table} (
        doc_id TEXT NOT NULL,
        filename TEXT NOT NULL,
        s3_key TEXT,
        public_url TEXT,
        page_count INTEGER,
        session_id TEXT NOT NULL DEFAULT 'system',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (doc_id, session_id)
    );
"""

def initialize_database():
    """Initializes the database tables (either Postgres or SQLite) with session schema migrations."""
    conn = get_connection()
    cursor = conn.cursor()
    
    is_pg = is_postgres_conn(conn)
    
    if is_pg:
        logger.info("Initializing Supabase PostgreSQL database tables...")
        # A document (doc_id = content hash) may belong to several sessions
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS uploaded_pdfs (
                doc_id VARCHAR(64) NOT NULL,
                filename VARCHAR(255) NOT NULL,
                s3_key VARCHAR(512),
                public_url VARCHAR(1024),
                page_count INTEGER,
                session_id VARCHAR(255) NOT NULL DEFAULT 'system',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (doc_id, session_id)
            );
        """)
        # Migration: Add session_id column if not exists in existing postgres DB
        cursor.execute("""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name='uploaded_pdfs' AND column_name='session_id';
        """)
        if not cursor.fetchone():
            logger.info("PG DB Migration: Adding session_id column to uploaded_pdfs table.")
            cursor.execute("ALTER TABLE uploaded_pdfs ADD COLUMN session_id VARCHAR(255) DEFAULT 'system';")

        # Migration: primary key doc_id -> (doc_id, session_id)
        cursor.execute("""
            SELECT c.conname, array_agg(a.attname::text)
            FROM pg_constraint c
            JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY(c.conkey)
            WHERE c.conrelid = 'uploaded_pdfs'::regclass AND c.contype = 'p'
            GROUP BY c.conname;
        """)
        pk = cursor.fetchone()
        if pk and sorted(pk[1]) == ["doc_id"]:
            logger.info("PG DB Migration: Changing uploaded_pdfs primary key to (doc_id, session_id).")
            cursor.execute("UPDATE uploaded_pdfs SET session_id = 'system' WHERE session_id IS NULL;")
            cursor.execute("ALTER TABLE uploaded_pdfs ALTER COLUMN session_id SET NOT NULL;")
            cursor.execute(f'ALTER TABLE uploaded_pdfs DROP CONSTRAINT "{pk[0]}";')
            cursor.execute("ALTER TABLE uploaded_pdfs ADD PRIMARY KEY (doc_id, session_id);")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_history_logs (
                id SERIAL PRIMARY KEY,
                session_id VARCHAR(255) NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
    else:
        logger.info("Initializing fallback SQLite database tables...")
        cursor.execute(_SQLITE_UPLOADED_PDFS_DDL.format(table="uploaded_pdfs"))
        # Migration: Add session_id column if not exists in existing sqlite DB
        cursor.execute("PRAGMA table_info(uploaded_pdfs);")
        columns = [row[1] for row in cursor.fetchall()]
        if 'session_id' not in columns:
            logger.info("SQLite DB Migration: Adding session_id column to uploaded_pdfs table.")
            cursor.execute("ALTER TABLE uploaded_pdfs ADD COLUMN session_id TEXT DEFAULT 'system';")

        # Migration: primary key doc_id -> (doc_id, session_id). SQLite cannot
        # alter a primary key, so the table is rebuilt and rows are copied over.
        cursor.execute("PRAGMA table_info(uploaded_pdfs);")
        pk_columns = [row[1] for row in cursor.fetchall() if row[5] > 0]
        if pk_columns == ["doc_id"]:
            logger.info("SQLite DB Migration: Changing uploaded_pdfs primary key to (doc_id, session_id).")
            cursor.execute("ALTER TABLE uploaded_pdfs RENAME TO uploaded_pdfs_old;")
            cursor.execute(_SQLITE_UPLOADED_PDFS_DDL.format(table="uploaded_pdfs"))
            cursor.execute("""
                INSERT INTO uploaded_pdfs (doc_id, filename, s3_key, public_url, page_count, session_id, created_at)
                SELECT doc_id, filename, s3_key, public_url, page_count, COALESCE(session_id, 'system'), created_at
                FROM uploaded_pdfs_old;
            """)
            cursor.execute("DROP TABLE uploaded_pdfs_old;")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_history_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
    conn.commit()
    cursor.close()
    conn.close()
    logger.info("Database initialization completed successfully.")

def db_save_doc(doc_id: str, filename: str, s3_key: str, public_url: str, page_count: int, session_id: str = "system"):
    """Saves or updates an uploaded PDF metadata record tied to a session ID."""
    conn = get_connection()
    cursor = conn.cursor()
    is_pg = is_postgres_conn(conn)
    
    if is_pg:
        query = """
            INSERT INTO uploaded_pdfs (doc_id, filename, s3_key, public_url, page_count, session_id)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (doc_id, session_id) DO UPDATE SET
                filename = EXCLUDED.filename,
                s3_key = EXCLUDED.s3_key,
                public_url = EXCLUDED.public_url,
                page_count = EXCLUDED.page_count;
        """
        cursor.execute(query, (doc_id, filename, s3_key, public_url, page_count, session_id))
    else:
        query = """
            INSERT OR REPLACE INTO uploaded_pdfs (doc_id, filename, s3_key, public_url, page_count, session_id)
            VALUES (?, ?, ?, ?, ?, ?);
        """
        cursor.execute(query, (doc_id, filename, s3_key, public_url, page_count, session_id))
        
    conn.commit()
    cursor.close()
    conn.close()
    logger.info(f"Saved document metadata to DB: {filename} ({doc_id}) for session '{session_id}'")

def db_list_docs(session_id: Optional[str] = None) -> List[dict]:
    """Lists all indexed documents uploaded by current session_id."""
    conn = get_connection()
    cursor = conn.cursor()
    is_pg = is_postgres_conn(conn)
    
    if session_id:
        if is_pg:
            query = """
                SELECT doc_id, filename, s3_key, public_url, page_count, session_id, created_at 
                FROM uploaded_pdfs 
                WHERE session_id = %s 
                ORDER BY created_at DESC;
            """
            cursor.execute(query, (session_id,))
        else:
            query = """
                SELECT doc_id, filename, s3_key, public_url, page_count, session_id, created_at 
                FROM uploaded_pdfs 
                WHERE session_id = ? 
                ORDER BY created_at DESC;
            """
            cursor.execute(query, (session_id,))
    else:
        query = "SELECT doc_id, filename, s3_key, public_url, page_count, session_id, created_at FROM uploaded_pdfs ORDER BY created_at DESC;"
        cursor.execute(query)
        
    rows = cursor.fetchall()
    
    docs = []
    for r in rows:
        if is_pg:
            docs.append({
                "doc_id": r[0],
                "filename": r[1],
                "s3_key": r[2],
                "public_url": r[3],
                "page_count": r[4],
                "session_id": r[5],
                "created_at": str(r[6])
            })
        else:
            docs.append({
                "doc_id": r["doc_id"],
                "filename": r["filename"],
                "s3_key": r["s3_key"],
                "public_url": r["public_url"],
                "page_count": r["page_count"],
                "session_id": r["session_id"],
                "created_at": str(r["created_at"])
            })

    cursor.close()
    conn.close()

    if not session_id:
        # Across all sessions a document can have several rows; keep the newest
        seen = set()
        unique_docs = []
        for d in docs:
            if d["doc_id"] not in seen:
                seen.add(d["doc_id"])
                unique_docs.append(d)
        docs = unique_docs
    return docs

def db_get_doc_by_id(doc_id: str) -> Optional[dict]:
    """Gets an uploaded PDF by its doc_id."""
    conn = get_connection()
    cursor = conn.cursor()
    is_pg = is_postgres_conn(conn)
    
    if is_pg:
        query = "SELECT doc_id, filename, s3_key, public_url, page_count FROM uploaded_pdfs WHERE doc_id = %s;"
        cursor.execute(query, (doc_id,))
        r = cursor.fetchone()
        if r:
            cursor.close()
            conn.close()
            return {"doc_id": r[0], "filename": r[1], "s3_key": r[2], "public_url": r[3], "page_count": r[4]}
    else:
        query = "SELECT doc_id, filename, s3_key, public_url, page_count FROM uploaded_pdfs WHERE doc_id = ?;"
        cursor.execute(query, (doc_id,))
        r = cursor.fetchone()
        if r:
            cursor.close()
            conn.close()
            return {"doc_id": r["doc_id"], "filename": r["filename"], "s3_key": r["s3_key"], "public_url": r["public_url"], "page_count": r["page_count"]}
            
    cursor.close()
    conn.close()
    return None

def db_save_chat(session_id: str, question: str, answer: str):
    """Logs a user query and assistant response."""
    conn = get_connection()
    cursor = conn.cursor()
    is_pg = is_postgres_conn(conn)
    
    if is_pg:
        query = "INSERT INTO chat_history_logs (session_id, question, answer) VALUES (%s, %s, %s);"
        cursor.execute(query, (session_id, question, answer))
    else:
        query = "INSERT INTO chat_history_logs (session_id, question, answer) VALUES (?, ?, ?);"
        cursor.execute(query, (session_id, question, answer))
        
    conn.commit()
    cursor.close()
    conn.close()
    logger.info(f"Saved chat history log for session '{session_id}' to DB.")

def db_get_chat_history(session_id: str, limit: Optional[int] = None) -> List[Tuple[str, str]]:
    """
    Retrieves chat logs for a session_id, oldest first.
    If limit is given, only the most recent `limit` entries are returned.
    """
    conn = get_connection()
    cursor = conn.cursor()
    is_pg = is_postgres_conn(conn)
    ph = "%s" if is_pg else "?"

    if limit is not None:
        # Fetch newest N, then reverse back to chronological order
        query = f"SELECT question, answer FROM chat_history_logs WHERE session_id = {ph} ORDER BY id DESC LIMIT {ph};"
        cursor.execute(query, (session_id, int(limit)))
    else:
        query = f"SELECT question, answer FROM chat_history_logs WHERE session_id = {ph} ORDER BY id ASC;"
        cursor.execute(query, (session_id,))
    rows = cursor.fetchall()

    if is_pg:
        history = [(r[0], r[1]) for r in rows]
    else:
        history = [(r["question"], r["answer"]) for r in rows]
    if limit is not None:
        history.reverse()

    cursor.close()
    conn.close()
    return history


def db_clear_session(session_id: str) -> List[Tuple[str, Optional[str]]]:
    """
    Deletes one session's document records and chat logs.
    Returns the (doc_id, s3_key) pairs that were registered to the session.
    """
    conn = get_connection()
    cursor = conn.cursor()
    ph = "%s" if is_postgres_conn(conn) else "?"
    try:
        cursor.execute(f"SELECT doc_id, s3_key FROM uploaded_pdfs WHERE session_id = {ph};", (session_id,))
        removed = [(r[0], r[1]) for r in cursor.fetchall()]
        cursor.execute(f"DELETE FROM uploaded_pdfs WHERE session_id = {ph};", (session_id,))
        cursor.execute(f"DELETE FROM chat_history_logs WHERE session_id = {ph};", (session_id,))
        conn.commit()
        logger.info(f"Cleared {len(removed)} document record(s) and chat logs for session '{session_id}'.")
        return removed
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()

def db_doc_ids_in_use(doc_ids: List[str]) -> set:
    """Returns the subset of doc_ids still registered to at least one session."""
    if not doc_ids:
        return set()
    conn = get_connection()
    cursor = conn.cursor()
    ph = "%s" if is_postgres_conn(conn) else "?"
    placeholders = ", ".join([ph] * len(doc_ids))
    cursor.execute(f"SELECT DISTINCT doc_id FROM uploaded_pdfs WHERE doc_id IN ({placeholders});", tuple(doc_ids))
    in_use = {r[0] for r in cursor.fetchall()}
    cursor.close()
    conn.close()
    return in_use

def db_count_session_docs(session_id: str) -> int:
    """Number of documents registered to a session."""
    conn = get_connection()
    cursor = conn.cursor()
    ph = "%s" if is_postgres_conn(conn) else "?"
    cursor.execute(f"SELECT COUNT(*) FROM uploaded_pdfs WHERE session_id = {ph};", (session_id,))
    count = cursor.fetchone()[0]
    cursor.close()
    conn.close()
    return int(count)

def db_clear_all():
    """Clears all metadata records and chat logs from the database."""
    conn = get_connection()
    cursor = conn.cursor()
    is_pg = is_postgres_conn(conn)
    
    try:
        if is_pg:
            cursor.execute("TRUNCATE TABLE uploaded_pdfs, chat_history_logs;")
        else:
            cursor.execute("DELETE FROM uploaded_pdfs;")
            cursor.execute("DELETE FROM chat_history_logs;")
        conn.commit()
        logger.info("Cleared all database tables successfully.")
    except Exception as e:
        logger.error(f"Error clearing database tables: {e}")
        conn.rollback()
    finally:
        cursor.close()
        conn.close()

