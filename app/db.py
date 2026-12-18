
import csv
import json
import sqlite3

from contextlib import contextmanager
from app.config import DATA_DIR, DB_PATH


# --------------------------------------------------
# DATABASE SCHEMA
# --------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    name TEXT,
    age INTEGER,
    city TEXT,
    allergies TEXT,
    conditions TEXT,
    budget REAL,
    insurance_plan TEXT,
    past_interactions TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    user_id TEXT,
    item TEXT,
    status TEXT,
    carrier TEXT,
    eta TEXT,
    amount_inr REAL,
    payment_status TEXT,
    placed_on TEXT
);

CREATE TABLE IF NOT EXISTS appointment_slots (
    slot_id TEXT PRIMARY KEY,
    doctor TEXT,
    specialty TEXT,
    city TEXT,
    slot_time TEXT,
    status TEXT,
    booked_by TEXT,
    reason TEXT
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT,
    reason TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_orders_user_id
ON orders(user_id);

CREATE INDEX IF NOT EXISTS idx_slots_status
ON appointment_slots(status);

CREATE INDEX IF NOT EXISTS idx_tickets_user_id
ON tickets(user_id);
"""


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def conn() -> sqlite3.Connection:
    """
    Create a configured SQLite connection.

    Existing modules can continue using conn().
    """

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        str(DB_PATH),
        timeout=30,
    )

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")

    return connection


@contextmanager
def db_connection():
    """
    Safely open, commit/rollback, and close a connection.
    """

    connection = conn()

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

def init_db(reset: bool = False) -> None:
    """
    Initialize database tables and seed mock data.

    reset=True deletes the existing database.
    Do not use reset=True during normal application startup.
    """

    if reset:
        for suffix in ("", "-wal", "-shm"):
            path = DB_PATH.parent / f"{DB_PATH.name}{suffix}"

            if path.exists():
                path.unlink()

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with db_connection() as connection:

        # Enable WAL for improved concurrent read/write behavior.
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")

        connection.executescript(SCHEMA)

        # Seed only tables that are empty.
        _seed(connection)


# --------------------------------------------------
# SEED DATA
# --------------------------------------------------

def _seed(connection: sqlite3.Connection) -> None:
    """
    Load mock data from the project's data directory.

    Expected files:
        data/users.json
        data/orders.csv
        data/appointment_slots.csv
    """

    users_file = DATA_DIR / "users.json"
    orders_file = DATA_DIR / "orders.csv"
    slots_file = DATA_DIR / "appointment_slots.csv"

    # Seed users.
    user_count = connection.execute(
        "SELECT COUNT(*) FROM users"
    ).fetchone()[0]

    if user_count == 0:

        if not users_file.exists():
            raise FileNotFoundError(
                f"Users data file not found: {users_file}"
            )

        with users_file.open(
            "r",
            encoding="utf-8"
        ) as file:

            users = json.load(file)

        for user in users:

            connection.execute(
                """
                INSERT INTO users (
                    user_id,
                    name,
                    age,
                    city,
                    allergies,
                    conditions,
                    budget,
                    insurance_plan,
                    past_interactions
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user["user_id"],
                    user["name"],
                    user.get("age"),
                    user.get("city"),
                    json.dumps(user.get("allergies", [])),
                    json.dumps(user.get("conditions", [])),
                    user.get("budget"),
                    user.get("insurance_plan"),
                    json.dumps(user.get("past_interactions", [])),
                )
            )

    # Seed orders.
    order_count = connection.execute(
        "SELECT COUNT(*) FROM orders"
    ).fetchone()[0]

    if order_count == 0:

        if not orders_file.exists():
            raise FileNotFoundError(
                f"Orders data file not found: {orders_file}"
            )

        with orders_file.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                connection.execute(
                    """
                    INSERT INTO orders (
                        order_id,
                        user_id,
                        item,
                        status,
                        carrier,
                        eta,
                        amount_inr,
                        payment_status,
                        placed_on
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["order_id"],
                        row["user_id"],
                        row["item"],
                        row["status"],
                        row["carrier"],
                        row["eta"],
                        float(row["amount_inr"]),
                        row["payment_status"],
                        row["placed_on"],
                    )
                )

    # Seed appointment slots.
    slot_count = connection.execute(
        "SELECT COUNT(*) FROM appointment_slots"
    ).fetchone()[0]

    if slot_count == 0:

        if not slots_file.exists():
            raise FileNotFoundError(
                f"Appointment slots file not found: {slots_file}"
            )

        with slots_file.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                connection.execute(
                    """
                    INSERT INTO appointment_slots (
                        slot_id,
                        doctor,
                        specialty,
                        city,
                        slot_time,
                        status
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["slot_id"],
                        row["doctor"],
                        row["specialty"],
                        row["city"],
                        row["slot_time"],
                        row["status"],
                    )
                )


# --------------------------------------------------
# GET USER
# --------------------------------------------------

def get_user(user_id: str) -> dict | None:
    """
    Retrieve one user by ID.
    """

    with db_connection() as connection:

        row = connection.execute(
            """
            SELECT *
            FROM users
            WHERE user_id = ?
            """,
            (user_id,)
        ).fetchone()

    if row is None:
        return None

    user = dict(row)

    for key in (
        "allergies",
        "conditions",
        "past_interactions"
    ):

        try:
            user[key] = json.loads(
                user.get(key) or "[]"
            )

        except (json.JSONDecodeError, TypeError):
            user[key] = []

    return user


# --------------------------------------------------
# LIST USERS
# --------------------------------------------------

def list_users() -> list[dict]:
    """
    Return all users for the Streamlit sidebar.
    """

    with db_connection() as connection:

        rows = connection.execute(
            """
            SELECT user_id, name
            FROM users
            ORDER BY name
            """
        ).fetchall()

    return [
        dict(row)
        for row in rows
    ]
