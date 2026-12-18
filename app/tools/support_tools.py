"""Customer-support tools. user_id is ALWAYS overwritten server-side by the agent loop,
so the LLM can never read or modify another customer's data."""
from langchain_core.tools import tool
from app.db import conn
from app.rag.store import get_client


@tool
def check_order_status(order_id: str, user_id: str = "auto") -> dict:
    """Get real-time status of one of the customer's orders by order ID (e.g. ORD-1001). Pass user_id='auto'."""
    with conn() as c:
        r = c.execute("SELECT * FROM orders WHERE order_id=? AND user_id=?",
                      (order_id.upper().strip(), user_id)).fetchone()
    return {"found": True, **dict(r)} if r else {"found": False, "message": "No such order on this account."}


@tool
def list_my_orders(user_id: str = "auto") -> list:
    """List the customer's recent orders. Use when they don't know the order ID. Pass user_id='auto'."""
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT order_id,item,status,eta,payment_status FROM orders WHERE user_id=? ORDER BY placed_on DESC",
            (user_id,))]


@tool
def list_open_slots(specialty: str = "", city: str = "") -> list:
    """List open appointment slots, optionally filtered by specialty (e.g. 'Cardiology') and city."""
    q, args = "SELECT slot_id,doctor,specialty,city,slot_time FROM appointment_slots WHERE status='open'", []
    if specialty:
        q += " AND LOWER(specialty) LIKE ?"; args.append(f"%{specialty.lower()}%")
    if city:
        q += " AND (LOWER(city)=? OR city='online')"; args.append(city.lower())
    with conn() as c:
        return [dict(r) for r in c.execute(q + " ORDER BY slot_time LIMIT 6", args)]


@tool
def book_appointment(slot_id: str, reason: str, user_id: str = "auto") -> dict:
    """Book an open slot for the customer. Only call after the customer confirms the slot. Pass user_id='auto'."""
    with conn() as c:  # single atomic UPDATE prevents double-booking
        cur = c.execute("UPDATE appointment_slots SET status='booked', booked_by=?, reason=? "
                        "WHERE slot_id=? AND status='open'", (user_id, reason, slot_id.upper()))
        if cur.rowcount == 0:
            return {"success": False, "message": "Slot not available."}
        r = c.execute("SELECT doctor,specialty,city,slot_time FROM appointment_slots WHERE slot_id=?",
                      (slot_id.upper(),)).fetchone()
    return {"success": True, "confirmation": f"CONF-{slot_id.upper()}", **dict(r)}


@tool
def cancel_appointment(slot_id: str, user_id: str = "auto") -> dict:
    """Cancel the customer's own booked appointment (also the first step of rescheduling). Pass user_id='auto'."""
    with conn() as c:
        cur = c.execute("UPDATE appointment_slots SET status='open', booked_by=NULL, reason=NULL "
                        "WHERE slot_id=? AND booked_by=? AND status='booked'", (slot_id.upper(), user_id))
    return {"success": cur.rowcount == 1}


@tool
def policy_lookup(query: str) -> list:
    """Search refund, insurance, billing, delivery and rescheduling policies."""
    res = get_client().get_collection("policies").query(query_texts=[query], n_results=2)
    return [{"title": m["title"], "text": d} for m, d in zip(res["metadatas"][0], res["documents"][0])]


@tool
def escalate_to_human(reason: str, user_id: str = "auto") -> dict:
    """Hand the conversation to a human agent (billing disputes, explicit request, unresolved after 2 attempts)."""
    with conn() as c:
        cur = c.execute("INSERT INTO tickets(user_id, reason) VALUES(?,?)", (user_id, reason))
    return {"ticket_id": f"TCK-{cur.lastrowid}", "expected_wait": "about 15 minutes"}


TOOLS = [check_order_status, list_my_orders, list_open_slots, book_appointment,
         cancel_appointment, policy_lookup, escalate_to_human]
TOOL_MAP = {t.name: t for t in TOOLS}
