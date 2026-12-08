"""Quick cleanup script — delete corrupted user profile from mindprint.db"""
import sqlite3, os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mindprint.db")
USER_ID = "Yash_Demo_Clean"

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

# users table uses `id` as the column, profiles uses `user_id`
cur.execute("DELETE FROM auth_events WHERE user_id = ?", (USER_ID,))
print(f"  auth_events: {cur.rowcount} rows deleted")

cur.execute("DELETE FROM sessions WHERE user_id = ?", (USER_ID,))
print(f"  sessions:    {cur.rowcount} rows deleted")

cur.execute("DELETE FROM profiles WHERE user_id = ?", (USER_ID,))
print(f"  profiles:    {cur.rowcount} rows deleted")

cur.execute("DELETE FROM users WHERE id = ?", (USER_ID,))
print(f"  users:       {cur.rowcount} rows deleted")

conn.commit()
conn.close()

print(f"\n✅ '{USER_ID}' fully purged from {DB_PATH}")
print("   Database is clean — ready for fresh enrollment.")
