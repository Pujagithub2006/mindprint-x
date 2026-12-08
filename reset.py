import sqlite3
import os

db_path = 'mindprint.db'

if os.path.exists(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # This deletes all data, giving you a fresh start for enrollment
    cursor.execute("DELETE FROM users")
    cursor.execute("DELETE FROM profiles")
    cursor.execute("DELETE FROM auth_events")
    
    conn.commit()
    conn.close()
    print("--- DATABASE WIPED CLEAN. READY FOR NEW ENROLLMENT. ---")
else:
    print(f"Database file '{db_path}' not found.")