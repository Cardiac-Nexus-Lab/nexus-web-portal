# pyrefly: ignore [missing-import]
from sqlalchemy import create_engine
import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:your_password@localhost:5432/cardiac_nexus")

try:
    engine = create_engine(DATABASE_URL)
    conn = engine.connect()
    print("PostgreSQL Connected Successfully")
    conn.close()
except Exception as e:
    print("Connection Failed")
    print(e)
