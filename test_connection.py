# test_connection.py
import asyncio
import asyncpg
from dotenv import load_dotenv
import os

load_dotenv()

async def test_connection():
    dsn = os.getenv("DATABASE_URL")
    
    print("=" * 60)
    print("🔍 DATABASE CONNECTION TEST")
    print("=" * 60)
    print(f"\n📋 Connection String (masked):")
    
    # Masquer le mot de passe dans l'affichage
    if dsn and "@" in dsn:
        parts = dsn.split("@")
        user_part = parts[0].split("//")[1].split(":")[0]
        host_part = parts[1]
        print(f"   postgresql://{user_part}:****@{host_part}")
    else:
        print(f"   {dsn}")
    
    try:
        print("\n🔌 Attempting connection...")
        conn = await asyncpg.connect(dsn=dsn)
        print("✅ Connection successful!")
        
        # Test query
        version = await conn.fetchval("SELECT version();")
        print(f"\n📊 PostgreSQL Version:")
        print(f"   {version[:80]}...")
        
        # Check if TimescaleDB is installed
        try:
            ts_version = await conn.fetchval("SELECT extversion FROM pg_extension WHERE extname = 'timescaledb';")
            if ts_version:
                print(f"\n⏱️  TimescaleDB Version: {ts_version}")
            else:
                print("\n⚠️  TimescaleDB extension not found")
        except:
            print("\n⚠️  TimescaleDB not installed")
        
        # Check for market_data table
        table_exists = await conn.fetchval("""
            SELECT EXISTS (
                SELECT FROM information_schema.tables 
                WHERE table_name = 'market_data'
            );
        """)
        
        if table_exists:
            count = await conn.fetchval("SELECT COUNT(*) FROM market_data;")
            print(f"\n📈 Table 'market_data': EXISTS ({count:,} rows)")
        else:
            print("\n⚠️  Table 'market_data': NOT FOUND")
            print("   Run setup script to create tables")
        
        await conn.close()
        print("\n" + "=" * 60)
        print("✅ TEST PASSED")
        print("=" * 60 + "\n")
        
    except asyncpg.exceptions.InvalidPasswordError:
        print("❌ AUTHENTICATION FAILED")
        print("\n💡 Solutions:")
        print("   1. Check your .env file")
        print("   2. Verify username and password")
        print("   3. Reset password: sudo -u postgres psql")
        print("      Then: ALTER USER oumay WITH PASSWORD 'new_password';")
        
    except asyncpg.exceptions.InvalidCatalogNameError:
        print("❌ DATABASE 'trading_db' DOES NOT EXIST")
        print("\n💡 Create it with:")
        print("   sudo -u postgres psql")
        print("   CREATE DATABASE trading_db;")
        
    except Exception as e:
        print(f"❌ CONNECTION FAILED: {type(e).__name__}")
        print(f"   {str(e)}")
        print("\n💡 Check:")
        print("   1. PostgreSQL is running: sudo service postgresql status")
        print("   2. .env file exists with DATABASE_URL")
        print("   3. Firewall allows port 5432")

if __name__ == "__main__":
    asyncio.run(test_connection())