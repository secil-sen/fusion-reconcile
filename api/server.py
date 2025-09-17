from __future__ import annotations

import os
import uvicorn
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()


def main() -> None:
    host = os.getenv("HOST", "0.0.0.0")
    port_str = os.getenv("PORT", "8090")
    try:
        port = int(port_str)
    except Exception:
        port = 8090
    uvicorn.run("api:app", host=host, port=port, reload=os.getenv("RELOAD", "true").lower() == "true")


if __name__ == "__main__":
    main()


