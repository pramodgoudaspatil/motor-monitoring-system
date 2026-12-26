import os
from datetime import datetime, timezone
from flask import Flask, request, jsonify
from supabase import create_client

app = Flask(__name__)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
supabase = create_client(SUPABASE_URL, SUPABASE_KEY) if SUPABASE_URL and SUPABASE_KEY else None

@app.get("/health")
def health():
    if supabase is None:
        return jsonify({"status": "receiver running", "database": "not configured"}), 503
    return jsonify({"status": "receiver running", "database": "connected"}), 200

@app.route("/sensor", methods=["GET", "POST"])
def sensor():
    if request.method == "GET":
        if supabase is None:
            return jsonify({"error": "Database is not configured"}), 503
        result = (supabase.table("motor_readings").select("*")
                  .order("created_at", desc=True).limit(1).execute())
        rows = result.data or []
        return jsonify(rows[0]["payload"] if rows else {})

    if supabase is None:
        return jsonify({"error": "Database is not configured"}), 503
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON object"}), 400

    data["timestamp"] = datetime.now(timezone.utc).isoformat()
    try:
        supabase.table("motor_readings").insert({"payload": data}).execute()
        return jsonify({"status": "saved"}), 200
    except Exception as exc:
        app.logger.exception("Could not save sensor reading")
        return jsonify({"error": "Could not save reading", "detail": str(exc)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
