import json, os, sys
sys.path.insert(0, os.getcwd())
import main
with main.SessionLocal() as db:
    rows = db.query(main.DBAnalysis).order_by(main.DBAnalysis.created_at.desc()).limit(8).all()
    for a in rows:
        r = json.loads(a.result_json)
        files = r.get("inputs", {}).get("mri_files", [])
        f = (r.get("summary") or {}).get("fusion") or {}
        print(a.created_at, "| MRI files:", [os.path.splitext(n.replace(".gz", ""))[1] + (".gz" if n.endswith(".gz") else "") for n in files],
              "| mode:", r.get("mri", {}).get("mode"), "| fusion:", "yes" if f else "no",
              "| mri note:", (f.get("mri_note") or "-")[:60])
