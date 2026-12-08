"""
Don du lieu TEST tren Firestore truoc khi bat dau thuc nghiem chinh thuc.
CHI xoa 5 collection DU LIEU do Cloud ghi (an toan, co the xoa het):
    sensor_raw, gru_dqn_history, forecast_results, agent_analysis, alerts
KHONG BAO GIO dong vao: users, diseases, app_settings, system_config, control (cau hinh / tai khoan / lenh dieu khien).

Chay trong thu muc agent_rag (noi co firebase-key.json):
    python clean_firestore.py            # chi DEM so tai lieu, KHONG xoa gi
    python clean_firestore.py --yes      # xoa that
Tuy chon: --only sensor_raw gru_dqn_history   (chi dinh bo con lai trong 5 collection tren)
"""
import argparse
import sys

SAFE_TO_DELETE = ("sensor_raw", "gru_dqn_history", "forecast_results", "agent_analysis", "alerts")
CHUNK = 400


def count_docs(db, name: str) -> int:
    total = 0
    for _ in db.collection(name).select([]).stream():
        total += 1
    return total


def delete_collection(db, name: str) -> int:
    deleted = 0
    while True:
        docs = list(db.collection(name).limit(CHUNK).stream())
        if not docs:
            return deleted
        batch = db.batch()
        for d in docs:
            batch.delete(d.reference)
        batch.commit()
        deleted += len(docs)
        print(f"   {name}: da xoa {deleted} tai lieu...")


def run(db, names, execute: bool) -> dict:
    result = {}
    for name in names:
        if name not in SAFE_TO_DELETE:
            raise ValueError(f"TU CHOI: '{name}' khong nam trong danh sach an toan {SAFE_TO_DELETE}")
    for name in names:
        n = count_docs(db, name)
        if execute:
            result[name] = delete_collection(db, name) if n else 0
            print(f"[XOA] {name}: {result[name]} tai lieu")
        else:
            result[name] = n
            print(f"[DEM] {name}: {n} tai lieu (CHUA xoa - them --yes de xoa that)")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true", help="xoa that (mac dinh chi dem)")
    ap.add_argument("--only", nargs="+", default=list(SAFE_TO_DELETE))
    ap.add_argument("--key", default="firebase-key.json")
    a = ap.parse_args()
    import firebase_admin
    from firebase_admin import credentials, firestore
    firebase_admin.initialize_app(credentials.Certificate(a.key))
    db = firestore.client()
    if a.yes:
        print("Se XOA VINH VIEN cac collection:", ", ".join(a.only))
        if input("Go 'xoa' de xac nhan: ").strip().lower() != "xoa":
            print("Da huy."); sys.exit(0)
    run(db, a.only, a.yes)


if __name__ == "__main__":
    main()
