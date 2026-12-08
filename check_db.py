import sqlite3
for p in ["backup_before_train/brain_tumour_before_nollm.db", "brain_tumour.db"]:
    c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    tabs = [r[0] for r in c.execute("select name from sqlite_master where type='table'")]
    print(p, {t: c.execute(f'select count(*) from "{t}"').fetchone()[0] for t in tabs})
