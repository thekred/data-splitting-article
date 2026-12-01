# -*- coding: utf-8 -*-
"""
Конвертер LMDG: .evtx -> компактные таблицы (rid, eid, время, токен события, метка) + проверка меток.
Запуск из папки, где лежат LMDG и evtx_dump.exe:   python lmdg_convert.py
Параметры: --hosts "LMTWIN10-010,LMTWIN10-08,Jump-Server"  --threads 4  --force
"""
import os, sys, csv, gzip, json, glob, re, time, argparse, subprocess, datetime, collections
try:
    import orjson; loads = orjson.loads
except Exception:
    loads = json.loads
ap = argparse.ArgumentParser()
ap.add_argument("--hosts_dir", default=os.path.join("LMDG", "Hosts_Logs")); ap.add_argument("--labels_dir", default=os.path.join("LMDG", "Labeled_Malicious_Events"))
ap.add_argument("--out", default="lmdg_data"); ap.add_argument("--evtx_dump", default="evtx_dump.exe" if os.name == "nt" else "./evtx_dump")
ap.add_argument("--hosts", default="LMTWIN10-010,LMTWIN10-08,Jump-Server"); ap.add_argument("--threads", type=int, default=0); ap.add_argument("--force", action="store_true")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
for d in (a.hosts_dir, a.labels_dir):
    if not os.path.isdir(d): sys.exit(f"Папка не найдена: {d}")

labels = collections.defaultdict(set)
for p in glob.glob(os.path.join(a.labels_dir, "*.csv")):
    m = re.match(r"Host-(.+?)_Log-", os.path.basename(p))
    if not m: continue
    with open(p, newline="") as f:
        for r in csv.DictReader(f): labels[m.group(1)].add(int(r["RecordId"]))

def base(v): return str(v).replace("\\", "/").rsplit("/", 1)[-1].lower()
def subj_cls(u):
    u = str(u or "")
    if u.endswith("$"): return "M"
    if u.upper() in ("SYSTEM", "LOCAL SERVICE", "NETWORK SERVICE", "-"): return "S"
    return "U"
def conv(host):
    src = os.path.join(a.hosts_dir, f"{host}_Security_log.evtx"); dst = os.path.join(a.out, f"{host}.csv.gz")
    if not os.path.exists(src): print(f"[{host}] файл не найден: {src}"); return
    if os.path.exists(dst) and not a.force: print(f"[{host}] уже сконвертирован, пропуск (--force чтобы заново)"); return
    L = labels.get(host, set()); found = 0; n = 0; bad = 0; tmin = tmax = None; T0 = time.time()
    cmd = [a.evtx_dump, "-t", str(a.threads), "-o", "jsonl", src]
    try: pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1 << 20)
    except FileNotFoundError: sys.exit(f"Не найден {a.evtx_dump}. Положите evtx_dump.exe рядом со скриптом или укажите --evtx_dump путь")
    tmp = dst + ".part"
    with gzip.open(tmp, "wt", newline="", compresslevel=3) as g:
        w = csv.writer(g); w.writerow(["rid", "eid", "t", "tok", "y"])
        for line in pr.stdout:
            if not line.startswith("{"): continue
            try:
                ev = loads(line)["Event"]; s = ev["System"]; rid = int(s["EventRecordID"]); eid = s["EventID"]
                if isinstance(eid, dict): eid = eid.get("#text")
                t = s["TimeCreated"]["#attributes"]["SystemTime"]; d = ev.get("EventData") or {}
                if not isinstance(d, dict): d = {}
                ts = int(datetime.datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp())
                proc = ""
                for k in ("NewProcessName", "ProcessName", "Application", "ParentProcessName"):
                    if d.get(k): proc = base(d[k]); break
                tok = f"{eid}|{proc}|{d.get('LogonType','')}|{d.get('ObjectType','')}|{d.get('Direction','')}|{subj_cls(d.get('SubjectUserName'))}"
                y = 1 if rid in L else 0; found += y
                w.writerow([rid, eid, ts, tok, y]); n += 1
                tmin = ts if tmin is None else min(tmin, ts); tmax = ts if tmax is None else max(tmax, ts)
            except Exception: bad += 1
            if n and n % 1000000 == 0: print(f"[{host}] {n/1e6:.0f} млн записей, {n/(time.time()-T0):.0f} зап/с", flush=True)
    pr.wait(); os.replace(tmp, dst)
    f = lambda x: datetime.datetime.fromtimestamp(x, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M") if x else "-"
    print(f"[{host}] ГОТОВО: записей={n}, ошибок разбора={bad}, период {f(tmin)} .. {f(tmax)} UTC, меток найдено {found} из {len(L)}, время {time.time()-T0:.0f} с", flush=True)
    if len(L) and found < len(L): print(f"[{host}] ПРЕДУПРЕЖДЕНИЕ: найдено меньше меток, чем в CSV ({found}/{len(L)})")
for h in [x.strip() for x in a.hosts.split(",") if x.strip()]: conv(h)
print("\nГотово. Файлы в папке:", a.out)
