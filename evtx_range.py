# -*- coding: utf-8 -*-
"""Быстро (без разбора событий) определяет диапазон RecordId и число записей в .evtx и сравнивает с метками.
Запуск:  python evtx_range.py "путь\\Hosts_Logs" "путь\\Labeled_Malicious_Events"
"""
import os, re, sys, struct, glob, csv, collections

def evtx_range(path):
    size = os.path.getsize(path); first = None; last = None; n_chunks = 0; n_rec = 0
    with open(path, "rb") as f:
        assert f.read(8) == b"ElfFile\x00", "не EVTX"
        nchunks = (size - 4096) // 65536
        for c in range(nchunks):
            f.seek(4096 + c * 65536); h = f.read(40)
            if len(h) < 40 or h[:8] != b"ElfChnk\x00": continue
            fnum, lnum, fid, lid = struct.unpack("<QQQQ", h[8:40])
            if lid < fid or fid == 0: continue
            n_chunks += 1; n_rec += lid - fid + 1
            first = fid if first is None else min(first, fid); last = lid if last is None else max(last, lid)
    return first, last, n_rec, n_chunks

hosts_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("LMDG", "Hosts_Logs")
lab_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join("LMDG", "Labeled_Malicious_Events")
for d in (hosts_dir, lab_dir):
    if not os.path.isdir(d): sys.exit(f"Папка не найдена: {d}\nЗапускайте из папки, где лежит LMDG, или укажите пути: python evtx_range.py <Hosts_Logs> <Labeled_Malicious_Events>")
labels = collections.defaultdict(list)
for p in glob.glob(os.path.join(lab_dir, "*.csv")):
    m = re.match(r"Host-(.+?)_Log-", os.path.basename(p))
    if not m: continue
    with open(p, newline="") as f:
        for r in csv.DictReader(f): labels[m.group(1)].append(int(r["RecordId"]))
print(f"{'хост':28s} {'ГБ':>6s} {'первый id':>11s} {'последний id':>12s} {'записей(~)':>11s} | {'меток':>6s} {'внутри диапазона':>17s}")
for p in sorted(glob.glob(os.path.join(hosts_dir, "*_Security_log.evtx"))):
    host = os.path.basename(p).replace("_Security_log.evtx", "")
    try: a, b, n, nc = evtx_range(p)
    except Exception as e: print(host, "ошибка:", e); continue
    L = labels.get(host, []); inside = sum(a <= x <= b for x in L) if L else 0
    print(f"{host:28s} {os.path.getsize(p)/1e9:6.1f} {a:>11} {b:>12} {n:>11} | {len(L):>6} {(str(inside)+'/'+str(len(L))) if L else '-':>17s}", flush=True)