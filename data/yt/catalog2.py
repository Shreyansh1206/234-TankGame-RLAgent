import json, subprocess, sys, concurrent.futures as cf
PY = sys.executable
Q = ["2 3 4 player games tank 6 players", "234 player games 6 player tank", "2 3 4 player games team vs team 6 players tank", "234 player mini games 6 player tank battle",
     "2 3 4 player games tank 3v3", "234 player games tanks team 3 vs 3", "2 3 4 player games 6 player gameplay", "234 player games new 6 player update tank",
     "2 3 4 player games tank multiplayer arena", "234 player games tank battle 4 player", "2 3 4 player games tank rocks bushes", "234 player games tanks all maps",
     "2 3 4 player games tank map 1 2 3", "2 3 4 player games tanks capture the flag", "234 oyuncu tank", "2 3 4 jogadores tanque 6 jogadores", "2 3 4 oyunculu oyunlar tank 6 kişilik"]
FMT = "%(id)s\t%(duration)s\t%(view_count)s\t%(upload_date)s\t%(channel)s\t%(title)s"
def s(q):
    r = subprocess.run([PY, "-m", "yt_dlp", "--flat-playlist", "--print", FMT, f"ytsearch80:{q}"], capture_output=True, text=True); rows = []
    for l in r.stdout.splitlines():
        p = l.split("\t")
        if len(p) == 6: rows.append(dict(id=p[0], duration=None if p[1] == "NA" else float(p[1]), views=None if p[2] == "NA" else int(p[2]), date=p[3], channel=p[4], title=p[5], query=q))
    return rows
have = {json.loads(l)["id"] for l in open("data/yt/catalog.jsonl")} | {x["id"] for x in json.load(open("data/yt/selected.json"))}
new = {}
with cf.ThreadPoolExecutor(6) as ex:
    for rows in ex.map(s, Q):
        for r in rows:
            if r["id"] not in have: new.setdefault(r["id"], r)
json.dump(list(new.values()), open("data/yt/catalog2.json", "w")); print(len(new), "new videos")
import collections, re
c = collections.Counter(r["channel"] for r in new.values()); print(c.most_common(12))
tank = [r for r in new.values() if re.search(r"tank|6 ?player|3 ?v ?3|team", r["title"], re.I) and (r["duration"] or 0) >= 60]
print(len(tank), "with tank/6p/team in title;", round(sum(r["duration"] for r in tank) / 3600, 1), "h")
