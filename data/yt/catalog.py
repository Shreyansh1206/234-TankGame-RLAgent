"""Stage 1: build a catalogue of candidate YouTube videos (metadata only, nothing downloaded).
usage: python data/yt/catalog.py [--per-query 60]
Writes data/yt/catalog.jsonl (id, title, channel, duration, views, upload_date) and prints a summary.
"""
import json, os, subprocess, sys, concurrent.futures as cf

PY = sys.executable
OUT = os.path.join(os.path.dirname(__file__), "catalog.jsonl")
N = int(sys.argv[sys.argv.index("--per-query") + 1]) if "--per-query" in sys.argv else 60
QUERIES = [
    "234 player games tank", "2 3 4 player games tanks", "234 player mini games tank battle",
    "2 3 4 player games tank 6 players", "234 player games team vs team tanks", "234 player games 3v3 tank",
    "2 3 4 player games tank flag", "234 player games tank map 1", "234 player mini games tank gameplay 4 player",
    "2 3 4 kişilik oyunlar tank", "jogos de 2 3 4 jogadores tanque", "juegos de 2 3 4 jugadores tanques",
    "2 3 4 player games tanks hindi", "2 3 4 pemain tank", "ألعاب 2 3 4 لاعبين دبابات",
    "234 player games tournament tank", "234 player games tank trophy", "234 player games tank battle 2 player",
]
FMT = "%(id)s\t%(duration)s\t%(view_count)s\t%(upload_date)s\t%(channel)s\t%(title)s"


def search(q):
    r = subprocess.run([PY, "-m", "yt_dlp", "--flat-playlist", "--print", FMT, f"ytsearch{N}:{q}"],
                       capture_output=True, text=True)
    rows = []
    for line in r.stdout.splitlines():
        p = line.split("\t")
        if len(p) == 6:
            rows.append(dict(id=p[0], duration=None if p[1] == "NA" else float(p[1]), views=None if p[2] == "NA" else int(p[2]),
                             date=p[3], channel=p[4], title=p[5], query=q))
    return rows


if __name__ == "__main__":
    seen = {}
    with cf.ThreadPoolExecutor(6) as ex:
        for rows in ex.map(search, QUERIES):
            for r in rows:
                seen.setdefault(r["id"], r)
    with open(OUT, "w") as f:
        for r in seen.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(seen), "unique videos ->", OUT)
