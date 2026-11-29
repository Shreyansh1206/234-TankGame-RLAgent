"""Exact game state from the modded game (tools/gamemod: exporter appended to objControl2vs2DM_Step_0).

The game writes one line per game step (30/s) to /data/data/com.ction.playergames/files/state.txt; we stream it with a
root `tail -F` over adb. Coordinates are GameMaker room px (1280x720 room, 0.1 m/px); `to_map` converts to the
1600x720 map frame the simulator / trained policy use (x stretched by 917/768, y unchanged).

Line format:  S|run_id|step|ms|M:S:frames|running|p1,p2,p3,p4|T;obj,x,y,rot,vx,vy,ammo,state,dead,rot_dir,engine,al2,al3,loading...|B;kind,x,y,vx,vy,rot...|C;type,x,y,rot...|K;x,y,rot...|P;x,y...|G;x,y,alarm0...
Tank state: 0 normal, 1 shield, 2 speed, 3 unlimited ammo. engine = button held. Barrel direction (room) = (-sin r, cos r), r = phy_rotation.
Teams: red = objTank2vs2red, objTankRed2vs2, objTankYellow2vs2 (score p1); blue = objTank2vs2blue, objTankBlue2vs2, objTankGreen2vs2 (score p2).
"""
import math, os, subprocess, threading, time

STATE_FILE = "/data/data/com.ction.playergames/files/state.txt"
# device-side follower that survives the exporter truncating the file every 10 s (toybox tail -f does not)
POLL = ("f={f}; n=$(stat -c %s $f 2>/dev/null || echo 0); while :; do s=$(stat -c %s $f 2>/dev/null || echo 0); "
        "if [ $s -lt $n ]; then n=0; fi; if [ $s -gt $n ]; then tail -c +$((n+1)) $f | head -c $((s-n)); n=$s; fi; sleep 0.005; done")
SX, OX = 917.0 / 768.0, 377.0 - 256.0 * 917.0 / 768.0          # map_x = SX * room_x + OX (from the 6 spawn points)
RED = ("objTankYellow2vs2", "objTank2vs2red", "objTankRed2vs2")       # spawn y order 191 / 359 / 527
BLUE = ("objTankBlue2vs2", "objTank2vs2blue", "objTankGreen2vs2")


def to_map(x, y): return SX * x + OX, y


def heading_map(r):
    """phy_rotation (deg) -> barrel heading in the map frame, degrees atan2(dy, dx) (y down), like sim.game6."""
    rr = math.radians(r); dx, dy = -math.sin(rr) * SX, math.cos(rr)
    return math.degrees(math.atan2(dy, dx))


def parse(line):
    """Section-tagged line (see exporter.gml): header fields, then |T |B |C |K |P |F |R |G sections in any order."""
    p = line.rstrip("\n").split("|")
    if len(p) < 8 or p[0] != "S": return None
    try:
        m, s, f = (int(v) for v in p[4].split(":"))
        d = dict(run=p[1], step=int(p[2]), ms=int(p[3]), time_left=m * 60 + s - (30 - f) / 30.0, running=p[5] == "1",
                 score=[int(v) for v in p[6].split(",")], tanks={}, shells=[], crates=[], bricks=[], palms=[], gates=[], flags={}, room=None)
        for sec in p[7:]:
            tag, items = sec[:1], sec.split(";")[1:]
            for e in items:
                v = e.split(",")
                if tag == "T":
                    d["tanks"][v[0]] = dict(x=float(v[1]), y=float(v[2]), rot=float(v[3]), vx=float(v[4]), vy=float(v[5]), ammo=int(float(v[6])),
                                            state=int(float(v[7])), dead=v[8] == "1", rot_dir=1 if v[9] == "1" else -1, held=v[10] == "1",
                                            reload=int(float(v[11])), power_t=int(float(v[12])))
                elif tag == "B": d["shells"].append(dict(kind=v[0], x=float(v[1]), y=float(v[2]), vx=float(v[3]), vy=float(v[4]), rot=float(v[5])))
                elif tag == "C": d["crates"].append(dict(type=int(v[0]), x=float(v[1]), y=float(v[2])))
                elif tag == "K": d["bricks"].append((float(v[0]), float(v[1]), float(v[2])))
                elif tag == "P": d["palms"].append((float(v[0]), float(v[1])))
                elif tag == "G": d["gates"].append((float(v[0]), float(v[1]), int(float(v[2]))))
                elif tag == "F": d["flags"][v[0]] = dict(x=float(v[1]), y=float(v[2]), owner=None if v[3] == "-1" else v[3])
                elif tag == "R": d["room"] = v[0]
        return d
    except (ValueError, IndexError):
        return None


class StateStream:
    """Background reader. The modded game connects to 127.0.0.1:7777 on the device; `adb reverse` forwards that to this
    host server. .latest = newest parsed state (or None); .recv_t = host time it arrived; .n = lines received."""
    def __init__(self, serial="emulator-5554", adb="tools/platform-tools/adb", port=7777, record=None):
        import socket
        self.latest = None; self.recv_t = 0.0; self.n = 0; self.port = port
        self.rec = None
        if record:                                             # raw exported lines (every step, both teams' button states) -> gzip
            import gzip; os.makedirs(os.path.dirname(record) or ".", exist_ok=True); self.rec = gzip.open(record, "at")
        subprocess.run([adb, "-s", serial, "reverse", f"tcp:{port}", f"tcp:{port}"], capture_output=True)
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM); self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port)); self.srv.listen(4)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try: conn, _ = self.srv.accept()
            except OSError: return
            threading.Thread(target=self._run, args=(conn,), daemon=True).start()   # a new round = a new connection

    def send_cmd(self, mask, bits):
        """In-game control (modded objControl2vs2DM Async/Begin Step): mask = tanks the agent controls, bits = keys down.
        bit order: 0 red-top O, 1 red-mid Z, 2 red-bottom U, 3 blue-top I, 4 blue-mid X, 5 blue-bottom P."""
        c = getattr(self, "conn", None)
        if c is None: return False
        try: c.sendall(bytes([mask & 63, bits & 63])); return True
        except OSError: return False

    def _run(self, conn):
        self.conn = conn
        buf = b""
        while True:
            try: chunk = conn.recv(65536)
            except OSError: break
            if not chunk: break
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                txt = line.decode("utf8", "replace"); d = parse(txt)
                if d:
                    self.latest, self.recv_t = d, time.time(); self.n += 1
                    if self.rec: self.rec.write(f"{self.recv_t:.3f}|{txt}\n")
        conn.close()

    def close(self):
        if self.rec:
            try: self.rec.close()
            except OSError: pass
        try: self.srv.close()
        except OSError: pass


if __name__ == "__main__":                   # quick latency / rate check
    s = StateStream(); t0 = time.time(); last = 0
    while time.time() - t0 < 10:
        time.sleep(1.0)
        d = s.latest
        if d: print(f"{s.n - last:3d} lines/s  step {d['step']}  t_left {d['time_left']:.1f}  score {d['score'][:2]}  tanks {len(d['tanks'])} shells {len(d['shells'])} crates {len(d['crates'])}")
        last = s.n
    s.close()
