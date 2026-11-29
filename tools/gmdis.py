"""Minimal GameMaker (bytecode 17) disassembler / expression printer for reading game rules from assets/game.droid.

usage: python tools/gmdis.py game.droid [name-substring ...]      -> prints matching code entries as pseudo-GML
Only aims at being readable (constants, assignments, calls, branches); not a full decompiler.
"""
import struct, sys

OPS = {0x07: "conv", 0x08: "*", 0x09: "/", 0x0A: "rem", 0x0B: "%", 0x0C: "+", 0x0D: "-", 0x0E: "&", 0x0F: "|", 0x10: "^",
       0x11: "neg", 0x12: "not", 0x13: "<<", 0x14: ">>", 0x15: "cmp", 0x45: "pop", 0x86: "dup", 0x9C: "ret", 0x9D: "exit",
       0x9E: "popz", 0xB6: "b", 0xB7: "bt", 0xB8: "bf", 0xBA: "pushenv", 0xBB: "popenv", 0xC0: "push", 0xC1: "pushloc",
       0xC2: "pushglb", 0xC3: "pushbltn", 0x84: "pushi", 0xD9: "call", 0x99: "callv", 0xFF: "break"}
CMP = {1: "<", 2: "<=", 3: "==", 4: "!=", 5: ">=", 6: ">"}
INST = {-1: "self", -2: "other", -3: "all", -4: "noone", -5: "global", -6: "builtin", -7: "local", -9: "stacktop", -15: "arg", -16: "static"}


class GM:
    def __init__(self, path):
        f = self.f = open(path, "rb").read(); self.ch = {}; p = 8
        while p < len(f):
            n = f[p:p + 4].decode(); sz = struct.unpack("<I", f[p + 4:p + 8])[0]; self.ch[n] = (p + 8, sz); p += 8 + sz
        s0, _ = self.ch["STRG"]; n = self.u32(s0); self.strings = [self.s(self.u32(s0 + 4 + 4 * i) + 4) for i in range(n)]
        self.varname = {}; self.funcname = {}
        v0, vsz = self.ch["VARI"]; q = v0 + 12
        while q + 20 <= v0 + vsz:
            nm, it, vid, occ, first = struct.unpack("<IiiIi", self.f[q:q + 20]); q += 20
            self._chain(first, occ, self.s(nm), self.varname)
        f0, _ = self.ch["FUNC"]; n = self.u32(f0); q = f0 + 4
        for i in range(n):
            nm, occ, first = struct.unpack("<IIi", self.f[q:q + 12]); q += 12
            a = first                                       # FUNC addresses point at the call's operand word
            for _ in range(occ):
                if a <= 0 or a >= len(self.f): break
                self.funcname[a - 4] = self.s(nm); nxt = self.u32(a) & 0x07FFFFFF
                if nxt == 0: break
                a += nxt
        o0, _ = self.ch["OBJT"]; n = self.u32(o0); self.objects = [self.s(self.u32(self.u32(o0 + 4 + 4 * i))) for i in range(n)]
        c0, _ = self.ch["CODE"]; n = self.u32(c0); self.code = {}
        for i in range(n):
            e = self.u32(c0 + 4 + 4 * i); nm, ln, lc, ac, rel, off = struct.unpack("<IIHHiI", self.f[e:e + 20])
            self.code[self.s(nm)] = (e + 12 + rel + off, ln - off if off < ln else ln, ac)

    def u32(self, p): return struct.unpack("<I", self.f[p:p + 4])[0]

    def s(self, ptr):
        ln = self.u32(ptr - 4); return self.f[ptr:ptr + ln].decode("utf8", "replace")

    def _chain(self, addr, occ, name, out):
        for _ in range(occ):
            if addr <= 0 or addr >= len(self.f): break
            out[addr] = name; nxt = self.u32(addr + 4) & 0x07FFFFFF
            if nxt == 0: break
            addr += nxt

    def disasm(self, name):
        start, ln, _ = self.code[name]; p = start; end = start + ln; out = []
        while p < end:
            w = self.u32(p); op = w >> 24; t1 = (w >> 16) & 0xF; t2 = (w >> 20) & 0xF; lo = w & 0xFFFF
            ins = dict(addr=p - start, op=OPS.get(op, hex(op)), t1=t1, t2=t2, lo=lo); size = 4
            if op in (0xC0, 0xC1, 0xC2, 0xC3):
                if t1 == 0: ins["val"] = struct.unpack("<d", self.f[p + 4:p + 12])[0]; size = 12
                elif t1 == 1: ins["val"] = struct.unpack("<f", self.f[p + 4:p + 8])[0]; size = 8
                elif t1 == 2: ins["val"] = struct.unpack("<i", self.f[p + 4:p + 8])[0]; size = 8
                elif t1 == 3: ins["val"] = struct.unpack("<q", self.f[p + 4:p + 12])[0]; size = 12
                elif t1 == 4: ins["val"] = bool(self.u32(p + 4)); size = 8
                elif t1 == 5:
                    inst = struct.unpack("<h", struct.pack("<H", lo))[0]
                    ins["val"] = f"{INST.get(inst, self.objects[inst] if 0 <= inst < len(self.objects) else 'obj%d' % inst)}.{self.varname.get(p, '?')}"; ins["vt"] = (self.u32(p + 4) >> 24) & 0xF8; size = 8
                elif t1 == 6: ins["val"] = repr(self.strings[self.u32(p + 4)]); size = 8
                elif t1 == 15: ins["val"] = struct.unpack("<h", struct.pack("<H", lo))[0]
            elif op == 0x84: ins["val"] = struct.unpack("<h", struct.pack("<H", lo))[0]
            elif op == 0x45:
                inst = struct.unpack("<h", struct.pack("<H", lo))[0]
                ins["val"] = f"{INST.get(inst, self.objects[inst] if 0 <= inst < len(self.objects) else 'obj%d' % inst)}.{self.varname.get(p, '?')}"; size = 8
            elif op == 0xD9: ins["val"] = self.funcname.get(p, "?"); ins["argc"] = lo; size = 8
            elif op in (0xB6, 0xB7, 0xB8):
                off = w & 0x7FFFFF
                if off & 0x400000: off -= 0x800000
                ins["val"] = p - start + off * 4
            elif op == 0x15: ins["val"] = CMP.get((w >> 8) & 0xFF, "?")
            elif op == 0xFF and t1 == 2: size = 8
            out.append(ins); p += size
        return out

    def pseudo(self, name):
        """Stack-machine -> readable lines."""
        st = []; lines = []
        for i in self.disasm(name):
            op, v = i["op"], i.get("val")
            if op in ("push", "pushloc", "pushglb", "pushbltn", "pushi"):
                if isinstance(v, str) and v.startswith("stacktop.") and st: st.append(f"{st.pop()}.{v[9:]}")
                elif isinstance(v, str) and i.get("vt") == 0 and st and i["t1"] == 5 and v.split(".")[0].startswith("obj") is False and False: st.append(v)
                else: st.append(str(round(v, 4) if isinstance(v, float) else v))
            elif op in ("*", "/", "+", "-", "%", "rem", "&", "|", "^", "<<", ">>"):
                b = st.pop() if st else "?"; a = st.pop() if st else "?"; st.append(f"({a} {op} {b})")
            elif op == "cmp":
                b = st.pop() if st else "?"; a = st.pop() if st else "?"; st.append(f"({a} {v} {b})")
            elif op in ("neg", "not"): st.append(f"{'-' if op == 'neg' else '!'}{st.pop() if st else '?'}")
            elif op == "conv": pass
            elif op == "dup": st.append(st[-1] if st else "?")
            elif op == "call":
                args = [st.pop() if st else "?" for _ in range(i["argc"])]; st.append(f"{v}({', '.join(args)})")
            elif op == "pop":
                val = st.pop() if st else "?"; lines.append(f"{i['addr']:5d}: {v} = {val}")
            elif op == "popz":
                if st: lines.append(f"{i['addr']:5d}: {st.pop()}")
            elif op in ("bt", "bf"): lines.append(f"{i['addr']:5d}: if {'!' if op == 'bf' else ''}{st.pop() if st else '?'} goto {v}")
            elif op == "b": lines.append(f"{i['addr']:5d}: goto {v}")
            elif op == "ret": lines.append(f"{i['addr']:5d}: return {st.pop() if st else ''}")
            elif op == "exit": lines.append(f"{i['addr']:5d}: exit")
            elif op == "pushenv": lines.append(f"{i['addr']:5d}: with ({st.pop() if st else '?'}) {{");
            elif op == "popenv": lines.append(f"{i['addr']:5d}: }}")
        return lines


if __name__ == "__main__":
    g = GM(sys.argv[1]); pats = sys.argv[2:]
    for nm in sorted(g.code):
        if not pats or any(p in nm for p in pats):
            print(f"===== {nm}"); print("\n".join(g.pseudo(nm)))
