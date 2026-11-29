"""Dataset statistics from segments.jsonl / videos.jsonl / download logs."""
import json, os, collections
S=[json.loads(l) for l in open('data/yt/segments.jsonl')]; V=[json.loads(l) for l in open('data/yt/videos.jsonl')]
raw=[f for f in os.listdir('data/yt/raw') if f.endswith('.mp4') and len(f)==15]
size=sum(os.path.getsize('data/yt/raw/'+f) for f in raw)/1e9
tot_dur=sum((v['dur'] or 0) for v in V)/3600
def hrs(rows): return sum(r['dur'] for r in rows)/3600
out=[]
sel=json.load(open('data/yt/selected.json'))
done=[l.split() for l in open('data/yt/logs/_done.txt')]
out.append(f"VIDEOS: selected {len(sel)}, downloaded {len(raw)} ({size:.1f} GB), failed {sum(1 for d in done if d[1]=='FAIL' and not os.path.exists('data/yt/raw/%s.mp4'%d[0]))}; labelled {len(V)} ({tot_dur:.1f} h of video)")
res=collections.Counter(v['res'] for v in V); out.append("resolutions: "+", ".join(f"{k}: {n}" for k,n in res.most_common(6)))
with_tank=[v for v in V if v['n_segments']>0]
out.append(f"videos containing at least one tank-arena segment: {len(with_tank)} of {len(V)}; tank-arena footage {hrs(S):.2f} h in {len(S)} segments (median segment {sorted(r['dur'] for r in S)[len(S)//2]:.0f} s)")
def by(key):
    c=collections.defaultdict(lambda:[0,0.0])
    for r in S: c[key(r)][0]+=1; c[key(r)][1]+=r['dur']/3600
    return sorted(c.items(),key=lambda kv:-kv[1][1])
out.append("\nBY ARENA / PLAYERS:"); [out.append(f"  {k[0]:<22} {k[1]}P  {n:4d} segments  {h:6.2f} h") for k,(n,h) in by(lambda r:(r['arena'],r['players']))]
out.append("\nBUTTON VISIBILITY BY ARENA (segments all-visible / total, hours all-visible / total):")
cal0=[r for r in S if r['buttons_expected']]
for ar in sorted({r['arena'] for r in cal0}, key=lambda a:-hrs([r for r in cal0 if r['arena']==a])):
    a=[r for r in cal0 if r['arena']==ar]; v=[r for r in a if r['all_buttons_visible']]
    out.append(f"  {ar:<28} {len(v):3d}/{len(a):3d} segments   {hrs(v):5.2f} / {hrs(a):5.2f} h")
out.append("\nBUTTON VISIBILITY TAG (all expected buttons found and visible in >=95% of frames):")
cal=[r for r in S if r['buttons_expected']]
ok=[r for r in cal if r['all_buttons_visible']]; bad=[r for r in cal if not r['all_buttons_visible']]
out.append(f"  calibrated segments {len(cal)}: ALL VISIBLE {len(ok)} ({hrs(ok):.2f} h), NOT all visible {len(bad)} ({hrs(bad):.2f} h)")
for lay in ('corner4','side6'):
    a=[r for r in cal if r['layout']==lay]
    if a: out.append(f"    layout {lay:<8}: {len(a)} segments, visible {sum(r['all_buttons_visible'] for r in a)} / not {sum(not r['all_buttons_visible'] for r in a)}  ({hrs([r for r in a if r['all_buttons_visible']]):.2f} h visible, {hrs([r for r in a if not r['all_buttons_visible']]):.2f} h not)")
nf=collections.Counter((r['buttons_found'],r['buttons_expected']) for r in bad); out.append("  not-visible breakdown (found/expected buttons): "+", ".join(f"{f}/{e}: {n}" for (f,e),n in sorted(nf.items())))
vf=[r['visible_frac'] for r in ok]; 
if vf: out.append(f"  among fully-visible segments: mean visible fraction {sum(vf)/len(vf):.3f}; mean fraction of button-frames pressed {sum(r['pressed_frac'] for r in ok)/len(ok):.3f}")
out.append("\nRESOLUTION x VISIBLE: "+", ".join(f"{k}: {sum(1 for r in ok if r['res']==k)}/{sum(1 for r in cal if r['res']==k)}" for k in res))
out.append("\nTOP CHANNELS by tank-arena hours: "+", ".join(f"{k} {h:.1f}h" for k,(n,h) in by(lambda r:r['channel'])[:6]))
t='\n'.join(out); open('data/yt/stats.txt','w').write(t); print(t)
