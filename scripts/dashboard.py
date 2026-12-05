"""Live dashboard (O5, D-091): the live simulator of O1 in a browser page, with buttons that trigger shocks.

    python scripts/dashboard.py [--port 8050]        then open http://localhost:8050

Runs on this computer only (Python's own HTTP server, bound to 127.0.0.1); the chart library is the installed Plotly
copy, so no internet is needed. Paths come from the dev split. A demonstration: nothing it shows is a result.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import plotly  # noqa: E402

from bench.live import LIVE, SHOCK_KINDS, LiveMarket  # noqa: E402

PLOTLY_JS = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
MAX_STEP = 252


class Session:
    """The one live market the page drives. All access goes through the lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.lm: LiveMarket | None = None
        self.market = None

    def reset(self, market: str, path: int) -> dict:
        if market not in LIVE["markets"]:
            raise ValueError(f"market must be one of {LIVE['markets']}")
        if not 0 <= path < 100000:
            raise ValueError("path must be between 0 and 99999")
        with self.lock:
            self.lm, self.market = LiveMarket.from_name(market, path), market
            return self.info()

    def info(self) -> dict:
        lm = self.lm
        return {"market": self.market, "path": lm.path, "environment": lm.cfg.environment, "days": lm.T,
                "policies": list(lm.rec.pi), "agents": list(lm.agents), "ensemble": list(lm.ensemble),
                "price0": lm.rec.price[0], "states": state_labels(lm)}

    def step(self, n: int) -> dict:
        n = max(1, min(int(n), MAX_STEP))
        with self.lock:
            lm = self.lm
            t0 = lm.t
            rows = lm.run(n)
            return {"t": [r["t"] for r in rows], "price": [r["price"] for r in rows],
                    "pi": {k: v[t0:] for k, v in lm.rec.pi.items()},
                    "wealth": {k: v[t0 + 1:] for k, v in lm.rec.wealth.items()},
                    "disagreement": [r["disagreement"] for r in rows], "state": lm.rec.state[t0:],
                    "drift": lm.rec.drift[t0:], "scale": lm.rec.scale[t0:], "done": lm.done}

    def shock(self, kind: str, value: float) -> dict:
        if kind not in SHOCK_KINDS:
            raise ValueError(f"kind must be one of {SHOCK_KINDS}")
        with self.lock:
            self.lm.shock(kind, value)
            return {"day": self.lm.t, "kind": kind, "value": float(value)}


def state_labels(lm: LiveMarket) -> list[str]:
    env, cfg = lm.cfg.environment, lm.cfg
    if env in ("E2", "E3"):
        return ["bull", "bear"]
    if env == "E4":
        return [f"vol {s:.0%}" for s in lm.states.s]
    return ["-"]


SESSION = Session()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):            # quiet
        pass

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/plotly.min.js":
            self._send(200, PLOTLY_JS.read_bytes(), "application/javascript")
        elif self.path == "/api/config":
            self._json({"markets": LIVE["markets"], "shocks": LIVE["shocks"], "max_step": MAX_STEP})
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/reset":
                self._json(SESSION.reset(str(body.get("market", LIVE["markets"][0])), int(body.get("path", 0))))
            elif SESSION.lm is None:
                self._json({"error": "reset first"}, 400)
            elif self.path == "/api/step":
                self._json(SESSION.step(body.get("n", 1)))
            elif self.path == "/api/shock":
                self._json(SESSION.shock(str(body["kind"]), float(body["value"])))
            else:
                self._send(404, b"not found", "text/plain")
        except (ValueError, KeyError, RuntimeError, json.JSONDecodeError) as e:
            self._json({"error": str(e)}, 400)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>ugrc-bench live</title>
<script src="/plotly.min.js"></script>
<style>
 body{font-family:"Segoe UI",system-ui,sans-serif;margin:0;color:#191919;background:#fafafa}
 header{padding:10px 16px;background:#fff;border-bottom:1px solid #e6e6e6;display:flex;flex-wrap:wrap;gap:10px;align-items:center}
 header h1{font-size:16px;margin:0 12px 0 0}
 select,input,button{font:inherit;font-size:13px;padding:4px 8px;border:1px solid #ccc;border-radius:4px;background:#fff}
 button{cursor:pointer} button.shock{border-color:#dc3c3d;color:#b03030}
 button.primary{background:#257de0;color:#fff;border-color:#257de0}
 .grp{display:flex;gap:6px;align-items:center;padding-right:10px;border-right:1px solid #eee}
 main{display:grid;grid-template-columns:1fr 290px;gap:10px;padding:10px}
 .plot{background:#fff;border:1px solid #e6e6e6;border-radius:6px;height:230px;margin-bottom:10px}
 aside{background:#fff;border:1px solid #e6e6e6;border-radius:6px;padding:10px 12px;font-size:13px;align-self:start}
 table{border-collapse:collapse;width:100%} td{padding:3px 2px;border-bottom:1px solid #f0f0f0}
 td.n{text-align:right;font-variant-numeric:tabular-nums}
 .sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
 .muted{color:#666} #log div{padding:2px 0}
</style></head><body>
<header>
 <h1>ugrc-bench live</h1>
 <div class="grp">Market <select id="market"></select> Path <input id="path" type="number" value="0" min="0" style="width:70px">
  <button id="reset">New session</button></div>
 <div class="grp"><button id="play" class="primary">Play</button>
  Speed <select id="speed"><option value="1">1 day</option><option value="5" selected>5 days</option>
  <option value="21">1 month</option><option value="63">3 months</option></select>/tick
  <button id="stepbtn">+1 day</button></div>
 <div class="grp" id="shockbtns">Shock now:</div>
 <div class="grp">Custom <select id="ckind"><option>drift</option><option>vol</option><option>jump</option></select>
  <input id="cval" type="number" step="0.05" value="-0.2" style="width:70px"><button id="cgo" class="shock">Apply</button></div>
</header>
<main><div>
 <div id="p_price" class="plot"></div><div id="p_alloc" class="plot"></div>
 <div id="p_err" class="plot"></div><div id="p_dis" class="plot"></div>
</div><aside>
 <div><b id="day">Day 0</b> <span class="muted" id="env"></span></div>
 <div class="muted" id="hidden" style="margin:4px 0 8px"></div>
 <table id="tbl"></table>
 <p class="muted" style="margin:8px 0 4px">Wealth relative to the full-information oracle (log, 0 = as good). Distance = mean |&pi; &minus; &pi;*| so far.</p>
 <b>Shocks</b><div id="log" class="muted">none yet</div>
 <p class="muted" style="font-size:12px">Demonstration on dev paths. Settings are not tuned; nothing here is a result (D-091).</p>
</aside></main>
<script>
const COL={oracle_full:"#191919",oracle_matched:"#888888",fixed_mix:"#b5b5b5",rolling_merton:"#257de0",
 trend:"#f47230",bocpd:"#00b894",hmm_online:"#8e5bd0",EW:"#d6336c"};
const NAME={oracle_full:"Full-information oracle",oracle_matched:"Information-matched oracle",fixed_mix:"Fixed mix",
 rolling_merton:"Rolling Merton",trend:"Trend",bocpd:"BOCPD",hmm_online:"Online HMM",EW:"EW (average)"};
let info=null, cfg=null, timer=null, D={}, shocks=[];
const L=(t)=>({margin:{l:52,r:12,t:28,b:28},title:{text:t,font:{size:13},x:0.01},paper_bgcolor:"#fff",plot_bgcolor:"#fff",
 xaxis:{gridcolor:"#eee",zeroline:false},yaxis:{gridcolor:"#eee",zeroline:false},showlegend:false,shapes:[]});
async function api(p,b){const r=await fetch(p,{method:b===undefined?"GET":"POST",headers:{"Content-Type":"application/json"},
 body:b===undefined?undefined:JSON.stringify(b)});const j=await r.json();if(!r.ok)throw new Error(j.error);return j;}
function line(name,dash,width){return {x:[],y:[],mode:"lines",name:NAME[name]||name,line:{color:COL[name]||"#555",dash:dash||"solid",width:width||1.4}};}
function initPlots(){
 const pol=info.policies, ag=info.agents;
 Plotly.newPlot("p_price",[{x:[],y:[],mode:"lines",line:{color:"#191919",width:1.3},name:"price"}],
  Object.assign(L("Price"),{yaxis:{type:"log",gridcolor:"#eee"}}),{displayModeBar:false,responsive:true});
 Plotly.newPlot("p_alloc",pol.map(p=>line(p,p=="oracle_matched"?"dash":"solid",p=="oracle_full"||p=="EW"?2.4:1.3)),
  Object.assign(L("Allocation to the risky asset (π)"),{showlegend:true,legend:{orientation:"h",y:-0.18,font:{size:11}},
  yaxis:{range:[-0.05,1.55],gridcolor:"#eee"},margin:{l:52,r:12,t:28,b:52}}),{displayModeBar:false,responsive:true});
 const ep=[...ag,"EW","oracle_matched"];
 Plotly.newPlot("p_err",ep.map(p=>line(p,p=="oracle_matched"?"dash":"solid",p=="EW"?2.2:1.3)),
  L("Distance from the full-information oracle |π − π*| (21-day average)"),{displayModeBar:false,responsive:true});
 Plotly.newPlot("p_dis",[{x:[],y:[],mode:"lines",name:"Disagreement",line:{color:"#f47230",width:1.6}},
  {x:[],y:[],mode:"lines",name:"EW exposure",yaxis:"y2",line:{color:"#d6336c",width:1.6}}],
  Object.assign(L("Disagreement between agents (std of π, left) and EW exposure (right)"),{showlegend:true,
  legend:{orientation:"h",y:1.13,x:0.55,font:{size:11}},yaxis2:{overlaying:"y",side:"right",range:[-0.05,1.55],showgrid:false}}),
  {displayModeBar:false,responsive:true});
}
function avg21(a){const o=[];let s=0;for(let i=0;i<a.length;i++){s+=a[i];if(i>=21)s-=a[i-21];o.push(s/Math.min(i+1,21));}return o;}
async function reset(){
 stop(); info=await api("/api/reset",{market:$("market").value,path:+$("path").value});
 D={t:[],price:[],pi:{},wealth:{},dis:[],err:{}}; info.policies.forEach(p=>{D.pi[p]=[];D.wealth[p]=[];D.err[p]=[];});
 shocks=[]; $("log").textContent="none yet"; $("env").textContent=`${info.market} · ${info.environment} · path ${info.path}`;
 initPlots(); render([]);
}
async function step(n){
 if(!info)return; const r=await api("/api/step",{n});
 const t0=D.t.length; D.t.push(...r.t); D.price.push(...r.price); D.dis.push(...r.disagreement); D.state=r.state; D.last=r;
 info.policies.forEach(p=>{D.pi[p].push(...r.pi[p]);D.wealth[p].push(...r.wealth[p]);
  r.pi[p].forEach((x,i)=>D.err[p].push(Math.abs(x-r.pi.oracle_full[i])));});
 const pol=info.policies, ep=[...info.agents,"EW","oracle_matched"];
 Plotly.extendTraces("p_price",{x:[r.t.map(x=>x+1)],y:[r.price]},[0]);
 Plotly.extendTraces("p_alloc",{x:pol.map(()=>r.t),y:pol.map(p=>r.pi[p])},pol.map((_,i)=>i));
 Plotly.restyle("p_err",{x:ep.map(()=>D.t),y:ep.map(p=>avg21(D.err[p]))});
 Plotly.extendTraces("p_dis",{x:[r.t,r.t],y:[r.disagreement,r.pi.EW]},[0,1]);
 render(r); if(r.done)stop();
}
function render(r){
 const n=D.t.length; $("day").textContent=`Day ${n} of ${info.days}`;
 if(n&&D.last){const s=D.last.state[D.last.state.length-1], k=D.last.scale.slice(-1)[0], d=D.last.drift.slice(-1)[0];
  $("hidden").textContent=`Hidden state now: ${info.states[s]}`+(d||k!=1?` · live drift ${d>=0?"+":""}${d.toFixed(2)}, vol ×${k.toFixed(2)}`:"");}
 const w0=n?Math.log(D.wealth.oracle_full[n-1]):0;
 $("tbl").innerHTML="<tr><td></td><td class=n>π now</td><td class=n>wealth</td><td class=n>distance</td></tr>"+
  info.policies.map(p=>{const pi=n?D.pi[p][n-1]:NaN, w=n?Math.log(D.wealth[p][n-1])-w0:0,
   e=n?D.err[p].reduce((a,b)=>a+b,0)/n:0;
   return `<tr><td><span class=sw style="background:${COL[p]}"></span>${NAME[p]}</td><td class=n>${isNaN(pi)?"–":pi.toFixed(2)}</td>`+
   `<td class=n>${w>=0?"+":""}${w.toFixed(3)}</td><td class=n>${p=="oracle_full"?"–":e.toFixed(3)}</td></tr>`;}).join("");
}
async function shock(kind,value,label){
 if(!info)return; const s=await api("/api/shock",{kind,value}); shocks.push(s);
 $("log").innerHTML=shocks.map(x=>`<div>day ${x.day}: ${x.kind} ${x.value>0?"+":""}${x.value}</div>`).join("");
 const sh=shocks.map(x=>({type:"line",xref:"x",yref:"paper",x0:x.day,x1:x.day,y0:0,y1:1,line:{color:"#dc3c3d",width:1,dash:"dot"}}));
 ["p_price","p_alloc","p_err","p_dis"].forEach(id=>Plotly.relayout(id,{shapes:sh}));
}
function play(){if(timer){stop();return;} $("play").textContent="Pause";
 timer=setInterval(()=>{step(+$("speed").value).catch(e=>{stop();alert(e.message);});},120);}
function stop(){if(timer)clearInterval(timer);timer=null;$("play").textContent="Play";}
const $=id=>document.getElementById(id);
(async()=>{cfg=await api("/api/config");
 cfg.markets.forEach(m=>{const o=document.createElement("option");o.textContent=m;$("market").appendChild(o);});
 Object.entries(cfg.shocks).forEach(([k,s])=>{const b=document.createElement("button");b.className="shock";
  b.textContent=k.replace("_"," ")+` (${s.kind} ${s.value})`;b.onclick=()=>shock(s.kind,s.value,k);$("shockbtns").appendChild(b);});
 $("reset").onclick=reset; $("play").onclick=play; $("stepbtn").onclick=()=>step(1);
 $("cgo").onclick=()=>shock($("ckind").value,+$("cval").value,"custom").catch(e=>alert(e.message));
 await reset();})();
</script></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8050)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"ugrc-bench live dashboard on http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
