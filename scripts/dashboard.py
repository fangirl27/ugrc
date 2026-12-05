"""Live dashboard (O5, D-091): the live simulator of O1 in a browser page, with buttons that trigger shocks.

    python scripts/dashboard.py [--port 8050]        then open http://localhost:8050

A link can open a ready-made demo, e.g. http://localhost:8050/?market=e3_regime_jump&path=0&days=1200&shock=600:vol:2
(run 1200 days, with a volatility shock x2 on day 600; several shocks are separated by commas).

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
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/plotly.min.js":
            self._send(200, PLOTLY_JS.read_bytes(), "application/javascript")
        elif path == "/api/config":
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
<html lang="en"><head><meta charset="utf-8"><title>ugrc-bench · live</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="/plotly.min.js"></script>
<style>
 :root{--bg:#f5f6f8;--card:#ffffff;--line:#e7e9ee;--text:#191919;--text2:#666666;--text3:#8a8f98;--accent:#257de0;
  --danger:#c93a3b;--radius:12px;--shadow:0 1px 2px rgba(16,24,40,.05),0 1px 3px rgba(16,24,40,.06)}
 *{box-sizing:border-box}
 body{font-family:"Segoe UI",system-ui,-apple-system,sans-serif;margin:0;color:var(--text);background:var(--bg);font-size:13px}
 header{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:14px 20px 10px}
 .brand h1{font-size:18px;margin:0;font-weight:650;letter-spacing:-.01em}
 .brand p{margin:2px 0 0;color:var(--text2);font-size:12.5px}
 .status{display:flex;align-items:center;gap:12px}
 .chip{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;background:var(--card);
  border:1px solid var(--line);color:var(--text2);font-size:12px;white-space:nowrap}
 .progress{width:180px}
 .progress .bar{height:6px;border-radius:99px;background:#e9ebef;overflow:hidden}
 .progress .bar i{display:block;height:100%;width:0;background:var(--accent);border-radius:99px;transition:width .2s}
 .progress span{display:block;font-size:12px;color:var(--text2);margin-top:4px;text-align:right;font-variant-numeric:tabular-nums}
 .controls{margin:0 20px;display:flex;flex-wrap:wrap;gap:10px}
 .group{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);
  padding:8px 12px;display:flex;align-items:center;gap:8px}
 .group .lbl{font-size:11px;font-weight:600;color:var(--text3);text-transform:uppercase;letter-spacing:.06em;margin-right:2px}
 select,input{font:inherit;padding:6px 8px;border:1px solid #d6d9e0;border-radius:8px;background:#fff;color:var(--text)}
 select:focus,input:focus,button:focus-visible{outline:2px solid #9dc8f7;outline-offset:1px}
 button{font:inherit;cursor:pointer;padding:6px 12px;border-radius:8px;border:1px solid #d6d9e0;background:#fff;color:var(--text);
  transition:background .12s,border-color .12s}
 button:hover{background:#f3f5f8}
 button.primary{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:600;min-width:84px}
 button.primary:hover{background:#1f6dc6}
 button.shock{border-color:#efc2c2;color:var(--danger);background:#fff}
 button.shock:hover{background:#fdf1f1}
 .seg{display:inline-flex;border:1px solid #d6d9e0;border-radius:8px;overflow:hidden}
 .seg button{border:0;border-radius:0;padding:6px 10px;color:var(--text2)}
 .seg button+button{border-left:1px solid #e3e6eb}
 .seg button.on{background:#eaf2fd;color:#1757ac;font-weight:600}
 .legend{margin:12px 20px 0;display:flex;flex-wrap:wrap;gap:6px}
 .legend button{display:inline-flex;align-items:center;gap:7px;padding:5px 11px;border-radius:999px;font-size:12.5px;color:var(--text)}
 .legend button.off{opacity:.38}
 .key{display:inline-block;width:16px;height:0;border-top:3px solid}
 .key.dash{border-top-style:dashed}
 main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:14px;padding:12px 20px 20px}
 .card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);padding:12px 14px}
 .card h2{font-size:13.5px;margin:0;font-weight:600}
 .card .sub{color:var(--text2);font-size:12px;margin:2px 0 4px}
 .plot{height:220px}
 .plot.tall{height:250px}
 .plot.small{height:170px}
 .charts{display:grid;gap:14px}
 .pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}
 aside{display:grid;gap:14px;align-content:start;min-width:0}
 .state{font-size:22px;font-weight:650;letter-spacing:-.01em;margin:4px 0 2px}
 .state small{font-size:12px;font-weight:400;color:var(--text2);display:block;margin-top:2px}
 table{border-collapse:collapse;width:100%;margin-top:6px;font-size:12.5px;table-layout:fixed}
 col.c1{width:46%} col.cn{width:18%}
 th{font-size:11px;font-weight:600;color:var(--text3);text-align:right;padding:4px 2px;text-transform:uppercase;letter-spacing:.04em}
 th:first-child{text-align:left}
 td{padding:6px 2px;border-top:1px solid #f0f1f4;font-variant-numeric:tabular-nums;text-align:right}
 td:first-child{text-align:left;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 tr.ref td{color:var(--text2)}
 .sw{display:inline-block;width:12px;height:3px;border-radius:2px;margin-right:7px;vertical-align:3px}
 .note{color:var(--text2);font-size:12px;line-height:1.45;margin:8px 0 0}
 #log{margin-top:6px;display:grid;gap:4px}
 #log div{display:flex;justify-content:space-between;padding:5px 8px;border-radius:8px;background:#f7f8fa;font-size:12px}
 #log span{color:var(--text2)}
 .empty{color:var(--text3);font-size:12px}
 @media (max-width:1100px){main{grid-template-columns:1fr}.pair{grid-template-columns:1fr}}
</style></head><body>
<header>
 <div class="brand"><h1>ugrc-bench · live market</h1>
  <p>A simulated market where the perfect decision is known. Watch the agents chase it, then shock the market.</p></div>
 <div class="status"><span class="chip" id="env">–</span>
  <div class="progress"><div class="bar"><i id="prog"></i></div><span id="day">Day 0</span></div></div>
</header>
<div class="controls">
 <div class="group"><span class="lbl">Market</span><select id="market"></select>
  <span class="lbl">Path</span><input id="path" type="number" value="0" min="0" style="width:72px">
  <button id="reset">New session</button></div>
 <div class="group"><button id="play" class="primary">▶ Play</button><button id="stepbtn">+1 day</button>
  <span class="lbl">Speed</span><div class="seg" id="speed"></div></div>
 <div class="group" id="shockbtns"><span class="lbl">Shock now</span></div>
 <div class="group"><span class="lbl">Custom</span><select id="ckind"><option>drift</option><option>vol</option><option>jump</option></select>
  <input id="cval" type="number" step="0.05" value="-0.2" style="width:76px"><button id="cgo" class="shock">Apply</button></div>
</div>
<div class="legend" id="legend"></div>
<main>
 <div class="charts">
  <div class="card"><h2>Price</h2><div class="sub">Grey bands: hidden bad times (bear). Red dotted lines: shocks.</div><div id="p_price" class="plot"></div></div>
  <div class="card"><h2>Allocation to the risky asset (π)</h2><div class="sub">0 = all cash, 1 = all in, 1.5 = borrowing to invest more. Black = the perfect decision.</div><div id="p_alloc" class="plot tall"></div></div>
  <div class="card"><h2>Distance from the perfect decision</h2><div class="sub">|π − π*|, 21-day average. Lower is better.</div><div id="p_err" class="plot"></div></div>
  <div class="pair">
   <div class="card"><h2>Disagreement between agents</h2><div class="sub">Standard deviation of the four learning agents' π.</div><div id="p_dis" class="plot small"></div></div>
   <div class="card"><h2>EW exposure</h2><div class="sub">π of the average of the four learning agents.</div><div id="p_ew" class="plot small"></div></div>
  </div>
 </div>
 <aside>
  <div class="card"><h2>Hidden state now</h2><div class="state" id="hidden">–</div>
   <div class="note">Only the full-information oracle can see this.</div></div>
  <div class="card"><h2>Leaderboard</h2>
   <table id="tbl"></table>
   <p class="note"><b>Wealth</b>: log wealth relative to the full-information oracle (0 = as good, below 0 = worse).
   <b>Dist.</b>: average |π − π*| so far. The oracles maximise <i>expected</i> growth, so on one path luck can put another player briefly ahead.</p></div>
  <div class="card"><h2>Shocks</h2><div id="log"><span class="empty">None yet. Use the red buttons.</span></div></div>
  <p class="note" style="padding:0 4px">Demonstration on dev paths. Settings are not tuned; nothing shown here is a research result (D-091).</p>
 </aside>
</main>
<script>
const COL={oracle_full:"#191919",oracle_matched:"#8a8f98",fixed_mix:"#c3c7ce",rolling_merton:"#257de0",trend:"#f47230",
 bocpd:"#00b894",hmm_online:"#f2a600",EW:"#ee7fac"};
const NAME={oracle_full:"Full-information oracle",oracle_matched:"Information-matched oracle",fixed_mix:"Fixed mix",
 rolling_merton:"Rolling Merton",trend:"Trend",bocpd:"BOCPD",hmm_online:"Online HMM",EW:"EW (average)"};
const SHORT={oracle_full:"Full-info oracle",oracle_matched:"Matched oracle",EW:"EW (average)"};
const WIDTH={oracle_full:2.6,oracle_matched:2,EW:2.4};
const SPEEDS=[["1 day",1],["1 week",5],["1 month",21],["3 months",63]];
let info=null,cfg=null,timer=null,D={},shocks=[],hidden=new Set(),speed=21;
const $=id=>document.getElementById(id);
const FONT={family:'"Segoe UI",system-ui,sans-serif',size:11.5,color:"#666666"};
function layout(extra){return Object.assign({margin:{l:46,r:10,t:6,b:26},paper_bgcolor:"#fff",plot_bgcolor:"#fff",font:FONT,
 showlegend:false,hovermode:"x unified",hoverlabel:{bgcolor:"#fff",bordercolor:"#e7e9ee",font:{color:"#191919",size:12}},
 xaxis:{gridcolor:"#f0f1f4",zeroline:false,showline:false,ticks:"",spikemode:"across",spikethickness:1,spikecolor:"#b8bcc4",spikedash:"solid"},
 yaxis:{gridcolor:"#f0f1f4",zeroline:false,showline:false,ticks:""},shapes:[]},extra||{});}
const CONF={displayModeBar:false,responsive:true};
async function api(p,b){const r=await fetch(p,{method:b===undefined?"GET":"POST",headers:{"Content-Type":"application/json"},
 body:b===undefined?undefined:JSON.stringify(b)});const j=await r.json();if(!r.ok)throw new Error(j.error);return j;}
function tr(p,dash){return {x:[],y:[],mode:"lines",name:NAME[p]||p,meta:p,visible:hidden.has(p)?"legendonly":true,
 hovertemplate:"%{y:.2f}<extra>"+(NAME[p]||p)+"</extra>",line:{color:COL[p]||"#555",dash:dash?"dash":"solid",width:WIDTH[p]||1.5}};}
const ALLOC=()=>info.policies, ERR=()=>[...info.agents,"EW","oracle_matched"];
function initPlots(){
 Plotly.newPlot("p_price",[{x:[],y:[],mode:"lines",line:{color:"#191919",width:1.6},hovertemplate:"%{y:.1f}<extra>price</extra>"}],
  layout({yaxis:{type:"log",gridcolor:"#f0f1f4",zeroline:false,ticks:""}}),CONF);
 Plotly.newPlot("p_alloc",ALLOC().map(p=>tr(p,p=="oracle_matched")),layout({yaxis:{range:[-0.06,1.58],gridcolor:"#f0f1f4",zeroline:false,ticks:""}}),CONF);
 Plotly.newPlot("p_err",ERR().map(p=>tr(p,p=="oracle_matched")),layout(),CONF);
 Plotly.newPlot("p_dis",[{x:[],y:[],mode:"lines",line:{color:"#6a4ce2",width:1.8},hovertemplate:"%{y:.3f}<extra>disagreement</extra>"}],layout(),CONF);
 Plotly.newPlot("p_ew",[{x:[],y:[],mode:"lines",line:{color:COL.EW,width:2},hovertemplate:"%{y:.2f}<extra>EW π</extra>"}],
  layout({yaxis:{range:[-0.06,1.58],gridcolor:"#f0f1f4",zeroline:false,ticks:""}}),CONF);
}
function buildLegend(){
 $("legend").innerHTML="";
 info.policies.forEach(p=>{const b=document.createElement("button");b.className=hidden.has(p)?"off":"";
  b.innerHTML=`<span class="key${p=="oracle_matched"?" dash":""}" style="border-color:${COL[p]}"></span>${NAME[p]}`;
  b.title="Click to hide or show";b.onclick=()=>{hidden.has(p)?hidden.delete(p):hidden.add(p);b.classList.toggle("off");applyVis();};
  $("legend").appendChild(b);});
}
function applyVis(){
 [["p_alloc",ALLOC()],["p_err",ERR()]].forEach(([id,list])=>
  Plotly.restyle(id,{visible:list.map(p=>hidden.has(p)?false:true)}));
}
function avg21(a){const o=[];let s=0;for(let i=0;i<a.length;i++){s+=a[i];if(i>=21)s-=a[i-21];o.push(s/Math.min(i+1,21));}return o;}
function shapes(){
 const out=[];
 if(info.states.length==2&&D.state.length){let s=null;
  for(let i=0;i<=D.state.length;i++){const bear=i<D.state.length&&D.state[i]==1;
   if(bear&&s===null)s=i; if(!bear&&s!==null){out.push({type:"rect",xref:"x",yref:"paper",x0:s,x1:i,y0:0,y1:1,
    fillcolor:"#e9ebef",opacity:.7,line:{width:0},layer:"below"});s=null;}}}
 shocks.forEach(x=>out.push({type:"line",xref:"x",yref:"paper",x0:x.day,x1:x.day,y0:0,y1:1,line:{color:"#c93a3b",width:1.2,dash:"dot"}}));
 return out;
}
async function reset(){
 stop();info=await api("/api/reset",{market:$("market").value,path:+$("path").value});
 D={t:[],price:[],pi:{},wealth:{},err:{},state:[]};info.policies.forEach(p=>{D.pi[p]=[];D.wealth[p]=[];D.err[p]=[];});
 shocks=[];$("log").innerHTML='<span class="empty">None yet. Use the red buttons.</span>';
 $("env").textContent=`${info.market} · ${info.environment} · path ${info.path}`;
 buildLegend();initPlots();render();
}
async function step(n){
 if(!info)return;const r=await api("/api/step",{n});
 D.t.push(...r.t);D.price.push(...r.price);D.state.push(...r.state);D.last=r;
 info.policies.forEach(p=>{D.pi[p].push(...r.pi[p]);D.wealth[p].push(...r.wealth[p]);
  r.pi[p].forEach((x,i)=>D.err[p].push(Math.abs(x-r.pi.oracle_full[i])));});
 const A=ALLOC(),E=ERR(),x1=r.t.map(x=>x+1);
 Plotly.extendTraces("p_price",{x:[x1],y:[r.price]},[0]);
 Plotly.extendTraces("p_alloc",{x:A.map(()=>r.t),y:A.map(p=>r.pi[p])},A.map((_,i)=>i));
 Plotly.restyle("p_err",{x:E.map(()=>D.t),y:E.map(p=>avg21(D.err[p]))});
 Plotly.extendTraces("p_dis",{x:[r.t],y:[r.disagreement]},[0]);
 Plotly.extendTraces("p_ew",{x:[r.t],y:[r.pi.EW]},[0]);
 const sh=shapes();Plotly.relayout("p_price",{shapes:sh});Plotly.relayout("p_alloc",{shapes:sh});
 ["p_err","p_dis","p_ew"].forEach(id=>Plotly.relayout(id,{shapes:sh.filter(s=>s.type=="line")}));
 render();if(r.done)stop();
}
function render(){
 const n=D.t.length;$("day").textContent=`Day ${n} of ${info.days}`;$("prog").style.width=(100*n/info.days)+"%";
 if(n&&D.last){const s=D.state[n-1],k=D.last.scale.slice(-1)[0],d=D.last.drift.slice(-1)[0];
  let extra=[];if(d)extra.push(`live drift ${d>0?"+":""}${d.toFixed(2)}`);if(k!=1)extra.push(`volatility ×${k.toFixed(2)}`);
  $("hidden").innerHTML=`${info.states[s]=="-"?"No hidden state":info.states[s]}<small>${extra.length?extra.join(" · "):(info.states[s]=="-"?"This market never changes on its own.":"&nbsp;")}</small>`;}
 else $("hidden").innerHTML="–<small>Press Play to start.</small>";
 const w0=n?Math.log(D.wealth.oracle_full[n-1]):0;
 const rows=info.policies.map(p=>({p,pi:n?D.pi[p][n-1]:NaN,w:n?Math.log(D.wealth[p][n-1])-w0:0,
  e:n?D.err[p].reduce((a,b)=>a+b,0)/n:NaN,ref:p.startsWith("oracle")}));
 rows.sort((a,b)=>(b.ref-a.ref)||(b.w-a.w));
 $("tbl").innerHTML="<colgroup><col class=c1><col class=cn><col class=cn><col class=cn></colgroup><tr><th>Player</th><th>π</th><th>Wealth</th><th>Dist.</th></tr>"+rows.map(r=>
  `<tr class="${r.ref?"ref":""}"><td><span class="sw" style="background:${COL[r.p]}"></span>${SHORT[r.p]||NAME[r.p]}</td>`+
  `<td>${isNaN(r.pi)?"–":r.pi.toFixed(2)}</td><td>${n?(r.w>=0?"+":"")+r.w.toFixed(3):"–"}</td>`+
  `<td>${r.p=="oracle_full"||isNaN(r.e)?"–":r.e.toFixed(3)}</td></tr>`).join("");
}
async function shock(kind,value){
 if(!info)return;const s=await api("/api/shock",{kind,value});shocks.push(s);
 const label={drift:"Drift",vol:"Volatility ×",jump:"Jump"}[s.kind];
 $("log").innerHTML=shocks.map(x=>`<div><b>${({drift:"Drift ",vol:"Volatility ×",jump:"Jump "})[x.kind]}${x.kind=="vol"?x.value:(x.value>0?"+":"")+x.value}</b><span>day ${x.day}</span></div>`).join("");
 const sh=shapes();Plotly.relayout("p_price",{shapes:sh});Plotly.relayout("p_alloc",{shapes:sh});
}
function play(){if(timer){stop();return;}$("play").textContent="❚❚ Pause";
 timer=setInterval(()=>{step(speed).catch(e=>{stop();alert(e.message);});},120);}
function stop(){if(timer)clearInterval(timer);timer=null;$("play").textContent="▶ Play";}
(async()=>{cfg=await api("/api/config");
 cfg.markets.forEach(m=>{const o=document.createElement("option");o.textContent=m;$("market").appendChild(o);});
 SPEEDS.forEach(([l,v])=>{const b=document.createElement("button");b.textContent=l;b.className=v==speed?"on":"";
  b.onclick=()=>{speed=v;[...$("speed").children].forEach(c=>c.classList.toggle("on",c===b));};$("speed").appendChild(b);});
 const NICE={drift_drop:"Drift drop",vol_spike:"Vol spike",crash:"Crash"};
 Object.entries(cfg.shocks).forEach(([k,s])=>{const b=document.createElement("button");b.className="shock";
  b.textContent=NICE[k]||k;b.title=`${s.kind} ${s.value}`;b.onclick=()=>shock(s.kind,s.value).catch(e=>alert(e.message));$("shockbtns").appendChild(b);});
 $("reset").onclick=reset;$("play").onclick=play;$("stepbtn").onclick=()=>step(1);
 $("market").onchange=reset;
 $("cgo").onclick=()=>shock($("ckind").value,+$("cval").value).catch(e=>alert(e.message));
 // ready-made demo: ?market=e3_regime_jump&path=0&days=1200&shock=600:vol:2,900:jump:-0.15
 const q=new URLSearchParams(location.search);
 if(q.get("market"))$("market").value=q.get("market"); if(q.get("path"))$("path").value=q.get("path");
 await reset();
 const days=Math.min(+(q.get("days")||0),info.days);
 const plan=(q.get("shock")||"").split(",").filter(Boolean).map(x=>x.split(":")).map(([d,k,v])=>({d:+d,k,v:+v})).sort((a,b)=>a.d-b.d);
 while(D.t.length<days){const due=plan.filter(x=>x.d==D.t.length);for(const x of due)await shock(x.k,x.v);
  const next=plan.find(x=>x.d>D.t.length);await step(Math.min(cfg.max_step,days-D.t.length,next?next.d-D.t.length:1e9));}
 document.body.dataset.ready="1";})();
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
