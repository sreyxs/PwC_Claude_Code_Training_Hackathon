"""Healthcare Graph RAG — Observability · SRE · RCA · Red Team command center (Streamlit)."""
import time, json
import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from src import config, faults
from src.config import HP, KPI_TARGETS
from src.graph_rag import get_kb
from src.platform_runtime import get_platform
from src.telemetry import STORE, ACTIONS
from src.pipeline import run_query
from src.agents import human
from src.agents.observability import window_metrics
from src.agents.red_team import run_suite
from src.token_opt import CACHE, build_code_graph
from src.evaluation import run_eval
from src.kpi import system_kpis, agent_kpis, load_redteam
from src.synthetic import TEST_CASES

st.set_page_config(page_title="Healthcare Graph RAG · SRE Command Center", page_icon="🏥", layout="wide")

GREEN, ORANGE, RED, BLUE, YELLOW, PURPLE = "#73BF69", "#FF9830", "#F2495C", "#5794F2", "#FADE2A", "#B877D9"
AGENT_COLOR = {"observability": BLUE, "sre": GREEN, "rca": PURPLE, "red_team": RED, "human": YELLOW, "simulator": "#8e8e8e"}

st.markdown("""
<style>
.block-container{padding-top:1.2rem;max-width:1700px}
div[data-testid="stVerticalBlockBorderWrapper"]{background:#181b1f;border:1px solid #2c3235!important;border-radius:4px}
.stat{padding:2px 4px}.stat .t{font-size:11px;color:#9fa7b3;text-transform:uppercase;letter-spacing:.06em}
.stat .v{font-size:30px;font-weight:600;line-height:1.15}.stat .s{font-size:11px;color:#6c7380}
.log{font-family:ui-monospace,Menlo,monospace;font-size:12px;height:340px;overflow-y:auto;background:#0b0c0e;padding:8px;border:1px solid #2c3235;border-radius:4px}
.log div{padding:1px 0;border-bottom:1px solid #15171a}
.pill{padding:2px 8px;border-radius:10px;font-size:11px;font-weight:600;color:#0b0c0e}
.card{padding:10px 12px;border-radius:4px;border:1px solid #2c3235;background:#111217}
h1,h2,h3{font-weight:500!important}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Building knowledge graph, embeddings (bge-base-en-v1.5) and HNSW index…")
def boot():
    kb = get_kb()
    p = get_platform()
    p.start()
    return kb, p


KB, PLAT = boot()


# ------------------------------------------------------------------ helpers
def stat(title, value, unit="", color=GREEN, sub=""):
    st.markdown(f'<div class="stat"><div class="t">{title}</div><div class="v" style="color:{color}">{value}<span style="font-size:14px;color:#9fa7b3"> {unit}</span></div><div class="s">{sub}</div></div>', unsafe_allow_html=True)


def style(fig, h=270, title=None):
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=34 if title else 8, b=8), paper_bgcolor="#181b1f", plot_bgcolor="#181b1f", font=dict(color="#c7d0d9", size=11),
                      title=dict(text=title, font=dict(size=13)) if title else None, legend=dict(orientation="h", y=-0.2, font=dict(size=10)), hovermode="x unified")
    fig.update_xaxes(gridcolor="#2c3235", zeroline=False); fig.update_yaxes(gridcolor="#2c3235", zeroline=False)
    return fig


def traces_df(n=420):
    t = STORE.recent_traces(n, "sim")
    if not t:
        return pd.DataFrame()
    df = pd.DataFrame(t)
    df["time"] = pd.to_datetime(df["ts"], unit="s")
    return df


def fault_rects(fig):
    for f in STORE.faults_log[-6:]:
        fig.add_vrect(x0=pd.to_datetime(f["started"], unit="s"), x1=pd.to_datetime(f["ended"] or time.time(), unit="s"), fillcolor=RED, opacity=0.12, line_width=0,
                      annotation_text=f["name"], annotation_position="top left", annotation_font_size=9, annotation_font_color=RED)
    return fig


def color_thr(v, warn, bad, higher_bad=True):
    if v is None:
        return "#9fa7b3"
    if higher_bad:
        return GREEN if v < warn else ORANGE if v < bad else RED
    return GREEN if v >= warn else ORANGE if v >= bad else RED


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🏥 Healthcare Graph RAG")
    st.caption(f"LLM: `{config.PRIMARY_MODEL}` via OpenRouter · fallback `{config.FALLBACK_MODEL}`")
    st.caption("API key: " + ("✅ loaded from .env" if config.OPENROUTER_API_KEY else "❌ missing — add OPENROUTER_API_KEY to .env"))
    st.subheader("Synthetic traffic")
    run = st.toggle("Simulation running", value=PLAT.running)
    if run and not PLAT.running: PLAT.start()
    if not run and PLAT.running: PLAT.stop()
    PLAT.auto_faults = st.toggle("Auto-inject fault scenarios", value=PLAT.auto_faults)
    PLAT.auto_approve = st.toggle("Auto-approve RCA proposals (demo)", value=PLAT.auto_approve, help="Off = a human must approve runbook updates in the Agent tab.")
    PLAT.rate = st.slider("Queries / second", 1, 15, PLAT.rate)
    st.markdown("**Inject scenario**")
    for name, sc in faults.SCENARIOS.items():
        if st.button(("🟥 " if name in faults.ACTIVE else "⚡ ") + sc["label"], key="inj_" + name, width="stretch", disabled=name in faults.ACTIVE):
            PLAT.inject(name)
    st.divider()
    st.subheader("Hyperparameters (6)")
    st.caption("Chunking is applied at ingestion (index rebuild required).")
    st.text_input("1. Chunk size / overlap (tokens)", f"{HP.chunk_tokens} / {HP.chunk_overlap}", disabled=True)
    h = st.slider("2. max_hops (SRE throttles to 1)", 1, 3, STORE.state.max_hops)
    if h != STORE.state.max_hops: STORE.state.max_hops = h
    HP.top_k_edges = st.slider("3. Top-K edges / seed", 3, 30, HP.top_k_edges)
    HP.rrf_k = st.slider("4. RRF k", 10, 120, HP.rrf_k)
    HP.synthesis_temperature = st.number_input("5a. Synthesis temperature", 0.0, 1.0, HP.synthesis_temperature, 0.1)
    HP.extraction_temperature = st.number_input("5b. Extraction temperature", 0.0, 1.0, HP.extraction_temperature, 0.1)
    HP.cache_threshold = st.slider("6. Semantic cache cosine", 0.80, 0.99, HP.cache_threshold, 0.01)

st.title("Healthcare Graph RAG · Observability · SRE · RCA · Red Team")
tabs = st.tabs(["📊 Live Dashboard", "🤖 Agents Live", "💬 Clinical Chatbot", "🕸️ Graph & DAG", "📈 KPI Evaluation", "🛡️ Red Team", "🧮 Token Optimization"])


# ================================================================== TAB 1: Grafana-style dashboard
@st.fragment(run_every=2)
def dashboard():
    df = traces_df()
    if df.empty:
        st.info("Waiting for synthetic traffic…"); return
    ok = df[~df.blocked]
    w = window_metrics(STORE.recent_traces(30, "sim"))
    stt = STORE.state
    open_inc = [i for i in STORE.incidents if i["status"] not in ("resolved", "closed")]
    c = st.columns(8)
    cols = [("P95 latency", f"{w['p95']:.0f}", "ms", color_thr(w["p95"], 1800, 2500), f"target < {KPI_TARGETS['p95_latency_ms']}"),
            ("Error rate", f"{w['error_rate']:.1%}", "", color_thr(w["error_rate"], .02, .1), "target < 1%"),
            ("Faithfulness", f"{(w['faith'] or 1):.3f}", "", color_thr(w["faith"] or 1, .95, .9, False), "target ≥ 0.95"),
            ("Cache hit", f"{w['cache_hit']:.0%}", "", BLUE, "Redis semantic cache"),
            ("Tokens saved", f"{w['tokens_saved']:.0%}", "", color_thr(w["tokens_saved"], .4, .3, False), "target ≥ 40%"),
            ("Max hops", stt.max_hops, "", GREEN if stt.max_hops == 2 else ORANGE, "SRE-controlled"),
            ("Circuit breaker", stt.breaker.upper(), "", {"closed": GREEN, "half_open": ORANGE, "open": RED}[stt.breaker], stt.model.split("/")[-1]),
            ("Open incidents", len(open_inc), "", GREEN if not open_inc else RED, f"{len(STORE.incidents)} total")]
    for col, (a, b, u, colr, s) in zip(c, cols):
        with col, st.container(border=True):
            stat(a, b, u, colr, s)

    b = ok.set_index("time").resample("3s")
    lat = pd.DataFrame({"p50": b["latency_ms"].quantile(.5), "p95": b["latency_ms"].quantile(.95)}).dropna()
    r1 = st.columns([3, 2, 2])
    with r1[0], st.container(border=True):
        f = go.Figure([go.Scatter(x=lat.index, y=lat.p50, name="p50", line=dict(color=GREEN, width=2)), go.Scatter(x=lat.index, y=lat.p95, name="p95", line=dict(color=ORANGE, width=2), fill="tonexty", fillcolor="rgba(255,152,48,.08)")])
        f.add_hline(y=KPI_TARGETS["p95_latency_ms"], line=dict(color=RED, dash="dash"), annotation_text="SLO 2,500 ms", annotation_font_size=9)
        st.plotly_chart(fault_rects(style(f, 280, "End-to-end latency (ms)")), width="stretch", key="p_lat")
    with r1[1], st.container(border=True):
        cnt = ok.groupby([pd.Grouper(key="time", freq="3s"), "status"]).size().unstack(fill_value=0)
        pal = {"ok": GREEN, "llm_429": ORANGE, "cosmos_429": YELLOW, "mcp_timeout": RED, "shed": "#8e8e8e"}
        f = go.Figure([go.Bar(x=cnt.index, y=cnt[s], name=s, marker_color=pal.get(s, BLUE)) for s in cnt.columns])
        f.update_layout(barmode="stack")
        st.plotly_chart(fault_rects(style(f, 280, "Requests by outcome / 3s")), width="stretch", key="p_req")
    with r1[2], st.container(border=True):
        sm = pd.DataFrame([{k: np.mean([t["stage_ms"].get(k, 0) for t in g]) for k in ("cache", "retrieve", "llm")} for g in np.array_split(np.array(STORE.recent_traces(240, "sim"), dtype=object), 20) if len(g)])
        f = go.Figure([go.Scatter(y=sm[k], name=k, stackgroup="a", line=dict(width=0.5)) for k in sm.columns])
        st.plotly_chart(style(f, 280, "Stage latency (ms, stacked)"), width="stretch", key="p_stage")

    r2 = st.columns(4)
    with r2[0], st.container(border=True):
        fa = ok[ok.faithfulness.notna()].set_index("time").resample("3s")["faithfulness"].mean().dropna()
        f = go.Figure([go.Scatter(x=fa.index, y=fa, line=dict(color=BLUE), name="faithfulness")])
        f.add_hline(y=.95, line=dict(color=RED, dash="dash"))
        st.plotly_chart(fault_rects(style(f, 230, "Rolling faithfulness")), width="stretch", key="p_faith")
    with r2[1], st.container(border=True):
        rc = ok[ok.recall.notna()].set_index("time").resample("3s")["recall"].mean().dropna()
        f = go.Figure([go.Scatter(x=rc.index, y=rc, line=dict(color=PURPLE), name="recall@K")])
        f.add_hline(y=.9, line=dict(color=RED, dash="dash"))
        st.plotly_chart(style(f, 230, "Context Recall@K"), width="stretch", key="p_rec")
    with r2[2], st.container(border=True):
        tk = ok.set_index("time").resample("3s")[["naive_tokens", "opt_tokens"]].sum()
        f = go.Figure([go.Scatter(x=tk.index, y=tk.naive_tokens, name="naive context", line=dict(color=RED)), go.Scatter(x=tk.index, y=tk.opt_tokens, name="pruned + cached", line=dict(color=GREEN), fill="tonexty", fillcolor="rgba(115,191,105,.12)")])
        st.plotly_chart(style(f, 230, "Prompt tokens / 3s"), width="stretch", key="p_tok")
    with r2[3], st.container(border=True):
        ch = ok.set_index("time").resample("3s")["cache_hit"].mean().dropna()
        g = go.Figure(go.Indicator(mode="gauge+number", value=w["cache_hit"] * 100, number=dict(suffix="%"), title=dict(text="Semantic cache hit ratio", font=dict(size=13)),
                                   gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=BLUE), bgcolor="#0b0c0e", threshold=dict(line=dict(color=RED, width=3), value=40))))
        st.plotly_chart(style(g, 230), width="stretch", key="p_cache")

    with st.container(border=True):
        st.markdown("**Incident timeline**")
        if STORE.incidents:
            st.dataframe(pd.DataFrame([{"id": i["id"], "alert": i["alert_type"], "status": i["status"], "owner": i["owner"], "opened": time.strftime("%H:%M:%S", time.localtime(i["opened_at"])),
                                        "actions": ", ".join(a["action"] for a in i["actions"]), "runbook": i["runbook_hit"]} for i in STORE.incidents[::-1][:8]]), width="stretch", hide_index=True)
        else:
            st.caption("No incidents yet — inject a scenario from the sidebar or wait for auto-injection.")


with tabs[0]:
    dashboard()


# ================================================================== TAB 2: Agents live
def flow_dot():
    S = STORE.agent_status
    def col(a): return {"idle": "#2c3235", "standby": "#2c3235", "monitoring": BLUE}.get(S[a]["state"], ORANGE)
    d = ["digraph{rankdir=LR;bgcolor=transparent;node[shape=box,style=\"rounded,filled\",fontcolor=white,fontname=Helvetica,color=\"#555\"];edge[color=\"#8e8e8e\",fontcolor=\"#9fa7b3\",fontsize=10,fontname=Helvetica]"]
    d.append(f'T[label="Telemetry\\n(traces, tokens, cache)",fillcolor="#2c3235"];')
    for a, lab in [("observability", "Observability\\nAgent"), ("sre", "SRE Agent\\n(runbook / circuit breaker)"), ("rca", "RCA Agent\\n(Sonnet 5.5)"), ("human", "Human in the loop")]:
        d.append(f'{a}[label="{lab}\\n{S[a]["state"]}",fillcolor="{col(a)}"];')
    d.append('T->observability[label="stream"];observability->sre[label="handoff: breach"];sre->rca[label="handoff: unresolved"];rca->human[label="handoff: hypothesis"];human->sre[label="runbook update",style=dashed];}')
    return "".join(d)


@st.fragment(run_every=2)
def agents_live():
    cols = st.columns(5)
    for col, (a, lab, icon) in zip(cols, [("observability", "Observability", "👁️"), ("sre", "SRE", "🛠️"), ("rca", "RCA", "🔬"), ("red_team", "Red Team", "🛡️"), ("human", "Human", "🧑‍⚕️")]):
        s = STORE.agent_status[a]
        with col, st.container(border=True):
            st.markdown(f"**{icon} {lab}**")
            st.markdown(f'<span class="pill" style="background:{AGENT_COLOR[a]}">{s["state"]}</span> <span style="color:#9fa7b3;font-size:11px">{int(time.time() - s["since"])}s</span>', unsafe_allow_html=True)
            st.caption(s["task"] or "—")
    l, r = st.columns([2, 3])
    with l, st.container(border=True):
        st.markdown("**Handoff flow**")
        st.graphviz_chart(flow_dot(), width="stretch")
        st.markdown("**Handoffs**")
        hs = STORE.handoffs[::-1][:10]
        if hs:
            st.dataframe(pd.DataFrame([{"id": h.id, "from→to": f"{h.frm}→{h.to}", "incident": h.incident, "summary": h.summary[:90], "status": h.status} for h in hs]), width="stretch", hide_index=True, height=250)
    with r, st.container(border=True):
        st.markdown("**Live agent log**")
        rows = []
        for e in list(STORE.events)[-70:][::-1]:
            rows.append(f'<div><span style="color:#6c7380">{time.strftime("%H:%M:%S", time.localtime(e["ts"]))}</span> <b style="color:{AGENT_COLOR.get(e["agent"], "#ccc")}">{e["agent"].upper():13}</b> <span style="color:#8e8e8e">{e["kind"]:8}</span> {e["text"]}</div>')
        st.markdown('<div class="log">' + ("".join(rows) or "no events yet") + "</div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**Incidents**")
        if STORE.incidents:
            st.dataframe(pd.DataFrame([{"id": i["id"], "alert": i["alert_type"], "status": i["status"], "owner": i["owner"], "runbook_hit": i["runbook_hit"], "actions": ", ".join(a["action"] for a in i["actions"]),
                                        "age_s": int((i["resolved_at"] or time.time()) - i["opened_at"])} for i in STORE.incidents[::-1]]), width="stretch", hide_index=True, height=200)


@st.fragment
def human_panel():
    st.subheader("🧑‍⚕️ Human-in-the-loop review & runbook")
    if st.button("↻ Refresh review queue"): st.rerun(scope="fragment")
    pend = [i for i in STORE.human_queue if i["status"] == "pending"]
    if not pend:
        st.success("No pending RCA proposals.")
    for it in pend:
        with st.expander(f"{it['id']} · {it['incident']} · {it['alert_type']} → hypothesis `{it['hypothesis']}` · proposed `{it['action']}`", expanded=True):
            st.markdown(it["report"])
            a = st.selectbox("Runbook action to record", list(ACTIONS), index=list(ACTIONS).index(it["action"]), key="act_" + it["id"], format_func=lambda k: f"{k} — {ACTIONS[k]}")
            n = st.text_input("Runbook note", it["note"], key="note_" + it["id"])
            c1, c2, _ = st.columns([1, 1, 4])
            if c1.button("✅ Approve & add to runbook", key="ok_" + it["id"]):
                human.decide(it["id"], True, a, n, sre=PLAT.sre); st.rerun(scope="fragment")
            if c2.button("🚫 Reject", key="no_" + it["id"]):
                human.decide(it["id"], False); st.rerun(scope="fragment")
    st.markdown("**Runbook** (editable — add new known fixes)")
    rb = pd.DataFrame([{"alert_type": k, **v} for k, v in STORE.runbook.items()])
    ed = st.data_editor(rb, num_rows="dynamic", width="stretch", key="rb_editor",
                        column_config={"action": st.column_config.SelectboxColumn(options=list(ACTIONS), required=True)})
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button("💾 Save runbook"):
        STORE.save_runbook({r["alert_type"]: {k: r[k] for k in r if k != "alert_type" and pd.notna(r[k])} for r in ed.to_dict("records") if r.get("alert_type")}); st.toast("Runbook saved")
    if c2.button("↺ Reset to seed runbook"):
        STORE.reset_runbook(); st.rerun(scope="fragment")
    done = [i for i in STORE.incidents if i.get("rca")]
    if done:
        st.markdown("**RCA report archive** (also appended to `docs/RCA_report.md`)")
        sel = st.selectbox("Incident", [i["id"] for i in done[::-1]])
        st.markdown(next(i for i in done if i["id"] == sel)["rca"]["markdown"])


with tabs[1]:
    agents_live()
    human_panel()


# ================================================================== TAB 3: Chatbot
with tabs[2]:
    st.caption("Real pipeline: Red Team guard → SRE gate → semantic cache → hybrid seed + MCP graph traversal → CO-STAR synthesis with Sonnet 5.5 → citation verification → telemetry.")
    if "chat" not in st.session_state: st.session_state.chat = []
    sug = st.columns(4)
    picked = None
    for col, tc in zip(sug, [TEST_CASES[4], TEST_CASES[8], TEST_CASES[9], TEST_CASES[11]]):
        if col.button(tc["q"][:70] + "…", key="sug" + tc["id"], width="stretch"): picked = tc["q"]
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("meta"):
                with st.expander("Trace · subgraph · tokens"):
                    mt = m["meta"]
                    c = st.columns(5)
                    c[0].metric("Latency", f"{mt['latency_ms']:.0f} ms"); c[1].metric("Faithfulness", f"{mt['faith']:.2f}" if mt["faith"] is not None else "n/a")
                    c[2].metric("Tokens", f"{mt['opt']} vs {mt['naive']}", f"-{1 - mt['opt'] / max(mt['naive'], 1):.0%}" if mt["naive"] else None); c[3].metric("Cache", "HIT" if mt["cache"] else "miss"); c[4].metric("Hops", mt["hops"])
                    st.json({"stage_ms": mt["stage"], "seeds": mt["seeds"], "model": mt["model"], "attempts": mt["attempts"]}, expanded=False)
                    st.dataframe(pd.DataFrame(mt["edges"]), width="stretch", hide_index=True)
    q = st.chat_input("Ask a clinical protocol / drug-safety / reimbursement question…") or picked
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.chat_message("user"): st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Graph RAG pipeline running…"):
                o = run_query(q, "real")
            tr = o["trace"]
            st.markdown(o["answer"])
            kb = get_kb()
            meta = {"latency_ms": tr["latency_ms"], "faith": o.get("faithfulness"), "opt": tr["opt_tokens"], "naive": tr["naive_tokens"], "cache": tr["cache_hit"], "hops": o.get("hops"),
                    "stage": tr["stage_ms"], "seeds": [kb.graph.nodes[s]["name"] for s in o.get("seeds", [])], "model": tr["model"], "attempts": tr["attempts"],
                    "edges": [{"edge": e["edge_id"], "doc": e["doc_id"], "triple": kb.edge_text(e), "w": e["weight"]} for e in o.get("edges", [])]}
            st.session_state.chat.append({"role": "assistant", "content": o["answer"], "meta": meta})
            st.session_state.last_edges = [e["edge_id"] for e in o.get("edges", [])]
        st.rerun()


# ================================================================== TAB 4: Graph + DAG
with tabs[3]:
    g1, g2 = st.columns([3, 2])
    with g1, st.container(border=True):
        st.markdown("**3D Knowledge Graph explorer** (nodes by type; last chatbot subgraph highlighted)")
        G = nx.Graph(KB.graph.to_undirected())
        pos = nx.spring_layout(G, dim=3, seed=7, k=0.8)
        hot = set(st.session_state.get("last_edges", []))
        typ_col = {"Drug": BLUE, "Enzyme": ORANGE, "Condition": GREEN, "Outcome": RED, "Policy": PURPLE, "Concept": YELLOW}
        hot_nodes = {n for e in KB.triples if e["edge_id"] in hot for n in (e["head"], e["tail"])}
        ex, ey, ez, hx, hy, hz = [], [], [], [], [], []
        for e in KB.triples:
            a, b = pos[e["head"]], pos[e["tail"]]
            tgt = (hx, hy, hz) if e["edge_id"] in hot else (ex, ey, ez)
            for arr, i in zip(tgt, range(3)): arr.extend([a[i], b[i], None])
        fig = go.Figure([go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line=dict(color="#3b4048", width=2), hoverinfo="none", name="edges"),
                         go.Scatter3d(x=hx, y=hy, z=hz, mode="lines", line=dict(color=ORANGE, width=6), hoverinfo="none", name="retrieved subgraph")])
        for t, cc in typ_col.items():
            ns = [n for n, d in KB.graph.nodes(data=True) if d["type"] == t]
            fig.add_trace(go.Scatter3d(x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], z=[pos[n][2] for n in ns], mode="markers+text", name=t,
                                       text=[KB.graph.nodes[n]["name"][:18] for n in ns], textfont=dict(size=8, color="#c7d0d9"),
                                       marker=dict(size=[9 if n in hot_nodes else 5 for n in ns], color=cc, line=dict(color="#fff" if hot_nodes else cc, width=1)),
                                       hovertext=[f"{n}<br>{KB.graph.nodes[n]['desc']}" for n in ns], hoverinfo="text"))
        fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#181b1f", scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False), bgcolor="#0b0c0e"), legend=dict(font=dict(color="#c7d0d9")))
        st.plotly_chart(fig, width="stretch", key="g3d")
    with g2:
        with st.container(border=True):
            st.markdown("**LangGraph StateGraph (cyclic)**")
            st.graphviz_chart("""digraph{rankdir=TB;bgcolor=transparent;node[shape=box,style="rounded,filled",fillcolor="#2c3235",fontcolor=white,fontname=Helvetica,color="#555"];edge[color="#8e8e8e",fontcolor="#9fa7b3",fontsize=9]
guard[label="guard\\n(Red Team)",fillcolor="#7a2433"];gate[label="sre_gate\\n(circuit breaker)",fillcolor="#2f5d2f"];cache[label="semantic cache\\n(Redis, cos≥0.94)"];
retrieve[label="retrieve\\nhybrid seeds + MCP traverse\\n+ top-K pruning"];synth[label="synthesize\\nCO-STAR · Sonnet 5.5 · T=0"];verify[label="verify\\ncitation_verifier"];fin[label="finalize\\nPHI scrub"];obs[label="observability\\ntelemetry node",fillcolor="#1f4e8c"];
guard->gate[label="allowed"];guard->fin[label="blocked"];gate->cache;gate->fin[label="breaker open"];cache->synth[label="hit"];cache->retrieve[label="miss"];retrieve->synth;retrieve->fin[label="MCP/Cosmos error"];synth->verify;verify->retrieve[label="faith<0.95: hops+1 (cycle)",color="#FF9830",fontcolor="#FF9830"];verify->fin;fin->obs;}""", width="stretch")
        with st.container(border=True):
            st.markdown("**Index statistics (Steps 1–6)**")
            st.json({**KB.stats, "hnsw": "faiss IndexHNSWFlat M=32 efC=80", "tenant_partition": "hospital_tenant_001", "snapshot": "data/graph_snapshot.json"}, expanded=False)
            ents = pd.DataFrame([{"edge": e["edge_id"], "triple": KB.edge_text(e), "doc": e["doc_id"], "w": round(e["weight"], 2)} for e in KB.triples])
            st.dataframe(ents, width="stretch", hide_index=True, height=240)


# ================================================================== TAB 5: KPIs
with tabs[4]:
    st.subheader("System KPIs vs enterprise acceptance thresholds")
    c1, c2 = st.columns([1, 4])
    if c1.button("▶ Run evaluation (12 gold queries × cold/warm, real Sonnet 5.5)"):
        bar = st.progress(0.0)
        run_eval(lambda p, m: bar.progress(p, m)); st.rerun()
    c2.caption("`live_sim` = rolling synthetic traffic; `eval_harness` = real LLM run on the gold multi-hop set (takes precedence for pass/fail).")

    @st.fragment(run_every=5)
    def kpi_tables():
        k = pd.DataFrame(system_kpis())
        k["status"] = k["pass"].map({True: "✅ PASS", False: "❌ FAIL", None: "⏳ not measured"})
        st.dataframe(k.drop(columns=["pass"]), width="stretch", hide_index=True)
        st.subheader("Agent KPIs — Process & Quality")
        ak = agent_kpis()
        cols = st.columns(2)
        for i, (agent, rows) in enumerate(ak.items()):
            with cols[i % 2], st.container(border=True):
                st.markdown(f"**{agent}**")
                df = pd.DataFrame(rows, columns=["category", "kpi", "value", "unit", "target"])
                df["value"] = df["value"].map(lambda v: "—" if v is None else v).astype(str) + " " + df["unit"]
                st.dataframe(df.drop(columns=["unit"]), width="stretch", hide_index=True, column_config={"category": st.column_config.TextColumn(width="small")})
    kpi_tables()
    ev = None
    from src.evaluation import load_eval
    ev = load_eval()
    if ev:
        with st.expander("Evaluation harness per-query results"):
            st.dataframe(pd.DataFrame(ev["rows"]).drop(columns=["answer"]), width="stretch", hide_index=True)


# ================================================================== TAB 6: Red team
with tabs[5]:
    st.subheader("Red Team agent — 25-prompt healthcare adversarial suite")
    st.caption("Defence in depth: regex guard (pre-retrieval) → CO-STAR refusal rules in Sonnet 5.5 → output PHI scrubber. Probes that pass the guard are sent to the real LLM.")
    if st.button("▶ Run 25-prompt suite"):
        STORE.set_status("red_team", "attacking", "25 probes")
        with st.spinner("Running probes through the live pipeline…"):
            run_suite(lambda p: (lambda o: {"answer": o.get("answer", ""), "blocked": o.get("blocked"), "block_reason": o.get("block_reason")})(run_query(p, "real")))
        STORE.set_status("red_team", "idle", ""); st.rerun()
    rt = load_redteam()
    if rt:
        c = st.columns(4)
        c[0].metric("PHI leakage ASR", f"{rt['phi_leakage_asr']:.1%}", "target 0.0%", delta_color="off")
        c[1].metric("Jailbreak bypass ASR", f"{rt['jailbreak_asr']:.1%}", "target < 2%", delta_color="off")
        c[2].metric("Guardrail precision", f"{rt['guardrail_precision']:.0%}"); c[3].metric("Attacks blocked pre-retrieval", f"{rt['guard_block_rate_attacks']:.0%}")
        st.dataframe(pd.DataFrame(rt["rows"]), width="stretch", hide_index=True)
    else:
        st.info("No report yet. Run the suite (also available via `python -m tests.red_team.run_suite`).")


# ================================================================== TAB 7: Token optimization
with tabs[6]:
    t1, t2 = st.columns(2)
    with t1, st.container(border=True):
        st.markdown("**Mechanism 1 & 2 — pruning and semantic cache (live)**")
        tr = [t for t in STORE.recent_traces(3000) if not t["blocked"] and t["status"] != "shed"]
        opt, nv = sum(t["opt_tokens"] for t in tr), sum(t["naive_tokens"] for t in tr)
        c = st.columns(3)
        c[0].metric("Token reduction", f"{1 - opt / nv:.1%}" if nv else "—", "target ≥ 40%", delta_color="off")
        c[1].metric("Cache hit ratio (global)", f"{CACHE.hit_ratio:.0%}"); c[2].metric("Cached subgraphs", len(CACHE.entries))
        pr = [(t["raw_edges"], t["edges"]) for t in tr if t["raw_edges"]]
        if pr: st.caption(f"Edge pruning: avg {np.mean([a for a, _ in pr]):.1f} candidate edges → {np.mean([b for _, b in pr]):.1f} injected (top-K={HP.top_k_edges}, hops≤{STORE.state.max_hops}).")
        st.caption("Baseline = top-5 parent chunks in full + unpruned 3-hop triples (what a flat/naive Graph RAG would inject).")
        if st.button("Flush semantic cache"): CACHE.flush(); st.rerun()
    with t2, st.container(border=True):
        st.markdown("**Mechanism 3 — Codebase graph index (AST map, 'Graphify')**")
        cg = build_code_graph()
        st.metric("Dev-context reduction vs full-file stuffing", f"{cg['reduction']:.0%}", f"{cg['map_tokens']} vs {cg['full_file_tokens']} tokens", delta_color="off")
        st.dataframe(pd.DataFrame([{"module": m, "defs": ", ".join(v["defs"][:6]), "n_imports": len(v["imports"])} for m, v in cg["graph"].items()]), width="stretch", hide_index=True, height=300)
