"""The LLM as a direct risk assessor (plan v2, section 6.5).

At each decision time T, the LLM sees the stay's last 24 hourly bins (bins < T,
the same information as every other detector), current treatments and the
latest labs. Arm R3 adds the radiology reports finalized (storetime) before
T. It returns the probability, in percent, of the composite event within the
next 6 h, plus a short rationale.

Subcommands:
  prepare  (CPU) build the decision grid and prompts for the pilot patients:
           <work>/llm/prompts_<arm>.parquet (private: contains patient data)
  run      (GPU) send one arm's shard to the local Ollama server; resumable,
           results in <work>/llm/out/<arm>/shard<k>_part<n>.parquet
  --backend mock answers with a heuristic and needs no GPU (smoke tests).

Time stamps in prompts are relative hours only (no dates, no IDs). Logs carry
counts and timings only. Rationales stay in the private work directory.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger("mon.llm_risk")

SYSTEM = (
    "You are an experienced intensive care physician reviewing an ICU patient's chart. "
    "Estimate the probability that, within the NEXT 6 HOURS, this patient will have at least one of: "
    "(a) a vasopressor started, or the vasopressor dose increased by at least 0.1 mcg/kg/min "
    "norepinephrine-equivalent; (b) new invasive mechanical ventilation (intubation); "
    "(c) new renal replacement therapy (dialysis); (d) death in the ICU. "
    "Typical ICU patients have a low probability in any 6-hour window (around 2%). "
    "Reply with JSON only: a brief rationale (at most 3 sentences), then risk_percent (0-100)."
)
SCHEMA = {"type": "object",
          "properties": {"rationale": {"type": "string"}, "risk_percent": {"type": "number"}},
          "required": ["rationale", "risk_percent"]}

O2_LEVELS = {0: "room air", 1: "O2", 2: "HFNC", 3: "NIV", 4: "invasive vent"}
TABLE = [  # column, header, decimals
    ("heart_rate", "HR", 0), ("resp_rate", "RR", 0), ("spo2", "SpO2", 0), ("map", "MAP", 0), ("sbp", "SBP", 0),
    ("temperature", "Temp", 1), ("fio2", "FiO2", 0), ("peep", "PEEP", 0), ("o2_support", "O2", None),
    ("ne_eq_dose", "NE-eq", 3), ("urine_ml", "Urine", 0), ("fluid_crystalloid_ml", "Fluids", 0),
    ("rass", "RASS", 0)]
LABS = [("lactate", "lactate mmol/L", 1), ("creatinine", "creatinine mg/dL", 2), ("bun", "BUN mg/dL", 0),
        ("sodium", "Na mmol/L", 0), ("potassium", "K mmol/L", 1), ("bicarbonate", "HCO3 mmol/L", 0),
        ("wbc", "WBC K/uL", 1), ("hemoglobin", "Hb g/dL", 1), ("platelet", "platelets K/uL", 0),
        ("glucose", "glucose mg/dL", 0), ("bilirubin_total", "bilirubin mg/dL", 1), ("ph", "pH", 2),
        ("pco2", "pCO2 mmHg", 0), ("po2", "pO2 mmHg", 0)]
EMPTY_RAD = pd.DataFrame({"storetime": pd.Series(dtype="datetime64[ns]"), "text": pd.Series(dtype=str)})
SED = ["sed_propofol", "sed_benzodiazepine", "sed_opioid", "sed_dexmedetomidine", "sed_ketamine"]


def _fmt(x, d):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return f"{x:.{d}f}" if d else f"{int(round(x))}"


def _last(h: pd.DataFrame, col: str):
    s = h[col].dropna() if col in h else pd.Series(dtype=float)
    if s.empty:
        return None, None
    return float(s.iloc[-1]), int(h.h.iloc[-1] - h.loc[s.index[-1], "h"]) + 1


def radiology_excerpt(text: str, max_chars: int) -> str:
    m = re.search(r"(FINDINGS|IMPRESSION)\s*:", text)
    t = text[m.start():] if m else text
    t = re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", t)).strip()
    return t[:max_chars] + (" [...]" if len(t) > max_chars else "")


def build_prompt(st: pd.Series, h: pd.DataFrame, T: int, rad: pd.DataFrame | None, pcfg: dict,
                 ews_pct: float | None = None) -> str:
    """h: the stay's hourly rows with bins T-24 .. T-1 (bins < T only)."""
    L = [f"Patient: {int(st.age)}-year-old {'male' if st.gender == 'M' else 'female'}, "
         f"{str(st.get('admission_type', '')).lower()} admission, unit: {st.get('first_careunit', 'ICU')}"
         + (f", weight {st.weight_kg:.0f} kg" if pd.notna(st.weight_kg) else "") + ".",
         f"Now: {T} hours after ICU admission."]
    cur = h.iloc[-1].reindex(h.columns.union(["proc_invasive_vent", "proc_rrt", "o2_support", "ne_eq_dose"] + SED))
    cur = cur.fillna({c: 0 for c in ["proc_invasive_vent", "proc_rrt", "ne_eq_dose"] + SED})
    now = []
    now.append(f"vasopressor {cur.ne_eq_dose:.3f} mcg/kg/min NE-equivalent" if cur.ne_eq_dose > 0 else "no vasopressor")
    sup = O2_LEVELS.get(int(cur.o2_support), "?") if pd.notna(cur.o2_support) else "unknown"
    now.append(f"respiratory support: {sup}")
    if cur.proc_invasive_vent > 0:
        now.append("invasive ventilation charted")
    if cur.proc_rrt > 0:
        now.append("renal replacement therapy running")
    sed = [c[4:] for c in SED if cur[c] > 0]
    now.append("sedation: " + (", ".join(sed) if sed else "none"))
    L.append("Current treatment (last hour): " + "; ".join(now) + ".")
    L += ["", f"Hourly data, last {len(h)} hours (hour -1 = the most recent; blank = not measured; "
              "NE-eq in mcg/kg/min; urine and fluids in mL per hour):",
          "hour," + ",".join(c[1] for c in TABLE)]
    for _, r in h.iterrows():
        cells = []
        for c, _, d in TABLE:
            if c == "o2_support":
                cells.append(O2_LEVELS.get(int(r[c]), "") if pd.notna(r[c]) else "")
            else:
                cells.append(_fmt(r[c], d) if c in r else "")
        L.append(f"{int(r.h - T)}," + ",".join(cells))
    labs = []
    for c, name, d in LABS:
        v, ago = _last(h, c)
        if v is not None:
            labs.append(f"{name} {_fmt(v, d)} ({ago} h ago)")
    gcs = [_last(h, c)[0] for c in ("gcs_eye", "gcs_verbal", "gcs_motor")]
    if all(g is not None for g in gcs):
        labs.append(f"GCS {int(sum(gcs))}")
    L += ["", "Latest labs within the last 24 h: " + ("; ".join(labs) if labs else "none") + "."]
    if rad is not None:
        if rad.empty:
            L += ["", "Radiology reports finalized in the last 72 h: none."]
        else:
            L += ["", "Radiology reports finalized in the last 72 h (most recent first):"]
            for _, r in rad.iterrows():
                L.append(f"--- report finalized {r.ago_h:.0f} h ago ---")
                L.append(radiology_excerpt(r.text, pcfg["radiology"]["max_chars"]))
    if ews_pct is not None:
        L += ["", "Statistical early-warning model (gradient boosting trained on ICU data, calibrated): estimated "
                  f"risk of the event within the next 6 hours = {ews_pct:.1f}% (ICU average about 2%). "
                  "Use it as one input; adjust it up or down if the chart gives you a reason."]
    L += ["", "What is the probability (percent) of the event defined above within the next 6 hours?"]
    return "\n".join(L)


def decision_grid(out: pd.DataFrame, cfg: dict, step: int) -> pd.DataFrame:
    rows = []
    s0 = cfg["at_risk_start_h"]
    for r in out.itertuples():
        if r.first_hour_event:
            continue
        stop = r.censor_h if pd.isna(r.composite_t) else min(r.censor_h, np.ceil(r.composite_t) - 1)
        for T in range(s0, int(np.floor(stop)) + 1, step):
            if pd.isna(r.composite_t) or T < r.composite_t:
                rows.append((r.stay_id, T))
    return pd.DataFrame(rows, columns=["stay_id", "T"])


def ews_percent(work: Path, hourly: pd.DataFrame, cohort: pd.DataFrame, grid: pd.DataFrame, cfg: dict) -> pd.Series:
    """Calibrated risk (percent) from the frozen supervised EWS (mon/rescore_ties.py), at each grid row."""
    import xgboost as xgb
    from mon.origins import build_origin_table
    meta = json.loads((work / "models" / "supervised_ews_meta.json").read_text())
    m = xgb.XGBClassifier()
    m.load_model(str(work / "models" / "supervised_ews.json"))
    O = build_origin_table(hourly, cohort, cfg)
    p = m.predict_proba(O[meta["features"]].to_numpy(np.float32))[:, 1]
    O = pd.DataFrame({"stay_id": O.stay_id.to_numpy(), "T": O.t.to_numpy(),
                      "ews": 100 * np.interp(p, meta["isotonic_x"], meta["isotonic_y"])})
    return grid.merge(O, on=["stay_id", "T"], how="left").ews


def load_radiology(path: Path, subjects: set) -> pd.DataFrame:
    parts = []
    for ch in pd.read_csv(path, usecols=["subject_id", "storetime", "text"], parse_dates=["storetime"],
                          chunksize=200_000):
        parts.append(ch[ch.subject_id.isin(subjects) & ch.storetime.notna()])
    return pd.concat(parts, ignore_index=True)


def prepare(a, cfg, rcfg):
    work = Path(a.work_dir)
    llm = work / "llm"
    llm.mkdir(parents=True, exist_ok=True)
    os.chmod(llm, 0o700)
    out = pd.read_parquet(work / "cache" / "outcomes.parquet")
    p = rcfg["pilot"]
    sel = out[(out.split == p["split"]) & (out.llm_rank < p["n_patients"])]
    cohort = pd.read_parquet(work / "cache" / "cohort.parquet").set_index("stay_id").loc[sel.stay_id]
    if "intime" not in cohort:
        cohort["intime"] = pd.Timestamp("2100-01-01")      # synthetic cohort
    hourly = pd.read_parquet(work / "cache" / "hourly.parquet")
    hourly = hourly[hourly.stay_id.isin(set(sel.stay_id))].sort_values(["stay_id", "h"])
    grid = decision_grid(sel, cfg, p["grid_step_h"])
    log.info("pilot: %d stays (%d with an event), %d decision times", len(sel),
             int(sel.composite_t.notna().sum() - sel.first_hour_event.sum()), len(grid))
    rad = None
    if any(v["radiology"] for v in rcfg["arms"].values()):
        rp = Path(a.radiology) if a.radiology else None
        if rp and rp.exists():
            rad = load_radiology(rp, set(cohort.subject_id))
            log.info("radiology: %d reports for the pilot subjects", len(rad))
        else:
            rad = EMPTY_RAD.assign(subject_id=pd.Series(dtype="int64"))
            log.warning("no radiology file given; R3 prompts will say 'none'")
    by_stay = dict(tuple(hourly.groupby("stay_id")))
    rad_by_subj = dict(tuple(rad.groupby("subject_id"))) if rad is not None else {}
    shard_of = {s: i % p["shards"] for i, s in enumerate(sorted(sel.stay_id))}
    lb, rl = rcfg["prompt"]["lookback_h"], rcfg["prompt"]["radiology"]
    ews = None
    if any(v.get("ews") for v in rcfg["arms"].values()):
        full = pd.read_parquet(work / "cache" / "cohort.parquet")
        ews = ews_percent(work, hourly, full[full.stay_id.isin(set(sel.stay_id))], grid, cfg).to_numpy()
        log.info("EWS: missing on %d of %d grid rows; median %.1f%%", int(np.isnan(ews).sum()), len(ews),
                 float(np.nanmedian(ews)))
    for arm, acfg in rcfg["arms"].items():
        if acfg.get("reuse"):
            continue
        rows = []
        for i, r in enumerate(grid.itertuples()):
            st = cohort.loc[r.stay_id]
            hs = by_stay[r.stay_id]
            h = hs[(hs.h >= r.T - lb) & (hs.h < r.T)]
            rr = None
            if acfg["radiology"]:
                now = st.intime + pd.Timedelta(hours=int(r.T))
                rr = rad_by_subj.get(st.subject_id, EMPTY_RAD)
                rr = rr[(rr.storetime < now) & (rr.storetime >= now - pd.Timedelta(hours=rl["lookback_h"]))]
                rr = rr.sort_values("storetime", ascending=False).head(rl["max_reports"]).copy()
                rr["ago_h"] = (now - rr.storetime).dt.total_seconds() / 3600
            ep = None
            if acfg.get("ews") and not np.isnan(ews[i]):
                ep = float(ews[i])
            rows.append((r.stay_id, r.T, shard_of[r.stay_id], build_prompt(st, h, r.T, rr, rcfg["prompt"], ep)))
        df = pd.DataFrame(rows, columns=["stay_id", "T", "shard", "prompt"])
        f = llm / f"prompts_{arm}.parquet"
        df.to_parquet(f, index=False)
        os.chmod(f, 0o600)
        n = df.prompt.str.len()
        log.info("arm %s: %d prompts, chars median %d, max %d", arm, len(df), int(n.median()), int(n.max()))


class MockLLM:
    """No GPU: a crude heuristic from the prompt text, for end-to-end tests."""
    def generate(self, prompt, system=None, json_mode=False, schema=None):
        r = 2.0
        if "no vasopressor" not in prompt:
            r += 10
        m = re.findall(r"lactate mmol/L ([\d.]+)", prompt)
        if m and float(m[0]) > 2:
            r += 8
        return json.dumps({"rationale": "mock", "risk_percent": r})

    def generate_lp(self, prompt, system=None, schema=None):
        txt = self.generate(prompt, system, schema=schema)
        r = int(json.loads(txt)["risk_percent"])
        toks = [{"token": '{"rationale": "mock", "risk_percent": '},
                {"token": str(r), "logprob": np.log(0.6),
                 "top_logprobs": [{"token": str(r), "logprob": np.log(0.6)}, {"token": str(r + 3), "logprob": np.log(0.3)},
                                  {"token": "}", "logprob": np.log(0.1)}]}, {"token": "}"}]
        return txt, toks


def logprob_client(rcfg):
    """LocalLLM (src/, unchanged) plus one call that also returns Ollama's per-token log probabilities."""
    sys.path.insert(0, "src")
    from llm_client import LocalLLM

    class LogprobLLM(LocalLLM):
        def generate_lp(self, prompt, system=None, schema=None):
            payload = {"model": self.model, "prompt": prompt, "system": system or "", "stream": False,
                       "format": schema, "logprobs": True, "top_logprobs": rcfg["llm"].get("top_logprobs", 20),
                       "options": {"temperature": self.temperature, "num_predict": self.max_tokens,
                                   "num_ctx": self.num_ctx}}
            for _ in range(3):
                resp = self._session.post(f"{self.host}/api/generate", json=payload, timeout=self.timeout)
                if resp.status_code < 500:
                    break
            resp.raise_for_status()
            body = resp.json()
            return body["response"], body.get("logprobs")
    return LogprobLLM(rcfg)


def expected_risk(logprobs) -> tuple[float | None, float | None]:
    """Expected risk_percent from the top log probabilities at the first token of its value.

    Llama-3 tokenizes 0-999 as single tokens, so the candidates at that position are whole numbers;
    the expected value over numeric candidates in 0-100 (renormalized) is a continuous score.
    Returns (expected value, probability mass on numeric candidates)."""
    if not logprobs:
        return None, None
    text = ""
    for t in logprobs:
        tok = t.get("token", "")
        if '"risk_percent"' in text and ":" in text.split('"risk_percent"')[-1] and tok.strip()[:1].isdigit():
            vals, ps = [], []
            for c in t.get("top_logprobs") or [t]:
                ct = c.get("token", "").strip()
                if ct.isdigit() and 0 <= int(ct) <= 100:
                    vals.append(int(ct))
                    ps.append(np.exp(c["logprob"]))
            if not ps:
                return None, None
            ps = np.asarray(ps)
            return float(np.dot(ps, vals) / ps.sum()), float(ps.sum())
        text += tok
    return None, None


def parse(text: str) -> tuple[float | None, str, str | None]:
    try:
        j = json.loads(text[text.find("{"):text.rfind("}") + 1])
        v = float(j["risk_percent"])
        if not 0 <= v <= 100:
            return None, str(j.get("rationale", ""))[:1000], "out_of_range"
        return v, str(j.get("rationale", ""))[:1000], None
    except Exception as e:  # noqa: BLE001
        return None, "", type(e).__name__


def run(a, cfg, rcfg):
    work = Path(a.work_dir)
    llm_dir = work / "llm"
    df = pd.read_parquet(llm_dir / f"prompts_{a.arm}.parquet")
    df = df[df.shard == a.shard]
    if a.limit:
        df = df.groupby("stay_id").head(2).head(a.limit)
    od = llm_dir / ("out_smoke" if a.limit else "out") / a.arm
    od.mkdir(parents=True, exist_ok=True)
    done = set()
    parts = sorted(od.glob(f"shard{a.shard}_part*.parquet"))
    for f in parts:
        d = pd.read_parquet(f, columns=["stay_id", "T"])
        done |= set(zip(d.stay_id, d["T"]))
    todo = df[[(s, t) not in done for s, t in zip(df.stay_id, df["T"])]]
    log.info("arm %s shard %d: %d prompts, %d done, %d to run", a.arm, a.shard, len(df), len(done), len(todo))
    if todo.empty:
        return
    use_lp = bool(rcfg["arms"][a.arm].get("logprobs"))
    if a.backend == "mock":
        client = MockLLM()
    elif use_lp:
        client = logprob_client(rcfg)
        client.load()
    else:
        sys.path.insert(0, "src")
        from llm_client import LocalLLM
        client = LocalLLM(rcfg)
        client.load()
    nthreads = rcfg["performance"]["llm_max_concurrent_requests"]

    def one(row):
        t0 = time.time()
        ev = mass = None
        try:
            if use_lp:
                txt, lp = client.generate_lp(row.prompt, system=SYSTEM, schema=SCHEMA)
                ev, mass = expected_risk(lp)
            else:
                txt = client.generate(row.prompt, system=SYSTEM, schema=SCHEMA)
            v, rat, err = parse(txt)
            if use_lp and err is None and ev is None:
                err = "no_logprobs"
        except Exception as e:  # noqa: BLE001
            v, rat, err = None, "", type(e).__name__
        return row.stay_id, row.T, v, rat, err, time.time() - t0, ev, mass

    t_start = time.time()
    n_part = len(parts)
    batch = a.batch
    rows = list(todo.itertuples())
    n_done = n_err = 0
    with ThreadPoolExecutor(nthreads) as ex:
        for i in range(0, len(rows), batch):
            res = list(ex.map(one, rows[i:i + batch]))
            d = pd.DataFrame(res, columns=["stay_id", "T", "risk", "rationale", "error", "latency_s", "risk_ev", "ev_mass"])
            f = od / f"shard{a.shard}_part{n_part:04d}.parquet"
            d.to_parquet(f, index=False)
            os.chmod(f, 0o600)
            n_part += 1
            n_done += len(d)
            n_err += int(d.error.notna().sum())
            el = time.time() - t_start
            log.info("arm %s shard %d: %d/%d done, %d failed, %.0f per hour, median latency %.1f s",
                     a.arm, a.shard, n_done, len(rows), n_err, n_done / el * 3600, d.latency_s.median())
    if a.limit and n_err > 0.1 * n_done:
        log.error("smoke run: %d of %d answers failed (> 10%%); stopping the pilot chain", n_err, n_done)
        sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run"])
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--llm-config", default="config/mon/llm_risk.yaml")
    ap.add_argument("--radiology", default=os.path.expanduser("~/physionet.org/files/mimic-iv-note/2.2/note/radiology.csv.gz"))
    ap.add_argument("--n-patients", type=int, default=None, help="override pilot.n_patients (tests)")
    ap.add_argument("--arm", default="R2")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--backend", default="ollama", choices=["ollama", "mock"])
    ap.add_argument("--limit", type=int, default=0, help="smoke: only this many prompts, written to out_smoke/")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(open(a.config))
    rcfg = yaml.safe_load(open(a.llm_config))
    if a.n_patients:
        rcfg["pilot"]["n_patients"] = a.n_patients
    (prepare if a.cmd == "prepare" else run)(a, cfg, rcfg)


if __name__ == "__main__":
    main()
