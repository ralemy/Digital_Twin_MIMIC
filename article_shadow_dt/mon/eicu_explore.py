"""Phase 4 preparation: survey eICU-CRD 2.0 dictionaries (aggregate counts only).

Lists the labels, drug names, units and treatment strings that the eICU mapping
(config/mon/items_eicu.yaml) has to cover, with row counts and the number of
stays using each. Counts below 10 are suppressed. No patient-level values,
IDs or times are written.

Output: <work>/eicu/explore.json (private work directory).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import duckdb

log = logging.getLogger("mon.eicu_explore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eicu-dir", default=os.path.expanduser("~/physionet.org/files/eicu-crd/2.0"))
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    e = Path(a.eicu_dir)
    outd = Path(a.work_dir) / "eicu"
    outd.mkdir(parents=True, exist_ok=True)
    os.chmod(outd, 0o700)
    con = duckdb.connect(config={"threads": a.threads, "memory_limit": "24GB",
                                 "temp_directory": os.environ.get("SLURM_TMPDIR", str(outd / "tmp"))})
    f = lambda t: f"read_csv_auto('{e / (t + '.csv.gz')}', all_varchar=false, sample_size=-1)"
    res = {}

    def q(name, sql, limit=400):
        t0 = time.time()
        df = con.execute(sql + f" LIMIT {limit}").df()
        if "n" in df:
            df = df[df.n >= 10]
        if "stays" in df:
            df = df[df.stays >= 10]
        res[name] = df.astype(str).to_dict(orient="records")
        log.info("%s: %d rows in %.0f s", name, len(df), time.time() - t0)

    q("patient_overview", f"""
        SELECT count(*) AS n, count(DISTINCT uniquepid) AS patients,
               sum(CASE WHEN unitvisitnumber = 1 THEN 1 ELSE 0 END) AS first_visits,
               sum(CASE WHEN unitdischargeoffset >= 30 * 60 THEN 1 ELSE 0 END) AS los_ge_30h,
               sum(CASE WHEN unitdischargestatus = 'Expired' THEN 1 ELSE 0 END) AS unit_expired,
               sum(CASE WHEN admissionweight IS NULL THEN 1 ELSE 0 END) AS weight_missing
        FROM {f('patient')}""")
    q("unittype", f"SELECT unittype, unitstaytype, count(*) n FROM {f('patient')} GROUP BY ALL ORDER BY n DESC")
    q("admitsource", f"SELECT unitadmitsource, count(*) n FROM {f('patient')} GROUP BY ALL ORDER BY n DESC")
    q("age_text", f"SELECT age, count(*) n FROM {f('patient')} WHERE NOT regexp_matches(age, '^[0-9]+$') GROUP BY ALL")
    q("infusion_drugs", f"""
        SELECT drugname, count(*) n, count(DISTINCT patientunitstayid) stays,
               avg(CASE WHEN TRY_CAST(drugrate AS DOUBLE) IS NULL THEN 1 ELSE 0 END) AS rate_nonnumeric_share
        FROM {f('infusionDrug')} GROUP BY ALL ORDER BY n DESC""", 600)
    q("infusion_weight", f"""SELECT avg(CASE WHEN TRY_CAST(patientweight AS DOUBLE) IS NULL THEN 1 ELSE 0 END) AS weight_missing_share,
                                    count(*) n FROM {f('infusionDrug')}""")
    q("nurse_charting", f"""
        SELECT nursingchartcelltypecat, nursingchartcelltypevallabel, nursingchartcelltypevalname,
               count(*) n, count(DISTINCT patientunitstayid) stays
        FROM {f('nurseCharting')} GROUP BY ALL ORDER BY n DESC""", 300)
    q("resp_charting", f"""
        SELECT respcharttypecat, respchartvaluelabel, count(*) n, count(DISTINCT patientunitstayid) stays
        FROM {f('respiratoryCharting')} GROUP BY ALL ORDER BY n DESC""", 300)
    q("resp_text_values", f"""
        SELECT respchartvaluelabel, respchartvalue, count(*) n FROM {f('respiratoryCharting')}
        WHERE TRY_CAST(respchartvalue AS DOUBLE) IS NULL GROUP BY ALL ORDER BY n DESC""", 300)
    q("nurse_o2_device_values", f"""
        SELECT nursingchartcelltypevallabel, nursingchartvalue, count(*) n FROM {f('nurseCharting')}
        WHERE nursingchartcelltypevallabel ILIKE '%O2%' AND TRY_CAST(nursingchartvalue AS DOUBLE) IS NULL
        GROUP BY ALL ORDER BY n DESC""", 150)
    q("respiratory_care", f"""
        SELECT count(*) n, count(DISTINCT patientunitstayid) stays,
               sum(CASE WHEN ventstartoffset <> 0 THEN 1 ELSE 0 END) AS ventstart_nonzero,
               sum(CASE WHEN ventendoffset <> 0 THEN 1 ELSE 0 END) AS ventend_nonzero
        FROM {f('respiratoryCare')}""")
    q("labs", f"""
        SELECT labname, labmeasurenamesystem, count(*) n, count(DISTINCT patientunitstayid) stays
        FROM {f('lab')} GROUP BY ALL ORDER BY n DESC""", 300)
    q("treatments_key", f"""
        SELECT treatmentstring, count(*) n, count(DISTINCT patientunitstayid) stays FROM {f('treatment')}
        WHERE regexp_matches(lower(treatmentstring), 'ventilat|intubat|dialysis|renal replacement|crrt|cvvh|hemofiltration|vasopressor|norepinephrine|dopamine|vasopressin|phenylephrine|epinephrine|comfort|palliative')
        GROUP BY ALL ORDER BY n DESC""", 300)
    q("intake_output", f"""
        SELECT celllabel, regexp_extract(cellpath, '^[^|]*\\|[^|]*', 0) AS path2, count(*) n,
               count(DISTINCT patientunitstayid) stays
        FROM {f('intakeOutput')} GROUP BY ALL ORDER BY n DESC""", 400)
    q("careplan_codestatus", f"""
        SELECT cplgroup, cplitemvalue, count(*) n FROM {f('carePlanGeneral')}
        WHERE cplgroup ILIKE '%code%' OR cplgroup ILIKE '%care limitation%' GROUP BY ALL ORDER BY n DESC""", 100)
    q("vital_periodic_observed", f"""
        SELECT count(*) n, avg((heartrate IS NOT NULL)::INT) hr, avg((respiration IS NOT NULL)::INT) rr,
               avg((sao2 IS NOT NULL)::INT) spo2, avg((systemicmean IS NOT NULL)::INT) map_art,
               avg((systemicsystolic IS NOT NULL)::INT) sbp_art, avg((temperature IS NOT NULL)::INT) temp_c
        FROM {f('vitalPeriodic')}""")
    q("vital_aperiodic_observed", f"""
        SELECT count(*) n, avg((noninvasivemean IS NOT NULL)::INT) nibp_mean,
               avg((noninvasivesystolic IS NOT NULL)::INT) nibp_sys
        FROM {f('vitalAperiodic')}""")
    (outd / "explore.json").write_text(json.dumps(res, indent=1))
    log.info("written %s", outd / "explore.json")


if __name__ == "__main__":
    main()
