"""Phase 4b preparation: survey HiRID 1.1.1 raw-stage tables (aggregate counts only).

Lists what the HiRID mapping (config/mon/items_hirid.yaml) has to cover:
observation variable ids, categorical codes (ventilator mode, airway code, ...),
pharma ids with dose units and routes, record-status flags, the observed span
of each stay and discharge status. Counts below 10 are suppressed. No
patient-level values, IDs or times are written.

Input: the unpacked raw-stage parquet tables (see jobs/mon/hirid_explore.sh)
and reference_data (general_table.csv, hirid_variable_reference.csv,
ordinal_vars_ref.csv).
Output: <work>/hirid/explore.json (private work directory).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import duckdb

log = logging.getLogger("mon.hirid_explore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work/hirid/raw"),
                    help="directory holding the unpacked observation_tables/ and pharma_records/ parquet")
    ap.add_argument("--ref-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work/hirid/ref"))
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--memory", default="40GB")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raw, ref = Path(a.raw_dir), Path(a.ref_dir)
    outd = Path(a.work_dir) / "hirid"
    outd.mkdir(parents=True, exist_ok=True)
    os.chmod(outd, 0o700)
    con = duckdb.connect(config={"threads": a.threads, "memory_limit": a.memory,
                                 "temp_directory": os.environ.get("SLURM_TMPDIR", str(outd / "tmp"))})
    obs_files = sorted(str(p) for p in raw.rglob("*.parquet") if "observation" in str(p))
    pha_files = sorted(str(p) for p in raw.rglob("*.parquet") if "pharma" in str(p))
    if not obs_files or not pha_files:
        raise SystemExit(f"no parquet found under {raw} (observation {len(obs_files)}, pharma {len(pha_files)})")
    log.info("observation parquet files: %d, pharma parquet files: %d", len(obs_files), len(pha_files))
    con.execute(f"CREATE VIEW obs AS SELECT * FROM read_parquet({obs_files!r}, union_by_name=true)")
    con.execute(f"CREATE VIEW pha AS SELECT * FROM read_parquet({pha_files!r}, union_by_name=true)")
    con.execute(f"CREATE VIEW gen AS SELECT * FROM read_csv_auto('{ref / 'general_table.csv'}')")
    con.execute(f"""CREATE VIEW vref AS SELECT "Source Table" AS src, "ID" AS id, "Variable Name" AS name,
                    "Unit" AS unit FROM read_csv_auto('{ref / 'hirid_variable_reference.csv'}', header=true)""")
    con.execute(f"CREATE VIEW oref AS SELECT * FROM read_csv_auto('{ref / 'ordinal_vars_ref.csv'}')")
    res = {"schema_obs": con.execute("DESCRIBE obs").df().astype(str).to_dict(orient="records"),
           "schema_pha": con.execute("DESCRIBE pha").df().astype(str).to_dict(orient="records")}

    def q(name, sql, limit=1000):
        t0 = time.time()
        df = con.execute(sql + f" LIMIT {limit}").df()
        for c in ("n", "patients"):
            if c in df:
                df = df[df[c] >= 10]
        res[name] = df.astype(str).to_dict(orient="records")
        log.info("%s: %d rows in %.0f s", name, len(df), time.time() - t0)

    q("general_overview", """
        SELECT count(*) n, count(DISTINCT patientid) patients,
               sum((age >= 18)::INT) adults, sum((sex = 'M')::INT) male,
               sum((discharge_status = 'dead')::INT) dead, sum((discharge_status = 'alive')::INT) alive,
               sum((discharge_status NOT IN ('dead', 'alive') OR discharge_status IS NULL)::INT) other_status,
               median(age) age_median FROM gen""")
    # Observed span of each stay, relative to admission, from all observations.
    q("stay_span", """
        WITH s AS (SELECT o.patientid, epoch(max(o.datetime) - min(g.admissiontime)) / 3600.0 AS last_h,
                          epoch(min(o.datetime) - min(g.admissiontime)) / 3600.0 AS first_h,
                          any_value(g.discharge_status) AS ds
                   FROM obs o JOIN gen g USING (patientid) GROUP BY o.patientid)
        SELECT count(*) n, sum((last_h >= 30)::INT) span_ge_30h, sum((last_h >= 30 AND ds = 'dead')::INT) dead_ge_30h,
               quantile_cont(first_h, [0.01, 0.5, 0.99]) first_obs_h_q, quantile_cont(last_h, [0.1, 0.25, 0.5, 0.75, 0.9]) last_obs_h_q,
               sum(least(greatest(last_h, 0), 14 * 24)) capped_patient_hours
        FROM s""")
    q("obs_variables", """
        SELECT o.variableid, any_value(r.name) AS name, any_value(r.unit) AS unit, count(*) n,
               count(DISTINCT o.patientid) patients,
               avg((o.value IS NULL)::INT) value_null_share,
               avg(((o.status & 2) > 0)::INT) invalidated_share,
               avg(((o.status & 32) > 0)::INT) not_measured_share,
               quantile_cont(o.value, [0.01, 0.5, 0.99]) value_q
        FROM obs o LEFT JOIN vref r ON r.id = o.variableid AND r.src = 'Observation'
        GROUP BY o.variableid ORDER BY n DESC""", 1000)
    q("obs_lab_type", "SELECT type, count(*) n FROM obs GROUP BY ALL ORDER BY n DESC")
    q("obs_status_flags", "SELECT status, count(*) n FROM obs GROUP BY ALL ORDER BY n DESC", 60)
    q("categorical_values", """
        SELECT o.variableid, any_value(r.name) AS name, o.value, any_value(orf.stringvalue) AS meaning, count(*) n,
               count(DISTINCT o.patientid) patients
        FROM obs o LEFT JOIN vref r ON r.id = o.variableid AND r.src = 'Observation'
        LEFT JOIN oref orf ON orf.variableid = o.variableid AND orf.code = o.value
        WHERE o.variableid IN (SELECT DISTINCT variableid FROM oref)
        GROUP BY o.variableid, o.value ORDER BY o.variableid, n DESC""", 1000)
    q("obs_stringvalues", """
        SELECT variableid, stringvalue, count(*) n FROM obs WHERE stringvalue IS NOT NULL
        GROUP BY ALL ORDER BY n DESC""", 300)
    q("obs_entry_lag_h", """
        SELECT variableid, count(*) n,
               quantile_cont(epoch(entertime - datetime) / 3600.0, [0.5, 0.9, 0.99]) lag_h_q
        FROM obs WHERE variableid IN (200, 110, 610, 4000, 300, 410, 24000524, 20000600, 20000200, 2010,
                                      10000100, 10020000, 3845, 15001552)
        GROUP BY ALL ORDER BY n DESC""")
    q("pharma_ids", """
        SELECT p.pharmaid, any_value(r.name) AS name, p.doseunit, p.route, p.typeid, p.subtypeid, count(*) n,
               count(DISTINCT p.patientid) patients, avg((p.givendose IS NULL)::INT) dose_null_share,
               quantile_cont(p.givendose, [0.1, 0.5, 0.9]) dose_q
        FROM pha p LEFT JOIN vref r ON r.id = p.pharmaid AND r.src = 'Pharma'
        GROUP BY p.pharmaid, p.doseunit, p.route, p.typeid, p.subtypeid ORDER BY n DESC""", 1500)
    q("pharma_recordstatus", "SELECT recordstatus, count(*) n FROM pha GROUP BY ALL ORDER BY n DESC", 60)
    q("pharma_key_rows", """
        SELECT p.pharmaid, any_value(r.name) AS name, p.recordstatus, p.doseunit, count(*) n,
               count(DISTINCT p.patientid) patients, count(DISTINCT p.infusionid) infusions,
               quantile_cont(p.givendose, [0.1, 0.5, 0.9]) dose_q,
               quantile_cont(epoch(p.enteredentryat - p.givenat) / 3600.0, [0.5, 0.9]) entry_lag_h_q
        FROM pha p LEFT JOIN vref r ON r.id = p.pharmaid AND r.src = 'Pharma'
        WHERE p.pharmaid IN (1000462, 1000656, 1000657, 1000658, 71, 1000750, 1000649, 1000650, 1000655,
                             112, 113, 426, 10002508)
        GROUP BY p.pharmaid, p.recordstatus, p.doseunit ORDER BY p.pharmaid, n DESC""")
    # Spacing between consecutive rows of one infusion (how rates are charted).
    q("pharma_infusion_spacing", """
        WITH x AS (SELECT pharmaid, epoch(givenat - lag(givenat) OVER (PARTITION BY infusionid ORDER BY givenat)) / 60.0 AS gap_min
                   FROM pha WHERE pharmaid IN (1000462, 1000656, 1000657, 1000649, 1000650, 113, 10002508))
        SELECT pharmaid, count(*) n, quantile_cont(gap_min, [0.1, 0.5, 0.9]) gap_min_q FROM x
        WHERE gap_min IS NOT NULL GROUP BY ALL""")
    q("reference_vasoactive_rrt_vent", """
        SELECT src, id, name, unit FROM vref
        WHERE regexp_matches(lower(name), 'noradr|adrenal|vasopress|dopam|phenyl|dobut|haemofil|hemofil|dialys|citrat|ventil|airway|tube|peep|fio2|oxygen|glasgow|rass|code|comfort|palliat|reanim|death|dnr')""")
    (outd / "explore.json").write_text(json.dumps(res, indent=1))
    os.chmod(outd / "explore.json", 0o600)
    log.info("written %s", outd / "explore.json")


if __name__ == "__main__":
    main()
