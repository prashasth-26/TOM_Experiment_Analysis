"""
frame_metrics.py — per-trial metrics computed from the raw eye-tracking frames.

Writes data/trial_summary/df_frame_metrics.csv, which the analysis notebook merges
into D (Section 0.7). Run once from anywhere inside the project:
    python code/frame_metrics.py
Takes a few minutes (it reads every raw EyeTracking file).

Columns (one row per Participant x TrialNumber):
  avg_speed_A_chk   Zone A speed recomputed the generator's way (should equal avg_speed_A)
  avg_speed_whole   mean speed while the agent is at z in [0, 6): Zone A + Zone B
  coll_A, coll_W    % of frames whose gaze collider hit is Agent_0 (Zone A / whole);
                    coll_A should equal percent_looks_to_agent_A
  geo25_A, geo35_A, geo50_A (and _W)
                    % of frames whose gaze ray passes within 0.25 / 0.35 / 0.50 m of the
                    agent's vertical axis, at a height between the agent's feet and 1.75 m.
                    A collider-free check of looks at the agent.
  subj_lat_A        subject's lateral movement over Zone A, + = toward the agent's side (m)
  agent_lat_A       same for the agent
  agent_maxdev_A    largest lateral distance of the agent from its start position in Zone A (m)
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent.parent]
             if (p / "code").is_dir() and (p / "data").is_dir()), Path.cwd())
RAW, SUMMARY = ROOT / "data" / "raw", ROOT / "data" / "trial_summary"

FILES = {1: '0629_P01_EyeTracking_20260629_154841.csv', 2: '0629_P02_EyeTracking_20260629_171118.csv',
         3: '0630_P03_EyeTracking_20260511_020911.csv', 4: '0722_P04_EyeTracking_20260722_140554.csv',
         5: '0722_P05_EyeTracking_20260722_163801.csv', 6: '0722_P06_EyeTracking_20260722_175500.csv',
         9: '1102_P09_EyeTracking_20261102_160445.csv', 10: '1103_P10_EyeTracking_20261103_104128.csv',
         11: '1103_P11_EyeTracking_20261103_200951.csv', 12: '1123_P12_EyeTracking_20261123_123328.csv',
         13: '1123_P13_EyeTracking_20261123_174312.csv'}
COLS = ['DeltaTime', 'TrialNumber', 'SubTask', 'HeadPos_X', 'HeadPos_Z',
        'CombinedOrigin_X', 'CombinedOrigin_Y', 'CombinedOrigin_Z',
        'CombinedDir_X', 'CombinedDir_Y', 'CombinedDir_Z', 'HasCombinedDirection',
        'Agent0_PosX', 'Agent0_PosY', 'Agent0_PosZ', 'GazedObjectName']
RADII = (0.25, 0.35, 0.50)
BODY_TOP = 1.75            # agent collider hits sit between ~0.2 and ~1.6 m above its feet


def trial_metrics(g, split_z, subject_left):
    g = g.copy()
    g["speed"] = np.sqrt(g.HeadPos_X.diff() ** 2 + g.HeadPos_Z.diff() ** 2) / g.DeltaTime
    ox, oy, oz = g.CombinedOrigin_X.values, g.CombinedOrigin_Y.values, g.CombinedOrigin_Z.values
    dx, dy, dz = g.CombinedDir_X.values, g.CombinedDir_Y.values, g.CombinedDir_Z.values
    hxz = np.sqrt(dx ** 2 + dz ** 2)
    vx, vz = g.Agent0_PosX.values - ox, g.Agent0_PosZ.values - oz
    with np.errstate(invalid="ignore", divide="ignore"):
        ux, uz = dx / hxz, dz / hxz
        t = vx * ux + vz * uz                                   # distance along the ray to the agent
        lat = np.abs(vx * uz - vz * ux)                         # horizontal miss distance
        yhit = oy + dy * (t / hxz) - g.Agent0_PosY.values       # ray height above the agent's feet
    valid = g.HasCombinedDirection.astype(str).str.lower().eq("true").values & (hxz > 1e-6)
    coll = g.GazedObjectName.eq("Agent_0").values
    zA = ((g.Agent0_PosZ >= 0) & (g.Agent0_PosZ < split_z)).values
    zW = ((g.Agent0_PosZ >= 0) & (g.Agent0_PosZ < 6)).values
    sgn = 1 if subject_left else -1
    row = dict(avg_speed_A_chk=g.speed[zA].mean(), avg_speed_whole=g.speed[zW].mean(),
               coll_A=100 * coll[zA].mean() if zA.any() else np.nan,
               coll_W=100 * coll[zW].mean() if zW.any() else np.nan)
    for r in RADII:
        geo = valid & (t > 0) & (lat < r) & (yhit > 0) & (yhit < BODY_TOP)
        row[f"geo{int(r * 100)}_A"] = 100 * geo[zA].mean() if zA.any() else np.nan
        row[f"geo{int(r * 100)}_W"] = 100 * geo[zW].mean() if zW.any() else np.nan
    a = g[zA]
    if len(a) >= 2:
        row.update(subj_lat_A=sgn * (a.HeadPos_X.iloc[-1] - a.HeadPos_X.iloc[0]),
                   agent_lat_A=sgn * (a.Agent0_PosX.iloc[-1] - a.Agent0_PosX.iloc[0]),
                   agent_maxdev_A=(a.Agent0_PosX - a.Agent0_PosX.iloc[0]).abs().max())
    return row


def main():
    out = []
    for p, fname in FILES.items():
        S = pd.read_csv(SUMMARY / f"df_trial_summary_P{p}.csv")
        split = S.set_index("TrialNumber").used_split_z.to_dict()
        left = S.set_index("TrialNumber").SubjectLeft.astype(str).str.lower().eq("true").to_dict()
        d = pd.read_csv(RAW / fname, skiprows=9, usecols=COLS, low_memory=False)
        d = d[(d.SubTask == "ExperimentalPhase") & (d.TrialNumber != 0)]
        for tn, g in d.groupby("TrialNumber", sort=False):
            out.append(dict(Participant=p, TrialNumber=tn,
                            **trial_metrics(g, split.get(tn, np.nan), left.get(tn, True))))
        print(f"P{p}: {d.TrialNumber.nunique()} trials")
    res = pd.DataFrame(out)
    res.to_csv(SUMMARY / "df_frame_metrics.csv", index=False)
    print(f"wrote {SUMMARY / 'df_frame_metrics.csv'}  ({len(res)} rows)")


if __name__ == "__main__":
    main()
