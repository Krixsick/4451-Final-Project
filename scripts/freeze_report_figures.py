"""Render the IEEE report assets, or regenerate them from the locked inputs.

Archive mode uses only tracked evidence (plus optional original NBA JSON logs).
Verified mode requires the exact Blueprint CSVs and the registered RQ3 dataset;
it reruns RQ3, checks the recorded outcomes, and only then exports locked weights.
Neither mode changes model selection or the official Phase 4 outputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.experiment_config import FEATURE_GROUPS, protocol_sha256
from scripts.modeling import TARGET, file_sha256
from scripts.report_figure_contract import (COUNTS, CUTOFF, TRAIN_SHA, VALIDATION_SHA,
    verify_official_csvs, verify_holdout_manifest, verify_holdout_predictions)

ROOT = Path(__file__).resolve().parents[1]
PHASE4 = ROOT / "reports/figures"
EVIDENCE = PHASE4 / "ieee/evidence"
SOURCE_COMMIT = "6a313852a6d1bb9d89b8cd3254840819b77ee807"
SEASONS = ("2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27")
EXPECTED = ((26039,20634),(25894,20855),(26401,21040),(26306,20932),(26651,21204),(5545,1496))
ARCHIVE_PNGS = {
    "fig3_rq3_pred_vs_actual.png": "5512301c578d3905fdea542f864f60f5ea1d95fd",
    "fig4_rq3_errors_and_strata.png": "2dd58e973b92202b97b861b085bde950b46b91b7",
}
COLORS = ["#17628f", "#a55316", "#26866f", "#655195"]
LABELS = {"points_season_avg":"Season-to-date points", "fga_last_10":"Field-goal attempts (10)",
    "minutes_last_5":"Minutes (5)", "points_last_5":"Points (5)", "fta_last_10":"Free-throw attempts (10)",
    "points_last_10":"Points (10)", "games_played_before":"Prior appearances", "age":"Age",
    "fg3a_last_10":"Three-point attempts (10)", "minutes_last_10":"Minutes (10)"}


def score(y, prediction):
    errors = np.asarray(prediction) - np.asarray(y)
    return float(np.abs(errors).mean()), float(np.sqrt(np.square(errors).mean()))


def check_validation_tables(rq1, rq2):
    """Verify source tables against the tracked official validation report."""
    md = (ROOT / "reports/BLUEPRINT_VALIDATION_RESULTS.md").read_text(encoding="utf-8")
    rows = [line.strip().strip("|").split("|") for line in md.splitlines() if line.startswith("| M")]
    rows = [[s.strip() for s in row] for row in rows]
    families = {"M0":"10-game mean", "M1":"Ridge", "M2":"Random Forest", "M3":"XGBoost"}
    actual1 = [(families[r[0]], float(r[3]), float(r[4])) for r in rows if len(r)==5]
    actual2 = [(families[r[0]], r[1], float(r[3]), float(r[4])) for r in rows if len(r)==6]
    for frame, actual in [(rq1, actual1), (rq2, actual2)]:
        if list(frame.itertuples(index=False, name=None)) != actual:
            raise ValueError("IEEE validation plot data differ from the official tables")


def check_aggregates(summary, baselines, histogram):
    if summary.set_index("split")["n"].to_dict() != COUNTS:
        raise ValueError("Incorrect scoring summary counts")
    if (histogram.duplicated(["split", "start_pts"]).any() or
        set(histogram["split"]) != set(COUNTS) or
        (histogram["count"] < 0).any() or (histogram["count"] % 1 != 0).any()):
        raise ValueError("Invalid histogram counts")
    for split, group in histogram.groupby("split", sort=False):
        edges = group["start_pts"].to_numpy()
        if not np.array_equal(edges, np.arange(0, edges[-1]+2, 2)):
            raise ValueError("Expected consecutive two-point bins")
        maximum = summary.loc[summary["split"].eq(split), "max"].item()
        if (group["count"].sum() != COUNTS[split] or
                group.loc[group["count"] > 0, "start_pts"].max() != (int(maximum)//2)*2):
            raise ValueError("Histogram excludes rows or observed maximum")
    if (baselines.duplicated(["split","rule"]).any() or len(baselines) != 6 or
            set(baselines["rule"]) != {"last10","season_mean"}):
        raise ValueError("Expected both historical rules for all three cohorts")
    for split, group in baselines.groupby("split"):
        if len(group) != 2 or not group["n"].eq(COUNTS[split]).all():
            raise ValueError("Baseline cohort mismatch")
    expected = {"Validation": (4.716219, 6.181266), "Holdout": (4.922393048128342, 6.492868877213253)}
    for split, metrics in expected.items():
        r = baselines.loc[baselines["split"].eq(split)&baselines["rule"].eq("last10")]
        np.testing.assert_allclose(r[["MAE","RMSE"]].iloc[0], metrics, rtol=0, atol=5e-7)


def scoring_aggregates(splits, target, recent, season_mean):
    summaries, checks, bins = [], [], []
    maximum = max(int(f[target].max()) for f in splits.values())
    for label, frame in splits.items():
        y = frame[target]
        if not (y.ge(0).all() and y.mod(1).eq(0).all()):
            raise ValueError("Expected nonnegative integer NBA points")
        summaries.append(dict(split=label,n=len(frame),mean=y.mean(),median=y.median(),
                              std=y.std(),p90=y.quantile(.9),max=y.max()))
        for rule, column in [("last10",recent),("season_mean",season_mean)]:
            mae,rmse = score(y,frame[column])
            checks.append(dict(split=label,rule=rule,n=len(frame),MAE=mae,RMSE=rmse))
        counts = np.bincount(y.to_numpy(dtype=int)//2, minlength=maximum//2+1)
        bins.extend(dict(split=label,start_pts=2*i,count=int(n)) for i,n in enumerate(counts))
    return tuple(pd.DataFrame(v) for v in (summaries, checks, bins))


def reconstruct_raw(log_dir):
    """Repeat the independent, target-only eligibility audit on the original logs."""
    hashes = json.loads((EVIDENCE / "source_log_sha256.json").read_text())
    assert set(hashes) == set(SEASONS)
    games = []
    for season, (source_n, eligible_n) in zip(SEASONS, EXPECTED):
        path = log_dir / (season+".json")
        if file_sha256(path) != hashes[season]:
            raise ValueError(f"NBA JSON differs from the archived independent audit: {path}")
        table = json.loads(path.read_bytes())["resultSets"][0]
        raw = pd.DataFrame(table["rowSet"], columns=table["headers"])
        if (len(raw) != source_n or raw.duplicated(["GAME_ID","PLAYER_ID"]).any()
                or not raw.WL.isin(["W","L"]).all()
                or not raw.SEASON_ID.astype(str).eq("2"+season[:4]).all()):
            raise ValueError(f"Unexpected raw player game logs: {season}")
        if season == SEASONS[-1] and raw.GAME_DATE.max() != CUTOFF:
            raise ValueError("Wrong holdout cutoff")
        raw = raw.sort_values(["PLAYER_ID","GAME_DATE","GAME_ID"])
        group = raw.groupby("PLAYER_ID", sort=False).PTS
        raw["last10"] = group.transform(lambda x: x.shift().rolling(10).mean())
        raw["season_mean"] = group.transform(lambda x: x.shift().expanding().mean())
        eligible = raw.dropna(subset=["last10"]).copy()
        if len(eligible) != eligible_n:
            raise ValueError(f"Wrong eligibility count: {season}")
        games.append(eligible)
    if games[-1].GAME_ID.nunique()!=104 or games[-1].PLAYER_ID.nunique()!=307:
        raise ValueError("Wrong holdout game/player count")
    return scoring_aggregates({"Train":pd.concat(games[:4]),"Validation":games[4],"Holdout":games[5]},
                              "PTS","last10","season_mean")


def check_same_aggregates(actual, expected):
    for a,b in zip(actual,expected):
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True),
                                       check_dtype=False, rtol=1e-10, atol=1e-10)


def archived_aggregates():
    result = tuple(pd.read_csv(EVIDENCE/name) for name in
        ("rechecked_scoring_summary.csv","rechecked_baselines.csv","scoring_histogram_counts.csv"))
    check_aggregates(*result)
    return result


def save(fig, path):
    fig.savefig(path,bbox_inches="tight",pad_inches=.055,
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def render(out, rq1, rq2, coefficients, histogram, verified):
    """Render the four compact figures used in the report."""
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
        "axes.spines.right":False,"pdf.fonttype":42,"axes.labelsize":8,"legend.fontsize":7.2})
    fig,ax=plt.subplots(figsize=(3.45,1.65),layout="constrained")
    for i,metric in enumerate(("MAE","RMSE")):
        ax.bar(np.arange(len(rq1))+(i-.5)*.32,rq1[metric],.30,label=metric,color=COLORS[i],
               hatch="//" if i else "",edgecolor="white",linewidth=.35)
    ax.set(xticks=range(4),xticklabels=["10-game\nmean","Ridge","Random\nForest","XGBoost"],
           ylim=(0,7.5),ylabel="Error (points)")
    ax.legend(loc="upper left",ncols=2,frameon=False)
    ax.grid(axis="y",alpha=.16); ax.set_axisbelow(True)
    save(fig,out/"fig1_rq1.pdf")
    fig,ax=plt.subplots(figsize=(3.45,1.70),layout="constrained")
    for i,(name,g) in enumerate(rq2.groupby("model",sort=False)):
        ax.plot(g.group,g.MAE,label=name,color=COLORS[i],marker=["o","s","^"][i],
                linestyle=["-","--","-."][i],linewidth=1.05,markersize=3.5)
    ax.set(ylabel="Validation MAE (points)",ylim=(4.653,4.689))
    ax.legend(loc="upper left",ncols=3,frameon=False,handlelength=1.15,columnspacing=.85)
    ax.grid(axis="y",alpha=.23)
    save(fig,out/"fig2_rq2.pdf")
    if (len(coefficients)!=10 or set(coefficients.feature)!=set(FEATURE_GROUPS["F1"])
            or not np.isfinite(coefficients.coef).all()):
        raise ValueError("Invalid Ridge F1 coefficients")
    fig,ax=plt.subplots(figsize=(3.45,2.03 if verified else 2.28),layout="constrained")
    data=coefficients.sort_values("coef")
    ax.barh(data.feature.map(LABELS),data.coef,
            color=[COLORS[1] if x<0 else COLORS[0] for x in data.coef],height=.6)
    ax.axvline(0,color="#243443",lw=.65); ax.set_xlabel("Coefficient (points per training SD)")
    ax.tick_params(axis="y",labelsize=7); ax.grid(axis="x",alpha=.16); ax.set_axisbelow(True)
    if not verified:
        ax.set_title("PROVISIONAL — archived cache; not locked fit",fontsize=7,color="#a55316")
    save(fig,out/("fig5_coefficients.pdf" if verified else "fig5_coefficients_provisional.pdf"))
    fig,ax=plt.subplots(figsize=(3.45,1.80),layout="constrained")
    for i,(label,g) in enumerate(histogram.groupby("split",sort=False)):
        n=g["count"].sum()
        ax.stairs(g["count"]/n*100,np.append(g.start_pts,g.start_pts.max()+2),
                  label=f"{label} ({n:,})",color=COLORS[i],linestyle=["-","--","-."][i],linewidth=1.15)
    ax.set(xlabel="Actual points (two-point bins)",ylabel="Appearances (%)",
           xlim=(0,int(histogram.start_pts.max())+3))
    ax.legend(loc="upper right",frameon=False); ax.grid(axis="y",alpha=.18)
    save(fig,out/"fig6_scoring_distribution.pdf")


def copy_archived_holdout(out):
    for name, expected in ARCHIVE_PNGS.items():
        path=PHASE4/name
        data=path.read_bytes()
        actual=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        if actual!=expected:
            raise ValueError(f"Archived holdout image changed: {name}")
        shutil.copyfile(path,out/name)


def reproduce_locked(train_path, val_path, test_dir, stage, reference):
    """Use the actual official evaluator; no test tuning or guessed dataset."""
    train,val=verify_official_csvs(train_path,val_path)
    # Lazy import keeps archive mode usable without NBA collection dependencies.
    from scripts.evaluate_rq3 import evaluate
    from scripts.evaluate_results import (extract_ridge_coefficients, make_figures, paired_bootstrap_ci)
    from scripts.experiment_config import SPLIT_FILES, SPLITS
    from scripts.modeling import load_clean_split
    rq3=stage/"rq3"
    evaluate(train_path,val_path,test_dir,rq3)
    manifest=json.loads((rq3/"evaluation.json").read_text())
    verify_holdout_manifest(manifest)
    preds=pd.read_csv(rq3/"predictions.csv",dtype={"game_id":"string"})
    strat=pd.read_csv(rq3/"stratified_metrics.csv")
    verify_holdout_predictions(preds)
    test=load_clean_split(test_dir/SPLIT_FILES["test"],SPLITS["test"])
    aggregates=scoring_aggregates({"Train":train,"Validation":val,"Holdout":test},
                                  TARGET,"points_last_10","points_season_avg")
    check_same_aggregates(aggregates,reference)
    # Verify the published holdout diagnostics, not just rounded global errors.
    bootstrap=paired_bootstrap_ci(preds[TARGET].to_numpy(),preds.ridge_points.to_numpy(),
                                   preds.baseline_points.to_numpy())
    archived=json.loads((PHASE4/"rq3_bootstrap_stats.json").read_text())
    for key in ("n","mae_diff_mean","mae_diff_ci95","rmse_diff_mean","rmse_diff_ci95"):
        np.testing.assert_allclose(bootstrap[key],archived[key],rtol=0,atol=1e-8)
    cols=["game_date","player_name","team_abbreviation",TARGET,"ridge_points","ridge_points_error"]
    outliers=preds.assign(abs_error=preds.ridge_points_error.abs()).nlargest(10,"abs_error")[cols]
    pd.testing.assert_frame_equal(outliers.reset_index(drop=True),
        pd.read_csv(PHASE4/"rq3_top10_outliers.csv"),check_dtype=False,rtol=0,atol=1e-9)
    min_groups=strat[strat.group.eq("prior_10_minutes")]
    for group,n,r,b in [("under 20",442,3.913,3.962),("20 to under 30",646,5.040,5.083),
                          ("30 or more",408,5.657,5.709)]:
        for method,mae in [("Ridge F1",r),("Ten-game mean",b)]:
            row=min_groups[min_groups.value.eq(group)&min_groups.method.eq(method)]
            if len(row)!=1 or row.n.item()!=n:
                raise ValueError("RQ3 prior-minutes subgroup counts disagree")
            np.testing.assert_allclose(row.MAE.item(),mae,atol=.000501,rtol=0)
    coefficients=extract_ridge_coefficients(train)
    # Keep the established RQ3 plot style, but use verified prediction rows.
    plots=stage/"phase4_replot"
    with plt.rc_context():
        make_figures(preds,strat,train,val,coefficients,plots)
    return coefficients,aggregates,plots,manifest


def build(output, *, log_dir=None, train=None, validation=None, test_dir=None):
    output=Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a fresh report output directory: {output}")
    verified=all(p is not None for p in (train,validation,test_dir))
    if not verified and any(p is not None for p in (train,validation,test_dir)):
        raise ValueError("Locked reproduction requires all three inputs")
    # Reject a wrong/missing training hash even before plotting or importing NBA dependencies.
    if verified:
        verify_official_csvs(train,validation)
    rq1=pd.read_csv(EVIDENCE/"rq1_metrics.csv")
    rq2=pd.read_csv(EVIDENCE/"rq2_metrics.csv")
    check_validation_tables(rq1,rq2)
    reference=archived_aggregates()
    if log_dir is not None:
        check_same_aggregates(reconstruct_raw(Path(log_dir)),reference)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage=Path(temp)
        final=stage/"report"
        final.mkdir()
        if verified:
            coefficients,aggregates,plots,manifest=reproduce_locked(train,validation,test_dir,stage,reference)
            for name in ARCHIVE_PNGS:
                shutil.copyfile(plots/name,final/name)
            status="locked_inputs_reproduced"
            coefficients.to_csv(final/"ridge_f1_coefficients.csv",index=False)
        else:
            coefficients=pd.read_csv(PHASE4/"ridge_f1_coefficients.csv")
            aggregates=reference
            copy_archived_holdout(final)
            manifest=None
            status="archive_only_figure5_provisional"
        render(final,rq1,rq2,coefficients,aggregates[2],verified)
        metadata={"mode":status,"source_commit":SOURCE_COMMIT,"protocol_sha256":protocol_sha256(),
            "expected_training_sha256":TRAIN_SHA,"expected_validation_sha256":VALIDATION_SHA,
            "official_training_hash_verified":verified,
            "raw_log_audit_rerun":log_dir is not None,"cohort_counts":COUNTS,
            "locked_rq3_evaluation":manifest,
            "validation_metrics_source":"reports/BLUEPRINT_VALIDATION_RESULTS.md (archived, no new search)",
            "figure5_source":("checksum-matched, training-only Ridge refit" if verified else
                "Phase 4 coefficient CSV; associated training summary has 83,462 rows; not verified as locked fit"),
            "figure6_source":("checksum-matched clean splits" if verified else
                "independent NBA LeagueGameLog eligibility audit; does not verify all feature CSV bytes"),
            "versions":{"matplotlib":matplotlib.__version__,"numpy":np.__version__,"pandas":pd.__version__},
            "file_sha256":{p.name:file_sha256(p) for p in sorted(final.iterdir())}}
        (final/"provenance.json").write_text(json.dumps(metadata,indent=2)+"\n")
        final.rename(output)
    return metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--nba-log-dir",type=Path,help="Optional original six NBA JSON responses")
    parser.add_argument("--verified",action="store_true",help="Reproduce the locked Ridge/RQ3 and final Figure 5")
    parser.add_argument("--train-csv",type=Path)
    parser.add_argument("--validation-csv",type=Path)
    parser.add_argument("--test-dir",type=Path)
    args=parser.parse_args()
    inputs=(args.train_csv,args.validation_csv,args.test_dir)
    if args.verified and not all(inputs):
        parser.error("--verified requires --train-csv, --validation-csv and --test-dir")
    if not args.verified and any(inputs):
        parser.error("Use --verified when supplying official split inputs")
    result=build(args.output_dir,log_dir=args.nba_log_dir,train=inputs[0],
                 validation=inputs[1],test_dir=inputs[2])
    print(result["mode"],args.output_dir)
    if not args.verified:
        print("Figure 5 is PROVISIONAL. Obtain the checksum-matched team files to finalize it.")


if __name__=="__main__":
    main()
