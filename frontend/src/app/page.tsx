"use client";

import { useEffect, useState } from "react";

type PipelineStatus = "idle" | "running" | "done" | "error";

interface TeamInfo {
  name: string;
}

interface MatchInfo {
  id: number;
  home_team: TeamInfo;
  away_team: TeamInfo;
  match_date: string;
  competition: string;
}

interface Prediction {
  id: number;
  match: MatchInfo;
  market: string;
  predicted_probability: number;
  bookmaker_odds: number;
  model_edge: number;
  kelly_criterion_stake: number;
  confidence_score: number;
}

interface LookbackBucket {
  bucket: string;
  count: number;
  hits: number;
  hit_rate: number;
  average_predicted_probability: number;
  actual_win_rate: number;
  calibration_gap: number;
  upset_rate: number;
}

interface LookbackSnapshot {
  id: number;
  threshold: number;
  total_predictions: number;
  finished_predictions: number;
  eligible_predictions: number;
  leakage_excluded_predictions: number;
  high_confidence_predictions: number;
  high_confidence_hits: number;
  high_confidence_hit_rate: number;
  average_predicted_probability: number;
  actual_win_rate: number;
  calibration_gap: number;
  brier_score: number;
  bucket_summary: LookbackBucket[];
  sample_predictions: Array<{
    prediction_id: number;
    match_id: number;
    home_team: string;
    away_team: string;
    predicted_probability: number;
    actual_home_win: number;
    bucket: string;
    is_high_confidence: boolean;
    is_hit: boolean;
    model_edge: number;
  }>;
  created_at: string;
  notes: string;
}

interface AnalysisResult {
  status: string;
  logs: string[];
  predictions: Prediction[];
  lookback: LookbackSnapshot | null;
  training_matches: number;
  upcoming_matches: number;
}

interface TrainResult {
  status: string;
  logs: string[];
  trained_on: number;
  training_matches: number;
  upcoming_matches: number;
}

interface StatusResult {
  training_matches: number;
  upcoming_matches: number;
  predictions: Prediction[];
  lookback: LookbackSnapshot | null;
}

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

function edgeColor(edge: number): string {
  if (edge >= 0.08) return "text-emerald-600 dark:text-emerald-400 font-bold";
  if (edge >= 0.04) return "text-yellow-600 dark:text-yellow-400 font-semibold";
  return "text-neutral-500";
}

function kellyBadge(kelly: number): string {
  if (kelly >= 5) return "bg-emerald-100 text-emerald-800 dark:bg-emerald-900 dark:text-emerald-200";
  if (kelly >= 2) return "bg-yellow-100 text-yellow-800 dark:bg-yellow-900 dark:text-yellow-200";
  return "bg-neutral-100 text-neutral-600 dark:bg-neutral-800 dark:text-neutral-400";
}

function LogPanel({ logs, status, title }: { logs: string[]; status: PipelineStatus; title: string }) {
  if (logs.length === 0) return null;
  return (
    <div className="mb-6 bg-zinc-900 dark:bg-zinc-800 rounded-lg p-4 font-mono text-xs text-green-400 space-y-1">
      <div className="text-zinc-500 mb-2 font-sans text-xs uppercase tracking-wide">{title}</div>
      {logs.map((line, i) => (
        <div key={i}>› {line}</div>
      ))}
      {status === "done" && <div className="text-emerald-400 font-bold">✓ Complete</div>}
      {status === "error" && <div className="text-red-400 font-bold">✗ Failed</div>}
    </div>
  );
}

export default function Home() {
  const [analysisStatus, setAnalysisStatus] = useState<PipelineStatus>("idle");
  const [analysisLogs, setAnalysisLogs] = useState<string[]>([]);
  const [analysisError, setAnalysisError] = useState<string>("");

  const [trainStatus, setTrainStatus] = useState<PipelineStatus>("idle");
  const [trainLogs, setTrainLogs] = useState<string[]>([]);
  const [trainError, setTrainError] = useState<string>("");

  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [lookback, setLookback] = useState<LookbackSnapshot | null>(null);
  const [dbStats, setDbStats] = useState<{ training: number; upcoming: number } | null>(null);

  const busy = analysisStatus === "running" || trainStatus === "running";

  useEffect(() => {
    fetch(`${API_URL}/api/status/`)
      .then((r) => r.json())
      .then((data: StatusResult) => {
        setDbStats({ training: data.training_matches, upcoming: data.upcoming_matches });
        if (data.predictions.length > 0) {
          setPredictions(data.predictions);
          setAnalysisStatus("done");
        }
        setLookback(data.lookback ?? null);
      })
      .catch(() => {/* backend not running yet */});
  }, []);

  async function runAnalysis() {
    setAnalysisStatus("running");
    setAnalysisLogs(["Starting analysis pipeline..."]);
    setAnalysisError("");
    setPredictions([]);
    setLookback(null);

    try {
      const response = await fetch(`${API_URL}/api/run-analysis/`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });

      if (!response.ok) {
        const text = await response.text();
        throw new Error(`HTTP ${response.status}: ${text.slice(0, 200)}`);
      }

      const data: AnalysisResult = await response.json();
      setAnalysisLogs(data.logs);
      setPredictions(data.predictions ?? []);
      setLookback(data.lookback ?? null);
      setDbStats({ training: data.training_matches, upcoming: data.upcoming_matches });
      setAnalysisStatus(data.status === "complete" ? "done" : "error");
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setAnalysisError(msg);
      setAnalysisStatus("error");
    }
  }

  async function runTraining() {
    setTrainStatus("running");
    setTrainLogs(["Starting full model retrain — this may take a few minutes..."]);
    setTrainError("");

    try {
      const response = await fetch(`${API_URL}/api/train-model/`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });

      if (!response.ok) {
        const text = await response.text();
        throw new Error(`HTTP ${response.status}: ${text.slice(0, 200)}`);
      }

      const data: TrainResult = await response.json();
      setTrainLogs(data.logs);
      if (data.training_matches !== undefined) {
        setDbStats({ training: data.training_matches, upcoming: data.upcoming_matches });
      }
      setTrainStatus(data.status === "complete" ? "done" : "error");
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setTrainError(msg);
      setTrainStatus("error");
    }
  }

  const hasEdge = predictions.filter((p) => p.model_edge > 0.02);
  const noEdge = predictions.filter((p) => p.model_edge <= 0.02);
  const highConfidenceBucket = lookback?.bucket_summary.find((bucket) => bucket.bucket === "0.75-0.79") ?? null;

  return (
    <div className="min-h-screen bg-zinc-50 dark:bg-zinc-950 text-neutral-800 dark:text-neutral-200 font-sans">
      <div className="max-w-5xl mx-auto px-6 py-10">

        {/* Header */}
        <div className="mb-8">
          <h1 className="text-3xl font-bold tracking-tight mb-1">
            LigaPro Ecuador — Betting Intelligence
          </h1>
          <p className="text-sm text-neutral-500 dark:text-neutral-400">
            National league matches only · Logistic Regression + Kelly Criterion
          </p>
        </div>

        {/* DB stats bar */}
        {dbStats && (
          <div className="flex gap-6 mb-6 text-sm text-neutral-500 dark:text-neutral-400">
            <span>
              <span className="font-semibold text-neutral-700 dark:text-neutral-300">{dbStats.training}</span> training matches
            </span>
            <span>
              <span className="font-semibold text-neutral-700 dark:text-neutral-300">{dbStats.upcoming}</span> upcoming fixtures
            </span>
            <span>
              <span className="font-semibold text-neutral-700 dark:text-neutral-300">{predictions.length}</span> predictions
            </span>
          </div>
        )}

        {lookback && (
          <section className="mb-8 rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <div>
                <h2 className="text-lg font-semibold">Prediction Lookback</h2>
                <p className="text-sm text-neutral-500 dark:text-neutral-400">
                  Evaluates stored predictions against finished results. Threshold: {(lookback.threshold * 100).toFixed(0)}%.
                </p>
              </div>
              <div className="text-xs text-neutral-500 dark:text-neutral-400">
                Last run {new Date(lookback.created_at).toLocaleString("es-EC")}
              </div>
            </div>

            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4 text-sm">
              <StatCard label="Eligible" value={lookback.eligible_predictions.toString()} />
              <StatCard label="High confidence" value={lookback.high_confidence_predictions.toString()} />
              <StatCard label="Hit rate" value={`${(lookback.high_confidence_hit_rate * 100).toFixed(1)}%`} accent={lookback.high_confidence_hit_rate < 0.5 ? "text-red-600" : "text-emerald-600"} />
              <StatCard label="Calibration gap" value={lookback.calibration_gap.toFixed(3)} accent={lookback.calibration_gap > 0.12 ? "text-amber-600" : "text-emerald-600"} />
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-4 text-sm">
              <StatCard label="Brier score" value={lookback.brier_score.toFixed(3)} />
              <StatCard label="Leakage excluded" value={lookback.leakage_excluded_predictions.toString()} />
              <StatCard label="Avg predicted win" value={`${(lookback.average_predicted_probability * 100).toFixed(1)}%`} />
            </div>

            {highConfidenceBucket && (
              <div className="mb-4 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900 dark:border-amber-900/50 dark:bg-amber-950/40 dark:text-amber-100">
                <div className="font-semibold mb-1">High-confidence bucket: {highConfidenceBucket.bucket}</div>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  <div>Count: {highConfidenceBucket.count}</div>
                  <div>Hit rate: {(highConfidenceBucket.hit_rate * 100).toFixed(1)}%</div>
                  <div>Actual win rate: {(highConfidenceBucket.actual_win_rate * 100).toFixed(1)}%</div>
                  <div>Upset rate: {(highConfidenceBucket.upset_rate * 100).toFixed(1)}%</div>
                </div>
              </div>
            )}

            <div className="overflow-hidden rounded-xl border border-zinc-200 dark:border-zinc-800">
              <div className="grid grid-cols-5 gap-px bg-zinc-200 dark:bg-zinc-800 text-xs font-semibold uppercase tracking-wide text-neutral-500 dark:text-neutral-400">
                <div className="bg-white dark:bg-zinc-900 px-3 py-2">Bucket</div>
                <div className="bg-white dark:bg-zinc-900 px-3 py-2">Count</div>
                <div className="bg-white dark:bg-zinc-900 px-3 py-2">Hit rate</div>
                <div className="bg-white dark:bg-zinc-900 px-3 py-2">Actual</div>
                <div className="bg-white dark:bg-zinc-900 px-3 py-2">Upset rate</div>
              </div>
              {lookback.bucket_summary.map((bucket) => (
                <div key={bucket.bucket} className="grid grid-cols-5 gap-px bg-zinc-100 dark:bg-zinc-800 text-sm">
                  <div className="bg-white dark:bg-zinc-900 px-3 py-2 font-medium">{bucket.bucket}</div>
                  <div className="bg-white dark:bg-zinc-900 px-3 py-2">{bucket.count}</div>
                  <div className="bg-white dark:bg-zinc-900 px-3 py-2">{(bucket.hit_rate * 100).toFixed(1)}%</div>
                  <div className="bg-white dark:bg-zinc-900 px-3 py-2">{(bucket.actual_win_rate * 100).toFixed(1)}%</div>
                  <div className="bg-white dark:bg-zinc-900 px-3 py-2">{(bucket.upset_rate * 100).toFixed(1)}%</div>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Action buttons */}
        <div className="flex flex-wrap gap-3 mb-8">
          {/* Run Analysis */}
          <button
            onClick={runAnalysis}
            disabled={busy}
            className="px-6 py-3 rounded-lg font-semibold text-white bg-blue-600 hover:bg-blue-700 disabled:bg-blue-400 disabled:cursor-not-allowed transition-colors shadow-sm"
          >
            {analysisStatus === "running" ? (
              <span className="flex items-center gap-2">
                <Spinner />
                Running analysis...
              </span>
            ) : "Run National Analysis"}
          </button>

          {/* Retrain Model */}
          <button
            onClick={runTraining}
            disabled={busy}
            className="px-6 py-3 rounded-lg font-semibold text-white bg-amber-600 hover:bg-amber-700 disabled:bg-amber-400 disabled:cursor-not-allowed transition-colors shadow-sm"
            title="Syncs all historical data (API-Football 2022-2024 + ESPN) and retrains the model. Run monthly."
          >
            {trainStatus === "running" ? (
              <span className="flex items-center gap-2">
                <Spinner />
                Retraining model...
              </span>
            ) : "Retrain Model"}
          </button>
        </div>

        {/* Training logs */}
        <LogPanel logs={trainLogs} status={trainStatus} title="Model training log" />
        {trainStatus === "error" && (
          <div className="mb-6 bg-red-50 dark:bg-red-950 border border-red-200 dark:border-red-800 rounded-lg p-4 text-sm text-red-700 dark:text-red-300">
            <span className="font-semibold">Training error: </span>{trainError}
          </div>
        )}

        {/* Analysis logs */}
        <LogPanel logs={analysisLogs} status={analysisStatus} title="Analysis pipeline log" />
        {analysisStatus === "error" && (
          <div className="mb-6 bg-red-50 dark:bg-red-950 border border-red-200 dark:border-red-800 rounded-lg p-4 text-sm text-red-700 dark:text-red-300">
            <span className="font-semibold">Analysis error: </span>{analysisError}
          </div>
        )}

        {/* Predictions with positive edge */}
        {hasEdge.length > 0 && (
          <section className="mb-10">
            <h2 className="text-lg font-semibold mb-4 flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-emerald-500 inline-block" />
              Value Bets ({hasEdge.length})
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {hasEdge.map((p) => (
                <div
                  key={p.id}
                  className="bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-700 rounded-xl p-5 shadow-sm"
                >
                  <div className="mb-3">
                    <h3 className="font-semibold leading-tight">
                      {p.match.home_team.name}
                    </h3>
                    <p className="text-sm text-neutral-400">vs {p.match.away_team.name}</p>
                    <p className="text-xs text-neutral-400 mt-0.5">
                      {new Date(p.match.match_date).toLocaleDateString("es-EC", {
                        weekday: "short", day: "numeric", month: "short"
                      })}
                    </p>
                  </div>

                  <div className="space-y-2 text-sm">
                    <div className="flex justify-between">
                      <span className="text-neutral-500">Model prob</span>
                      <span className="font-mono">{(p.predicted_probability * 100).toFixed(1)}%</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">Implied prob</span>
                      <span className="font-mono">
                        {p.bookmaker_odds > 0
                          ? ((1 / p.bookmaker_odds) * 100).toFixed(1) + "%"
                          : "—"}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-500">Edge</span>
                      <span className={`font-mono ${edgeColor(p.model_edge)}`}>
                        {(p.model_edge * 100).toFixed(2)}%
                      </span>
                    </div>
                    <div className="flex justify-between items-center pt-1 border-t border-zinc-100 dark:border-zinc-800">
                      <span className="text-neutral-500">Kelly stake</span>
                      <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${kellyBadge(p.kelly_criterion_stake ?? 0)}`}>
                        {(p.kelly_criterion_stake ?? 0).toFixed(2)}% bankroll
                      </span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Evaluated but no edge */}
        {noEdge.length > 0 && (
          <section>
            <h2 className="text-base font-medium mb-3 text-neutral-500">
              Monitored — no edge ({noEdge.length})
            </h2>
            <div className="divide-y divide-zinc-100 dark:divide-zinc-800 border border-zinc-200 dark:border-zinc-700 rounded-xl overflow-hidden">
              {noEdge.map((p) => (
                <div key={p.id} className="flex items-center justify-between px-4 py-3 bg-white dark:bg-zinc-900 text-sm">
                  <div>
                    <span className="font-medium">{p.match.home_team.name}</span>
                    <span className="text-neutral-400 mx-1">vs</span>
                    <span>{p.match.away_team.name}</span>
                  </div>
                  <div className="flex gap-4 text-neutral-400 font-mono text-xs">
                    <span>{(p.predicted_probability * 100).toFixed(1)}%</span>
                    <span className={edgeColor(p.model_edge)}>
                      {p.model_edge > 0 ? "+" : ""}{(p.model_edge * 100).toFixed(2)}%
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Empty state */}
        {!busy && predictions.length === 0 && analysisStatus !== "error" && (
          <div className="text-center py-20 text-neutral-400">
            <p className="text-lg mb-2">No predictions yet</p>
            <p className="text-sm">
              Click <span className="font-semibold text-blue-500">Run National Analysis</span> to sync upcoming fixtures and score them with the saved model.
            </p>
            <p className="text-sm mt-1">
              Use <span className="font-semibold text-amber-500">Retrain Model</span> once a month to incorporate new match results.
            </p>
          </div>
        )}

      </div>
    </div>
  );
}

function Spinner() {
  return (
    <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24" fill="none">
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
    </svg>
  );
}

function StatCard({ label, value, accent }: { label: string; value: string; accent?: string }) {
  return (
    <div className="rounded-xl border border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-zinc-950">
      <div className="text-xs uppercase tracking-wide text-neutral-500 dark:text-neutral-400">{label}</div>
      <div className={`mt-1 text-lg font-semibold ${accent ?? "text-neutral-900 dark:text-neutral-100"}`}>{value}</div>
    </div>
  );
}
