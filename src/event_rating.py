"""Event-based team rating: each event is its own unit instead of each calendar year.

- A team's rating carries from one event to the next. At the start of each new event (the team's
  first map in a tournament it hasn't played), it is pulled toward its tier's starting rating:
  rating = mean + carry^(1 + extra_gap/180) * (rating - mean), where extra_gap is days off past 30.
- Each map moves the rating by K * event weight * Bo weight * (won - expected), so a Masters
  counts for more than a Challengers split.
- Round margin (PARAMS["mov"]): "none" uses won/lost only, "share" uses the round share
  (13-2 -> 0.87, 13-11 -> 0.54) as the result, "log" scales K by ln(margin + 1), damped when the
  favourite wins (538-style), so blowouts move ratings more than close maps.
- Features: current rating, rating going into this event, form inside this event, and results
  over the last few events.
- EventGlicko: the same event structure as a Glicko-2 rating, which keeps an uncertainty (RD) next
  to each rating. New teams and teams starting a new event are uncertain and move fast; teams that
  play a lot settle. One day of maps is one rating period.

Usage (tune carry and K on the validation split, Elo alone):
    python src/event_rating.py data/maps_all.parquet            # Elo grid (mov x K x carry)
    python src/event_rating.py data/maps_all.parquet --glicko   # Glicko-2 grid
"""
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

TIER_START = {1: 1500.0, 2: 1400.0, 3: 1300.0}
BO_WEIGHT = {1: 0.6, 3: 1.0, 5: 1.2}
PARAMS = {
    "K": 12.0,                # tuned on 2025 H2 maps with mov "log" (0.6724; won/lost only, K 16: 0.6748)
    "carry": 0.9,             # share of a rating's distance from the tier mean kept into a new event
    "gap_free_days": 30,      # normal break between events: no extra pull
    "gap_scale_days": 180,    # every 180 extra days off is one more carry step
    "w_international": 1.25,  # Masters / Champions
    "w_tier1": 1.0,           # VCT leagues, Kickoffs
    "w_tier2": 0.8,           # Challengers, qualifier playoffs
    "w_tier3": 0.6,           # open qualifiers
    "w_offseason": 0.5,       # showmatches / off-season events
    "last_events": 3,         # "recent events" window
    "mov": "log",             # round margin: "none", "share" or "log" (see module docstring). "share"
                              # tunes the same (0.6719) but squashes ratings, so diff/400 is no longer a win chance
}
OFFSEASON_WORDS = ("red bull", "showmatch", "off-season", "offseason", "invitational")


def event_weight(tournament, international, tier, params=PARAMS):
    name = str(tournament).lower()
    if any(w in name for w in OFFSEASON_WORDS):
        return params["w_offseason"]
    if international:
        return params["w_international"]
    return params.get(f"w_tier{int(tier)}", params["w_tier3"])


def expected(r_a, r_b):
    return 1 / (1 + 10 ** ((r_b - r_a) / 400))


def round_share(won, rounds_won, rounds_lost):
    """Share of rounds won, or the plain map result when round scores are missing."""
    if rounds_won is None or rounds_lost is None or rounds_won != rounds_won or rounds_won + rounds_lost == 0:
        return float(won)
    return rounds_won / (rounds_won + rounds_lost)


def mov_multiplier(won, rounds_won, rounds_lost, gap_a):
    """538-style margin multiplier: ln(margin + 1), smaller when the favourite (by gap_a = r_a - r_b) wins."""
    if rounds_won is None or rounds_lost is None or rounds_won != rounds_won:
        return 1.0
    winner_gap = gap_a if won else -gap_a
    return np.log(abs(rounds_won - rounds_lost) + 1) * 2.2 / (0.001 * winner_gap + 2.2)


class Team:
    def __init__(self, rating, tier):
        self.rating = rating
        self.tier = tier
        self.event = None
        self.event_start = rating
        self.events = []                       # tournaments in the order the team played them
        self.results = defaultdict(list)       # tournament -> [(won, expected, weight)]
        self.last_date = None


class EventElo:
    def __init__(self, params=None):
        self.p = {**PARAMS, **(params or {})}
        self.teams = {}

    def enter(self, team, tournament, tier, date):
        """Call before the team's maps on `date`: starts a new event for it if this tournament is new."""
        tier = int(tier)
        t = self.teams.get(team)
        if t is None:
            t = self.teams[team] = Team(TIER_START.get(tier, 1300.0), tier)
        if tournament not in t.events:
            if t.events:   # not the first event: pull toward the tier mean, more after a long break
                gap = max((date - t.last_date).days - self.p["gap_free_days"], 0) if t.last_date is not None else 0
                carry = self.p["carry"] ** (1 + gap / self.p["gap_scale_days"])
                mean = TIER_START.get(tier, 1300.0)
                t.rating = mean + carry * (t.rating - mean)
            t.events.append(tournament)
            t.event_start = t.rating
            t.tier = tier
        t.event = tournament
        return t

    def features(self, team):
        t = self.teams[team]
        now = t.results.get(t.event, [])
        in_event = (sum(w for w, _, _ in now) + 0.5 * 4) / (len(now) + 4)
        past = [e for e in t.events if e != t.event][-self.p["last_events"]:]
        rows = [r for e in past for r in t.results[e]]
        wsum = sum(w for _, _, w in rows)
        wr = (sum(won * w for won, _, w in rows) + 0.5 * 4) / (wsum + 4)
        adj = sum((won - ex) * w for won, ex, w in rows) / (wsum + 5)
        return {"event_elo": t.rating, "event_start_elo": t.event_start, "in_event_form": in_event,
                "last_events_wr": wr, "last_events_adj": adj, "events_played": np.log1p(len(t.events))}

    def update(self, team_a, team_b, a_won, tournament, international, tier, best_of,
               rounds_won=None, rounds_lost=None):
        """rounds_won / rounds_lost are team A's; without them every mode falls back to won/lost."""
        a, b = self.teams[team_a], self.teams[team_b]
        ea = expected(a.rating, b.rating)
        w = event_weight(tournament, international, tier, self.p)
        bo = BO_WEIGHT.get(int(best_of), 1.0) if best_of == best_of else 1.0
        mov = self.p["mov"]
        if mov == "share":
            delta = self.p["K"] * w * bo * (round_share(a_won, rounds_won, rounds_lost) - ea)
        elif mov == "log":
            mult = mov_multiplier(a_won, rounds_won, rounds_lost, a.rating - b.rating)
            delta = self.p["K"] * w * bo * mult * (a_won - ea)
        else:
            delta = self.p["K"] * w * bo * (a_won - ea)
        a.results[tournament].append((a_won, ea, w))
        b.results[tournament].append((1 - a_won, 1 - ea, w))
        a.rating += delta
        b.rating -= delta
        return ea


def run(maps, params=None):
    """Every map's pre-map ratings (as of the start of its day). Returns (match_id, map, team_a, team_b, ea, a_won, date)."""
    elo = EventElo(params)
    out = []
    maps = maps.copy()
    maps["tier"] = maps["tier"].fillna(1).astype(int) if "tier" in maps else 1
    if "best_of" not in maps:
        maps["best_of"] = np.nan
    for date, day in maps.groupby("date", sort=True):
        for (team, tourn), g in day.groupby(["team", "tournament"], sort=False):
            elo.enter(team, tourn, g["tier"].min(), date)
        pairs = [g for _, g in day.groupby(["match_id", "map"], sort=False) if len(g) == 2]
        for g in pairs:
            a, b = sorted(g.to_dict("records"), key=lambda r: r["team"])
            out.append((a["match_id"], a["map"], a["team"], b["team"],
                        expected(elo.teams[a["team"]].rating, elo.teams[b["team"]].rating), a["won"], date))
        for g in pairs:
            a, b = g.to_dict("records")
            elo.update(a["team"], b["team"], a["won"], a["tournament"], a["international"],
                       max(a["tier"], b["tier"]), a["best_of"], a["rounds_won"], a["rounds_lost"])
        for t in set(day["team"]):
            elo.teams[t].last_date = date
    return pd.DataFrame(out, columns=["match_id", "map", "team_a", "team_b", "p_a", "a_won", "date"])


def fit_scale(r, lo):
    """Win-probability scale on the rating gap, fitted on maps before `lo` (round-share ratings are squashed)."""
    from sklearn.linear_model import LogisticRegression
    p = np.clip(r["p_a"], 1e-6, 1 - 1e-6)
    x = np.log(p / (1 - p)).to_numpy().reshape(-1, 1)
    fit = (r["date"] >= "2023-06-01") & (r["date"] < lo)
    m = LogisticRegression(fit_intercept=False, C=1e6).fit(np.vstack([x[fit], -x[fit]]),
                                                            np.concatenate([r["a_won"][fit], 1 - r["a_won"][fit]]))
    return float(m.coef_[0, 0])


def score_run(r, lo, hi):
    """Valid log loss raw and after the win-probability scale fitted on earlier maps."""
    from sklearn.metrics import log_loss
    scale = fit_scale(r, lo)
    v = r[(r["date"] >= lo) & (r["date"] < hi)]
    p = np.clip(v["p_a"], 1e-6, 1 - 1e-6)
    p_scaled = 1 / (1 + np.exp(-scale * np.log(p / (1 - p))))
    return log_loss(v["a_won"], p), log_loss(v["a_won"], p_scaled), scale


ELO_GRID = {"none": (12, 16, 20, 24), "log": (6, 8, 12, 16), "share": (32, 48, 64, 96)}


def tune(maps, lo="2025-07-01", hi="2026-01-01"):
    """Grid search round-margin mode, K and carry on the validation split by map log loss (after scaling)."""
    results = []
    for mov, ks in ELO_GRID.items():
        for carry in (0.8, 0.85, 0.9):
            for k in ks:
                raw, scaled, scale = score_run(run(maps, {"carry": carry, "K": k, "mov": mov}), lo, hi)
                results.append({"mov": mov, "carry": carry, "K": k, "raw": raw, "valid_log_loss": scaled,
                                "scale": scale})
                print(f"  {mov:<5} carry {carry:.2f}  K {k:>2}: {scaled:.4f} (raw {raw:.4f}, scale {scale:.2f})",
                      flush=True)
    best = min(results, key=lambda x: x["valid_log_loss"])
    print(f"best: mov {best['mov']}, carry {best['carry']}, K {best['K']} ({best['valid_log_loss']:.4f})")
    return best


# ---------------------------------------------------------------- Glicko-2

G2 = 173.7178   # Glicko-1 <-> Glicko-2 scale
GLICKO_PARAMS = {
    "rd_start": {1: 200.0, 2: 250.0, 3: 300.0},   # starting RD by tier: open qualifier teams are least known
    "rd_max": 350.0,
    # tuned on 2025 H2 maps: 0.6704 log loss (event Elo won/lost only: 0.6748, with mov "log": 0.6724)
    "rd_daily": 5.0,          # RD growth per idle day (in quadrature: sqrt(days) * rd_daily)
    "event_rd_bump": 20.0,    # RD added (in quadrature) at the start of each new event
    "pull": 1.0,              # share of distance from the tier mean kept into a new event (1 = no pull)
    "tau": 0.3,               # volatility change limit (barely matters here)
    "sigma": 0.06,            # starting volatility
    "mov": "share",           # "none" (won/lost) or "share" (round share as the score)
    "win_scale": 1.6,         # round-share ratings are squashed: logit of P(map win) = scale * Glicko logit
}


def _g(phi):
    return 1 / np.sqrt(1 + 3 * phi ** 2 / np.pi ** 2)


class GTeam:
    def __init__(self, mu, phi, sigma, tier):
        self.mu, self.phi, self.sigma, self.tier = mu, phi, sigma, tier
        self.events = []
        self.last_date = None    # last day this team's RD was brought up to date
        self.games = []          # this day's (opp_mu, opp_phi, score, weight)


class EventGlicko:
    """Glicko-2 with event starts. Same calls as EventElo: enter() per team per day, features() and
    pair_logit() before the day's maps, update() per map, then end_day(date) once the day is done."""

    def __init__(self, params=None, elo_params=None):
        self.p = {**GLICKO_PARAMS, **(params or {})}
        self.ep = {**PARAMS, **(elo_params or {})}
        self.teams = {}

    def enter(self, team, tournament, tier, date):
        tier = int(tier)
        t = self.teams.get(team)
        if t is None:
            mu = (TIER_START.get(tier, 1300.0) - 1500) / G2
            t = self.teams[team] = GTeam(mu, self.p["rd_start"].get(tier, self.p["rd_max"]) / G2,
                                         self.p["sigma"], tier)
            t.last_date = date
        days = (date - t.last_date).days if t.last_date is not None else 0
        add = days * (self.p["rd_daily"] / G2) ** 2
        if tournament not in t.events:
            if t.events:   # a new event: less sure of the team, more so after a long break
                gap = max(days - self.ep["gap_free_days"], 0)
                add += (self.p["event_rd_bump"] / G2) ** 2 * (1 + gap / self.ep["gap_scale_days"])
                mean = (TIER_START.get(tier, 1300.0) - 1500) / G2
                t.mu = mean + self.p["pull"] * (t.mu - mean)
            t.events.append(tournament)
            t.tier = tier
        t.phi = min(np.sqrt(t.phi ** 2 + add), self.p["rd_max"] / G2)
        t.last_date = date
        return t

    def features(self, team):
        t = self.teams[team]
        return {"glicko_mu": 1500 + G2 * t.mu, "glicko_phi": G2 * t.phi}

    def pair_logit(self, team_a, team_b):
        """Logit of P(A beats B), with both teams' uncertainty widening the odds toward 50/50."""
        a, b = self.teams[team_a], self.teams[team_b]
        return float(self.p["win_scale"] * _g(np.sqrt(a.phi ** 2 + b.phi ** 2)) * (a.mu - b.mu))

    def update(self, team_a, team_b, a_won, tournament, international, tier, best_of,
               rounds_won=None, rounds_lost=None):
        """Records the map; ratings move in end_day() (both teams use their start-of-day ratings)."""
        a, b = self.teams[team_a], self.teams[team_b]
        w = event_weight(tournament, international, tier, self.ep)
        w *= BO_WEIGHT.get(int(best_of), 1.0) if best_of == best_of else 1.0
        s = round_share(a_won, rounds_won, rounds_lost) if self.p["mov"] == "share" else float(a_won)
        a.games.append((b.mu, b.phi, s, w))
        b.games.append((a.mu, a.phi, 1 - s, w))

    def _volatility(self, t, v, delta):
        tau, phi, sigma = self.p["tau"], t.phi, t.sigma
        a = np.log(sigma ** 2)

        def f(x):
            ex = np.exp(x)
            return ex * (delta ** 2 - phi ** 2 - v - ex) / (2 * (phi ** 2 + v + ex) ** 2) - (x - a) / tau ** 2

        A = a
        if delta ** 2 > phi ** 2 + v:
            B = np.log(delta ** 2 - phi ** 2 - v)
        else:
            k = 1
            while f(a - k * tau) < 0:
                k += 1
            B = a - k * tau
        fa, fb = f(A), f(B)
        for _ in range(100):
            if abs(B - A) <= 1e-6:
                break
            C = A + (A - B) * fa / (fb - fa)
            fc = f(C)
            if fc * fb <= 0:
                A, fa = B, fb
            else:
                fa /= 2
            B, fb = C, fc
        return np.exp(A / 2)

    def end_day(self, date):
        for t in self.teams.values():
            if not t.games:
                continue
            opp_mu, opp_phi, s, w = (np.array(x) for x in zip(*t.games))
            g = _g(opp_phi)
            e = 1 / (1 + np.exp(-g * (t.mu - opp_mu)))
            v = 1 / np.sum(w * g ** 2 * e * (1 - e))
            gain = np.sum(w * g * (s - e))
            t.sigma = self._volatility(t, v, v * gain)
            phi_star = np.sqrt(t.phi ** 2 + t.sigma ** 2)
            t.phi = 1 / np.sqrt(1 / phi_star ** 2 + 1 / v)
            t.mu += t.phi ** 2 * gain
            t.games = []
            t.last_date = date


def run_glicko(maps, params=None, elo_params=None):
    """Every map's pre-day Glicko-2 win probability, same columns as run()."""
    gl = EventGlicko(params, elo_params)
    out = []
    maps = maps.copy()
    maps["tier"] = maps["tier"].fillna(1).astype(int) if "tier" in maps else 1
    if "best_of" not in maps:
        maps["best_of"] = np.nan
    for date, day in maps.groupby("date", sort=True):
        for (team, tourn), g in day.groupby(["team", "tournament"], sort=False):
            gl.enter(team, tourn, g["tier"].min(), date)
        pairs = [g for _, g in day.groupby(["match_id", "map"], sort=False) if len(g) == 2]
        for g in pairs:
            a, b = sorted(g.to_dict("records"), key=lambda r: r["team"])
            out.append((a["match_id"], a["map"], a["team"], b["team"],
                        1 / (1 + np.exp(-gl.pair_logit(a["team"], b["team"]))), a["won"], date))
        for g in pairs:
            a, b = g.to_dict("records")
            gl.update(a["team"], b["team"], a["won"], a["tournament"], a["international"],
                      max(a["tier"], b["tier"]), a["best_of"], a["rounds_won"], a["rounds_lost"])
        gl.end_day(date)
    return pd.DataFrame(out, columns=["match_id", "map", "team_a", "team_b", "p_a", "a_won", "date"])


def tune_glicko(maps, lo="2025-07-01", hi="2026-01-01"):
    """Grid search the Glicko-2 settings on the validation split by map log loss (after scaling)."""
    results = []
    for mov in ("none", "share"):
        for tau in (0.3, 0.6):
            for bump in (30, 60, 100):
                for daily in (1.0, 3.0):
                    for pull in (1.0, 0.9):
                        prm = {"mov": mov, "tau": tau, "event_rd_bump": bump, "rd_daily": daily, "pull": pull}
                        raw, scaled, scale = score_run(run_glicko(maps, prm), lo, hi)
                        results.append({**prm, "raw": raw, "valid_log_loss": scaled, "scale": scale})
                        print(f"  {mov:<5} tau {tau}  bump {bump:>3}  daily {daily}  pull {pull}: "
                              f"{scaled:.4f} (raw {raw:.4f}, scale {scale:.2f})", flush=True)
    best = min(results, key=lambda x: x["valid_log_loss"])
    print("best:", {k: best[k] for k in ("mov", "tau", "event_rd_bump", "rd_daily", "pull", "valid_log_loss")})
    return best


if __name__ == "__main__":
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    import players as players_mod
    maps = players_mod.canonical(pd.read_parquet(sys.argv[1]))
    tune_glicko(maps) if "--glicko" in sys.argv else tune(maps)
