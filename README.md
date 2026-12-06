# ============================================================
# FOOTBALL PREDICTOR 5.0 - VERSIÓN DEFINITIVA
# Python 3.9+ | Pydroid 3 | football-data.org
# ============================================================

import os
import csv
import json
import time
import math
import random
import requests
from datetime import datetime, timedelta, timezone
from collections import defaultdict, Counter

# ================= CONFIGURACIÓN =================

TOKEN = "d00ee56192d14f4aa0d21df97a1720c3"

BASE_URL = "https://api.football-data.org/v4"

COMPETITIONS = {
    "PL": "Premier League",
    "PD": "La Liga",
    "BL1": "Bundesliga",
    "SA": "Serie A",
    "FL1": "Ligue 1",
    "DED": "Eredivisie",
    "PPL": "Primeira Liga",
    "ELC": "Championship",
    "CL": "Champions League",
    "BSA": "Brasileirão"
}

CACHE_FILE = "football_cache.json"
MODEL_FILE = "football_model.json"
PREDICTIONS_FILE = "football_predictions.csv"
RESULTS_FILE = "football_results.csv"

CACHE_HOURS = 4
RECENT_MATCHES = 14
BOOTSTRAP_ITERATIONS = 180
MONTE_CARLO_ITERATIONS = 8000
REQUEST_TIMEOUT = 25

DEFAULT_MODEL = {
    "elo_home_advantage": 65.0,
    "elo_scale": 400.0,
    "elo_goal_factor": 0.00065,
    "home_advantage": 1.10,
    "shrinkage": 6.0,
    "learning_rate": 0.06,
    "rho": -0.13,
    "last_backtest_accuracy": 0.0,
    "backtest_count": 0,
    "version": "5.0"
}

# ================= UTILIDADES =================

def clamp(value, low, high):
    return max(low, min(high, value))

def percentage(value):
    return round(value * 100, 2)

def fair_odds(probability):
    if probability <= 0:
        return None
    return round(1.0 / probability, 2)

def poisson_sample(lam):
    if lam <= 0:
        return 0
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        k += 1
        p *= random.random()
        if p <= L:
            return k - 1

def poisson_prob(lam, k):
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

# ================= ARCHIVOS =================

def load_json(filename, default):
    if not os.path.exists(filename):
        return default
    try:
        with open(filename, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

def save_json(filename, data):
    try:
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"Error guardando {filename}: {e}")

def load_model():
    model = load_json(MODEL_FILE, DEFAULT_MODEL.copy())
    for k, v in DEFAULT_MODEL.items():
        model.setdefault(k, v)
    return model

def save_model(model):
    save_json(MODEL_FILE, model)

# ================= API =================

def api_get(endpoint, params=None):
    if not TOKEN:
        print("ERROR: Token no configurado")
        return None

    headers = {"X-Auth-Token": TOKEN}
    url = BASE_URL + endpoint

    try:
        r = requests.get(url, headers=headers, params=params, timeout=REQUEST_TIMEOUT)
        if r.status_code == 429:
            print("Límite de API alcanzado. Espera unos minutos.")
            return None
        if r.status_code == 403:
            print("Acceso denegado a este recurso.")
            return None
        if r.status_code != 200:
            print(f"Error API {r.status_code}")
            return None
        return r.json()
    except requests.exceptions.RequestException as e:
        print(f"Error de conexión: {e}")
        return None

def load_cache():
    return load_json(CACHE_FILE, {})

def save_cache(cache):
    save_json(CACHE_FILE, cache)

def get_competition_matches(code, cache):
    now = time.time()
    cached = cache.get(code)
    if cached and (now - cached.get("timestamp", 0)) < CACHE_HOURS * 3600:
        return cached.get("matches", [])

    date_to = datetime.now(timezone.utc).date()
    date_from = date_to - timedelta(days=400)

    params = {
        "dateFrom": date_from.isoformat(),
        "dateTo": date_to.isoformat(),
        "status": "FINISHED"
    }

    print(f"Descargando historial: {code}...")
    data = api_get(f"/competitions/{code}/matches", params)
    if not data:
        return cached.get("matches", []) if cached else []

    matches = data.get("matches", [])
    cache[code] = {"timestamp": now, "matches": matches}
    save_cache(cache)
    return matches

def get_upcoming_matches(code, days=2):
    today = datetime.now(timezone.utc).date()
    params = {
        "dateFrom": today.isoformat(),
        "dateTo": (today + timedelta(days=days)).isoformat(),
        "status": "SCHEDULED"
    }
    data = api_get(f"/competitions/{code}/matches", params)
    return data.get("matches", []) if data else []

# ================= PREPARACIÓN =================

def prepare_matches(raw_matches):
    matches = []
    for m in raw_matches:
        score = m.get("score", {}).get("fullTime", {})
        hg = score.get("home")
        ag = score.get("away")
        if not isinstance(hg, int) or not isinstance(ag, int):
            continue
        home = m.get("homeTeam", {}).get("name")
        away = m.get("awayTeam", {}).get("name")
        if not home or not away:
            continue
        matches.append({
            "date": m.get("utcDate", ""),
            "home": home,
            "away": away,
            "hg": hg,
            "ag": ag,
            "competition": m.get("competition", {}).get("code", "")
        })
    matches.sort(key=lambda x: x["date"])
    return matches

def calculate_league_averages(matches):
    if not matches:
        return 1.45, 1.15
    home_avg = sum(m["hg"] for m in matches) / len(matches)
    away_avg = sum(m["ag"] for m in matches) / len(matches)
    return max(0.35, home_avg), max(0.30, away_avg)

# ================= ELO =================

def calculate_elo_ratings(matches, model):
    ratings = defaultdict(lambda: 1500.0)
    k_base = 22.0
    home_adv = model["elo_home_advantage"]
    scale = model["elo_scale"]

    for m in matches:
        home, away = m["home"], m["away"]
        rh, ra = ratings[home], ratings[away]
        expected = 1.0 / (1.0 + 10 ** (-(rh + home_adv - ra) / scale))
        if m["hg"] > m["ag"]:
            actual = 1.0
        elif m["hg"] == m["ag"]:
            actual = 0.5
        else:
            actual = 0.0
        goal_diff = abs(m["hg"] - m["ag"])
        margin = math.log(goal_diff + 1) + 1.0
        change = k_base * margin * (actual - expected)
        ratings[home] += change
        ratings[away] -= change
    return ratings

# ================= ESTADÍSTICAS =================

def get_team_matches(matches, team, before=None, limit=RECENT_MATCHES):
    result = []
    for m in matches:
        if before and m["date"] >= before:
            continue
        if m["home"] == team or m["away"] == team:
            result.append(m)
    return result[-limit:]

def calculate_team_stats(matches, team, league_home, league_away, shrinkage, before=None):
    recent = get_team_matches(matches, team, before=before)
    home_scored, home_conceded = [], []
    away_scored, away_conceded = [], []
    all_scored, all_conceded = [], []

    for m in recent:
        if m["home"] == team:
            s, c = m["hg"], m["ag"]
            home_scored.append(s)
            home_conceded.append(c)
        else:
            s, c = m["ag"], m["hg"]
            away_scored.append(s)
            away_conceded.append(c)
        all_scored.append(s)
        all_conceded.append(c)

    def avg(values, prior, weight):
        n = len(values)
        if n == 0:
            return prior
        return (sum(values) + prior * weight) / (n + weight)

    return {
        "attack_home": avg(home_scored, league_home, shrinkage),
        "defence_home": avg(home_conceded, league_away, shrinkage),
        "attack_away": avg(away_scored, league_away, shrinkage),
        "defence_away": avg(away_conceded, league_home, shrinkage)
    }

# ================= LAMBDA =================

def predict_lambdas(matches, home, away, model, ratings=None, before=None):
    filtered = [m for m in matches if not before or m["date"] < before]
    league_home, league_away = calculate_league_averages(filtered)

    home_stats = calculate_team_stats(matches, home, league_home, league_away, model["shrinkage"], before)
    away_stats = calculate_team_stats(matches, away, league_home, league_away, model["shrinkage"], before)

    home_att = home_stats["attack_home"] / league_home
    away_def = away_stats["defence_away"] / league_home
    away_att = away_stats["attack_away"] / league_away
    home_def = home_stats["defence_home"] / league_away

    home_lambda = league_home * home_att * away_def * model["home_advantage"]
    away_lambda = league_away * away_att * home_def

    if ratings:
        diff = ratings.get(home, 1500) - ratings.get(away, 1500)
        adj = math.exp(clamp(diff * model["elo_goal_factor"], -0.28, 0.28))
        home_lambda *= adj
        away_lambda /= adj

    return clamp(home_lambda, 0.18, 4.2), clamp(away_lambda, 0.18, 4.2)

# ================= DIXON-COLES + MONTE CARLO =================

def dixon_coles_matrix(home_lambda, away_lambda, rho, max_goals=8):
    matrix = {}
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = poisson_prob(home_lambda, i) * poisson_prob(away_lambda, j)
            if i == 0 and j == 0:
                p *= (1 - home_lambda * away_lambda * rho)
            elif i == 0 and j == 1:
                p *= (1 + home_lambda * rho)
            elif i == 1 and j == 0:
                p *= (1 + away_lambda * rho)
            elif i == 1 and j == 1:
                p *= (1 - rho)
            matrix[(i, j)] = max(0.0, p)
    total = sum(matrix.values())
    if total > 0:
        for k in matrix:
            matrix[k] /= total
    return matrix

def monte_carlo_from_matrix(matrix, iterations=MONTE_CARLO_ITERATIONS):
    scores = list(matrix.keys())
    probs = list(matrix.values())
    home_wins = draws = away_wins = 0
    over15 = over25 = over35 = under25 = btts = 0
    score_counts = Counter()

    for _ in range(iterations):
        idx = random.choices(range(len(scores)), weights=probs, k=1)[0]
        hg, ag = scores[idx]
        total = hg + ag
        if hg > ag:
            home_wins += 1
        elif hg == ag:
            draws += 1
        else:
            away_wins += 1
        if total >= 2: over15 += 1
        if total >= 3: over25 += 1
        if total >= 4: over35 += 1
        if total <= 2: under25 += 1
        if hg > 0 and ag > 0: btts += 1
        score_counts[(hg, ag)] += 1

    n = float(iterations)
    return {
        "home": home_wins / n,
        "draw": draws / n,
        "away": away_wins / n,
        "over15": over15 / n,
        "over25": over25 / n,
        "over35": over35 / n,
        "under25": under25 / n,
        "btts_yes": btts / n,
        "btts_no": 1 - btts / n,
        "scores": score_counts
    }

# ================= PREDICCIÓN =================

def make_prediction(matches, home, away, model, ratings):
    home_l, away_l = predict_lambdas(matches, home, away, model, ratings)
    matrix = dixon_coles_matrix(home_l, away_l, model["rho"])
    sim = monte_carlo_from_matrix(matrix)

    scores = sorted(sim["scores"].items(), key=lambda x: x[1], reverse=True)[:8]

    return {
        "home": home,
        "away": away,
        "lambda_home": round(home_l, 3),
        "lambda_away": round(away_l, 3),
        "home_win": sim["home"],
        "draw": sim["draw"],
        "away_win": sim["away"],
        "1X": sim["home"] + sim["draw"],
        "X2": sim["draw"] + sim["away"],
        "12": sim["home"] + sim["away"],
        "over15": sim["over15"],
        "over25": sim["over25"],
        "over35": sim["over35"],
        "under25": sim["under25"],
        "btts_yes": sim["btts_yes"],
        "btts_no": sim["btts_no"],
        "scores": [
            {"score": f"{h}-{a}", "probability": count / MONTE_CARLO_ITERATIONS}
            for (h, a), count in scores
        ]
    }

# ================= PRESENTACIÓN =================

def print_market(name, prob):
    print(f"{name:<26} {percentage(prob):>6.2f}%   Cuota justa: {fair_odds(prob)}")

def print_prediction(pred):
    print("\n" + "=" * 62)
    print(f"  {pred['home']}  vs  {pred['away']}")
    print("=" * 62)
    print("\nGOLES ESPERADOS")
    print(f"  Local     : {pred['lambda_home']}")
    print(f"  Visitante : {pred['lambda_away']}")
    print("\nMERCADO 1X2")
    print_market("Victoria local", pred["home_win"])
    print_market("Empate", pred["draw"])
    print_market("Victoria visitante", pred["away_win"])
    print("\nDOBLE OPORTUNIDAD")
    print_market("1X", pred["1X"])
    print_market("X2", pred["X2"])
    print_market("12", pred["12"])
    print("\nMERCADO DE GOLES")
    print_market("Más de 1.5", pred["over15"])
    print_market("Más de 2.5", pred["over25"])
    print_market("Más de 3.5", pred["over35"])
    print_market("Menos de 2.5", pred["under25"])
    print("\nAMBOS EQUIPOS MARCAN")
    print_market("BTTS Sí", pred["btts_yes"])
    print_market("BTTS No", pred["btts_no"])
    print("\nMARCADORES MÁS PROBABLES")
    for item in pred["scores"]:
        print(f"  {item['score']:<6} {percentage(item['probability']):>6.2f}%   → cuota {fair_odds(item['probability'])}")
    print("=" * 62)

# ================= EXPORTACIÓN =================

def export_prediction(pred, competition):
    file_exists = os.path.exists(PREDICTIONS_FILE)
    fields = [
        "date", "competition", "home", "away",
        "lambda_home", "lambda_away",
        "home_win", "draw", "away_win",
        "1X", "X2", "12",
        "over15", "over25", "over35", "under25",
        "btts_yes", "btts_no"
    ]
    row = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "competition": competition,
        "home": pred["home"],
        "away": pred["away"],
        "lambda_home": pred["lambda_home"],
        "lambda_away": pred["lambda_away"],
        "home_win": round(pred["home_win"], 4),
        "draw": round(pred["draw"], 4),
        "away_win": round(pred["away_win"], 4),
        "1X": round(pred["1X"], 4),
        "X2": round(pred["X2"], 4),
        "12": round(pred["12"], 4),
        "over15": round(pred["over15"], 4),
        "over25": round(pred["over25"], 4),
        "over35": round(pred["over35"], 4),
        "under25": round(pred["under25"], 4),
        "btts_yes": round(pred["btts_yes"], 4),
        "btts_no": round(pred["btts_no"], 4)
    }
    try:
        with open(PREDICTIONS_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    except Exception as e:
        print(f"Error exportando: {e}")

# ================= BACKTEST =================

def run_backtest(matches, model, min_train=40):
    if len(matches) < min_train + 20:
        print("No hay suficientes partidos para backtesting.")
        return model

    correct = 0
    total = 0
    print(f"\nIniciando backtest ({len(matches)} partidos)...")

    for i in range(min_train, len(matches)):
        train = matches[:i]
        test = matches[i]
        ratings = calculate_elo_ratings(train, model)
        pred = make_prediction(train, test["home"], test["away"], model, ratings)

        if test["hg"] > test["ag"]:
            real = "home"
        elif test["hg"] == test["ag"]:
            real = "draw"
        else:
            real = "away"

        probs = {"home": pred["home_win"], "draw": pred["draw"], "away": pred["away_win"]}
        predicted = max(probs, key=probs.get)

        if predicted == real:
            correct += 1
        total += 1

        if total % 30 == 0:
            print(f"  Procesados {total}...")

    accuracy = correct / total if total > 0 else 0.0
    print(f"\nAcierto real: {correct}/{total} = {percentage(accuracy)}%")
    model["last_backtest_accuracy"] = round(accuracy, 4)
    model["backtest_count"] = model.get("backtest_count", 0) + 1
    save_model(model)
    return model

# ================= MENÚ =================

def select_competition():
    print("\nCompeticiones:")
    codes = list(COMPETITIONS.keys())
    for i, code in enumerate(codes, 1):
        print(f"  {i:2d}. {code} - {COMPETITIONS[code]}")
    print(f"  {len(codes)+1:2d}. Todas")

    while True:
        try:
            choice = int(input("\nElige número: ").strip())
            if 1 <= choice <= len(codes):
                return [codes[choice - 1]]
            if choice == len(codes) + 1:
                return codes
        except ValueError:
            pass
        print("Opción no válida.")

def main():
    print("=" * 62)
    print("   FOOTBALL PREDICTOR 5.0 - VERSIÓN DEFINITIVA")
    print("=" * 62)

    model = load_model()
    cache = load_cache()

    while True:
        print("\nMENÚ")
        print("  1. Partidos de hoy y mañana")
        print("  2. Predecir partido específico")
        print("  3. Backtest + aprendizaje")
        print("  4. Ver parámetros del modelo")
        print("  5. Limpiar caché")
        print("  0. Salir")

        opt = input("\nOpción: ").strip()

        if opt == "0":
            print("Listo.")
            break

        elif opt == "1":
            codes = select_competition()
            all_matches = []
            for code in codes:
                raw = get_competition_matches(code, cache)
                all_matches.extend(prepare_matches(raw))
            all_matches.sort(key=lambda x: x["date"])
            ratings = calculate_elo_ratings(all_matches, model)

            for code in codes:
                upcoming = get_upcoming_matches(code, days=2)
                if not upcoming:
                    print(f"No hay partidos próximos en {code}")
                    continue
                print(f"\n>>> {COMPETITIONS.get(code, code)}")
                for m in upcoming:
                    home = m["homeTeam"]["name"]
                    away = m["awayTeam"]["name"]
                    date = m["utcDate"][:16].replace("T", " ")
                    pred = make_prediction(all_matches, home, away, model, ratings)
                    print_prediction(pred)
                    export_prediction(pred, code)
                    print(f"Fecha: {date}")
                    input("Enter para siguiente...")

        elif opt == "2":
            codes = select_competition()
            all_matches = []
            for code in codes:
                raw = get_competition_matches(code, cache)
                all_matches.extend(prepare_matches(raw))
            all_matches.sort(key=lambda x: x["date"])
            ratings = calculate_elo_ratings(all_matches, model)
            home = input("Equipo local: ").strip()
            away = input("Equipo visitante: ").strip()
            pred = make_prediction(all_matches, home, away, model, ratings)
            print_prediction(pred)
            export_prediction(pred, "CUSTOM")

        elif opt == "3":
            codes = select_competition()
            all_matches = []
            for code in codes:
                raw = get_competition_matches(code, cache)
                all_matches.extend(prepare_matches(raw))
            all_matches.sort(key=lambda x: x["date"])
            model = run_backtest(all_matches, model)

        elif opt == "4":
            print("\nParámetros actuales:")
            for k, v in model.items():
                print(f"  {k}: {v}")

        elif opt == "5":
            if os.path.exists(CACHE_FILE):
                os.remove(CACHE_FILE)
                print("Caché eliminada.")
            else:
                print("No había caché.")

        else:
            print("Opción no válida.")

if __name__ == "__main__":
    main()