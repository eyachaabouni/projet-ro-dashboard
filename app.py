"""
TABLEAU DE BORD : AIDE À LA NAVIGATION AÉRIENNE, TUNISIE ET VOISINS
Version complète + Vulnérabilité, Salle de Crise (Réacheminement), Front de Pareto & Monte-Carlo

Lancer depuis un terminal de l'environnement projet_ro :
    cd %USERPROFILE%\\Documents\\projet_RO
    streamlit run app.py
"""

import os
import urllib.request
import json
import warnings

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

warnings.filterwarnings("ignore")
st.set_page_config(
    page_title="Navigation aérienne : Tunisie & Méditerranée",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background-color: rgba(31, 58, 95, 0.05);
        border-left: 4px solid #1F3A5F;
        padding: 10px 14px;
        border-radius: 6px;
    }
</style>
""", unsafe_allow_html=True)

_ICI = os.path.dirname(os.path.abspath(__file__))
_LOCAL = os.path.join(_ICI, "data", "clean")          # dossier à côté de app.py (GitHub / Streamlit Cloud)
_ANCIEN = os.path.join(os.path.expanduser("~"), "Documents", "projet_RO", "data", "clean")
DOSSIER_DEFAUT = os.environ.get("PROJET_CLEAN", _LOCAL if os.path.isdir(_LOCAL) else _ANCIEN)
OBJECTIFS = ["Coût carburant", "Durée", "CO2", "Risque météo", "Inconfort"]
PRESETS = {
    "Économique": [0.60, 0.10, 0.10, 0.10, 0.10],
    "Rapide": [0.10, 0.60, 0.10, 0.10, 0.10],
    "Écologique": [0.10, 0.10, 0.60, 0.10, 0.10],
    "Confort": [0.10, 0.10, 0.10, 0.20, 0.50],
    "Équilibré": [0.20, 0.20, 0.20, 0.20, 0.20],
}
MOIS = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet",
        "Août", "Septembre", "Octobre", "Novembre", "Décembre"]
ESCALE_H = 1.5          # hypothèse : temps de correspondance ajouté à chaque escale
VENT_TRAV_MAX = 25.0    # nœuds (règle R04)
RAFALE_MAX = 40.0       # nœuds (règle R05)
DEGAGEMENT_KM = 500     # km (règle R08)


def afficher(fig):
    """Compatible avec les anciennes et les nouvelles versions de Streamlit."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def tableau(df, hide_index=True, **kw):
    """Affiche un tableau. Repli HTML si pyarrow est bloqué."""
    if not st.session_state.get("arrow_bloque", False):
        try:
            st.dataframe(df, hide_index=hide_index, **kw)
            return
        except ImportError:
            st.session_state["arrow_bloque"] = True

    def fmt(x):
        if isinstance(x, (int, float, np.number)) and not pd.isna(x):
            return f"{x:,.0f}".replace(",", " ") if abs(x) >= 100 else f"{x:.3g}"
        return str(x)

    html = df.to_html(index=not hide_index, border=0, na_rep="—", float_format=fmt, escape=True)
    st.markdown(
        """<style>
        .tab-simple {overflow-x:auto; max-height:420px; overflow-y:auto; font-size:0.85rem;}
        .tab-simple table {border-collapse:collapse; width:100%;}
        .tab-simple th {background:rgba(31,58,95,0.12); text-align:left; position:sticky; top:0;}
        .tab-simple th, .tab-simple td {padding:5px 9px; border-bottom:1px solid rgba(128,128,128,0.25);}
        </style><div class="tab-simple">""" + html + "</div>", unsafe_allow_html=True)


def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    f1, f2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((f2 - f1) / 2) ** 2 + np.cos(f1) * np.cos(f2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def hhmm(minutes):
    return f"{int(minutes // 60) % 24:02d}:{int(minutes % 60):02d}"


# ----------------------------------------------------------------- données
@st.cache_data(show_spinner=False)
def charger_csv(dossier):
    def lire(nom):
        return pd.read_csv(os.path.join(dossier, nom))
    airports = lire("airports_final.csv").merge(lire("weather_zone.csv"), on="icao", how="left")
    legs, aircraft = lire("legs_clean.csv"), lire("aircraft_clean.csv")
    regles, liens = lire("regulations_clean.csv"), lire("regulation_links.csv")
    nb = liens.groupby(["regulation_id", "cible"]).size().rename("nb").reset_index()
    regles = regles.merge(nb, left_on="id", right_on="regulation_id").drop(columns="regulation_id")
    chemin = os.path.join(dossier, "weather_monthly.csv")
    mensuel = pd.read_csv(chemin) if os.path.exists(chemin) else None
    chemin_rw = os.path.join(dossier, "runways.csv")
    runways = pd.read_csv(chemin_rw) if os.path.exists(chemin_rw) else None
    return airports, legs, aircraft, regles, mensuel, runways


@st.cache_data(show_spinner=False)
def charger_neo4j(uri, user, password):
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(uri, auth=(user, password))
    def q(cypher):
        with driver.session() as s:
            return pd.DataFrame(s.run(cypher).data())
    airports = q("""MATCH (a:Airport)-[:LOCATED_IN]->(w:WeatherZone)
        RETURN a.icao AS icao, a.iata AS iata, a.name AS name, a.city AS municipality,
        a.country AS iso_country, a.lat AS latitude_deg, a.lon AS longitude_deg,
        a.runway_max_m AS runway_max_m, w.weather_risk AS risque_meteo,
        w.gust_p95_kt AS rafale_p95_kt, w.crosswind_p95_kt AS xwind_p95_kt,
        w.rain_pct_hours AS pluie_pct_heures, w.wind_mean_kt AS vent_moy_kt,
        w.unavail_pct AS indispo_pct""")
    legs = q("""MATCH (l:Leg)-[:PART_OF]->(x:Route), (x)-[:DEPARTS_FROM]->(d:Airport),
        (x)-[:ARRIVES_AT]->(a:Airport), (l)-[:USES]->(ac:Aircraft)
        RETURN l.id AS leg_id, d.iata AS src, a.iata AS dst, ac.type AS type_oaci,
        l.distance_km AS distance_km, l.duration_h AS duree_h, l.fuel_kg AS carburant_kg,
        l.cost_usd AS cout_usd, l.co2_kg AS co2_kg, l.comfort AS confort,
        l.turbulence AS c_turbulence, l.crosswind AS c_vent_trav,
        l.delay_risk AS c_retard, l.feasible AS faisable""")
    aircraft = q("""MATCH (a:Aircraft) RETURN a.type AS type_oaci, a.name AS aircraft,
        a.mtow_kg AS mtow, a.pax_max AS pax_max, a.cruise_speed_kmh AS cruise_speed_kmh,
        a.range_km AS cruise_range, a.runway_min_m AS runway_min_m, a.source AS source""")
    regles = q("""MATCH (t)-[:SUBJECT_TO]->(g:Regulation)
        RETURN g.id AS id, g.title AS intitule, g.value AS valeur, g.status AS statut_source,
        labels(t)[0] AS cible, count(t) AS nb ORDER BY id""")
    driver.close()
    return airports, legs, aircraft, regles, None, None


def airports_du_mois(airports, mensuel, mois):
    if mensuel is None or not mois:
        return airports
    mm = mensuel[mensuel.mois == mois].set_index("icao")
    a = airports.copy()
    for col in ["rafale_p95_kt", "xwind_p95_kt", "risque_meteo", "pluie_pct_heures",
                "vent_moy_kt", "indispo_pct"]:
        if col in mm.columns:
            a[col] = a.icao.map(mm[col]).fillna(a[col] if col in a.columns else np.nan)
    return a


def preparer(legs, aircraft, prix_co2, airports):
    """Colonnes normalisées pour l'optimisation."""
    legs = legs[legs.faisable.astype(bool)].copy()
    legs = legs.merge(aircraft[["type_oaci", "mtow", "pax_max"]], on="type_oaci", how="left")
    met = airports.set_index("iata")
    rs, rd = met.loc[legs.src], met.loc[legs.dst]
    legs["c_turbulence"] = ((rs.rafale_p95_kt.values + rd.rafale_p95_kt.values) / 2 / RAFALE_MAX).clip(0, 1)
    legs["c_vent_trav"] = (rd.xwind_p95_kt.values / VENT_TRAV_MAX).clip(0, 1)
    legs["c_retard"] = (rs.risque_meteo.values + rd.risque_meteo.values) / 2
    facteur = np.where(legs.mtow < 30000, 1.3, np.where(legs.mtow > 150000, 0.8, 1.0))
    legs["inconfort"] = ((0.35 * (legs.c_turbulence * facteur).clip(0, 1)
                          + 0.25 * legs.c_vent_trav) / 0.60).round(3)
    legs["risque"] = legs.c_retard
    legs["cout_eff"] = legs.cout_usd + legs.co2_kg / 1000 * prix_co2
    for col, nom in [("cout_eff", "cout"), ("duree_h", "duree"), ("co2_kg", "co2")]:
        legs[nom + "_g"] = legs[col] / legs[col].max()
        legs[nom + "_r"] = legs[col] / legs.groupby(["src", "dst"])[col].transform("max")
    return legs


def score(df, w, suffixe):
    w = np.array(w, dtype=float)
    w = w / w.sum() if w.sum() > 0 else np.ones(5) / 5
    return (w[0] * df["cout_" + suffixe] + w[1] * df["duree_" + suffixe] + w[2] * df["co2_" + suffixe]
            + w[3] * df["risque"] + w[4] * df["inconfort"])


# ----------------------------------------------------------------- modèles existants
def meilleurs_itineraires(legs, w, penalite, origine, destination, k=4, exclus=()):
    L = legs[~legs.src.isin(exclus) & ~legs.dst.isin(exclus)].copy()
    if L.empty:
        return []
    L["score"] = score(L, w, "g")
    meilleur = L.loc[L.groupby(["src", "dst"])["score"].idxmin()]
    G = nx.DiGraph()
    for _, r in meilleur.iterrows():
        G.add_edge(r.src, r.dst, w=r.score + penalite, leg=r.leg_id)
    if origine not in G or destination not in G or not nx.has_path(G, origine, destination):
        return []
    resultats = []
    for chemin in nx.shortest_simple_paths(G, origine, destination, weight="w"):
        if len(chemin) - 1 > 3:
            continue
        ids = [G[a][b]["leg"] for a, b in zip(chemin[:-1], chemin[1:])]
        sel = L[L.leg_id.isin(ids)].set_index("leg_id").loc[ids]
        resultats.append({
            "Itinéraire": " → ".join(chemin),
            "Avions": " / ".join(sel.type_oaci),
            "Escales": len(ids) - 1,
            "Distance (km)": sel.distance_km.sum(),
            "Durée (h)": round(sel.duree_h.sum() + ESCALE_H * (len(ids) - 1), 2),
            "Carburant (kg)": sel.carburant_kg.sum(),
            "Coût ($)": sel.cout_usd.sum(),
            "CO2 (kg)": sel.co2_kg.sum(),
            "Risque météo max": round(sel.risque.max(), 3),
            "Confort": round(1 - sel.inconfort.mean(), 3),
            "Score": round(sum(G[a][b]["w"] for a, b in zip(chemin[:-1], chemin[1:])), 4),
            "chemin": chemin,
            "leg_ids": ids,
        })
        if len(resultats) >= k:
            break
    return resultats


def affecter_flotte(legs, c, capacite):
    legs = legs.reset_index(drop=True)
    routes = legs.groupby(["src", "dst"]).ngroup().values
    types = pd.factorize(legs.type_oaci)[0]
    n, nr, nt = len(legs), routes.max() + 1, types.max() + 1
    A_route, A_type = lil_matrix((nr, n)), lil_matrix((nt, n))
    for j in range(n):
        A_route[routes[j], j] = 1
        A_type[types[j], j] = 1
    res = milp(c=np.asarray(c), integrality=np.ones(n), bounds=Bounds(0, 1),
               constraints=[LinearConstraint(A_route.tocsr(), 1, 1),
                            LinearConstraint(A_type.tocsr(), 0, capacite)])
    if not res.success:
        return None
    return legs[res.x > 0.5].copy()


def verifier_conformite(leg_ids, legs, airports, aircraft):
    ap, ac = airports.set_index("iata"), aircraft.set_index("type_oaci")
    lignes = []
    for lid in leg_ids:
        l = legs[legs.leg_id == lid].iloc[0]
        a, s, d = ac.loc[l.type_oaci], ap.loc[l.src], ap.loc[l.dst]
        lib = f"{l.src}→{l.dst} ({l.type_oaci})"

        def ligne(regle, valeur, limite, statut):
            lignes.append({"Liaison": lib, "Règle": regle, "Valeur": str(valeur),
                           "Limite": str(limite), "Statut": statut})

        lim = 0.9 * a.cruise_range if pd.notna(a.cruise_range) else None
        ligne("R03 Autonomie (km)", round(l.distance_km), round(lim) if lim else "n/d",
              "✓" if lim and l.distance_km <= lim else "✗")
        for nom, aero in [("R01 Piste de départ (m)", s), ("R02 Piste d'arrivée (m)", d)]:
            ok = pd.notna(a.runway_min_m) and aero.runway_max_m >= a.runway_min_m
            ligne(nom, aero.runway_max_m, f"≥ {a.runway_min_m}", "✓" if ok else "✗")
        ligne("R04 Vent traversier à l'arrivée (kt, p95)", round(d.xwind_p95_kt, 1), f"≤ {VENT_TRAV_MAX}",
              "✓" if d.xwind_p95_kt <= VENT_TRAV_MAX else "✗")
        ligne("R05 Rafales à l'arrivée (kt, p95)", round(d.rafale_p95_kt, 1), f"≤ {RAFALE_MAX}",
              "✓" if d.rafale_p95_kt <= RAFALE_MAX else "✗")
        ligne("R06 Visibilité minimale", "non évalué", "METAR non traité", "—")
        dist = haversine(d.latitude_deg, d.longitude_deg, ap.latitude_deg, ap.longitude_deg)
        proches = ap[(ap.index != l.dst) & (dist <= DEGAGEMENT_KM)
                     & (ap.runway_max_m >= (a.runway_min_m if pd.notna(a.runway_min_m) else 0))]
        ligne(f"R08 Dégagement à ≤ {DEGAGEMENT_KM} km", ", ".join(proches.index[:4]) or "aucun dans la base",
              "≥ 1 aéroport", "✓" if len(proches) else "⚠")
        if "LY" in (s.iso_country, d.iso_country):
            ligne("R09 Zone à risque (FIR de Tripoli)", "Libye", "consulter bulletins EASA", "⚠")
    return pd.DataFrame(lignes)


def analyse_sensibilite(legs, penalite, o, d, n=200, seed=0):
    rng = np.random.default_rng(seed)
    comptes = {}
    for w in rng.dirichlet(np.ones(5), n):
        r = meilleurs_itineraires(legs, w, penalite, o, d, k=1)
        if r:
            cle = f"{r[0]['Itinéraire']}  [{r[0]['Avions']}]"
            comptes[cle] = comptes.get(cle, 0) + 1
    return (pd.Series(comptes, dtype=float) / n * 100).sort_values(ascending=False)


def bascule_carbone(legs_all, aircraft, airports, poids, penalite, o, d, prix_max=500, pas=25):
    lignes, prec = [], None
    for p in range(0, prix_max + 1, pas):
        L = preparer(legs_all, aircraft, p, airports)
        r = meilleurs_itineraires(L, poids, penalite, o, d, k=1)
        if not r:
            continue
        cle = (r[0]["Itinéraire"], r[0]["Avions"])
        if cle != prec:
            lignes.append({"À partir de ($/t CO2)": p, "Itinéraire": cle[0], "Avions": cle[1],
                           "CO2 (kg)": r[0]["CO2 (kg)"], "Coût carburant ($)": r[0]["Coût ($)"]})
            prec = cle
    return pd.DataFrame(lignes)


def courbe_vitesse(leg, ac, valeur_heure):
    mtow, v0 = ac.mtow, ac.cruise_speed_kmh
    usd_kg = leg.cout_usd / leg.carburant_kg if leg.carburant_kg else 0.8
    try:
        from openap import FuelFlow
        ff = FuelFlow(str(ac.type_oaci).lower(), use_synonym=True)
    except Exception:
        ff = None
    lignes = []
    for f in np.linspace(0.80, 1.05, 11):
        v = v0 * f
        flow = None
        if ff is not None:
            try:
                flow = ff.enroute(mass=0.8 * mtow, tas=v / 1.852, alt=35000) * 3600
            except Exception:
                flow = None
        if flow is None:
            flow = 0.03 * mtow * f ** 2
        cruise_h = leg.distance_km / v
        carb = flow * cruise_h * 1.15
        duree = cruise_h + 0.5
        lignes.append({"Vitesse (km/h)": round(v), "Durée (h)": round(duree, 2),
                       "Carburant (kg)": round(carb), "Coût carburant ($)": round(carb * usd_kg),
                       "Coût du temps ($)": round(valeur_heure * duree),
                       "Coût total ($)": round(carb * usd_kg + valeur_heure * duree),
                       "CO2 (kg)": round(carb * 3.16)})
    return pd.DataFrame(lignes), ff is not None


def rotation_optimale(legs, aircraft, type_oaci, base, debut_h, fin_h, rot_min, rendement, taux):
    pas = 15
    T = int((fin_h - debut_h) * 60 // pas)
    pax = aircraft.set_index("type_oaci").loc[type_oaci, "pax_max"]
    if pd.isna(pax) or T <= 0:
        return None
    arcs = legs[legs.type_oaci == type_oaci]
    depart = {a: g for a, g in arcs.groupby("src")}
    best = [dict() for _ in range(T + 1)]
    best[0][base] = (0.0, None)
    for t in range(T + 1):
        for ap, (val, _) in list(best[t].items()):
            if t < T and (ap not in best[t + 1] or best[t + 1][ap][0] < val):
                best[t + 1][ap] = (val, (t, ap, None))
            for r in (depart[ap].itertuples() if ap in depart else []):
                t2 = t + int(np.ceil((r.duree_h * 60 + rot_min) / pas))
                gain = pax * taux * r.distance_km * rendement - r.cout_usd
                if t2 <= T and (r.dst not in best[t2] or best[t2][r.dst][0] < val + gain):
                    best[t2][r.dst] = (val + gain, (t, ap, r))
    if base not in best[T]:
        return None
    vols, t, ap = [], T, base
    while t > 0:
        _, prev = best[t][ap]
        t0, ap0, arc = prev
        if arc is not None:
            dep = debut_h * 60 + t0 * pas
            vols.append({"Départ": hhmm(dep), "De": arc.src, "Vers": arc.dst,
                         "Arrivée": hhmm(dep + arc.duree_h * 60), "Avion": type_oaci,
                         "Distance (km)": arc.distance_km,
                         "Recette ($)": round(pax * taux * arc.distance_km * rendement),
                         "Coût carburant ($)": arc.cout_usd,
                         "CO2 (kg)": arc.co2_kg})
        t, ap = t0, ap0
    vols.reverse()
    return best[T][base][0], vols


def construire_graphe(legs, w, exclus=()):
    L = legs[~legs.src.isin(exclus) & ~legs.dst.isin(exclus)].copy()
    L["score"] = score(L, w, "g")
    best = L.loc[L.groupby(["src", "dst"])["score"].idxmin()]
    G = nx.DiGraph()
    G.add_nodes_from(sorted((set(legs.src) | set(legs.dst)) - set(exclus)))
    for r in best.itertuples(index=False):
        G.add_edge(r.src, r.dst, w=float(r.score))
    return G


def distances(G):
    return {(a, b): d for a, dd in nx.all_pairs_dijkstra_path_length(G, weight="w")
            for b, d in dd.items() if a != b}


def impact_fermeture(legs, w, fermes):
    d0 = distances(construire_graphe(legs, w))
    d1 = distances(construire_graphe(legs, w, fermes))
    ref = {k: v for k, v in d0.items() if k[0] not in fermes and k[1] not in fermes}
    perdus = [k for k in ref if k not in d1]
    hausse = [d1[k] - ref[k] for k in ref if k in d1]
    return len(ref), perdus, (float(np.mean(hausse)) if hausse else 0.0)


# ----------------------------------------------------------------- MODÈLES DU POSTER + NOUVEAUX MODULES (2, 3, 4)
def analyser_vulnerabilite_poster(airports, legs):
    """Criticité (importance x risque) et cascade cumulative en <= 3 vols."""
    G = nx.DiGraph()
    for _, row in airports.iterrows():
        G.add_node(row["iata"], risk=float(row["risque_meteo"] if pd.notna(row["risque_meteo"]) else 0.40),
                   name=row.get("municipality", row["iata"]))

    routes_uniques = legs[["src", "dst"]].drop_duplicates()
    for _, r in routes_uniques.iterrows():
        if r["src"] in G and r["dst"] in G:
            G.add_edge(r["src"], r["dst"])

    btw = {n: 0.0 for n in G.nodes()}
    nodes_list = list(G.nodes())
    for s in nodes_list:
        for t in nodes_list:
            if s == t:
                continue
            try:
                paths = list(nx.all_shortest_paths(G, source=s, target=t))
                if not paths or len(paths[0]) - 1 > 6:
                    continue
                part = 1.0 / len(paths)
                for p in paths:
                    for inter in p[1:-1]:
                        btw[inter] += part
            except nx.NetworkXNoPath:
                continue

    max_b = max(btw.values()) if btw and max(btw.values()) > 0 else 1.0
    df = pd.DataFrame([
        {
            "iata": n,
            "Ville": G.nodes[n]["name"],
            "Degré total": G.degree(n),
            "Isolé": G.degree(n) == 0,
            "Intermédiarité": round(btw[n], 2),
            "Importance": round(btw[n] / max_b, 3),
            "Risque météo": round(G.nodes[n]["risk"], 3),
            "Criticité": round((btw[n] / max_b) * G.nodes[n]["risk"], 3),
        }
        for n in nodes_list
    ]).sort_values(["Intermédiarité", "Criticité"], ascending=False).reset_index(drop=True)

    p85_r, p50_r = np.percentile(df["Risque météo"], 85), np.percentile(df["Risque météo"], 50)
    p85_c, p50_c = np.percentile(df["Criticité"], 85), np.percentile(df["Criticité"], 50)

    def cat_risque(r):
        if r >= p85_r:
            return "Élevé (Rouge ≥ P85)"
        if r >= p50_r:
            return "Moyen (Orange [P50, P85[)"
        return "Faible (Vert < P50)"

    def cat_taille(c):
        if c > 0 and c >= p85_c:
            return "Grand hub (≥ P85)"
        if c > 0 and c >= p50_c:
            return "Moyen (≥ P50)"
        return "Petit (< P50)"

    df["Classe risque"] = df["Risque météo"].apply(cat_risque)
    df["Catégorie"] = df["Criticité"].apply(cat_taille)

    N = len(df)
    total_paires = N * (N - 1)
    isoles_set = set(df[df["Isolé"]]["iata"])
    ordre_fermeture = df[~df["Isolé"]]["iata"].tolist()

    def compter_joignables_3vols(fermes_set):
        ouverts = [n for n in nodes_list if n not in fermes_set]
        H = G.subgraph(ouverts)
        lengths = dict(nx.all_pairs_shortest_path_length(H, cutoff=3))
        joign = sum(
            1 for u in ouverts for v in ouverts
            if u != v and v in lengths.get(u, {})
        )
        ouverts_relies = [n for n in ouverts if n not in isoles_set]
        possibles = len(ouverts_relies) * max(0, len(ouverts_relies) - 1)
        return joign, possibles

    cascade_rows = []
    fermes = set()
    j0, p0 = compter_joignables_3vols(fermes)
    cascade_rows.append({
        "k": 0,
        "Dernier fermé": "(réseau complet)",
        "Joignables (≤3 vols)": j0,
        f"Part / {total_paires} (%)": round(100 * j0 / total_paires, 1) if total_paires else 0,
        "Possibles ouverts & reliés": p0,
        "Part ouverts & reliés (%)": round(100 * j0 / p0, 1) if p0 else 0,
    })

    for idx, hub in enumerate(ordre_fermeture[:8], start=1):
        fermes.add(hub)
        jk, pk = compter_joignables_3vols(fermes)
        cascade_rows.append({
            "k": idx,
            "Dernier fermé": hub,
            "Joignables (≤3 vols)": jk,
            f"Part / {total_paires} (%)": round(100 * jk / total_paires, 1) if total_paires else 0,
            "Possibles ouverts & reliés": pk,
            "Part ouverts & reliés (%)": round(100 * jk / pk, 1) if pk else 0,
        })

    return G, df, pd.DataFrame(cascade_rows)


# MODULE 4 : Attaque Ciblée vs Pannes Aléatoires (Monte-Carlo)
@st.cache_data(show_spinner=False)
def simuler_monte_carlo_vs_cible(nodes_tuple, edges_tuple, ordre_cible_tuple, n_sim=100, seed=42):
    """Compare l'attaque ciblée (par intermédiarité) à n_sim pannes aléatoires pour k = 0..8."""
    G = nx.DiGraph()
    G.add_nodes_from(nodes_tuple)
    G.add_edges_from(edges_tuple)
    N = len(nodes_tuple)
    total_paires = N * (N - 1)
    max_k = min(8, len(ordre_cible_tuple))

    def taux_joignable(fermes_set):
        ouverts = [n for n in nodes_tuple if n not in fermes_set]
        H = G.subgraph(ouverts)
        lengths = dict(nx.all_pairs_shortest_path_length(H, cutoff=3))
        joign = sum(1 for u in ouverts for v in ouverts if u != v and v in lengths.get(u, {}))
        return 100.0 * joign / total_paires if total_paires else 0.0

    # Courbe ciblée
    cible_vals = [taux_joignable(set(ordre_cible_tuple[:k])) for k in range(max_k + 1)]

    # Courbes aléatoires (uniquement parmi les nœuds actifs pour équité)
    rng = np.random.default_rng(seed)
    actifs = list(ordre_cible_tuple)
    mat_rand = np.zeros((n_sim, max_k + 1))
    for s in range(n_sim):
        perm = rng.permutation(actifs)
        for k in range(max_k + 1):
            mat_rand[s, k] = taux_joignable(set(perm[:k]))

    return pd.DataFrame({
        "k (aéroports fermés)": list(range(max_k + 1)),
        "Attaque ciblée (Top hubs)": np.round(cible_vals, 1),
        "Panne aléatoire (Moyenne)": np.round(mat_rand.mean(axis=0), 1),
        "Aléatoire P10 (Pire cas)": np.round(np.percentile(mat_rand, 10, axis=0), 1),
        "Aléatoire P90 (Meilleur cas)": np.round(np.percentile(mat_rand, 90, axis=0), 1),
    })


# MODULE 3 : Front de Pareto des chemins de secours évitant les NO-GO
def calculer_pareto_chemins_secours(legs, G_topo, origine, destination, exclus_set):
    """Évalue tous les chemins simples (<= 3 vols) sans NO-GO et extrait les solutions non dominées."""
    noeuds_ok = [n for n in G_topo.nodes() if n not in exclus_set]
    G_ok = G_topo.subgraph(noeuds_ok)
    if origine not in G_ok or destination not in G_ok or origine == destination:
        return pd.DataFrame()

    # Meilleure liaison (coût minimal) par arc dirigé
    best_arc = legs.loc[legs.groupby(["src", "dst"])["cout_usd"].idxmin()].set_index(["src", "dst"])

    lignes = []
    for path in nx.all_simple_paths(G_ok, source=origine, target=destination, cutoff=3):
        cout_tot, duree_tot, co2_tot, dist_tot, avions = 0.0, 0.0, 0.0, 0.0, []
        valide = True
        for u, v in zip(path[:-1], path[1:]):
            if (u, v) not in best_arc.index:
                valide = False
                break
            r = best_arc.loc[(u, v)]
            cout_tot += float(r["cout_usd"])
            duree_tot += float(r["duree_h"])
            co2_tot += float(r["co2_kg"])
            dist_tot += float(r["distance_km"])
            avions.append(str(r["type_oaci"]))
        if not valide:
            continue
        escales = len(path) - 2
        duree_tot += escales * ESCALE_H
        lignes.append({
            "Itinéraire": " → ".join(path),
            "Escales": escales,
            "Avions": " / ".join(avions),
            "Coût ($)": round(cout_tot, 1),
            "Durée (h)": round(duree_tot, 2),
            "CO2 (kg)": round(co2_tot, 1),
            "Distance (km)": round(dist_tot, 0),
        })

    if not lignes:
        return pd.DataFrame()

    df = pd.DataFrame(lignes).sort_values(["Coût ($)", "Durée (h)"]).reset_index(drop=True)

    # Extraction des solutions non dominées (minimisation simultanée Coût, Durée, CO2)
    pareto_flags = []
    vals = df[["Coût ($)", "Durée (h)", "CO2 (kg)"]].values
    for i in range(len(df)):
        domine = False
        for j in range(len(df)):
            if i == j:
                continue
            if np.all(vals[j] <= vals[i]) and np.any(vals[j] < vals[i]):
                domine = True
                break
        pareto_flags.append("⭐ Optimal Pareto" if not domine else "Dominé")

    df["Statut Pareto"] = pareto_flags
    return df


# MODULE 2 : Salle de Crise — Réacheminement et vérification de capacité en sièges
def plan_reacheminement_crise(legs, airports, fermes_set, taux_remplissage=0.80):
    """
    Identifie les routes coupées par les aéroports NO-GO, estime les passagers bloqués
    (selon pax_max de l'avion affecté) et recherche une alternative ouverte
    (via un hub ouvert ou un aéroport de dégagement proche) en vérifiant la capacité résiduelle.
    """
    if not fermes_set:
        return pd.DataFrame(), pd.DataFrame()

    # Une liaison représentative (plus gros porteur disponible) par route src->dst
    rep_routes = legs.sort_values("pax_max", ascending=False).drop_duplicates(subset=["src", "dst"]).copy()
    rep_routes["pax_max"] = rep_routes["pax_max"].fillna(150)

    coupees = rep_routes[rep_routes["src"].isin(fermes_set) | rep_routes["dst"].isin(fermes_set)].copy()
    ouvertes = rep_routes[~rep_routes["src"].isin(fermes_set) & ~rep_routes["dst"].isin(fermes_set)].copy()

    # Graphe des routes ouvertes pondéré par durée + capacité
    G_ouv = nx.DiGraph()
    for _, r in ouvertes.iterrows():
        G_ouv.add_edge(r["src"], r["dst"], duree=r["duree_h"], cap=r["pax_max"], avion=r["type_oaci"])

    pos = airports.set_index("iata")[["latitude_deg", "longitude_deg", "municipality"]]

    def aeroports_proches_ouverts(code, rayon_km=450):
        if code not in pos.index:
            return []
        lat0, lon0 = pos.loc[code, "latitude_deg"], pos.loc[code, "longitude_deg"]
        candidats = []
        for other, row in pos.iterrows():
            if other == code or other in fermes_set:
                continue
            d = haversine(lat0, lon0, row["latitude_deg"], row["longitude_deg"])
            if d <= rayon_km:
                candidats.append((other, round(d)))
        return sorted(candidats, key=lambda x: x[1])

    plans = []
    for _, r in coupees.iterrows():
        src, dst = r["src"], r["dst"]
        pax_bloques = int(round(r["pax_max"] * taux_remplissage))
        motif = f"{src} fermé" if src in fermes_set else f"{dst} fermé"
        if src in fermes_set and dst in fermes_set:
            motif = f"{src} et {dst} fermés"

        # Recherche d'un point d'entrée/sortie de substitution si origine ou destination fermée
        srcs_alt = [(src, 0)] if src not in fermes_set else aeroports_proches_ouverts(src)
        dsts_alt = [(dst, 0)] if dst not in fermes_set else aeroports_proches_ouverts(dst)

        meilleure_sol = None
        for s_alt, d_s in srcs_alt[:3]:
            for d_alt, d_d in dsts_alt[:3]:
                if s_alt == d_alt or s_alt not in G_ouv or d_alt not in G_ouv:
                    continue
                try:
                    chemin = nx.shortest_path(G_ouv, source=s_alt, target=d_alt, weight="duree")
                    if len(chemin) - 1 > 3:
                        continue
                    cap_min = min(G_ouv[u][v]["cap"] for u, v in zip(chemin[:-1], chemin[1:]))
                    transfert = ""
                    if d_s > 0:
                        transfert += f"Bus/Train {src}→{s_alt} ({d_s} km) + "
                    if d_d > 0:
                        transfert += f" + Bus/Train {d_alt}→{dst} ({d_d} km)"
                    solution_txt = f"{transfert}{' → '.join(chemin)}".strip(" +")
                    taux_charge_report = round(100 * pax_bloques / cap_min, 0) if cap_min else 999
                    statut_cap = "✅ Capacité OK" if cap_min >= pax_bloques else "⚠️ Déborderait (2e vol requis)"
                    meilleure_sol = {
                        "Vol annulé": f"{src} → {dst} ({r['type_oaci']})",
                        "Cause": motif,
                        "Passagers à reporter": pax_bloques,
                        "Plan de réacheminement": solution_txt,
                        "Capacité min. corridor": int(cap_min),
                        "Charge report (%)": f"{taux_charge_report:.0f} %",
                        "Faisabilité sièges": statut_cap,
                    }
                    break
                except nx.NetworkXNoPath:
                    continue
            if meilleure_sol:
                break

        if not meilleure_sol:
            meilleure_sol = {
                "Vol annulé": f"{src} → {dst} ({r['type_oaci']})",
                "Cause": motif,
                "Passagers à reporter": pax_bloques,
                "Plan de réacheminement": "Aucune alternative ouverte (≤ 450 km / ≤ 3 vols)",
                "Capacité min. corridor": 0,
                "Charge report (%)": "—",
                "Faisabilité sièges": "❌ Report impossible",
            }
        plans.append(meilleure_sol)

    df_plans = pd.DataFrame(plans)
    synthese_hubs = (
        df_plans.groupby("Cause", as_index=False)
        .agg(Vols_annulés=("Vol annulé", "count"), Passagers_bloqués=("Passagers à reporter", "sum"))
        .sort_values("Passagers_bloqués", ascending=False)
    )
    return df_plans, synthese_hubs


@st.cache_data(ttl=600, show_spinner=False)
def recuperer_meteo_live(airports_df, runways_df=None):
    caps_par_icao = {}
    if runways_df is not None and not runways_df.empty:
        col_id = "airport_ident" if "airport_ident" in runways_df.columns else runways_df.columns[0]
        for _, rw in runways_df.iterrows():
            icao = str(rw.get(col_id, "")).strip()
            caps = []
            for c in ["le_heading_degT", "he_heading_degT"]:
                if c in runways_df.columns and pd.notna(rw.get(c)):
                    caps.append(float(rw[c]))
            if icao and caps:
                caps_par_icao.setdefault(icao, []).extend(caps)

    lats = ",".join(f"{x:.4f}" for x in airports_df["latitude_deg"])
    lons = ",".join(f"{x:.4f}" for x in airports_df["longitude_deg"])
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}"
        "&current=wind_speed_10m,wind_direction_10m,wind_gusts_10m&wind_speed_unit=kn"
    )
    api_ok = False
    donnees_api = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ProjetRO-ESSAI/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            donnees_api = payload if isinstance(payload, list) else [payload]
            if len(donnees_api) == len(airports_df):
                api_ok = True
    except Exception:
        api_ok = False

    rows = []
    for i, (_, ap) in enumerate(airports_df.iterrows()):
        if api_ok and "current" in donnees_api[i]:
            cur = donnees_api[i]["current"]
            w_spd = float(cur.get("wind_speed_10m", 10.0))
            w_dir = float(cur.get("wind_direction_10m", 0.0))
            w_gust = float(cur.get("wind_gusts_10m", w_spd * 1.3))
        else:
            w_spd = float(ap.get("vent_moy_kt", 10.0) if pd.notna(ap.get("vent_moy_kt")) else 10.0)
            w_dir = 0.0
            w_gust = float(ap.get("rafale_p95_kt", 18.0) if pd.notna(ap.get("rafale_p95_kt")) else 18.0)

        caps = caps_par_icao.get(str(ap["icao"]), [])
        if caps and api_ok:
            xwind = min(abs(w_spd * np.sin(np.radians(w_dir - h))) for h in caps)
        else:
            xwind = float(ap.get("xwind_p95_kt", w_spd * 0.7) if pd.notna(ap.get("xwind_p95_kt")) else w_spd * 0.7)

        rows.append({
            "iata": ap["iata"],
            "icao": ap["icao"],
            "vent_base_kt": round(w_spd, 1),
            "xwind_base_kt": round(xwind, 1),
            "gust_base_kt": round(w_gust, 1),
            "source_live": "Open-Meteo (Temps réel)" if api_ok else "Base météo (Repli hors-ligne)",
        })
    return pd.DataFrame(rows), api_ok


def evaluer_statuts_meteo(df_live, stress=1.0):
    out = df_live.copy()
    out["Vent traversier (kt)"] = (out["xwind_base_kt"] * stress).round(1)
    out["Rafales (kt)"] = (out["gust_base_kt"] * stress).round(1)

    def statut(row):
        xw, gu = row["Vent traversier (kt)"], row["Rafales (kt)"]
        if xw > VENT_TRAV_MAX or gu > RAFALE_MAX:
            return "NO-GO"
        if xw >= 0.8 * VENT_TRAV_MAX or gu >= 0.8 * RAFALE_MAX:
            return "ATTENTION"
        return "OK"

    out["Statut"] = out.apply(statut, axis=1)
    return out


def figure_graphe_elliptique(G, df_crit, mode="criticite", df_meteo=None, sub_nodes=None, titre=""):
    H = G.subgraph(sub_nodes) if sub_nodes else G
    isoles = sorted([n for n, d in H.degree() if d == 0])
    connectes = sorted([n for n in H.nodes() if n not in isoles])

    pos = {}
    N = max(1, len(connectes))
    for i, node in enumerate(connectes):
        angle = 2 * np.pi * i / N
        pos[node] = (1.65 * np.cos(angle), 1.0 * np.sin(angle))
    for idx, iso in enumerate(isoles):
        pos[iso] = (-2.15, 0.35 - idx * 0.65)

    meta = df_crit.set_index("iata")
    statut_map = df_meteo.set_index("iata")["Statut"].to_dict() if df_meteo is not None else {}

    fig = go.Figure()
    annotations = []
    edge_x, edge_y = [], []
    for u, v in H.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        annotations.append(dict(
            ax=x0 + 0.72 * (x1 - x0), ay=y0 + 0.72 * (y1 - y0), axref="x", ayref="y",
            x=x0 + 0.84 * (x1 - x0), y=y0 + 0.84 * (y1 - y0), xref="x", yref="y",
            showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=1.1,
            arrowcolor="rgba(100, 116, 139, 0.65)"
        ))

    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(width=1.0, color="rgba(148, 163, 184, 0.55)"),
        hoverinfo="none", showlegend=False
    ))

    node_x, node_y, sizes, colors, texts, hovers = [], [], [], [], [], []
    top3_cascade = set(df_crit[~df_crit["Isolé"]].head(3)["iata"])

    for n in H.nodes():
        node_x.append(pos[n][0])
        node_y.append(pos[n][1])
        row = meta.loc[n]
        cat = row["Catégorie"]
        sz = 34 if "Grand" in cat else (25 if "Moyen" in cat else 19)
        sizes.append(sz)
        texts.append(n)

        if "Rouge" in row["Classe risque"]:
            col = "#C0392B"
        elif "Orange" in row["Classe risque"]:
            col = "#E67E22"
        else:
            col = "#27AE60"

        if mode == "cascade" and n in top3_cascade:
            col = "#9CA3AF"
        elif mode == "meteo":
            st_m = statut_map.get(n, "OK")
            if st_m == "NO-GO":
                col = "#111827"
            elif st_m == "ATTENTION":
                col = "#7E22CE"

        colors.append(col)
        hovers.append(
            f"<b>{n} ({row['Ville']})</b><br>"
            f"Intermédiarité : {row['Intermédiarité']} (Imp. {row['Importance']})<br>"
            f"Risque météo : {row['Risque météo']} | Criticité : {row['Criticité']}<br>"
            f"Statut météo : {statut_map.get(n, 'OK')}"
        )

    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=texts, textposition="middle center",
        textfont=dict(color="white", size=9, family="Arial Black"),
        marker=dict(size=sizes, color=colors, line=dict(width=1.5, color="white")),
        hovertext=hovers, hoverinfo="text", showlegend=False
    ))

    if isoles and not sub_nodes:
        annotations.append(dict(
            x=-2.15, y=0.72, text="<i>Isolés (0 vol)</i>",
            showarrow=False, font=dict(size=10, color="#6B7280")
        ))

    fig.update_layout(
        title=dict(text=titre, font=dict(size=13, color="#1F3A5F")),
        annotations=annotations,
        xaxis=dict(visible=False, range=[-2.5, 2.05]),
        yaxis=dict(visible=False, range=[-1.3, 1.3]),
        plot_bgcolor="white",
        height=390,
        margin=dict(l=5, r=5, t=35, b=5),
    )
    return fig


# ----------------------------------------------------------------- interface
st.title("✈️ Aide à la navigation aérienne : Tunisie & Méditerranée")
st.caption("Neo4j Aura + Recherche Opérationnelle + Vulnérabilité, Salle de Crise & Pareto")

with st.sidebar:
    st.header("1. Source de données")
    source = st.radio("Mode de connexion", ["Fichiers CSV", "Base Neo4j Aura"])
    if source == "Fichiers CSV":
        dossier = st.text_input("Dossier data/clean", DOSSIER_DEFAUT)
    else:
        uri = st.text_input("URI Neo4j Aura", "neo4j+s://xxxxxxxx.databases.neo4j.io")
        user = st.text_input("Utilisateur", "neo4j")
        mdp = st.text_input("Mot de passe", type="password")

    st.header("2. Météo Live & Stress")
    stress_factor = st.slider("Facteur de stress éolien (--stress)", 1.0, 3.5, 3.0, 0.5)
    exclure_nogo_routage = st.checkbox("Exclure les aéroports NO-GO du routage", value=True)

    st.header("3. Poids des objectifs")
    poids = [st.slider(o, 0, 10, 2) for o in OBJECTIFS]
    penalite = st.slider("Pénalité par escale (score)", 0.0, 0.5, 0.10, 0.01)
    prix_co2 = st.slider("Prix du CO2 ($/tonne)", 0, 500, 0, 25)

try:
    if source == "Fichiers CSV":
        airports_annuel, legs_all, aircraft, regles, mensuel, runways = charger_csv(dossier)
    else:
        airports_annuel, legs_all, aircraft, regles, mensuel, runways = charger_neo4j(uri, user, mdp)
except Exception as e:
    st.error(f"Impossible de charger les données : {e}")
    st.stop()

mois_num = None
if mensuel is not None:
    choix = st.sidebar.selectbox("Période météo historique", ["Moyenne annuelle"] + MOIS)
    mois_num = MOIS.index(choix) + 1 if choix != "Moyenne annuelle" else None
airports = airports_du_mois(airports_annuel, mensuel, mois_num)
a_indispo = "indispo_pct" in airports.columns and airports["indispo_pct"].notna().any()

legs = preparer(legs_all, aircraft, prix_co2, airports)
liste_iata = sorted(set(airports.iata.dropna().unique()))

# Calculs globaux Poster + Live
G_topo, df_crit, df_cascade = analyser_vulnerabilite_poster(airports, legs)
df_live_raw, api_live_ok = recuperer_meteo_live(airports, runways)
df_meteo_live = evaluer_statuts_meteo(df_live_raw, stress=stress_factor)
aeroports_nogo = set(df_meteo_live[df_meteo_live["Statut"] == "NO-GO"]["iata"])

onglets = st.tabs([
    "🛡️ Vulnérabilité & Pareto",
    "🚨 Salle de Crise (Réacheminement)",
    "🗺️ Carte et indicateurs",
    "🧭 Itinéraire optimal",
    "✈️ Fiche avion",
    "⚡ Vitesse optimale",
    "🔄 Rotation journalière",
    "📊 Affectation de flotte",
    "🌦️ Saisonnalité",
    "📉 Résilience & Monte-Carlo",
    "⚠️ Alertes",
])

# --- 0. VULNÉRABILITÉ TOPOLOGIQUE, MÉTÉO LIVE & FRONT DE PARETO (MODULE 3)
with onglets[0]:
    st.subheader("Synthèse de vulnérabilité du réseau aérien Tunisie–Méditerranée")

    j0 = df_cascade.iloc[0][f"Part / {len(airports)*(len(airports)-1)} (%)"]
    j3 = df_cascade.iloc[min(3, len(df_cascade)-1)][f"Part / {len(airports)*(len(airports)-1)} (%)"]
    nb_nogo = int((df_meteo_live["Statut"] == "NO-GO").sum())
    nb_att = int((df_meteo_live["Statut"] == "ATTENTION").sum())

    ouverts_m = [n for n in G_topo.nodes() if n not in aeroports_nogo]
    H_m = G_topo.subgraph(ouverts_m)
    len_m = dict(nx.all_pairs_shortest_path_length(H_m, cutoff=3))
    joign_m = sum(1 for u in ouverts_m for v in ouverts_m if u != v and v in len_m.get(u, {}))
    part_m = round(100 * joign_m / (len(airports) * (len(airports) - 1)), 1)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Paires joignables (réseau complet)", f"{j0:.1f} %")
    k2.metric("Après fermeture top 3 hubs (k=3)", f"{j3:.1f} %", delta=f"{j3 - j0:.1f} pts", delta_color="inverse")
    k3.metric(f"NO-GO météo (stress ×{stress_factor:g})", f"{nb_nogo} fermés", delta=f"{nb_att} ATTENTION", delta_color="off")
    k4.metric("Paires restantes sous météo", f"{part_m:.1f} %", delta=f"{joign_m} paires")

    st.divider()

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.markdown("### 1. Criticité des plateformes ($\text{importance} \\times \text{risque}$)")
        afficher(figure_graphe_elliptique(
            G_topo, df_crit, mode="criticite", df_meteo=df_meteo_live,
            titre="Graphe 1 — Couleur = risque météo | Taille = criticité"
        ))
        tableau(df_crit[["iata", "Ville", "Intermédiarité", "Importance", "Risque météo", "Criticité", "Classe risque"]].head(10))

    with col_g2:
        st.markdown("### 2. Cascade de fermetures des hubs ($k=3$)")
        afficher(figure_graphe_elliptique(
            G_topo, df_crit, mode="cascade", df_meteo=df_meteo_live,
            titre="Graphe 2 — Top 3 hubs fermés (gris) | Autres = risque météo"
        ))
        tableau(df_cascade)

    st.divider()

    col_g3, col_g4 = st.columns(2)
    with col_g3:
        st.markdown(f"### 3. Météo en direct & statuts NO-GO (stress ×{stress_factor:g})")
        afficher(figure_graphe_elliptique(
            G_topo, df_crit, mode="meteo", df_meteo=df_meteo_live,
            titre="Graphe 3 — NO-GO (noir), ATTENTION (violet), OK (risque)"
        ))
        tableau(df_meteo_live[["iata", "Vent traversier (kt)", "Rafales (kt)", "Statut", "source_live"]]
                .sort_values(["Statut", "Vent traversier (kt)"], ascending=[True, False]))

    with col_g4:
        st.markdown("### 4. Chemins praticables & Front de Pareto (Module 3)")
        c_o, c_d = st.columns(2)
        orig_p = c_o.selectbox("Origine", liste_iata, index=liste_iata.index("TUN") if "TUN" in liste_iata else 0, key="p_orig")
        dest_p = c_d.selectbox("Destination", liste_iata, index=liste_iata.index("CDG") if "CDG" in liste_iata else 1, key="p_dest")

        df_pareto = calculer_pareto_chemins_secours(legs, G_topo, orig_p, dest_p, aeroports_nogo)
        if not df_pareto.empty:
            noeuds_sous_graphe = set()
            for it in df_pareto["Itinéraire"]:
                noeuds_sous_graphe.update(it.split(" → "))
            nb_opt = int((df_pareto["Statut Pareto"] == "⭐ Optimal Pareto").sum())
            st.success(
                f"**{len(df_pareto)} chemins praticables** trouvés sans NO-GO, dont **{nb_opt} solution(s) optimale(s) de Pareto** "
                "(compromis Coût / Durée / CO2 non dominés)."
            )
            afficher(figure_graphe_elliptique(
                G_topo, df_crit, mode="meteo", df_meteo=df_meteo_live, sub_nodes=noeuds_sous_graphe,
                titre=f"Graphe 4 — Sous-graphe praticable {orig_p} → {dest_p}"
            ))
        else:
            st.error(f"Aucun chemin en ≤ 3 vols disponible entre {orig_p} et {dest_p} sous ces conditions météo.")

    # MODULE 3 : Graphique et tableau du Front de Pareto sur les itinéraires de secours
    if not df_pareto.empty:
        st.divider()
        st.markdown(f"### 🎯 Arbitrage multicritère (Front de Pareto) : `{orig_p} → {dest_p}`")
        p_col1, p_col2 = st.columns([1.15, 1.35])
        with p_col1:
            fig_par = px.scatter(
                df_pareto, x="Durée (h)", y="Coût ($)", color="Statut Pareto",
                size="CO2 (kg)", hover_data=["Itinéraire", "Avions", "Escales", "CO2 (kg)"],
                color_discrete_map={"⭐ Optimal Pareto": "#C0392B", "Dominé": "#94A3B8"},
                title="Coût ($) vs Durée (h) — Taille = émissions CO2"
            )
            opt_df = df_pareto[df_pareto["Statut Pareto"] == "⭐ Optimal Pareto"].sort_values("Durée (h)")
            if len(opt_df) > 1:
                fig_par.add_trace(go.Scatter(
                    x=opt_df["Durée (h)"], y=opt_df["Coût ($)"],
                    mode="lines", line=dict(color="#C0392B", dash="dash", width=2),
                    name="Frontière de Pareto"
                ))
            afficher(fig_par)
        with p_col2:
            tableau(df_pareto.sort_values(["Statut Pareto", "Coût ($)"], ascending=[True, True]))

# --- 1. MODULE 2 : SALLE DE CRISE & RÉACHEMINEMENT DES PASSAGERS
with onglets[1]:
    st.subheader("🚨 Salle de Crise : Gestion des fermetures et réacheminement des passagers")
    st.write(
        "Lorsqu'un aéroport ferme (**NO-GO** météo ou incident), ce module évalue le volume de passagers bloqués "
        "et calcule des itinéraires de report via des plateformes ouvertes (≤ 450 km pour un transfert terrestre "
        "+ vol de contournement) en vérifiant la **capacité maximale en sièges (`pax_max`)**."
    )

    sc1, sc2 = st.columns([2, 1])
    fermes_crise = sc1.multiselect(
        "Aéroports fermés (pré-rempli avec les NO-GO météo en direct)",
        liste_iata,
        default=sorted(list(aeroports_nogo)),
    )
    taux_remp_crise = sc2.slider("Taux de remplissage moyen des vols", 0.50, 1.00, 0.85, 0.05)

    if not fermes_crise:
        st.success("Aucun aéroport fermé actuellement : trafic nominal sur l'ensemble du réseau.")
    else:
        df_plans, df_hubs_crise = plan_reacheminement_crise(legs, airports, set(fermes_crise), taux_remp_crise)
        tot_vols = len(df_plans)
        tot_pax = int(df_plans["Passagers à reporter"].sum())
        nb_ok_cap = int((df_plans["Faisabilité sièges"] == "✅ Capacité OK").sum())
        nb_debord = int((df_plans["Faisabilité sièges"] == "⚠️ Déborderait (2e vol requis)").sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Routes directes coupées", tot_vols)
        m2.metric("Passagers impactés (est.)", f"{tot_pax:,}".replace(",", " "))
        m3.metric("Reports absorbés (1 vol)", f"{nb_ok_cap} / {tot_vols}")
        m4.metric("Renforts capacitaires requis", nb_debord)

        c_crise1, c_crise2 = st.columns([1, 2])
        with c_crise1:
            st.markdown("#### Impact par cause de fermeture")
            tableau(df_hubs_crise)
            if not df_hubs_crise.empty:
                afficher(px.bar(df_hubs_crise, x="Cause", y="Passagers_bloqués",
                                color="Cause", title="Passagers bloqués par perturbation"))
        with c_crise2:
            st.markdown("#### Plan détaillé de réacheminement et contrôle de capacité")
            tableau(df_plans)

# --- 2. Carte et indicateurs
with onglets[2]:
    indicateur = st.selectbox("Colorer les routes selon", ["distance_km", "cout_usd", "co2_kg", "duree_h"])
    meilleurs = legs.loc[legs.groupby(["src", "dst"])[indicateur].idxmin()]
    pos = airports.set_index("iata")[["latitude_deg", "longitude_deg"]]
    fig = go.Figure()
    vmin, vmax = meilleurs[indicateur].min(), meilleurs[indicateur].max()
    for _, r in meilleurs.iterrows():
        if r.src in pos.index and r.dst in pos.index:
            t = (r[indicateur] - vmin) / (vmax - vmin + 1e-9)
            fig.add_trace(go.Scattergeo(
                lon=[pos.loc[r.src, "longitude_deg"], pos.loc[r.dst, "longitude_deg"]],
                lat=[pos.loc[r.src, "latitude_deg"], pos.loc[r.dst, "latitude_deg"]],
                mode="lines", line=dict(width=1.2, color=f"rgba({int(255*t)},{int(120*(1-t))},{int(255*(1-t))},0.6)"),
                hoverinfo="text", text=f"{r.src}-{r.dst}: {r[indicateur]:.0f}", showlegend=False))
    fig.add_trace(go.Scattergeo(
        lon=airports.longitude_deg, lat=airports.latitude_deg, mode="markers+text",
        text=airports.iata, textposition="top center",
        marker=dict(size=9, color=airports.risque_meteo, colorscale="YlOrRd", cmin=0, cmax=1,
                    showscale=True, colorbar=dict(title="Risque météo")),
        hovertext=airports.municipality + " (" + airports.icao + ")", name="Aéroports"))
    fig.update_geos(fitbounds="locations", showcountries=True, showland=True, landcolor="rgb(243,243,236)")
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=30, b=0))
    afficher(fig)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Aéroports", len(airports))
    k2.metric("Routes", legs.groupby(["src", "dst"]).ngroups)
    k3.metric("Liaisons (route × avion)", len(legs))
    k4.metric("Types d'avions", legs.type_oaci.nunique())

# --- 3. Itinéraire optimal
with onglets[3]:
    cA, cB = st.columns(2)
    origine = cA.selectbox("Départ", liste_iata, index=liste_iata.index("TUN") if "TUN" in liste_iata else 0)
    destination = cB.selectbox("Arrivée", liste_iata, index=liste_iata.index("CDG") if "CDG" in liste_iata else 1)
    exclus_opt = aeroports_nogo if exclure_nogo_routage else set()
    if exclure_nogo_routage and exclus_opt:
        st.info(f"Aéroports NO-GO exclus automatiquement du calcul : **{', '.join(sorted(exclus_opt))}**")
    if origine == destination:
        st.warning("Choisissez deux aéroports différents.")
    else:
        res = meilleurs_itineraires(legs, poids, penalite, origine, destination, exclus=exclus_opt)
        if not res:
            st.warning("Aucun itinéraire (3 liaisons maximum) entre ces deux aéroports dans les données.")
        else:
            tab = pd.DataFrame(res).drop(columns=["chemin", "leg_ids"])
            st.subheader("Meilleurs itinéraires selon vos poids")
            tableau(tab, hide_index=True)
            pos = airports.set_index("iata")[["latitude_deg", "longitude_deg"]]
            fig = go.Figure()
            for i, r in enumerate(res):
                ch = r["chemin"]
                fig.add_trace(go.Scattergeo(
                    lon=[pos.loc[a, "longitude_deg"] for a in ch], lat=[pos.loc[a, "latitude_deg"] for a in ch],
                    mode="lines+markers+text", text=ch, textposition="top center",
                    line=dict(width=4 if i == 0 else 1.5), name=("Optimal : " if i == 0 else "Alternative : ") + r["Itinéraire"]))
            fig.update_geos(fitbounds="locations", showcountries=True)
            fig.update_layout(height=450, margin=dict(l=0, r=0, t=20, b=0))
            afficher(fig)

            st.subheader("Scénarios comparables")
            lignes = []
            for nom, wp in PRESETS.items():
                r = meilleurs_itineraires(legs, wp, penalite, origine, destination, k=1, exclus=exclus_opt)
                if r:
                    lignes.append({"Scénario": nom, **{c: r[0][c] for c in
                                   ["Itinéraire", "Avions", "Durée (h)", "Coût ($)", "CO2 (kg)",
                                    "Risque météo max", "Confort"]}})
            sc = pd.DataFrame(lignes)
            tableau(sc, hide_index=True)

            st.subheader("Check-list de conformité de l'itinéraire optimal")
            conf = verifier_conformite(res[0]["leg_ids"], legs, airports, aircraft)
            tableau(conf, hide_index=True)

            st.subheader("Robustesse de la recommandation (sensibilité aux poids)")
            if st.button("Lancer 200 tirages aléatoires de poids"):
                freq = analyse_sensibilite(legs, penalite, origine, destination)
                afficher(px.bar(freq.reset_index(), x="index", y=0, labels={"index": "Itinéraire [avions]",
                                "0": "Fréquence (%)"}))

            st.subheader("Point de bascule du prix du carbone")
            if st.button("Chercher les changements d'itinéraire (0 à 500 $/t)"):
                bas = bascule_carbone(legs_all, aircraft, airports, poids, penalite, origine, destination)
                tableau(bas, hide_index=True)

# --- 4. Fiche avion
with onglets[4]:
    type_choisi = st.selectbox("Type d'avion", sorted(aircraft.type_oaci.unique()))
    fiche = aircraft[aircraft.type_oaci == type_choisi].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Passagers max", int(fiche.pax_max) if pd.notna(fiche.pax_max) else "n/d")
    c2.metric("Vitesse de croisière", f"{fiche.cruise_speed_kmh:.0f} km/h")
    c3.metric("Autonomie", f"{fiche.cruise_range:.0f} km" if pd.notna(fiche.cruise_range) else "n/d")
    c4.metric("Piste min.", f"{fiche.runway_min_m:.0f} m" if pd.notna(fiche.runway_min_m) else "n/d")
    sel = legs[legs.type_oaci == type_choisi]
    if len(sel):
        afficher(px.scatter(sel, x="distance_km", y="carburant_kg", color="co2_kg",
                            hover_data=["leg_id", "duree_h", "cout_usd"],
                            title="Consommation selon la distance"))
        tableau(sel[["leg_id", "distance_km", "duree_h", "carburant_kg", "cout_usd",
                     "co2_kg", "inconfort", "risque"]].round(2), hide_index=True)

# --- 5. Vitesse optimale
with onglets[5]:
    liste_legs = sorted(legs.leg_id)
    leg_id = st.selectbox("Liaison", liste_legs, index=liste_legs.index("TUN-CDG-A320") if "TUN-CDG-A320" in liste_legs else 0)
    valeur_h = st.slider("Valeur d'une heure de vol ($/h)", 0, 5000, 1500, 100)
    leg = legs[legs.leg_id == leg_id].iloc[0]
    ac_row = aircraft[aircraft.type_oaci == leg.type_oaci].iloc[0]
    courbe, via_openap = courbe_vitesse(leg, ac_row, valeur_h)
    opt = courbe.loc[courbe["Coût total ($)"].idxmin()]
    m1, m2, m3 = st.columns(3)
    m1.metric("Vitesse optimale", f"{opt['Vitesse (km/h)']:.0f} km/h")
    m2.metric("Durée", f"{opt['Durée (h)']:.2f} h")
    m3.metric("CO2", f"{opt['CO2 (kg)']:.0f} kg")
    fig = go.Figure()
    for col in ["Coût carburant ($)", "Coût du temps ($)", "Coût total ($)"]:
        fig.add_trace(go.Scatter(x=courbe["Vitesse (km/h)"], y=courbe[col], mode="lines+markers", name=col))
    fig.add_vline(x=opt["Vitesse (km/h)"], line_dash="dash")
    afficher(fig)
    tableau(courbe, hide_index=True)

# --- 6. Rotation journalière
with onglets[6]:
    r1, r2, r3 = st.columns(3)
    types_dispo = sorted(legs.type_oaci.unique())
    type_rot = r1.selectbox("Type d'avion", types_dispo, index=types_dispo.index("A320") if "A320" in types_dispo else 0)
    bases = sorted(legs[legs.type_oaci == type_rot].src.unique())
    base = r2.selectbox("Base", bases, index=bases.index("TUN") if "TUN" in bases else 0) if bases else None
    rot = r3.slider("Temps de rotation (min)", 20, 120, 45, 5)
    r4, r5, r6 = st.columns(3)
    debut_h, fin_h = r4.slider("Plage d'exploitation (heures)", 0, 24, (6, 23))
    rendement = r5.slider("Recette par passager-km ($)", 0.02, 0.30, 0.10, 0.01)
    taux = r6.slider("Taux de remplissage", 0.4, 1.0, 0.8, 0.05)
    if base:
        sortie = rotation_optimale(legs, aircraft, type_rot, base, debut_h, fin_h, rot, rendement, taux)
        if sortie and sortie[1]:
            profit, vols = sortie
            tab = pd.DataFrame(vols)
            a, b, c = st.columns(3)
            a.metric("Vols dans la journée", len(tab))
            b.metric("Profit journalier ($)", f"{profit:,.0f}")
            c.metric("CO2 de la journée (t)", f"{tab['CO2 (kg)'].sum() / 1000:.1f}")
            tableau(tab, hide_index=True)

# --- 7. Affectation de flotte
with onglets[7]:
    capacite = st.slider("Routes maximum par type d'avion", 5, 120, 40)
    legs["score_r"] = score(legs, poids, "r")
    sol = affecter_flotte(legs, legs["score_r"].values, capacite)
    if sol is not None:
        a, b, c, d = st.columns(4)
        a.metric("Routes affectées", len(sol))
        b.metric("Coût total ($)", f"{sol.cout_usd.sum():,.0f}")
        c.metric("CO2 total (t)", f"{sol.co2_kg.sum() / 1000:,.0f}")
        d.metric("Confort moyen", f"{1 - sol.inconfort.mean():.3f}")
        rep = sol.type_oaci.value_counts().rename_axis("Type").reset_index(name="Routes")
        afficher(px.bar(rep, x="Type", y="Routes", title="Répartition de la flotte"))
        tableau(sol[["src", "dst", "type_oaci", "distance_km", "duree_h", "cout_usd", "co2_kg"]], hide_index=True)

# --- 8. Saisonnalité
with onglets[8]:
    if mensuel is None:
        st.info("La saisonnalité utilise le fichier weather_monthly.csv (mode « Fichiers CSV »).")
    else:
        mesures = {"Risque météo (0 à 1)": "risque_meteo", "Vent traversier p95 (kt)": "xwind_p95_kt",
                   "Rafales p95 (kt)": "rafale_p95_kt", "Pluie (% des heures)": "pluie_pct_heures"}
        nom_mesure = st.radio("Indicateur", list(mesures), horizontal=True)
        piv = mensuel.pivot(index="icao", columns="mois", values=mesures[nom_mesure])
        afficher(px.imshow(piv, aspect="auto", color_continuous_scale="YlOrRd"))

# --- 9. MODULE 4 : RÉSILIENCE & ATTAQUE CIBLÉE VS PANNES ALÉATOIRES (MONTE-CARLO)
with onglets[9]:
    st.subheader("📉 Attaque Ciblée vs Pannes Aléatoires (Simulation Monte-Carlo)")
    st.write(
        "Un réseau aérien en étoile (*hub-and-spoke*) résiste bien aux pannes accidentelles touchant des aéroports "
        "au hasard, mais s'effondre rapidement lors d'une perturbation ciblée sur ses grands hubs (`TUN`, `CDG`, `MRS`)."
    )

    mc_col1, mc_col2 = st.columns([1, 2.2])
    with mc_col1:
        n_tirages = st.slider("Nombre de tirages Monte-Carlo", 50, 300, 100, 50)
        ordre_cible = tuple(df_crit[~df_crit["Isolé"]]["iata"].tolist())
        df_mc = simuler_monte_carlo_vs_cible(
            tuple(G_topo.nodes()),
            tuple(G_topo.edges()),
            ordre_cible,
            n_sim=n_tirages,
        )
        tableau(df_mc)

    with mc_col2:
        fig_mc = go.Figure()
        # Bande d'incertitude P10-P90 des pannes aléatoires
        fig_mc.add_trace(go.Scatter(
            x=list(df_mc["k (aéroports fermés)"]) + list(df_mc["k (aéroports fermés)"])[::-1],
            y=list(df_mc["Aléatoire P90 (Meilleur cas)"]) + list(df_mc["Aléatoire P10 (Pire cas)"])[::-1],
            fill="toself", fillcolor="rgba(39, 174, 96, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Bande P10–P90 (Pannes aléatoires)"
        ))
        fig_mc.add_trace(go.Scatter(
            x=df_mc["k (aéroports fermés)"], y=df_mc["Panne aléatoire (Moyenne)"],
            mode="lines+markers", line=dict(color="#27AE60", width=3),
            name="Panne aléatoire (Moyenne Monte-Carlo)"
        ))
        fig_mc.add_trace(go.Scatter(
            x=df_mc["k (aéroports fermés)"], y=df_mc["Attaque ciblée (Top hubs)"],
            mode="lines+markers", line=dict(color="#C0392B", width=3.5),
            name="Fermeture ciblée (Top hubs : TUN, CDG, MRS...)"
        ))
        fig_mc.update_layout(
            title=f"Connectivité résiduelle (≤ 3 vols) : Ciblée vs {n_tirages} tirages aléatoires",
            xaxis_title="Nombre d'aéroports fermés (k)",
            yaxis_title="Part des 380 paires joignables (%)",
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        afficher(fig_mc)

    st.divider()
    st.subheader("Simulateur manuel de fermeture simultanée (graphe pondéré)")
    fermes = st.multiselect("Choisir des aéroports à fermer", liste_iata, key="res_multi")
    if fermes:
        n, perdus, hausse = impact_fermeture(legs, poids, fermes)
        r_m1, r_m2 = st.columns(2)
        r_m1.metric("Paires devenues inaccessibles", f"{len(perdus)} sur {n}")
        r_m2.metric("Hausse moyenne du score des paires restantes", f"{hausse:.3f}")

# --- 10. Alertes
with onglets[10]:
    seuil = st.slider("Seuil d'alerte météo (indice de risque)", 0.0, 1.0, 0.45, 0.05)
    risque = airports[airports.risque_meteo >= seuil].sort_values("risque_meteo", ascending=False)
    st.subheader("Alertes météo")
    if risque.empty:
        st.success("Aucun aéroport au-dessus du seuil.")
    else:
        colonnes = ["iata", "municipality", "risque_meteo", "rafale_p95_kt", "xwind_p95_kt", "pluie_pct_heures"]
        if a_indispo:
            colonnes.append("indispo_pct")
        tableau(risque[colonnes].round(2), hide_index=True)
    st.subheader("Règles du graphe")
    tableau(regles.rename(columns={"intitule": "intitulé", "nb": "éléments concernés"}), hide_index=True)