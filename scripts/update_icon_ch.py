#!/usr/bin/env python3
"""MeteoSwiss ICON-CH1-EPS (1 km) et ICON-CH2-EPS (2 km), membre de contrôle -> contrat départemental AROME v3.

Données ouvertes de MeteoSwiss (CC BY 4.0), catalogue STAC de data.geo.admin.ch : un fichier GRIB2 par champ, par échéance et par membre.
Seul le membre de contrôle (« ctrl ») est lu. Grille native icosaédrique ; domaine : 42,08 à 50,48 °N, -0,77 à 17,68 °E (une partie de la France).
Les départements dont toutes les communes ne sont pas dans le domaine sont écartés (pas de fichier : le modèle n'est pas proposé).
"""
from __future__ import annotations
import argparse, concurrent.futures, gzip, json, re, struct, tempfile, threading, time, urllib.error, urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import schema_v3 as schema

STAC = 'https://data.geo.admin.ch/api/stac/v1'
VERSION = '1.1.0'
LOCK = threading.Lock()
# Distance maximale (km) entre une commune et le point de grille le plus proche : au-delà, la commune est hors du domaine.
DISTANCE_MAX_KM = 5.0

MODELES = {
    'ch1': {'collection': 'ch.meteoschweiz.ogd-forecasting-icon-ch1', 'prefixe': 'icon-ch1-eps', 'nom': 'ICON-CH1 1 km', 'resolution_km': 1, 'heures': 33, 'domaine': 'Suisse et abords (extraction France)'},
    'ch2': {'collection': 'ch.meteoschweiz.ogd-forecasting-icon-ch2', 'prefixe': 'icon-ch2-eps', 'nom': 'ICON-CH2 2 km', 'resolution_km': 2, 'heures': 120, 'domaine': 'Suisse et abords (extraction France)'},
}
# Champs lus (nom MeteoSwiss, en minuscules dans les fichiers) -> (unité attendue, cumul ou rafale sur la dernière heure).
CHAMPS = ('t_2m', 'td_2m', 'u_10m', 'v_10m', 'vmax_10m', 'tot_prec', 'snow_gsp', 'cape_ml', 'clct', 'clcl', 'clcm', 'clch', 'ps', 'pmsl')
CUMULS = ('tot_prec', 'snow_gsp')
UNAVAILABLE = ['visibility_km', 'reflectivity_dbz', 'graupel_mm', 'lightning_score', 'hail_risk_code', 'convective_precipitation_mm', 'storm_type_code']

# Carte du vent en mer (app.alertes-meteo.com/meteo-cotier) : grille régulière Web Mercator sur le golfe du Lion et la côte provençale,
# au format des grilles d'AROME (en-tête HKV1, uint16, 65535 = hors domaine). Le sud du cadre suit la limite du domaine ICON-CH (42,08 °N).
CARTE = {'south': 42.1, 'west': 1.8, 'north': 44.0, 'east': 7.8}
PAS_CARTE = {'ch1': 0.015, 'ch2': 0.025}
# Couche -> (minimum, maximum) du codage ; vent en km/h, pression en hPa.
CARTE_COUCHES = {'vent': (0.0, 150.0), 'rafales': (0.0, 200.0), 'vent_u': (-150.0, 150.0), 'vent_v': (-150.0, 150.0), 'pression': (950.0, 1050.0)}


def download(url, timeout=90):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'AlertesMeteo-ICON-CH/1.0'}), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or attempt == 3:
                raise
            time.sleep(2 ** attempt)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def stac_search(collection, variable):
    """Fichiers du membre de contrôle d'un champ : {(calcul AAAAMMJJHHMM, échéance h) : adresse signée}."""
    corps = {'collections': [collection], 'forecast:variable': variable.upper(), 'forecast:perturbed': False, 'limit': 100}
    found = {}
    while corps is not None:
        request = urllib.request.Request(f'{STAC}/search', json.dumps(corps).encode(), {'content-type': 'application/json', 'User-Agent': 'AlertesMeteo-ICON-CH/1.0'})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=60) as r:
                    page = json.load(r)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        for feature in page['features']:
            href = next(iter(feature['assets'].values()))['href']
            m = re.search(r'-(\d{12})-(\d+)-' + re.escape(variable) + r'-ctrl\.grib2', href)
            if m:
                found[m[1], int(m[2])] = href
        # Page suivante : le lien « next » donne un complément (curseur) à fusionner avec la demande d'origine.
        nxt = next((l for l in page.get('links', []) if l['rel'] == 'next'), None)
        corps = {**corps, **nxt['body']} if nxt and page['features'] else None
    return found


def constants_url(collection):
    with urllib.request.urlopen(f'{STAC}/collections/{collection}/assets', timeout=60) as r:
        assets = json.load(r)['assets']
    return next(a['href'] for a in assets if a['id'].startswith('horizontal_constants'))


def select_run(listings, steps):
    for run in sorted({r for r, _ in listings['t_2m']}, reverse=True):
        if all((run, s) in listings[v] for v in CHAMPS for s in (steps[1:] if v in ('vmax_10m',) else steps)):
            return run
    raise ValueError('Aucun calcul ICON-CH complet : publication précédente conservée.')


def step_hours(value):
    m = re.fullmatch(r'(\d+(?:\.\d+)?)([smhd]?)', str(value).lower())
    if not m:
        raise ValueError('Unité de temps GRIB inconnue')
    h = float(m[1]) * {'': 1, 's': 1 / 3600, 'm': 1 / 60, 'h': 1, 'd': 24}[m[2]]
    if not h.is_integer():
        raise ValueError('Échéance non horaire')
    return int(h)


def decode(payload, run, step, variable, indices=None, grid_size=None):
    from eccodes import codes_new_from_message, codes_get, codes_get_values, codes_get_double_elements, codes_release
    if payload[:4] != b'GRIB' or payload[-4:] != b'7777' or payload[7] != 2:
        raise ValueError('Message GRIB2 invalide')
    with LOCK:
        g = codes_new_from_message(payload)
        try:
            if codes_get(g, 'gridType') != 'unstructured_grid' or (grid_size and codes_get(g, 'numberOfDataPoints') != grid_size):
                raise ValueError('Grille ICON-CH différente')
            actual_run = f"{int(codes_get(g, 'dataDate')):08d}{int(codes_get(g, 'dataTime')):04d}"
            if run and (actual_run != run or step_hours(codes_get(g, 'endStep')) != step):
                raise ValueError('Mélange de calculs ou échéances')
            start = step_hours(codes_get(g, 'startStep'))
            if variable in CUMULS and start != 0:
                raise ValueError('Cumul non initialisé au début du calcul')
            if variable == 'vmax_10m' and step > 0 and not 0 <= start < step:
                raise ValueError('Période de rafale invalide')
            values = np.asarray(codes_get_values(g) if indices is None else codes_get_double_elements(g, 'values', indices), dtype=float)
            missing = float(codes_get(g, 'missingValue'))
            if np.any(~np.isfinite(values) | (np.abs(values) > 1e20) | np.isclose(values, missing, rtol=0, atol=1e-9)):
                raise ValueError(f'Valeurs absentes dans {variable}')
            return values, start
        finally:
            codes_release(g)


def constants(payload):
    """Latitudes, longitudes (degrés) et altitudes (m) de la grille, depuis le fichier de constantes horizontales."""
    from eccodes import codes_new_from_message, codes_get, codes_get_values, codes_release
    found = {}
    offset = 0
    while offset < len(payload):
        length = int.from_bytes(payload[offset + 8:offset + 16], 'big')
        g = codes_new_from_message(payload[offset:offset + length])
        try:
            short = codes_get(g, 'shortName')
            if short in ('tlat', 'tlon', 'h'):
                found[short] = np.asarray(codes_get_values(g), dtype=float)
        finally:
            codes_release(g)
        offset += length
    if set(found) != {'tlat', 'tlon', 'h'}:
        raise ValueError('Constantes de grille incomplètes')
    return found['tlat'], found['tlon'], found['h']


def xyz(lat, lon):
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def merc_y(lat):
    return np.log(np.tan(np.pi / 4 + np.deg2rad(lat) / 2))


def map_grid(lat, lon, pas, resolution_km):
    """Cellules de la carte (ligne 0 = nord) -> point de grille ICON-CH le plus proche ; cellule hors domaine si aucun point à moins de 1,5 maille."""
    b = CARTE
    y_n, y_s = merc_y(b['north']), merc_y(b['south'])
    w = int(round((b['east'] - b['west']) / pas))
    h = int(round((y_n - y_s) / np.deg2rad(pas)))
    lons = b['west'] + (np.arange(w) + 0.5) * (b['east'] - b['west']) / w
    lats = np.rad2deg(2 * np.arctan(np.exp(y_n - (np.arange(h) + 0.5) * (y_n - y_s) / h)) - np.pi / 2)
    la, lo = np.meshgrid(lats, lons, indexing='ij')
    proches = np.flatnonzero((lat > b['south'] - 0.3) & (lat < b['north'] + 0.3) & (lon > b['west'] - 0.3) & (lon < b['east'] + 0.3))
    if not len(proches):
        raise ValueError('Cadre de la carte hors du domaine ICON-CH')
    distance, k = cKDTree(xyz(lat[proches], lon[proches])).query(xyz(la.ravel(), lo.ravel()))
    return w, h, proches[k], distance * 6371 <= 1.5 * resolution_km


def encode_probe(values, w, h, lo, hi):
    """Grille HKV1 gzip (comme AROME) : largeur, hauteur, min, max (float32) puis uint16 ligne par ligne depuis le nord ; 65535 = absent."""
    raw = np.full(w * h, 65535, dtype='<u2')
    ok = np.isfinite(values)
    raw[ok] = np.round((np.clip(values[ok], lo, hi) - lo) / (hi - lo) * 65534).astype('<u2')
    return gzip.compress(b'HKV1' + struct.pack('<HHff', w, h, lo, hi) + raw.tobytes(), mtime=0)


def write_maps(output, cfg, run_date, generated, w, h, inside, fields):
    """maps/index.json + maps/values/<couche>/<échéance>.hkv.gz ; `fields` : u_10m, v_10m, vmax_10m (m/s), pmsl (Pa), échéance × cellule dans le domaine."""
    root = Path(output) / 'maps'
    steps = []
    for lead in range(1, fields['u_10m'].shape[0]):
        u, v = fields['u_10m'][lead] * 3.6, fields['v_10m'][lead] * 3.6
        couches = {'vent': np.hypot(u, v), 'rafales': fields['vmax_10m'][lead] * 3.6, 'vent_u': u, 'vent_v': v, 'pression': fields['pmsl'][lead] / 100}
        probes = {}
        for nom, valeurs in couches.items():
            plein = np.full(w * h, np.nan)
            plein[inside] = valeurs
            chemin = f'maps/values/{nom}/{lead:03d}.hkv.gz'
            (root / 'values' / nom).mkdir(parents=True, exist_ok=True)
            (Path(output) / chemin).write_bytes(encode_probe(plein, w, h, *CARTE_COUCHES[nom]))
            probes[nom] = chemin
        steps.append({'lead_hour': lead, 'valid_time': schema.iso_utc(run_date + timedelta(hours=lead)), 'files': {}, 'probes': probes})
    index = {'schema_version': 1, 'status': 'ok', 'generated_at': generated, 'run_time': schema.iso_utc(run_date), 'projection': 'EPSG:3857', 'bounds': CARTE,
             'width': w, 'height': h, 'model': cfg['nom'], 'layers': {}, 'steps': steps}
    (root / 'index.json').write_text(json.dumps(index, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    return len(steps)


def make_catalog(path, lat, lon, tag):
    payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    communes = payload['communes']
    if len(communes) < 34000 or len({c[0] for c in communes}) != len(communes):
        raise ValueError('Catalogue communal incomplet ou dupliqué')
    coords = np.array([[c[5], c[6]] for c in communes])
    tree = cKDTree(xyz(lat, lon))
    distance, nearest = tree.query(xyz(coords[:, 0], coords[:, 1]))
    inside = distance * 6371 <= DISTANCE_MAX_KM
    by_dept = defaultdict(list)
    total = defaultdict(int)
    for c, ok, gid in zip(communes, inside, nearest):
        code = str(c[2]).upper()
        total[code] += 1
        if ok:
            by_dept[code].append((c, int(gid)))
    # Département complet seulement : une commune hors du domaine le fait écarter (pas de fichier, le modèle n'y est pas proposé).
    complets = {code: e for code, e in by_dept.items() if len(e) == total[code]}
    if not complets:
        raise ValueError('Aucun département couvert par le domaine')
    departments = {}
    model_ids = sorted({g for e in complets.values() for _, g in e})
    position = {g: i for i, g in enumerate(model_ids)}
    for code, entries in sorted(complets.items()):
        global_ids = sorted({g for _, g in entries})
        local = {g: i for i, g in enumerate(global_ids)}
        points = [[int(g), round(float(lat[g]), 5), round(float(lon[g]), 5)] for g in global_ids]
        rows = [[str(c[0]), str(c[1]), list(c[3]), int(c[4]), float(c[5]), float(c[6]), local[g]] for c, g in entries]
        # Identifiants globaux = position dans `model_ids` (les tableaux de valeurs ne gardent que ces points).
        departments[code] = schema.DepartmentData(code, np.array([position[g] for g in global_ids]), points, rows)
    n = sum(len(e) for e in complets.values())
    return schema.NationalCatalog(str(payload.get('catalog_version', '1')) + f'-icon-{tag}-0001', model_ids, lat[model_ids], lon[model_ids], [''] * len(model_ids), departments, n)


def hourly(raw, starts, steps):
    hours = np.arange(steps[-1] + 1)
    out = {}
    for variable, array in raw.items():
        if variable == 'vmax_10m':
            continue
        if variable in CUMULS and np.any(np.diff(array, axis=0) < -.05):
            raise ValueError('Cumul décroissant')
        out[variable] = np.stack([np.interp(hours, steps, row) for row in array.T], axis=1)
    gust = np.full_like(out['t_2m'], np.nan)
    periods = [None] * len(hours)
    for i, end in enumerate(steps):
        if end == 0:
            continue
        start = starts[i]
        first = max(start + 1, steps[i - 1] + 1)
        gust[first:end + 1] = raw['vmax_10m'][i]
        periods[first:end + 1] = [end - start] * max(0, end + 1 - first)
    out['vmax_10m'] = gust
    return out, periods


def humidity(t_k, td_k):
    """Humidité relative (%) depuis la température et le point de rosée (formule de Magnus)."""
    t, td = t_k - 273.15, td_k - 273.15
    return np.clip(100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t)), 0, 100)


def transform(raw, altitude, previous, lead):
    values = {
        'temperature_k': raw['t_2m'], 'dewpoint_k': raw['td_2m'], 'humidity_pct': humidity(raw['t_2m'], raw['td_2m']),
        'wind_u_ms': raw['u_10m'], 'wind_v_ms': raw['v_10m'], 'gust_speed_ms': raw['vmax_10m'],
        'precipitation_total_mm': raw['tot_prec'], 'snow_total_mm': raw['snow_gsp'],
        'cloud_low_pct': raw['clcl'], 'cloud_mid_pct': raw['clcm'], 'cloud_high_pct': raw['clch'],
        'surface_pressure_pa': raw['ps'], 'cape_jkg': raw['cape_ml'],
    }
    data, state = schema.transform_step(values, altitude, previous, lead)
    data['dewpoint_c'] = schema.rounded(raw['td_2m'] - 273.15, 1)
    data['lcl_m'] = schema.rounded(np.clip(125 * (raw['t_2m'] - raw['td_2m']), 0, 5000), 0)
    data['pressure_hpa'] = schema.rounded(raw['pmsl'] / 100, 0)
    data['cloud_cover_pct'] = schema.rounded(np.clip(raw['clct'], 0, 100), 0)
    condition = data['condition_code'].copy()
    cloud = raw['clct']
    sky = np.select([cloud <= 20, cloud <= 55, cloud <= 85], [1, 2, 3], default=4)
    condition[condition <= 4] = sky[condition <= 4]
    data['condition_code'] = condition
    for name in UNAVAILABLE:
        data[name] = np.full(altitude.shape, np.nan)
    return data, state


def validate_product(root, leads):
    root = Path(root)
    ref = json.loads((Path(__file__).resolve().parents[1] / 'tests/reference-schema.json').read_text())
    index = json.loads((root / 'index.json').read_text())
    files = list((root / 'departements').glob('*.json'))
    assert files and len(files) == len(index['departments'])
    count = total_rows = 0
    for path in files:
        d = json.loads(path.read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        assert d['schema_version'] == 3 and d['status'] == 'ok' and d['department'] == path.stem
        assert d['columns'] == {k: ref[k] for k in ('points', 'communes', 'values')}
        assert all(len(p) == 4 for p in d['points'])
        assert all(len(c) == 7 and type(c[6]) == int and 0 <= c[6] < len(d['points']) for c in d['communes'])
        assert len(d['forecast']) == leads
        for h, (date, rows) in enumerate(d['forecast']):
            assert datetime.fromisoformat(date.replace('Z', '+00:00')) == datetime.fromisoformat(index['model']['run_time'].replace('Z', '+00:00')) + timedelta(hours=h)
            assert len(rows) == len(d['points']) and all(len(r) == 33 and all(v is None or type(v) in (int, float) for v in r) for r in rows)
            total_rows += len(rows)
        assert len(d['communes']) == index['departments'][path.stem]['communes']
        count += len(d['communes'])
    assert count == index['coverage']['communes']
    # Carte du vent en mer : une grille par couche et par échéance (sauf l'heure du calcul, sans rafale).
    carte = json.loads((root / 'maps/index.json').read_text())
    assert carte['status'] == 'ok' and len(carte['steps']) == leads - 1
    for st in carte['steps']:
        assert set(st['probes']) == set(CARTE_COUCHES) and all((root / f).stat().st_size > 16 for f in st['probes'].values())
    print(f'Contrat v3 vérifié : {count} communes, {len(files)} départements, {total_rows} lignes, 33 colonnes.', flush=True)


def build(model, catalog_path, output, repository, force=False):
    cfg = MODELES[model]
    steps = list(range(cfg['heures'] + 1))
    leads = len(steps)
    listings = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(stac_search, cfg['collection'], v): v for v in CHAMPS}
        for job in concurrent.futures.as_completed(jobs):
            listings[jobs[job]] = job.result()
    run = select_run(listings, steps)
    run_date = datetime.strptime(run, '%Y%m%d%H%M').replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc) - run_date > timedelta(hours=30):
        raise ValueError('Calcul ICON-CH trop ancien')
    current_url = repository if repository.startswith('http') else f'https://raw.githubusercontent.com/{repository}/data-{model}/index.json'
    try:
        current = json.loads(download(current_url))
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        current = {}
    if not force and current.get('model', {}).get('run_time') == schema.iso_utc(run_date) and current['model'].get('pipeline_version') == VERSION:
        print('Calcul déjà publié.', flush=True)
        return
    print(f"Calcul {cfg['nom']} sélectionné :", run, flush=True)
    lat, lon, altitude_all = constants(download(constants_url(cfg['collection'])))
    grid_size = len(lat)
    catalog = make_catalog(catalog_path, lat, lon, model)
    altitude = altitude_all[catalog.model_indexes]
    for d in catalog.departments.values():
        for p, g in zip(d.points, d.global_point_ids):
            p.append(schema.json_number(altitude[g], True))
    # Points de la carte du vent en mer, lus dans les mêmes fichiers que ceux des communes (colonnes ajoutées après elles).
    map_w, map_h, map_nearest, map_inside = map_grid(lat, lon, PAS_CARTE[model], cfg['resolution_km'])
    n_communes = len(catalog.model_indexes)
    communes_idx = np.asarray(catalog.model_indexes, dtype=np.int64)
    extra = np.setdiff1d(map_nearest[map_inside], communes_idx)
    all_idx = np.concatenate([communes_idx, extra])
    ordre = np.argsort(all_idx)
    map_cols = ordre[np.searchsorted(all_idx[ordre], map_nearest[map_inside])]
    fetch_idx = [int(x) for x in all_idx]
    print(f'Carte : {map_w}×{map_h}, {int(map_inside.sum())} cellules dans le domaine, {len(extra)} points de grille en plus', flush=True)
    del lat, lon, altitude_all
    raw = {v: np.full((len(steps), len(all_idx)), np.nan) for v in CHAMPS}
    starts = [0] * len(steps)

    def fetch(v, i, s):
        return v, i, decode(download(listings[v][run, s]), run, s, v, fetch_idx, grid_size)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(fetch, v, i, s) for i, s in enumerate(steps) for v in CHAMPS if not (v == 'vmax_10m' and s == 0)]
        try:
            for n, job in enumerate(concurrent.futures.as_completed(jobs), 1):
                v, i, (values, start) = job.result()
                raw[v][i] = values
                if v == 'vmax_10m':
                    starts[i] = start
                if n % 100 == 0:
                    print(f'Champs téléchargés et validés : {n}/{len(jobs)}', flush=True)
        except Exception:
            for job in jobs:
                job.cancel()
            raise
    raw, periods = hourly(raw, starts, steps)
    carte = {v: raw[v][:, map_cols] for v in ('u_10m', 'v_10m', 'vmax_10m', 'pmsl')}
    raw = {v: a[:, :n_communes] for v, a in raw.items()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    generated = schema.iso_utc(datetime.now(timezone.utc))
    n_cartes = write_maps(output, cfg, run_date, generated, map_w, map_h, map_inside, carte)
    del carte
    state = {}
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        handles = {code: (temp / f'{code}.ndjson').open('w', encoding='utf-8') for code in catalog.departments}
        try:
            for lead in range(leads):
                data, state = transform({v: a[lead] for v, a in raw.items()}, altitude, state, lead)
                for code, d in catalog.departments.items():
                    json.dump([schema.iso_utc(run_date + timedelta(hours=lead)), schema.compact_rows(data, d.global_point_ids)], handles[code], ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                    handles[code].write('\n')
        finally:
            for f in handles.values():
                f.close()
        department_index, total = schema.write_departments(output, temp, catalog, generated)
    index = {
        'schema_version': 3, 'status': 'ok', 'generated_at': generated,
        'model': {'name': cfg['nom'], 'provider': 'MeteoSwiss', 'dataset': f"{cfg['prefixe'].upper()} membre de contrôle, grille native icosaédrique", 'domain': cfg['domaine'], 'resolution_km': cfg['resolution_km'],
                  'forecast_hours_requested': leads - 1, 'run_time': schema.iso_utc(run_date), 'pipeline_version': VERSION, 'catalog_version': catalog.version, 'storm_diagnostics': False, 'snow_diagnostics': True,
                  'source_url': 'https://data.geo.admin.ch/collections/' + cfg['collection'], 'license': 'CC BY 4.0 — MeteoSwiss'},
        'coverage': {'label': 'Départements entièrement couverts par le domaine', 'communes': catalog.commune_count, 'departments': len(catalog.departments)},
        'condition_codes': schema.CONDITION_CODES,
        'diagnostics': {'unavailable': UNAVAILABLE, 'native_steps_hours': steps, 'gust_period_hours': periods, 'note': 'Membre de contrôle de l\'ensemble ICON-CH-EPS. Neige : précipitations neigeuses grande échelle seulement. Humidité calculée depuis la température et le point de rosée. null signifie indisponible.'},
        'search': {'provider': 'API Découpage administratif', 'endpoint': 'https://geo.api.gouv.fr/communes'}, 'maps': {'status': 'ok', 'index': 'maps/index.json', 'layers': sorted(CARTE_COUCHES), 'steps': n_cartes, 'bounds': CARTE},
        'departments': department_index, 'total_department_bytes': total,
    }
    (output / 'index.json').write_text(json.dumps(index, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    validate_product(output, leads)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=sorted(MODELES), required=True)
    p.add_argument('--catalog', default='config/communes-france.json')
    p.add_argument('--output-dir')
    p.add_argument('--repository', default='meteofrance66/ICON-CH-MeteoSwiss')
    p.add_argument('--force', action='store_true')
    a = p.parse_args()
    build(a.model, a.catalog, a.output_dir or f'build/{a.model}', a.repository, a.force)
