import json, sys, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import update_icon_ch as m


class ContractTests(unittest.TestCase):
    def test_modeles(self):
        self.assertEqual(m.MODELES['ch1']['heures'], 33)
        self.assertEqual(m.MODELES['ch2']['heures'], 120)
        self.assertIn('vmax_10m', m.CHAMPS)

    def test_exact_arome_columns(self):
        ref = json.loads((ROOT / 'tests/reference-schema.json').read_text())
        self.assertEqual(list(m.schema.VALUE_COLUMNS), ref['values'])
        self.assertEqual(len(ref['values']), 33)

    def test_hourly_conserves_cumuls_and_gust_periods(self):
        steps = [0, 1, 2, 3]
        raw = {'t_2m': np.array([[270.], [271.], [272.], [273.]]), 'tot_prec': np.array([[0.], [1.], [3.], [3.]]), 'snow_gsp': np.zeros((4, 1)),
               'vmax_10m': np.array([[0.], [4.], [10.], [6.]])}
        out, periods = m.hourly(raw, [0, 0, 1, 2], steps)
        np.testing.assert_array_equal(np.diff(out['tot_prec'][:, 0]), [1, 2, 0])
        self.assertEqual(periods, [None, 1, 1, 1])
        self.assertTrue(np.isnan(out['vmax_10m'][0, 0]))
        np.testing.assert_array_equal(out['vmax_10m'][1:, 0], [4, 10, 6])
        raw['tot_prec'][3] = 0
        with self.assertRaises(ValueError):
            m.hourly(raw, [0, 0, 1, 2], steps)

    def test_carte_grille_et_codage_hkv(self):
        import gzip, struct
        # Grille ICON factice tous les 0,01° : toutes les cellules du cadre sont dans le domaine, sauf au sud de 42,5 °N.
        lat, lon = np.meshgrid(np.arange(42.5, 44.2, 0.01), np.arange(1.6, 8.0, 0.01), indexing='ij')
        w, h, nearest, inside = m.map_grid(lat.ravel(), lon.ravel(), 0.05, 1)
        self.assertEqual(w, 120)
        self.assertTrue(30 < h < 60)
        self.assertFalse(inside[-1])  # coin sud-est, hors domaine
        self.assertTrue(inside[0])  # coin nord-ouest
        values = np.full(w * h, np.nan)
        values[inside] = 42.0
        b = gzip.decompress(m.encode_probe(values, w, h, 0.0, 150.0))
        self.assertEqual(b[:4], b'HKV1')
        self.assertEqual(struct.unpack('<HHff', b[4:16]), (w, h, 0.0, 150.0))
        data = np.frombuffer(b[16:], dtype='<u2')
        self.assertEqual(data[-1], 65535)
        self.assertAlmostEqual(data[0] / 65534 * 150, 42.0, places=2)

    def test_humidity_from_dewpoint(self):
        np.testing.assert_allclose(m.humidity(np.array([283.15]), np.array([283.15])), [100], atol=0.01)
        h = m.humidity(np.array([293.15]), np.array([283.15]))[0]
        self.assertTrue(50 < h < 55)

    def test_catalog_excludes_partial_departments(self):
        path = ROOT / 'config/communes-france.json'
        communes = json.loads(path.read_text(encoding='utf-8-sig'))['communes']
        # Grille fictive limitée à l'Est de la France (Bas-Rhin et Haut-Rhin) : tout autre département est écarté.
        keep = [c for c in communes if str(c[2]) in ('67', '68')]
        lat = np.array([c[5] for c in keep])
        lon = np.array([c[6] for c in keep])
        catalog = m.make_catalog(path, lat, lon, 'test')
        self.assertEqual(set(catalog.departments), {'67', '68'})
        for d in catalog.departments.values():
            for c in d.communes:
                point = d.points[c[6]]
                self.assertAlmostEqual(point[1], c[4], places=4)
            self.assertEqual(len(d.points), len({c[6] for c in d.communes}))


if __name__ == '__main__':
    unittest.main()
