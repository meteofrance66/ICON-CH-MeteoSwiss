# ICON-CH1 et ICON-CH2 (MeteoSwiss) au format départemental

Prévisions du membre de contrôle des ensembles **ICON-CH1-EPS (1 km, 33 h)** et **ICON-CH2-EPS (2 km, 120 h)** de MeteoSwiss, converties au contrat départemental v3 (33 colonnes, même format qu'AROME et ICON-EU) pour la carte météo d'outils.alertes-meteo.com.

- Source : données ouvertes de MeteoSwiss (catalogue STAC `data.geo.admin.ch`), licence CC BY 4.0. Aucun autre service.
- Domaine : 42,08 à 50,48 °N, -0,77 à 17,68 °E. Seuls les départements **entièrement** dans le domaine sont publiés.
- Publication : branches orphelines `data-ch1` et `data-ch2` (`index.json` + `departements/XX.json`).
- MeteoSwiss ne garde que 24 h de calculs : le workflow tourne toutes les 3 h.
- Lancer à la main : `python scripts/update_icon_ch.py --model ch1|ch2 --force` (`requirements.txt`).
