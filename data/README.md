# Dáta (nie sú súčasťou repozitára)

Surové merania a metadáta obsahujú údaje pacientov a majú ~26 GB, preto sú vylúčené cez `.gitignore`.
Na spustenie pipeline ich ulož takto (celý priečinok `RehaPiano` zo Synology rozbalený do `data/`):

```
data/
├── RehaPiano/                         priečinok zo Synology
│   ├── final_pre_studentov_nemocnica/      (povinný) 74 pacientov: merania.csv, pacienti.csv, steps/
│   ├── final_pre_studentov_zdravi/         (povinný) 89 zdravých z meracieho centra (9. 9. a 9.–13. 11. 2026)
│   ├── final_pre_studentov_laboratorium/   (povinný) 78 zdravých z laboratória TUKE (február 2025)
│   ├── 24_4_2025_pacienti/, 23_10_2026_nemocnica_pacienti/, 06_11_2026_nemocnica/, ...
│   │                                       priečinky so súbormi results_<uuid>_<YYYYMMDD-HHMMSS>
│   ├── 25_03_2025_calibration/             (kalibrácia; potvrdzuje opačné znamienko kanála 9)
│   └── datasets/                           staršie exporty metadát (dataset_full.csv, dataset_patients.csv)
├── raw/RehaPiano -> ../RehaPiano      odkaz, ktorý používa kód
└── metadata -> RehaPiano/datasets     odkaz na staršie exporty metadát
```

**Metadáta.** Ak existujú priečinky `final_pre_studentov_*`, kód berie metadáta (osoby, merania, kroky hry) iba
z nich: `merania.csv` + `pacienti.csv` / `ucastnici.csv`. Kľúčom je `(measurement_id, step_id)`, `step_id` je
v názve súboru `steps/<measurement_id>_<step_id>.pkl`. Signály sa čítajú zo súborov `steps/*.pkl`: obsahujú
tie isté vzorky ako pôvodné súbory `results_*` (overené na dátach), ale existujú pre každý krok, aj tam, kde súbor
`results_*` chýba. Predspracovanie a kontroly kvality sa nemenia. Staršie exporty
(`dataset_full.csv`, `dataset_patients.csv`, `dataset_*_en.csv`) sa použijú len s prepínačom
`--legacy-metadata` skriptov `build_exact_force.py` a `build_rhythm.py`.

V režime `--legacy-metadata` sa súbory `results_*` hľadajú rekurzívne, takže štruktúra podpriečinkov v `RehaPiano/` môže byť ľubovoľná.
Cesty sú nastavené v `src/rehapiano/common/config.py` (`FINAL_EXPORT_DIRS`).

**Výber pacientov.** Do analýzy vstupujú len pacienti s parézou ruky podľa otázky `q9_pareza` v `pacienti.csv`
(ľahká, stredne ťažká alebo ťažká paréza). Pacienti „bez postihnutia“ alebo len s „iné (tremor alebo ataxia)“ sa
nepoužijú. Pravidlo je v `src/rehapiano/common/config.py` (`PATIENT_INCLUSION_*`).

**Výber zdravých.** Súbor `data/participant_labels.csv` (zdraví bez ťažkostí podľa dotazníka) je v gite.
Zhoduje sa s otázkou `dotaznik_ochorenie` v `ucastnici.csv`; pri nových zdravých osobách ho treba doplniť.
