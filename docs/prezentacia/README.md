# Prezentácia RehaPiano

**Hlavná verzia je `RehaPiano_prezentacia.pptx`** – úpravy robíme priamo v PowerPointe (alebo Keynote).
HTML snímky nižšie a `build_pptx.js` zostávajú len ako pôvodný zdroj; po úpravách v `.pptx` ich už nepoužívame,
inak by sa prepísali.

Prezentácia projektu (14 snímok, 16:9, ~7 minút). Každá snímka je jeden malý HTML súbor, spoločný vzhľad je v CSS,
z nich sa poskladá jedna HTML stránka a PDF.

```
docs/prezentacia/
  deck.json            názov, PORADIE snímok ("order"), sekcie, písmo
  deck.css             spoločný vzhľad: farby, veľkosti písma, karty, stĺpce, animácie
  slides/<id>.html     jedna snímka = jeden <section id="<id>">; <aside> na konci = poznámky rečníka
  img/                 obrázky použité na snímkach
  build_pdf.py         poskladá prezentacia.html a RehaPiano_prezentacia.pdf
  make_figures.py      nanovo vytvorí obrázky z výsledkov v outputs/
  RehaPiano_prezentacia.pdf   hotové PDF
```

## Snímky

| # | súbor `slides/…` | obsah |
|---|---|---|
| 1 | `cover.html` | titulná snímka, autori |
| 2 | `ciel.html` | cieľ práce: normálne hodnoty a klasifikátor (tmavá snímka) |
| 3 | `data.html` | popis dát: 138 zdravých, 46 pacientov, dve cvičenia |
| 4 | `meranie.html` | čo meriame v signáli (obrázky `ef_signal`, `rytmus_stlacenia`) |
| 5 | `fourier.html` | Fourierova transformácia (`fourier_rozklad`, `fourier_spektrum`) |
| 6 | `metodika.html` | sledované parametre oboch cvičení |
| 7 | `vysledky-ef.html` | výsledky Exact Force (`obr_ef_parametre`) |
| 8 | `vysledky-rh.html` | výsledky Rhythm (`obr_rytmus_parametre`) |
| 9 | `normy.html` | normy podľa dekád (`obr_normy`) |
| 10 | `roc.html` | ako čítať ROC krivku a AUC (`roc_histogram`, `roc_krivka`) |
| 11 | `klasifikator.html` | AUC klasifikátora (`obr_klasifikator`) a ablácia |
| 12 | `porovnanie.html` | porovnanie cvičení, 46 bodiek pacientov |
| 13 | `zaver.html` | záver a obmedzenia |
| 14 | `dakujeme.html` | poďakovanie (tmavá snímka) |

## Ako upraviť

- **Text alebo číslo:** otvor `slides/<id>.html` a prepíš text medzi značkami, napr. `<h2 class="title">…</h2>` (nadpis snímky, zobrazí sa veľkými písmenami),
  `<p>…</p>` (odsek), `<b>…</b>` (tučné). Diakritika sa píše normálne.
- **Poznámky rečníka:** text v `<aside>…</aside>` na konci snímky (v PDF nie sú).
- **Nová snímka:** skopíruj podobnú snímku, premenuj súbor aj `id` v `<section id="…">` na to isté nové meno
  (bez medzier a diakritiky) a pridaj id do `"order"` v `deck.json` na miesto, kde má byť.
- **Poradie / odstránenie snímky:** zmeň zoznam `"order"` v `deck.json`.
- **Obrázok:** daj súbor do `img/` a na snímke `<img src="img/nazov.png" style="width:…px; height:…px">`.
  Pomer šírky a výšky drž rovnaký ako má obrázok.
- **Farby a veľkosti písma:** premenné na začiatku `deck.css` (`--healthy` modrá = zdraví, `--patient` oranžová =
  pacienti, `--ef` fialová = Exact Force) a pravidlá `h1`, `h2`, `p`, `.num`, `.big`.
- **Pozadie snímky:** trieda na `<section>`: bez triedy svetlé, `class="tone"` béžové, `class="dark"` tmavé.

Snímka má 1920 × 1080 px a okraje 128 px. Keď text pretečie dole, skráť ho alebo zmenši obrázok, inak sa odreže.
Písmo nedávaj menšie ako 24 px (čitateľnosť na projektore).

## Ako vytvoriť PDF

```
python docs/prezentacia/build_pdf.py
```

Skript poskladá `prezentacia.html` a cez Edge alebo Chrome z nej vytlačí `RehaPiano_prezentacia.pdf`.
Bez Edge/Chrome: `python docs/prezentacia/build_pdf.py --html`, otvor `prezentacia.html` v prehliadači
a daj Tlač → Uložiť ako PDF (veľkosť strany sa nastaví sama). `prezentacia.html` je aj rýchly náhľad po úprave.

## Keď sa zmenia dáta

Čísla na snímkach sú napísané ručne podľa dokumentácie (`docs/latex/dokumentacia.tex`), po prepočte ich treba
skontrolovať a prepísať. Grafy sa obnovia takto:

```
python docs/latex/make_figures.py
python docs/prezentacia/make_figures.py
```

`ef_signal.png`, `rytmus_stlacenia.png` a `fourier_*.png` ukazujú surový signál jedného zdravého človeka (zo
surových záznamov, ktoré nie sú v repozitári) a zostávajú, ako sú.

## Online verzia

Pôvodná prezentácia je aj na claude.ai (prezentačný režim, poznámky rečníka, export do PowerPoint). Úpravy
v tomto priečinku sa tam neprenesú samy – ak chce niekto upravovať online verziu, autor ju musí zdieľať s právom
úprav. Snímky tu majú rovnaký formát, len obrázky sú tam nahrané ako `/_blob/…` namiesto `img/…`.
