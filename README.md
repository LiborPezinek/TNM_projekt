# TNM_projekt
Závěrečný projekt předmětu TNM.

## Porovnání algoritmů Retinex

Čtyři metody zvýraznění detailů a úpravy barev jsou aplikovány na stejné čtyři fotografie. V [obrazové tabulce](results/porovnani.png) tvoří každá scéna jeden řádek. Sloupce zleva zobrazují originál, SSR, MSR, MSRCR a MSRCP. [Zvětšené výřezy](results/detaily.png) umožňují srovnat okenní rám a povrch žluté papriky.

## Spuštění

Výpočet a testy byly ověřeny v projektové `.venv` s Pythonem 3.14.2, NumPy 2.5.5, OpenCV 5.1.0 a Matplotlib 3.11.2. Příkazy spouštěj v PowerShellu v kořenové složce repozitáře. Při prvním spuštění v nové kopii repozitáře vytvoř prostředí a nainstaluj knihovny.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Výpočet všech čtyř metod a sestavení výsledné tabulky spustíš jedním příkazem.

```powershell
.\.venv\Scripts\python.exe main.py
```

Pro vlastní fotografie použij přepínače `--input` a `--output`. Fotografie ve formátu JPG, JPEG nebo PNG vlož přímo do vstupní složky. Jejich názvy určují popisky a abecední pořadí řádků.

```powershell
.\.venv\Scripts\python.exe main.py --input moje_fotky --output moje_vysledky
```

## Vstupy a výsledky

| Fotografie | Co porovnat |
|---|---|
| Okno v protisvětle | Na levé straně rámu sledovat kresbu ve stínu a přechod do jasné oblohy. |
| Noční ulice v Praze | Porovnat tmavou boční uličku s osvětlenou fasádou, její barvu a viditelnost detailů. |
| Barevné papriky | Sledovat odstín slupky na stejném místě ve světle a ve stínu. |
| Šálek kávy | Na dobře osvětleném kontrolním snímku posoudit barvu podšálku a kontrast kresby dřeva. |

Ve složce `results/` najdeš tabulku `porovnani.png` a v podsložce každé fotografie čtyři samostatné soubory `ssr.png`, `msr.png`, `msrcr.png` a `msrcp.png`. Pro dodané fotografie program vytváří také `detaily.png` se stejnými výřezy napříč metodami. Fotografie a licence potřebné ke sdílení výsledků uvádí [přehled zdrojů](images/ZDROJE.md).

Na dodaných snímcích je dobře vidět rozdíl v práci s barvami. Po SSR a MSR vystoupí rám okna ze stínu, zároveň zeslábne modrá barva oblohy. Na spodní části žluté papriky se po MSRCR objeví fialová plocha. MSRCP na stejném místě zachová žlutý odstín a zesvětlí jej. Na kávě lze pozorovat, jak tatáž úprava ovlivní již dobře čitelnou scénu.

## Jak probíhá výpočet

Funkce `apply_all(rgb)` v [retinex.py](retinex.py) přijímá pole NumPy typu `uint8` tvaru `(výška, šířka, 3)` v pořadí RGB. Vrací slovník výstupů stejného tvaru a typu s klíči `SSR`, `MSR`, `MSRCR` a `MSRCP`. Využívá společné mezivýpočty. V [test_retinex.py](test_retinex.py) se jednotlivé metody počítají také samostatně pro kontrolu shody s dávkovým výpočtem. Čtení fotografií, vykreslení a uložení zajišťuje [main.py](main.py).

1. **Příprava.** Pro porovnání se větší fotografie poměrově zmenší na delší stranu 1000 px. U menších se zachovají původní rozměry. Všechny metody dostanou stejnou fotografii v RGB. Výpočty probíhají v plovoucí řádové čárce.
2. **SSR.** Pro jednotlivé kanály se vypočítá `log(I + 1) − log(blur(I, σ) + 1)`. Gaussův filtr se zrcadlením na okrajích odhaduje okolní osvětlení. Pro referenční delší stranu 1000 px platí σ = 80 px. Všechna měřítka se násobí poměrem skutečné delší strany k 1000.
3. **MSR.** Jde o aritmetický průměr tří surových odezev SSR s referenčními σ = 15, 80 a 250 px. Převod na zobrazitelný rozsah následuje až po zprůměrování.
4. **MSRCR.** Každý kanál výsledku MSR se násobí faktorem `log(125 × J_c / (J_R + J_G + J_B))`, kde `J_c = I_c + 1`. Varianta používá percentilové roztažení podle IPOL.
5. **MSRCP.** MSR se použije na intenzitu `L = (R + G + B) / 3`. Po roztažení intenzity na cílovou hodnotu `L′` se původní RGB násobí společným faktorem `min(L′ / L, 255 / max(R, G, B))`. Zachová se poměr kanálů až na zaokrouhlení. Černý pixel zůstane černý.

U SSR, MSR a MSRCR se 1. a 99. percentil každého kanálu převedou na 0 a 255. Hodnoty mimo tento interval se oříznou. U MSRCP se stejné pravidlo použije na intenzitu před výpočtem násobku. Pokud oba percentily splynou, použije se původní složka. Zvolený postup vychází z článku [Petro, Sbert a Morel, *Multiscale Retinex*, IPOL 2014](https://www.ipol.im/pub/art/2014/107/).

## Ověření

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_retinex
```

Testy ověřují číselnou hodnotu SSR na izolovaném světlém bodu, průměrování měřítek MSR, konstantní a černé plochy, korekci barev MSRCR, zachování poměru kanálů u MSRCP a shodu samostatných funkcí s dávkovým výpočtem.
