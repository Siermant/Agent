# Raport Crypto — kontrola, rzadsze transakcje i wznowienie

Dane i koszty pochodzą z PR #8. Wznowienie wykorzystuje wyłącznie izolowany ledger w pamięci, z osobnym stanem i zapisanym pierwotnym szczytem. Dla kontroli zwroty, maksymalne obsunięcia, koszty i liczba transakcji wszystkich okresów zgadzają się z zamrożonym CSV. Reguły i kryteria spisano przed uruchomieniem wariantów. Wyniki 2024–2026 są retrospektywne.

## Przyczyna zatrzymania

| Profil | Pierwszy trwały stop i ostatnia transakcja | Gotówka PLN | Szczyt ryzyka PLN | Sesje z odrzuconym sygnałem od 2023 do 18 grudnia 2026 |
|---|---|---:|---:|---:|
| B | 2022-05-10 | 20 444,51 | 22 950,62 | 1 234 |
| C | 2021-12-18 | 18 593,02 | 20 672,72 | 1 157 |
| D | 2022-05-13 | 20 033,37 | 22 263,21 | 1 214 |

Na koniec tych sesji każdy portfel miał wyłącznie gotówkę poniżej 90% szczytu. Próg dzienny i tygodniowy były wtedy nieaktywne. Późniejsze sygnały przeszły sprawdzenie sygnału strategii, po czym odrzucono je przy wycenie otwarcia, przed obliczeniem wielkości zlecenia. W stanie gotówkowym zmiana ceny instrumentu nie podnosi wartości portfela. W kontrolnej próbie do końca 2025 r. B, C i D miały odpowiednio 1 334, 1 476 i 1 331 dni dowolnej blokady na zamknięciu.

## Wynik za 2021–2025

Każde pole zawiera zwrot przed podatkiem, maksymalne obsunięcie i liczbę transakcji.

| Profil | Kontrola | Rzadsze transakcje | Wznowienie |
|---|---|---|---|
| A | +7,66% · 5,64% · 304 | +0,75% · 7,19% · 172 | +7,66% · 5,64% · 304 |
| B | +2,22% · 10,92% · 508 | +8,33% · 5,86% · 126 | +1,16% · 12,19% · 1 374 |
| C | −7,03% · 10,06% · 908 | +2,36% · 5,92% · 148 | −9,84% · 12,78% · 1 206 |
| D | +0,17% · 10,02% · 684 | +6,07% · 5,29% · 146 | −3,07% · 12,92% · 1 780 |

Wariant wznowienia uruchomił się dla C 5 lutego 2022, a dla B i D 7 lipca 2022. Dla wszystkich trzech zwiększył obrót i maksymalne obsunięcie oraz pogorszył wynik względem pozostania w gotówce. Wariant ograniczonego obrotu uniknął blokad w próbie bazowej. Przy kosztach ×2 zwroty A–D wyniosły odpowiednio −2,49%, +3,16%, −3,60% i +0,66%.

W retrospekcji 2024–2025 niższy obrót dał A +1,61%, B +2,56%, C −0,31% i D +2,61%. Dochód pasywnego E wyniósł +88,59% przy maksymalnym obsunięciu 32,08%. Pasywne BTC/ETH przy alokacjach dopasowanych do ekspozycji kontroli z lat 2021–2022, gotówka i kolejne scenariusze są w CSV. Sharpe zakłada stopę wolną od ryzyka 0%. Różnica między kosztem bazowym a ×2 może obejmować inną ścieżkę blokad i wykonań.

```sh
python -m ops.strategy_research.run --cache data/historical-replay --output data/strategy-research
```

[Protokół i przyszła próba](PLAN.md) · [Wyniki roczne, okresowe i benchmarki](crypto.csv) · [Diagnoza i daty wznowień](diagnostics.json)

## Próba na nowych instrumentach

Pary LTC/EUR i XRP/EUR spełniły kontrolę kompletności. Analiza objęła 2 198 zamkniętych dni na parę, w tym 20 dni rozgrzewki. Pobrano sześć nowych odpowiedzi Bitstamp. Kursy NBP pochodziły z cache.

| Profil w 2021–2025 | Kontrola | Rzadsze transakcje | Rzadsze transakcje przy kosztach ×2 | Wznowienie |
|---|---:|---:|---:|---:|
| A | +2,77% | −0,28% | −0,46% | +4,38% |
| B | +8,32% | +14,84% | −0,20% | +4,81% |
| C | +0,71% | −1,35% | −1,56% | −2,46% |
| D | +4,27% | −0,28% | −0,84% | +0,80% |

Rezultat wariantu rzadszych wejść dla B zależy od założeń kosztowych. Poprawa D z BTC/ETH nie powtórzyła się na tych instrumentach. Pasywny LTC dał −41,78% przed podatkiem. W kontroli średnia ekspozycja A–D jest znacznie niższa od pełnej ekspozycji tego benchmarku.

```sh
python -m ops.strategy_research.run --independent --cache data/historical-replay --output data/strategy-independent
python -m ops.strategy_research.run --forward --cache data/strategy-forward-cache --output data/strategy-forward
```

Tryb forward używa dat od 1 stycznia do 31 marca 2027, 20 dni rozgrzewki i portfeli startujących od gotówki. Uruchomienie wymaga zakończenia całego okna. Test forward jest przygotowany i oczekuje na dane.

[Wyniki roczne LTC/XRP](independent.csv) · [Manifest](independent-sources.json) · [Diagnostyka](independent-diagnostics.json)
