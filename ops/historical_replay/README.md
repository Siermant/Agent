# Odtworzenie wieloletniego badania

Uruchom z katalogu repozytorium na Pythonie 3.12. Konfiguracja ustala okresy i koszty, a strategie korzystają z istniejącego silnika Crypto. Używany jest domyślny kapitał 20 000 PLN. Obliczenia są deterministyczne.

```sh
python -m ops.historical_replay.run \
  --config ops/historical_replay/config.json \
  --cache data/historical-replay \
  --output data/historical-results
```

- `manifest.json` zawiera publiczne adresy zapytań, daty pobrania i SHA-256 odpowiedzi. Wyniki w Markdown i CSV są zagregowane. Katalog `data/` zawiera lokalne kopie odpowiedzi i jest ignorowany przez Git.
- Dane spot Bitstamp obejmują 2 198 zamkniętych dni UTC na parę, w tym 20 sesji rozgrzewki. Kompletność kalendarza 24/7, zakres, para, OHLC i dodatni wolumen są sprawdzane przed replayem. Publiczne API jest dostępne bez tokenu. Dokumentacja wskazuje odrębną umowę na komercyjne korzystanie z danych. [Bitstamp API](https://www.bitstamp.net/api/)
- Każde otwarcie i zamknięcie tego samego dnia używa tego samego kursu EUR z ostatniego wcześniejszego dnia publikacji. Numery tabel i daty sprawdzono względem rocznych wykazów archiwum. Zapytania do API są dzielone na maksymalnie 90 dni. [API NBP](https://api.nbp.pl/) · [Archiwum tabel NBP](https://static.nbp.pl/dane/kursy/xml/dir.txt)
- Pierwsze pobranie zużyło 38 zapytań dla całego okresu, obejmujących 6 stron świec, 25 przedziałów EUR i 7 indeksów archiwum NBP. Ponowny odczyt użył cache bez zapytań. Przy odtwarzaniu wydania porównaj hashe treści z manifestem. Indeks bieżącego roku może się zmieniać wraz z kolejnymi publikacjami.
- Audyt PR #7 dostarcza warunki pokrycia portfeli GPW/Xetra dla 2027. Ten replay stosuje te same zasady kompletności do sesji spot 24/7 i wykorzystuje istniejące funkcje NBP. `paper_walk` i `paper_cycle` rozliczają konkretny rok podatkowy oraz wymagają katalogu dopuszczeń. Dla tej wieloletniej próby użyto `global_agent.backtest`. [Audyt PR #7](https://github.com/Siermant/Agent/pull/7)
- Eksport zbiorczy GPW dostarczył ceny PKO BP i indeksu dochodowego WIG. Dla obu plików sprawdzono identyfikatory, unikalność dat i spójność OHLC. Zbiory mają identyczne daty od pierwszej sesji 2021 do 18 grudnia 2026. Pełne rozliczenie PKO BP wymaga jeszcze niezależnego kalendarza i uzgodnienia dat odcięcia, płatności, dywidend i pozostałych zdarzeń. Dla Xetra potrzeba surowych otwarć i odpowiednich benchmarków dochodowych w PLN. [Archiwum GPW](https://www.gpw.pl/archiwum-notowan) · [WIG](https://gpwbenchmark.pl/karta-indeksu?isin=PL9999999995) · [Dywidendy PKO BP](https://www.pkobp.pl/relacje-inwestorskie/akcje-i-dywidendy/)

| GPW | Sesje 2021 / 2022 / 2023 / 2024 / 2025 / 2026 do 18 XII | SHA-256 pliku XLS pobranego 19 XII 2026 |
|---|---|---|
| [PKOBP](https://www.gpw.pl/archiwum-notowan?fetch=1&type=10&instrument=PKOBP&date=) | 251 / 251 / 250 / 249 / 249 / 245 | `2e3d8694063752afb042d12c2d7b9fa6a01346fe8ca3ab426379446416ec77d4` |
| [WIG](https://www.gpw.pl/archiwum-notowan?fetch=1&type=1&instrument=WIG&date=) | 251 / 251 / 250 / 249 / 249 / 245 | `2fa86a51e7e776db526ba205cf360875f064fcdd5d4b6a1a2af39c0203de9b08` |

Wyniki przy kosztach bazowych wykazały brak dalszych wykonań B–D od 2023. W tych profilach wycena w kolejnych okresach była płaska. CAGR i zmienność pasywnego E odzwierciedlają znacznie większą ekspozycję na BTC niż w A–D.
