# Rzeczywisty replay IBM na NYSE

Publiczne demo Alpha Vantage dostarczyło 100 zamkniętych sesji IBM od 30 lipca do 18 grudnia 2026. Metadane identyfikują akcję, NYSE oraz USD. Surowe OHLC i wolumen zostały zweryfikowane dzień po dniu z kalendarzem rynku. Zakres 80 sesji od 27 sierpnia do 18 grudnia jest wspólny dla porównań po rozgrzewce 20 sesji. Bar dostawcy opisuje otwarcie i zamknięcie dzienne. Brak znacznika źródłowej aukcji w odpowiedzi.

| Scenariusz | TWR przy kosztach ×1 | Max DD | Wykonania | TWR przy kosztach ×2 |
|---|---:|---:|---:|---:|
| B z docelową pozycją 20% | +4,14% | 2,59% | 5 | +3,46% |
| Kup i trzymaj, docelowo 20% | +5,86% | 2,27% | 1 | +5,73% |
| Kup i trzymaj, do 100% | +33,68% | 11,40% | 1 | +31,51% |

Kapitał 20 000 PLN, bez kolejnych wpłat, przed podatkiem. Benchmark w CSV to bezkosztowy dochodowy IBM z tym samym limitem ekspozycji i przepływami. Na potrzeby pojedynczej próby dostęp jest ograniczony do tego emitenta. Tryb demo nie dostarczył szerokiego benchmarku SPY. Wyniku dla 80 sesji nie ekstrapolujemy na CAGR. Prowizja 0,29%, minimum 5 PLN, model FX 0,25% na stronę, spread 0,20% i poślizg 0,10% to scenariusz badawczy.

Dwie dywidendy z okresu danych uzgodniono z wykazem IBM. W samym replayu wypada dywidenda z odcięciem 10 listopada i płatnością 10 grudnia. Należność i wypłatę przeliczono ostatnim dostępnym kursem tabeli A USD z datą wcześniejszą niż sesja. W próbie brak splitów. Dane pobrano z publicznego demo do prywatnego badania. Warunki pozwalają na indywidualne użycie niekomercyjne. Repozytorium zawiera wyłącznie hashe, identyfikację źródeł i zagregowane metryki.

```sh
python -m ops.portfolio_research.nyse --cache data/gpw-etf-research --fx-cache data/historical-replay --output data/portfolio-results
```

[Wyniki IBM](ibm.csv) · [Manifest IBM](ibm_sources.json) · [Źródła USD NBP](ibm_fx_manifest.json) · [Dywidendy IBM](https://www.ibm.com/investor/governance/ibm-cash-dividends) · [Regulamin Alpha Vantage](https://www.alphavantage.co/terms_of_service/)

## Pozostałe źródła i opakowania

| Zakres | Status |
|---|---|
| XNAS | Demo zwróciło 100 dziennych OHLC MSFT. Zapytania demo o dywidendy, splity i metadane MSFT zwróciły komunikat wymagający klucza. Brak kwalifikacji pełnego szeregu dochodowego. |
| Xetra | Katalog obejmuje VWCE, EUNA, EUNK, VUSA i SAP. Nie uzyskano pewnej serii otwarć XETR z uprawnieniami i pełnymi zdarzeniami. Publiczny zbiór AWS Deutsche Börse ma status wycofanego, a próba dostępu do archiwum zwróciła HTTP 403. GPW ETFIWDA to odrębny listing w PLN. |
| USA szerzej | Środowisko nie ma przekazanego dostępu do Alpaca PAPER. Dane demo potwierdzają tylko opisany zakres, a NYSE przedstawia historię giełdową jako produkt danych. |
| IKE eMakler | Wersjonowana taryfa i katalog z grudnia 2026 wymagają kwalifikacji dokładnego listingu i historycznej dostępności dla każdego ETF z raportu. Krótkie badanie IBM nie potwierdza jego dostępności w tym opakowaniu. |
| OKI Poland i Global | Wymagana niezależna kwalifikacja instrumentów i osobny wieloletni model rocznych wartości, zwolnień i zasad 2027 w scenariuszu kontrfaktycznym. |
| Rachunek zwykły | Model okresowy wymaga pełnych danych o odliczanych kosztach, zagranicznej dywidendzie, podatku u źródła i uzgodnionych okresach rozliczeń. Tabele pokazują wynik przed podatkiem. |

[Audyt źródeł z PR #9](../gpw_replay/COVERAGE.md) · [AWS Deutsche Börse](https://registry.opendata.aws/deutsche-boerse-pds/) · [Dane historyczne NYSE](https://www.nyse.com/market-data/historical) · [Model opakowań](../PAPER_ACCOUNT_COMPARISON.md)
