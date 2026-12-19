# Pokrycie i kwalifikacja innych rynków

Próby PKO BP, Allegro i ETFBW20TR w PLN są gotowe do odtworzenia. Wielorynkowe porównanie wymaga następnych zakwalifikowanych źródeł. [Wyniki GPW](RAPORT.md)

| Zakres | Obserwacja | Brak do replayu |
|---|---|---|
| Xetra VWCE i EUNA | Katalog i audyt mają zweryfikowane ISIN i EUR oraz przykłady kursu zamknięcia. Sprawdzona strona giełdy wyświetla instrument VWCE. | Powtarzalna historia rzeczywistych otwarć XETR, kalendarz i benchmarki dochodowe PLN dla właściwych ekspozycji. |
| Xetra EUNK, VUSA i SAP | Katalog identyfikuje EUNK `IE00B4K48X80`, VUSA `IE00B3XXRP09` i SAP `DE0007164600`. EUNK akumuluje dochód. Dla VUSA i SAP potrzebne są kompletne wypłaty. | Otwarcia dla konkretnego miejsca obrotu oraz uzgodnione daty wypłat, zdarzenia i benchmarki dochodowe PLN. |
| XNAS i XNYS | Istniejący importer Alpaca wymaga zatwierdzonego dostępu do danych. Publiczna próba interfejsu Nasdaq zwróciła strukturę z notowaniami AAPL i SPY, a regulamin ogranicza przechwytywanie danych i tworzenie pochodnych zestawów. Wyniki nie korzystają z tych notowań. Demo Alpha Vantage nie udostępniło pełnej historii IBM. | Bezpłatne źródło ze zgodą na lokalny replay, właściwym znacznikiem sesji, polityką dla splitów i dywidend oraz porównywalnym benchmarkiem dochodowym. |
| Dodatkowe akcje GPW | Działające archiwum zbiorcze i walidacja kalendarza gotowe dla kolejnego instrumentu. | Punktowe potwierdzenie dostępności w badanym okresie i uzgodnione zdarzenia. Wybór kolejnych spółek wymaga historycznego uniwersum lub jawnie warunkowej próby. |

[Katalog i przykłady wejścia](../PAPER_ACCOUNT_COMPARISON.md) · [Audyt Xetra](https://github.com/Siermant/Agent/pull/7) · [Zasady Nasdaq](https://www.nasdaq.com/legal)

## IKE, OKI i rachunek zwykły

Raporty dla GPW pokazują efektywność reguł i koszty przed podatkiem. Dane eMakler pochodzą z migawki z grudnia 2026. Potrzeba historycznie poprawnego katalogu, taryf i zweryfikowanej dostępności papierów w danym opakowaniu. Dla OKI kalkulator wymaga zasad 2027 i rocznego rozliczenia wyceny. Wieloletnie porównanie kontrfaktyczne wymaga jawnego modelu na prawdziwych datach, z rozliczeniem przepływów i zasad przenoszenia stanu na następny rok. Zwykły rachunek wymaga modelu rocznego PIT od zrealizowanych zysków i dywidend. Istniejący `account_paper` korzysta z jednorocznej księgi i zweryfikowanego katalogu. Zgromadzone dane nie kwalifikują historycznego porównania wszystkich opakowań.

[Model porównania rachunków](../PAPER_ACCOUNT_COMPARISON.md) · [Zasady i źródła podatkowe](../INVESTMENT_TAX.md)
