# Backtest akcji i ETF na GPW

Trzy niezależne próby po 20 000 PLN, przed podatkiem. PKO BP i Allegro mają po 1 495 sesji od 2021 do 18 grudnia 2026 i benchmark dochodowy WIG. ETFBW20TR ma 1 350 sesji od 2 sierpnia 2021 do 18 grudnia 2026 i benchmark dochodowy WIG20TR. ETF ma krótsze pokrycie ze względu na dostępny eksport i rozgrzewkę wskaźników. Wyniki są warunkowe dla trzech konkretnych instrumentów z obecnej oferty rynku. Nie rekonstruują historycznego składu indeksów.

| Profil | PKO BP 2021–2025 po kosztach | PKO BP obsunięcie | ETF 2 VIII 2021–2025 po kosztach | ETF obsunięcie |
|---|---:|---:|---:|---:|
| A | +46,86% | 38,37% | +33,54% | 15,77% |
| B | +96,87% | 56,79% | −19,93% | 56,86% |
| C | −86,05% | 87,20% | −85,02% | 86,31% |
| D | −27,48% | 58,16% | −30,75% | 50,33% |
| E | +233,48% | 53,17% | +62,53% | 43,66% |
| Benchmark | +105,59% | — | +68,75% | — |

A i B na PKO BP zmieniły znak zwrotu przy podwojeniu modelowych kosztów, do −8,29% i −3,14%. Profil E na PKO BP uwzględnia dywidendy, które po wypłacie pozostają w gotówce. WIG i WIG20TR są indeksami dochodowymi i stanowią punkty odniesienia bez kosztów realizacji.

Allegro poszerza próbę o handel internetowy. Za lata 2021–2025 profile A–E uzyskały kolejno −43,45%, −74,35%, −99,82%, −95,02% i −63,00%, przy +105,59% WIG. Historia GPW zaczyna się na debiucie z 12 października 2020. Kontrola kursów odniesienia nie wykryła korekt wymagających dywidendy lub splitu. [Allegro](https://about.allegro.eu/financial-results) · [Manifest Allegro](allegro.json)

## Dane i model

- Dane pochodzą z archiwum GPW, pobrano 19 grudnia 2026. Hash każdego pliku sprawdzany jest przed użyciem. Identyfikatory, sesje i OHLC zweryfikowano względem reguł kalendarza XWAR i porównano z oficjalnym planem GPW dla lat 2025–2026. Każda sesja ma cenę otwarcia i zamknięcia. Zasady dostępu do plików źródłowych nie stanowią licencji na redystrybucję, więc w repozytorium pozostają manifesty i zagregowane wyniki. [GPW](https://www.gpw.pl/archiwum-notowan) · [Kalendarz GPW](https://www.gpw.pl/szczegoly-sesji/#bez-sesji) · [Kalendarz XWAR](https://github.com/gerrymanoim/exchange_calendars/blob/master/exchange_calendars/exchange_calendar_xwar.py)
- Pięć dywidend PKO BP zweryfikowano z informacją emitenta o kwocie brutto, dniu ustalenia prawa i terminie wypłaty. Daty odcięcia uzgodniono z kursem odniesienia GPW obliczonym z dziennej zmiany. Sprawdzono serię na każdym kolejnym dniu, z tolerancją zaokrąglenia notowań. W granicach tej kontroli nie wykryto splitów ani dodatkowych korekt. W szeregu ETF nie znaleziono wypłat ani korekt wymagających dodatkowego przepływu. [PKO BP](https://www.pkobp.pl/relacje-inwestorskie/akcjonariusze) · [AgioFunds](https://agiofunds.pl/fundusz/beta-etf-wig20tr-pfiz/)
- Kwalifikacja do dywidendy odbywa się przed transakcjami na otwarciu dnia odcięcia. Należność wchodzi do wyceny tego dnia, a gotówkę uwalnia się po zamknięciu sesji wypłaty. Wartość ta nie jest dopisywana do surowego kursu wykonania. Sygnały A–D stosują dochodowy szereg pomocniczy liczony tylko z zamkniętych sesji. [Zdarzenia PKO BP](events.json) · [Manifest ETF](etf.json)
- A–D używają maksymalnie 90% kapitału na pojedynczą pozycję i liczb całkowitych akcji. Po wyjściu kolejny sygnał może wejść od następnej sesji. E realizuje jeden zakup. To porównanie reguł sygnałów na GPW bez mechanizmu blokad Crypto. Koszty bazowe to 0,29% prowizji z minimum 5 PLN, pełny spread 0,20% i poślizg 0,10% na stronę. Brutto to ponowne wykonanie bez kosztów. Pokazano również wrażliwość ×2. Sharpe zakłada 0% stopy wolnej od ryzyka i 252 sesje rocznie.

## Odtworzenie

Potrzebne są lokalne kopie XLS z manifestów i pakiety `xlrd` oraz `python-dateutil` wyłącznie do odczytu danych badawczych. Eksport GPW rośnie wraz z nowymi sesjami, więc nowe kopie wymagają ponownego sprawdzenia zakresu i hashy.

```sh
python -m ops.gpw_replay.run --quotes data/gpw-2026-12-19/pkobp.xls --benchmark data/gpw-2026-12-19/wig.xls --output data/pkobp.csv
python -m ops.gpw_replay.run --instrument allegro --quotes data/gpw-2026-12-19/allegro.xls --benchmark data/gpw-2026-12-19/wig.xls --output data/allegro.csv
python -m ops.gpw_replay.run --instrument etf --quotes data/gpw-2026-12-19/etfbw20tr.xls --benchmark data/gpw-2026-12-19/wig20tr.xls --output data/etfbw20tr.csv
```

[Okresy i wyniki roczne PKO BP](pkobp.csv) · [Okresy i wyniki roczne ETF](etfbw20tr.csv) · [Okresy i wyniki roczne Allegro](allegro.csv)
