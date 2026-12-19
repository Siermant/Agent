# Portfele ETF i akcje GPW przed podatkiem

Ceny to rzeczywiste otwarcia i zamknięcia w PLN z archiwum GPW. Wszystkie porównywane konfiguracje w danej grupie mają identyczne daty wpłat. Rebalancing jest roczny, kwartalny lub progowy, gdy odchylenie wagi na poprzednim zamknięciu wynosi co najmniej 5 pkt proc. Wariant buy-and-hold kupuje ze środków dostępnych przy wpłatach i utrzymuje pozycje. Kwoty 20 000 PLN i 500 PLN miesięcznie są symulowane. Wpłaty miesięczne zaczynają się w kolejnym miesiącu, na pierwszej albo drugiej sesji. Zlecenia mają całkowitą liczbę jednostek. Koszt bazowy to 0,29% prowizji, minimum 5 PLN, pełny spread 0,20% i poślizg 0,10% na stronę. PLN na GPW nie wymaga odrębnej transakcji FX. Wydatki funduszu są już odzwierciedlone w notowaniach.

| Okno i konfiguracja | Łączne wpłaty PLN | Wartość końcowa PLN | TWR | XIRR | Max DD | Wykonania |
|---|---:|---:|---:|---:|---:|---:|
| 29 VI 2021–18 XII 2026 · USA, pasywny | 53 000 | 80 223,65 | +67,83% | 11,07% | 26,09% | 67 |
| 29 VI 2021–18 XII 2026 · Polska, pasywny | 53 000 | 106 934,29 | +112,96% | 18,94% | 43,88% | 67 |
| 17 I 2022–18 XII 2026 · USA/obligacje 60/40, bez sprzedaży | 49 500 | 65 612,11 | +39,04% | 8,24% | 19,21% | 115 |
| To samo · rebalancing kwartalny | 49 500 | 65 520,93 | +39,09% | 8,20% | 19,01% | 91 |
| To samo · rebalancing progowy | 49 500 | 65 653,80 | +39,50% | 8,26% | 18,94% | 77 |
| 5 III–18 XII 2026 · rynki rozwinięte, pasywny | 24 500 | 28 418,45 | +17,90% | 22,99% | 9,91% | 9 |
| To samo · rynki rozwinięte/obligacje 80/20 bez sprzedaży | 24 500 | 27 699,88 | +14,56% | 18,69% | 8,39% | 10 |

Tabela pokazuje koszty ×1 i pierwszą sesję miesiąca. Zakresy odpowiadają wspólnym sesjom aktywów. ETFBSPXPL jest ekspozycją na S&P 500 zabezpieczoną do PLN. ETFIWDA obejmuje rynki rozwinięte, bez rynków wschodzących. Kursy funduszu obligacyjnego ETFBTBSP są dostępne od 17 stycznia 2022, a konkretny listing GPW ETFIWDA od 5 marca 2026. Okresy obejmują odpowiednio 1 374, 1 235 oraz 202 sesje. XIRR jest annualizowany i w krótkiej próbie nie opisuje typowego rocznego wyniku. Próby nie mają zweryfikowanej dłuższej historii tych listingów ani porównania inflacyjnego.

CSV zawiera także wariant 80/20, wpłatę jednorazową, koszty ×2, termin alternatywny, zysk kwotowy, zmienność i czas pod wodą. TWR, CAGR i maksymalne obsunięcie wynikają z indeksu jednostkowego uwzględniającego moment wpłaty. XIRR wykorzystuje daty wpłat i końcową wycenę. WIG20TR został wyceniony jako indeks dochodowy z identycznym harmonogramem wpłat; stanowi odniesienie dla ekspozycji krajowej. Osobną kontrolę stanowi bezkosztowy buy-and-hold na tych samych aktywach i proporcjach wpłat.

## Wieloinstrumentowy model GPW

Rzeczywiste PKO BP, Allegro i ETFBW20TR od 2 sierpnia 2021 do 18 grudnia 2026. Model celuje w maksymalnie 20% na instrument i grupę bezpośrednią oraz 60% łącznie. Grupy to bank, handel detaliczny i oddzielna pozycja szerokiego ETF. Pozycje mogą przekraczać wagę docelową w trakcie sesji. Udziały sektorów w samym ETF nie są dodawane do osobnych ekspozycji. Sygnały B używają wyłącznie poprzednich zamknięć, na szeregu dochodowym PKO BP bez ponownego zaliczania przepływu. Permanentny stop na poziomie 15% od szczytu indeksu jednostkowego powoduje przejście do gotówki na kolejnym otwarciu. Przy kosztach bazowych wariant miał −11,53% TWR, 15,16% maksymalnego obsunięcia i 196 wykonań, a pasywna kontrola z tym samym kapitałem i 60% początkowej ekspozycji +67,86%, 33,16% i 3 wykonania. Dobór jest warunkowy dla trzech zweryfikowanych instrumentów, bez odtwarzania historycznego składu indeksu.

## Odtworzenie

Prywatne pliki XLS należy odczytać z zatwierdzonych kopii wskazanych hashami. Raporty produktu, identyfikatory, miejsca obrotu i adresy eksportu są w manifestach. Warunki dostępu nie potwierdzają redystrybucji plików. Walidacja wykrywa niespójny kalendarz, nieoczekiwany identyfikator i nierozliczoną korektę kursu odniesienia.

```sh
python -m ops.portfolio_research.run --etf-cache data/gpw-etf-research --warsaw-cache data/gpw-2026-12-19 --output data/portfolio-results
```

[Historia ETF i benchmark](etf_sources.json) · [Wyniki ETF](etf.csv) · [Wyniki wieloinstrumentowe GPW](warsaw.csv) · [Wcześniejsza kwalifikacja GPW](../gpw_replay/RAPORT.md)
