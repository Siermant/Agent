# Protokół badania A–D

Punkt wyjścia to zamrożony raport PR #8. Zachowujemy kapitał 20 000 PLN, brak wpłat, te same świece i kursy, bazowe koszty oraz koszt ×2. Trening obejmuje 2021–2022, walidacja 2023, a lata 2024–2026 to retrospekcja. Porównujemy wszystkie warianty bez przeszukiwania parametrów.

- Kontrola zachowuje reguły i trwałą blokadę.
- Wariant ograniczonego obrotu sprawdza zamknięcia tylko w poniedziałek przy wejściu. Wymaga pierwotnego sygnału i kursu powyżej SMA20 o co najmniej modelowy koszt wejścia i wyjścia oraz 0,5 pkt proc. Od ostatniego wykonania dla danej pary musi minąć siedem dni. Wyjście następuje po zaniku pierwotnego sygnału utrzymania i spadku kursu co najmniej 1% poniżej SMA20 albo od razu przy progu ryzyka.
- Wariant kontrolowanego wznowienia używa pierwotnych sygnałów. Badamy jedno hipotetyczne wznowienie na profil z oddzielnym punktem odniesienia po 30 kolejnych dniach gotówkowego stopu i zamknięciu BTC co najmniej 2% nad SMA20. Limit pozycji po wznowieniu to 1,5% kapitału na parę, a dodatkowy stop 3% względem punktu wznowienia zamyka pozycje na najbliższym otwarciu i kończy eksperyment dla profilu. Historia oraz maksymalne obsunięcie są liczone od pierwotnego kapitału i szczytu. Wznowienie ma osobny tryb offline ze stanem i datą w raporcie.
- Porównania pasywne to E, gotówka i utrzymywane po połowie BTC/ETH. Kapitał części BTC/ETH odpowiada średniej ekspozycji bazowego profilu w 2021–2022 i jest zamrożony dla walidacji i retrospekcji. To benchmark o założonym dopasowaniu ekspozycji, oparty na obserwacji początkowej próby.
- Kryterium oceny to zwrot po kosztach wraz z maksymalnym obsunięciem, liczbą wykonań, blokadami, średnią ekspozycją i zachowaniem przy kosztach ×2. Zmniejszenie obrotu samo w sobie nie wystarcza do uznania profilu za lepszy. Walidacja ma potwierdzić kierunek wyniku z treningu. Publikujemy również wyniki ujemne.

Po zamrożeniu konfiguracji niezależny test może użyć pierwszych 90 zakończonych dni 2027, według prawdziwych danych spot i tabel NBP. Stan wylicza się chronologicznie z dziennika danych zakończonych sesji. Do porównania przyjęte są wszystkie warianty i identyczne koszty. Nie dobieramy rynku ani dat do wyników po zakończeniu obserwacji.

## Próba na innych instrumentach

Z góry wydzieliliśmy Bitstamp LTC/EUR i XRP/EUR. Użyjemy ich dla zamrożonych wariantów A–D na tych samych datach co dla BTC/EUR i ETH/EUR, z pasywnym LTC jako odniesieniem. Dla benchmarków mieszanych wagi bierzemy z kalibracji BTC/ETH. Dane LTC i XRP nie uczestniczyły w ustalaniu parametrów. Kryterium włączenia jest komplet wszystkich sesji obu par. Próba sprawdza przenoszenie między instrumentami wybranymi z dzisiejszej listy. Dzieli historię rynku z próbą główną i pozostaje warunkowa dla dwóch par.
