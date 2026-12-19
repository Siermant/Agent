# Strategia B — mniejszy obrót, koszty i ryzyko

Porównanie wykorzystuje zamrożony protokół i wcześniej obserwowane pary. Kontrole B, A i D odtworzyły opublikowane stopy zwrotu przy kosztach ×1 i ×2. W obu wariantach nadal obowiązują pierwotne blokady ledger. Dane giełdowe i kursy NBP odczytano z prywatnego cache.

## Pełne lata 2021–2025

| Rynek | B | Zwrot po kosztach ×1 | Zwrot po kosztach ×2 | Max DD ×1 | Wykonania ×1 |
|---|---|---:|---:|---:|---:|
| BTC/ETH | Oryginalna | +2,22% | +1,24% | 10,92% | 508 |
| BTC/ETH | Zamrożona PR #9 | +8,33% | +3,16% | 5,86% | 126 |
| BTC/ETH | Większy margines | +6,75% | +3,89% | 7,22% | 120 |
| BTC/ETH | Budżet ryzyka | +4,06% | +1,21% | 2,98% | 126 |
| LTC/XRP | Oryginalna | +8,32% | +5,25% | 10,34% | 140 |
| LTC/XRP | Zamrożona PR #9 | +14,84% | −0,20% | 10,33% | 134 |
| LTC/XRP | Większy margines | +0,16% | +0,16% | 10,33% | 84 |
| LTC/XRP | Budżet ryzyka | +9,04% | +7,03% | 4,00% | 134 |

W kontroli PR #9 na BTC/ETH 22 zamknięte pozycje zyskały średnio 252 PLN, a 41 pozycji straciło średnio 95 PLN. Większy margines odrzucił 11 dodatkowych okazji po podstawowym filtrze. Budżet ryzyka zachował liczbę wykonań i obniżył średni zysk i stratę do 116 i 43 PLN. Na LTC/XRP po podwojeniu kosztów zamrożona B miała 720 prób wejścia odrzuconych ze względu na stan ryzyka, a budżet ryzyka nie odnotował takich odrzuceń. Jest to wpływ kosztów na ścieżkę blokad i ekspozycji, obok bezpośredniego potrącenia prowizji.

Większy margines pogorszył Sortino w walidacji 2023 z 1,09 do 0,47. Budżet ryzyka poprawił tę miarę w walidacji do 1,22, ale pogorszył ją w kalibracji z 0,42 do 0,32. Oba warianty nie spełniły wcześniej ustalonego kryterium zmiany. Zachowujemy zamrożoną B w protokole przyszłej obserwacji.

CSV zawiera osobno 2022 i 2024, wyniki roczne, oba scenariusze kosztów, miary ekspozycji i blokad, zrealizowany rozkład zysków i strat, A, D oraz benchmark pasywny z alokacją zakotwiczoną w ekspozycji B z kalibracji BTC/ETH. Sharpe i Sortino zakładają 0% stopy wolnej od ryzyka. Lata 2024–2026 i LTC/XRP służą ocenie retrospektywnej. Próba forward 2027-Q1 jest przygotowana w istniejącym runnerze i wymaga danych po zakończeniu kwartału.

```sh
python -m ops.b_research.run --cache data/historical-replay --output data/b-research
```

[Protokół](PLAN.md) · [Wyniki i diagnostyka](results.csv) · [Manifest](sources.json)
