# Dividend reference FX
Read-only NBP Table A USD archive lookup. Reuses fx_reference.rates and history.prior_rate. Queries the seven calendar days strictly preceding the simulated New York processing date (also excludes the current Polish date). No rate fallback or future lookup. Weekend/holiday gaps use the latest available prior observation. NBP documents Table A publication on working days (https://nbp.pl/statystyka-i-sprawozdawczosc/kursy/informacja-o-terminach-publikacji-kursow-walut/) and historical API (https://api.nbp.pl/). Availability is conservatively modeled at the end of the effective date in Warsaw, not a verified historical publication timestamp or vintage. This is a research convention, not tax advice, broker FX, or a confirmed payment conversion. The future payable date must not be queried until reached. No active ledger or automated posting integration.

Run unit tests:
```sh
python3 -B -m unittest discover -s tests -p 'test_dividend_fx.py' -v
python3 -B -m global_agent.dividend_fx --at 2026-12-04T19:00:00+00:00
```
