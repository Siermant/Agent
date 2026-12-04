# Dividend simulation journal (sandbox)
The journal uses only SQLite :memory:, with no production path, broker, network or scheduler. It calls the existing entitlement qualifier and tests hypothetical withholding, historical reference FX availability and idempotent economic IDs. Inputs must be supplied explicitly; test values 15% and 4.00 PLN/USD are synthetic, not a tax determination or verified NBP fixing. The model rounds withholding per entitlement in USD, then modeled net PLN to cents. Same-input repeat is a no-op; changed inputs and subsequent frozen/missing events require review. The date is the simulated processing day, never a backdated actual payment. No live balance, risk, performance or rebalancing change. Memory journal is intentionally nonpersistent; later production design needs persistent atomic cash-event ledger, historical policy and review approval, opening receipt replay, migration/rollback and export tests.

Run:
```sh
python3 -B -m unittest discover -s tests -p 'test_dividend*.py' -v
```
