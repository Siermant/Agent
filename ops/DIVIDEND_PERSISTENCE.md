# Persistent dividend sandbox journal
This test-only module creates its own private temporary directory and dedicated simulated-dividends.db. It accepts no live ledger path and has no CLI, service, network or credentials. On reopen it checks the directory/file identity, owner, mode, SQLite application ID/version and integrity. Credits are append-only under normal SQL operations. BEGIN IMMEDIATE serializes batches. Same-input replay after a process restart must add zero entries. Synthetic test values remain 15% withholding and 4 PLN/USD, not production policy.

Run: python3 -B -m unittest discover -s tests -p 'test_dividend*.py' -v

Limitations: this is not a tamper-proof audit log, payment verification or production cash ledger. It conservatively rejects changed settlement inputs, including later-date repricing of an existing credit, until historical replay and correction policies are specified. No live balances, rebalance blocks or valuation flags change. Production journal migration, cash/position replay, risk history, validated NBP source and tax policy remain separate.
