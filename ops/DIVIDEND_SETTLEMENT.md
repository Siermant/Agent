# Dividend settlement qualification (read-only)

The existing Global opening receipt enforces unchanged positions, cash and fills. Do not book dividend cash into that ledger with the present valuation code. The new offline planner checks the existing local entitlement report, matches the curated issuer evidence, validates dates and totals, retains frozen events and generates a deterministic economic settlement ID. A due date is not payment evidence. Every output remains non-posting; no rebalancing block is lifted.

Run from a pinned staging checkout:
```sh
python3 -B -m unittest discover -s tests -p 'test_dividend*.py' -v
python3 -B -m global_agent.dividend_settlement --report /var/cache/gta-dividend-export/dividends.json
```

Future work: explicit simulated payment policy vs actual evidence, payment-date historical FX without look-ahead, tax/currency policy, atomic idempotent cash-event journal, replay of opening receipt plus cash events, updated valuation/risk/export and rollback tests on a copy. Production activation and policy changes are separate. No network, new timer, remote publication or active database writes in this stage.
