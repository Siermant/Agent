# Current checkpoint — 2026-12-16

Baseline: f7b1cd8ac01e157056effe49f5a5c1547a041739. GitHub Actions run 48765430107: 386 tests passed. Dividend discovery candidate queue implemented on develop, production deployment not confirmed. Last observed VM report (Dec 11): 10 dividend entitlements, USD 23.44 gross, 16/16 systemd jobs healthy. Historical observation, not current status.

Decision: develop IKE + OKI; exclude IKZE. Preserve Global A–E and Crypto, existing IKE research, no real trading. Current priority: verify 2027 legal rules and build a pure, versioned tax/eligibility model before adding portfolios.

## Incremental backlog
1. Inspect existing IKE research/cost and dividend tax modules; verify official OKI legislation, effective dates, rates, exemptions, asset classification, IKE limit and withdrawal rules. Record source URLs and dates. Implement pure Decimal-based rules and tests, unknowns fail closed.
2. Add instrument eligibility registry and daily valuation/asset-tax model; test mixed assets, missing data and boundary cases.
3. Compare IKE/OKI/ordinary account net outcomes, fees, withholding and liquidity; shared data, no production writes.
4. Isolated paper portfolios, read-only panel and sanitized diagnostics. Preserve existing ledger schema unless a separate migration is qualified.
5. Profile CPU/RAM/API usage, remove duplicated fetches, test outages and regression. Prepare pinned release and rollback for approval.

Update this short checkpoint after each batch, not a full project recap. Codex task dispatch is not confirmed; issue is a handoff queue.
