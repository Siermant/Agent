# Current checkpoint — 2026-12-16

Develop baseline `72a5c4aff340bbba8784156d9fbbec125b8eaf7e` passed 386/386 tests locally on Python 3.12. The previous checkpoint `f7b1cd8ac01e157056effe49f5a5c1547a041739` passed 386 tests in Actions run `48765430107` and included the dividend candidate queue. The last observed VM report (2026-12-11) recorded 10 dividend entitlements, USD 23.44 gross and 16/16 systemd jobs healthy. Current VM and deployment status are unverified.

## Issue #3, batch 1

Implementation commit `4fcf0fc008cc01d8074e5b462c741d04d62dd6d7` on `codex/ike-oki-tax-foundation`. `global_agent/tax_rules.py` adds annual IKE limits, brokerage and holder-withdrawal qualifications, full-return and ordinary investment PIT estimates, and NBP FX conversion. `global_agent/oki_tax.py` adds evidence-based exemption classification and 2027 asset tax using per-account statutory annual averages. `global_agent/dividend_tax.py` shares the 19% rate with the new rules. `ops/INVESTMENT_TAX.md` records official publications and the input contracts. The 2027 IKE limit is PLN 30,099 and the 2027 OKI asset tax rate is 0.85%.

Focused local validation passed 25/25 tests across `test_tax_rules.py`, `test_oki_tax.py` and `test_dividend_tax.py`. The full local `python -m unittest discover -s tests -v` passed 403/403 tests on Python 3.12. Batch 1 runs offline for research and preserves the Global A–E and Crypto implementations, the existing ledgers and IKE research. IKZE stays outside scope.

## PR #4 follow-up, batch 2

Base `5120a11f116f16469010bb8af257df3aa02b5c7b` from PR #4. OKI commit `033e1f50504dbb102866ef12f31b7ff72b483bc9` adds dated instrument evidence and closing valuation to `global_agent/oki_eligibility.py`, `global_agent/oki_valuation.py` and `global_agent/oki_tax.py`. The calculation produces daily values, statutory averages and 2027 tax from complete account snapshots, with calendar, FX, flow, fund and transfer checks. Populate evidence and reconciled valuations for any paper universe before using it.

mBank commit `d3625a4f4348389406d3c68186d08ad9d1cb5be7` adds `global_agent/ike_emakler.py` and the optional paper scenario in `global_agent/ike_cost_study.py`. The baseline tariff is effective 2026-03-20. The published offer was verified on 2026-12-16 for the four existing EUR Xetra ETFs. The profile uses equal starting cash across cost scenarios and tracks IKE contribution room separately. It applies the dated broker assumptions to historical series as a research scenario. Sources and input details are in `ops/INVESTMENT_TAX.md`.

Focused local validation passed 20/20 OKI tests and 19/19 IKE tests. The full local `python -W error::SyntaxWarning -m unittest discover -s tests -v` passed 421/421 tests on Python 3.12. The work uses synthetic fixtures and keeps all portfolios virtual. Integration of an actual mBank account and import of real deposits or trades were deferred by the owner.

## PR #5 follow-up, batches 3–4 paper foundation

Base `f4071946556185a40d8c988cb43680d49c64a47a` from PR #5. Implementation `52fc7190683db6458a580f2cd1e6ba6ca651f9f6` adds `global_agent/paper_catalog.py`, `global_agent/account_comparison.py` and `global_agent/account_paper.py`. The 2026-12-16 eMakler snapshot adds EUNK and VUSA to the four EUR Xetra ETFs. The OKI records cover PKO BP in the investment exemption group and SAP outside the exemption. Official listing, custody, issuer and tariff sources and the JSON input contract are in `ops/PAPER_ACCOUNT_COMPARISON.md`.

The isolated SQLite journal replays a shared daily tape across the 20 reference A–E portfolios for IKE, OKI Poland, OKI Global and an ordinary account. It tracks cost, FX, dividends, net returns, reserves, benchmark, risk and turnover. A pooled OKI scenario splits one synthetic contribution budget and applies one taxpayer exemption. Admission, prices, NBP fixes and corporate-action coverage fail closed. Reruns, rollback and restart were tested against synthetic observations, including an eight-week tape.

Local validation passed 13/13 focused comparison and journal tests, 19/19 focused IKE tests, and 434/434 full regression tests on Python 3.12. The documented CLI example reproduced exactly after restart. The 2027 market tape with independently verified historical prices, FX, corporate actions and total-return benchmarks is outstanding. The synthetic replay tests determinism and isolation, not investment returns. Work remains local paper research, with existing Global and Crypto ledgers preserved.

## Incremental backlog

3. Qualify a shared input tape for the reference portfolios. Collect dated prices and actual session/holiday coverage for the configured listings, preceding-day NBP FX, a sourced PLN total-return benchmark, and corporate action and withholding scenarios. Convert these to `MarketDay` JSON, check missing data and execute an offline replay via `global_agent.account_paper` before multiweek observation of the paper portfolios. Extend instrument evidence only when the listing and account facts are verified.
4. Add the read-only paper comparison panel and sanitized diagnostics after the input tape is qualified. Preserve the existing ledger schema unless a separate migration is qualified.
5. Profile CPU, RAM and API use, remove duplicated fetches, test outages and run regression. Prepare a pinned release, backup and rollback for approval.

## PR #6, batches 5–7 partial checkpoint — 2026-12-19

Base `d74c955376c845721b781a3b16d29b951ed35db9`. Changes include `6a58830` (global_agent/paper_nbp.py), `e7883b7` (account_paper.py, paper_cycle.py, paper_panel.py and __main__.py), `712e9024b18f988a7b301361cc73cdbc08d54061` (paper_walk.py), tests/test_paper_cycle.py and `cfbcff1` (.github/workflows/tests.yml). See ops/PAPER_CYCLE.md for the private bundle, CLI and proposed integration/rollback. PR #4 → #5 → #6 ancestry verified. No merge or deployment.

Local Python 3.12 focused tests passed 4/4 and full regression passed 438/438 in 11.245 s. NBP table A returned 22 EUR fixes in January 2024. The repeated identical window was served from disk (1 request then 0). Synthetic microbenchmark, ten warm repeats of advance with 56 identical daily input frames per replay, 20 accounts, one initial PLN 3000 deposit, no network. Full report versus cached compact panel path used 0.285 vs 0.027 CPU seconds, 0.285 vs 0.027 wall seconds, process peak RSS 21416 vs 20896 KiB and 0 vs 0 API calls. Different outputs, no claim of faster new-day replay or lower VM memory use.

No investment results. Next obtain permitted, point-in-time XWAR/XETR listing histories, calendar and raw bars for PKOBP, SAP, VWCE and EUNA, reconciled actions/withholding and independent PLN total-return levels. Verify source rights and timestamps before use. Current catalogue and OKI year prevent historical all-account replay. The offline ranking has synthetic coverage only. Longer windows, a separate historical counterfactual tax model, real walk-forward evaluation, strategy tuning and staging profiles remain open. No running scheduler, no production changes.

GitHub Actions run 50465650235 passed on cfbcff16d91e5273e42812882fb4516d105bdae5 before this documentation checkpoint.

## PR #8, historical replay checkpoint — 2026-12-19

PR #6 base `942588daa4f03d33d4a6c77adaf20ace3ee83188`. Implementation `173c8048b8d355ffc8afa4c10360ecea0d672811` adds optional fill tracing to global_agent/backtest.py, a private cached tape and aggregate reports under ops/historical_replay/, regressions in tests/test_historical_replay.py and CI for the stacked PR. PR #7 (`22b13fb`) remains the 2027 reference-account data audit. The isolated Crypto study uses the established risk model, prior NBP FX and complete UTC sessions. No tax treatment is applied.

Qualified Bitstamp BTC/EUR and ETH/EUR, 2,198 UTC sessions per instrument including 20 warmup sessions, through 2026-12-18. The first collection took 38 requests including seven NBP publication indexes. Reproduction used the private cache and zero requests. The two runs produced identical metrics. Starting capital PLN 20,000, no additional flows. A had the highest calibration Sharpe among A–D in 2021–2022. In untouched 2024–2025 net returns before tax were A +1.31%, B–D 0.00% with zero fills, and passive E +88.59%. A and E maximum drawdowns in that period were 5.43% and 32.08%. At double costs A returned −1.02%. These are conditional results for two available instruments, with unequal exposure and fixed rules.

Local Python 3.12 passed 2/2 focused tests and 440/440 full regression in 11.599 s. Actions run 50466973635 passed at the code checkpoint. Report, configuration, aggregate CSV and source manifest are committed under ops/historical_replay/. No provider payloads are committed.

GPW bulk archive supplied PKOBP/WIG OHLC for identical 1,495 sessions across the study years and partial 2026. Source links, counts and hashes are in the replay README. Next reconcile the independent exchange calendar and issuer actions for PKOBP and implement dividend-aware execution and valuation using the existing account model before a GPW replay. Xetra opens, actions, benchmark and historical eligibility remain unresolved. No server work or PR merges.

## PR #9 — strategy diagnostics and Warsaw replay, 2026-12-19

Base PR #8 `2313bd846ae7e44575194627c32ead1b1fa884c3`. Protocol `6ccdc53`, Crypto `a230a6e`, initial Warsaw `ba6f24c`, independent Crypto and forward CLI `0ab93a2`, Allegro `009daf904c2f000d0ed35934f6fa55c2264ee8df`. Code lives in global_agent/backtest.py, ops/strategy_research/, ops/gpw_replay/ and the replay input/metrics helpers. Existing benchmark outputs are frozen and the baseline Crypto returns, trade counts, costs and maximum drawdowns matched across all shared periods. The production ledger implementation was unchanged.

B–D stopped after reaching cash below 90% of the risk peak, on 2022-05-10, 2021-12-18 and 2022-05-13 respectively. They still produced 1,234 / 1,157 / 1,214 rejected opening signals from 2023 through 2026-12-18. In the 2021–2025 BTC/ETH replay, the lower-turnover B and D returned +8.33% and +6.07% net of costs, vs +2.22% and +0.17% for control. Isolated recovery worsened return and drawdown for B–D relative to staying in cash. With separate LTC/XRP observations, the lower-turnover B returned +14.84% and −0.20% at double costs. The 2024–2026 BTC/ETH comparisons are retrospective. The fixed 2027-Q1 runner requires complete closed data.

PKO BP and Allegro replayed 1,495 sessions each through 2026-12-18. ETFBW20TR replayed 1,350 sessions from 2021-08-02. PKO BP models five reconciled gross dividends with ex-date entitlements and payment-date cash. WIG and WIG20TR are the appropriate PLN total-return references. Passive E returned +233.48% on PKO BP, −63.00% on Allegro and +62.53% on the ETF within their 2021–2025 spans. The instruments are case studies rather than a reconstruction of past membership. Tests use synthetic inputs only to verify mechanics. Results use provider observations and remain before tax.

Focused regression 3/3. Python 3.12 full local regression 443/443 in 10.201 s. Reruns produced identical PKO BP and ETF CSV files. The dependent CI job passed at `0ab93a2` in Actions run 50473203072. Manifests, reports and aggregate CSV are in the research directories. Raw data stays in the ignored local cache.

Next qualify permitted Xetra and XNAS/XNYS raw open/close feeds and complete cash actions and benchmarks. Nasdaq terms restrict data capture and derived use. The official Xetra listing and prior audit have not established repeatable raw opens. The historic eMakler-admission, annual ordinary PIT cash-flow model and authorized 2027 OKI counterfactual still need evidence for tax-wrapper comparisons. See ops/gpw_replay/COVERAGE.md.
