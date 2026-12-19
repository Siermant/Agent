# Current checkpoint — 2026-12-17

## PR #6 follow-up, shared 2027 market data

Issue #3 is open. Remote develop is `72a5c4aff340bbba8784156d9fbbec125b8eaf7e`.
The open stack is PR #4 `5120a11f116f16469010bb8af257df3aa02b5c7b`,
PR #5 `f4071946556185a40d8c988cb43680d49c64a47a`, and PR #6
`d74c955376c845721b781a3b16d29b951ed35db9`. GitHub reported a passing
unittest check for PR #4 (run `49778595191`) and no checks for PR #5 or #6.
The current branch
`codex/paper-market-data-qualification` is based on PR #6. Implementation
`9c5a580b9fdd09e23278a2a4c69b6a413d25e4b9` adds the coverage check
and reviewed JSON evidence in `ops/paper_market_data/`, the source and gaps
report `ops/PAPER_MARKET_DATA.md`, the comparison guide link and
`tests/test_paper_market_data.py`.

The published calendars plan 256 Xetra and 251 GPW sessions for the four
reference listings, requiring 1,019 raw open/close bars. As of the review,
2027 coverage is 0 of 365 days. The calendar plan and December 2026 source
sample contain verified observations from Deutsche Börse, GPW, NBP and GPW
Benchmark. Qualification remains blocked on the completed dates, repeatable
raw Xetra opening prices, reconciled actual sessions, prior NBP fixings,
corporate actions and withholding, and WIG PLN total-return levels including
the preceding close. The coverage check returned `blocked` with exit 1.
The source report records the empty Xetra history result and EODHD demo HTTP 403.

On Python 3.12.14, `python -W error::SyntaxWarning -m unittest discover -s tests -p test_paper_market_data.py -v`
passed 6 tests, and the same command with `test_account_comparison.py` passed
13. The full `python -W error::SyntaxWarning -m unittest discover -s tests -v`
passed 440 tests in 11.072 s. An isolated `python -m global_agent.account_paper`
CLI replay of 56 synthetic test days produced 20 portfolio histories and five
OKI pools with 555 simulated fills. Restarting with an empty batch returned
byte-identical JSON. This checkpoint introduces no live trading or deployment.

Next action after the first January sessions close: qualify an observed
Jan 1–4 prefix against the published plan, including the 2026-12-30 WIG
close, prior NBP EUR fixings, raw bars and corporate-action evidence.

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

3. Qualify the 2027 input tape incrementally, starting with the Jan 1–4 prefix in the current checkpoint. Convert the reviewed observations to `MarketDay` JSON, check missing data and execute an offline replay via `global_agent.account_paper` before multiweek observation. Extend instrument evidence when verified listing and account facts are available.
4. Add the read-only paper comparison panel and sanitized diagnostics after the input tape is qualified. Preserve the existing ledger schema unless a separate migration is qualified.
5. Profile CPU, RAM and API use, remove duplicated fetches, test outages and run regression. Prepare a pinned release, backup and rollback for approval.

## PR #6, batches 5–7 partial checkpoint — 2026-12-19

Base `d74c955376c845721b781a3b16d29b951ed35db9`. Changes include `6a58830` (global_agent/paper_nbp.py), `e7883b7` (account_paper.py, paper_cycle.py, paper_panel.py and __main__.py), `712e9024b18f988a7b301361cc73cdbc08d54061` (paper_walk.py), tests/test_paper_cycle.py and `cfbcff1` (.github/workflows/tests.yml). See ops/PAPER_CYCLE.md for the private bundle, CLI and proposed integration/rollback. PR #4 → #5 → #6 ancestry verified. No merge or deployment.

Local Python 3.12 focused tests passed 4/4 and full regression passed 438/438 in 11.245 s. NBP table A returned 22 EUR fixes in January 2024. The repeated identical window was served from disk (1 request then 0). Synthetic microbenchmark, ten warm repeats of advance with 56 identical daily input frames per replay, 20 accounts, one initial PLN 3000 deposit, no network. Full report versus cached compact panel path used 0.285 vs 0.027 CPU seconds, 0.285 vs 0.027 wall seconds, process peak RSS 21416 vs 20896 KiB and 0 vs 0 API calls. Different outputs, no claim of faster new-day replay or lower VM memory use.

No investment results. Next obtain permitted, point-in-time XWAR/XETR listing histories, calendar and raw bars for PKOBP, SAP, VWCE and EUNA, reconciled actions/withholding and independent PLN total-return levels. Verify source rights and timestamps before use. Current catalogue and OKI year prevent historical all-account replay. The offline ranking has synthetic coverage only. Longer windows, a separate historical counterfactual tax model, real walk-forward evaluation, strategy tuning and staging profiles remain open. No running scheduler, no production changes.

GitHub Actions run 50465650235 passed on cfbcff16d91e5273e42812882fb4516d105bdae5 before this documentation checkpoint.
