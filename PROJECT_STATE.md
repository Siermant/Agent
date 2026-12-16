# Current checkpoint — 2026-12-16

Develop baseline `72a5c4aff340bbba8784156d9fbbec125b8eaf7e` passed 386/386 tests locally on Python 3.12. The previous checkpoint `f7b1cd8ac01e157056effe49f5a5c1547a041739` passed 386 tests in Actions run `48765430107` and included the dividend candidate queue. The last observed VM report (2026-12-11) recorded 10 dividend entitlements, USD 23.44 gross and 16/16 systemd jobs healthy. Current VM and deployment status are unverified.

## Issue #3, batch 1

Implementation commit `4fcf0fc008cc01d8074e5b462c741d04d62dd6d7` on `codex/ike-oki-tax-foundation`. `global_agent/tax_rules.py` adds annual IKE limits, brokerage and holder-withdrawal qualifications, full-return and ordinary investment PIT estimates, and NBP FX conversion. `global_agent/oki_tax.py` adds evidence-based exemption classification and 2027 asset tax using per-account statutory annual averages. `global_agent/dividend_tax.py` shares the 19% rate with the new rules. `ops/INVESTMENT_TAX.md` records official publications and the input contracts. The 2027 IKE limit is PLN 30,099 and the 2027 OKI asset tax rate is 0.85%.

Focused local validation passed 25/25 tests across `test_tax_rules.py`, `test_oki_tax.py` and `test_dividend_tax.py`. The full local `python -m unittest discover -s tests -v` passed 403/403 tests on Python 3.12. Batch 1 runs offline for research and preserves the Global A–E and Crypto implementations, the existing ledgers and IKE research. IKZE stays outside scope.

## PR #4 follow-up, batch 2

Base `5120a11f116f16469010bb8af257df3aa02b5c7b` from PR #4. OKI commit `033e1f50504dbb102866ef12f31b7ff72b483bc9` adds dated instrument evidence and closing valuation to `global_agent/oki_eligibility.py`, `global_agent/oki_valuation.py` and `global_agent/oki_tax.py`. The calculation produces daily values, statutory averages and 2027 tax from complete account snapshots, with calendar, FX, flow, fund and transfer checks. Populate evidence and reconciled valuations for any paper universe before using it.

mBank commit `d3625a4f4348389406d3c68186d08ad9d1cb5be7` adds `global_agent/ike_emakler.py` and the optional paper scenario in `global_agent/ike_cost_study.py`. The baseline tariff is effective 2026-03-20. The published offer was verified on 2026-12-16 for the four existing EUR Xetra ETFs. The profile uses equal starting cash across cost scenarios and tracks IKE contribution room separately. It applies the dated broker assumptions to historical series as a research scenario. Sources and input details are in `ops/INVESTMENT_TAX.md`.

Focused local validation passed 20/20 OKI tests and 19/19 IKE tests. The full local `python -W error::SyntaxWarning -m unittest discover -s tests -v` passed 421/421 tests on Python 3.12. The work uses synthetic fixtures and keeps all portfolios virtual. Integration of an actual mBank account and import of real deposits or trades were deferred by the owner.

## Incremental backlog

3. Qualify evidence for the selected paper instrument universe. Connect OKI valuations and broker costs to comparable IKE, OKI and ordinary-account strategies using the same cash flows and market inputs. Compare net outcomes, fees, withholding, benchmarks, risk and liquidity. Run historical tests and observe the paper portfolios over multiple weeks before adding capital allocation.
4. Add isolated paper portfolios, the read-only panel and sanitized diagnostics. Preserve the existing ledger schema unless a separate migration is qualified.
5. Profile CPU, RAM and API use, remove duplicated fetches, test outages and run regression. Prepare a pinned release, backup and rollback for approval.
