# Shared IKE and OKI market data for 2027

Review date 2026-12-17. **Qualification is blocked.** The 20 reference
portfolios require four listings. The published calendar covers the 2027
plan. The completed 2027 coverage is 0 of 365 days. The December 2026
source sample is outside the replay period.

| Input | Requirement | Evidence and remaining gap |
|---|---|---|
| Prices | 1,019 raw open/close bars in listing currency | VWCE `IE00BK5BQT80`, EUNA `IE00BDBRDM35` and SAP `DE0007164600` each require 256 XETR/EUR bars. PKOBP `PLPKO0000016` requires 251 XWAR/PLN bars. The GPW end-of-session export supplied the PKOBP open and close for 2026-12-16. The exchange listing pages supplied the previous session close for the three XETR listings. The Xetra history request returned an empty object, and the EODHD demo request returned HTTP 403. Repeatable raw Xetra opening-price coverage is unresolved. |
| Sessions | An open bar or explicit closure for each listing on 365 dates | The published plans differ on Jan 6, May 3, May 27, Nov 1 and Nov 11. No sessions are scheduled on Jan 1. Both markets first open on Jan 4. Xetra also schedules trading on May 6 and May 17. Reconcile actual sessions, any suspensions and the Xetra auction series before compiling the tape. Check the exchange's circular for the final 2027 trading day. |
| FX | One prior NBP Table A EUR fixing per calendar day, plus any dividend currency required by the tape | The NBP API returned six numbered EUR quotes for Dec 9–16. For example, the Dec 16 valuation uses the Dec 15 table `243/A/NBP/2026`. The quote published on Dec 16 is eligible starting Dec 17. Verify prior business days against the NBP archive, independently of GPW and Xetra. Archive the prior fixing even when it falls in 2026. |
| Corporate actions | Dated event or verified absence for every listing, plus tax scenario evidence | Issuer materials identify VWCE and EUNA as accumulating share classes. SAP lists May 5, 2027 for its AGM, May 6 for ex-dividend and May 11 for payment. Gross amount, final dates and modeled withholding still require evidence. PKO BP publishes dividend resolutions and payment history. No complete actions feed was established for the four listings. |
| Benchmark | One preceding close and 365 calendar-day WIG levels | GPW Benchmark identifies WIG as a total-return index and supplied three completed December session closes. Use the published PLN index level on GPW sessions and carry it across verified closures. For the Jan 1 start collect the 2026-12-30 close. WIG is a domestic equity reference common to all portfolios. It carries a different geographic and asset-class exposure from the global equity and bond holdings. |

[Deutsche Börse 2027 calendar](https://www.cashmarket.deutsche-boerse.com/resource/blob/5674438/db983db1c0f7a3819ff84f8460793062/data/deutsche-boerse-trading-calendar-2027.pdf) ·
[GPW dates without sessions](https://www.gpw.pl/szczegoly-sesji/#bez-sesji) ·
[Xetra auctions](https://www.cashmarket.deutsche-boerse.com/cash-en/trading/Xetra/continuous-trading-with-auctions/auctionschedule) ·
[GPW end-of-session data](https://www.gpw.pl/dane-po-zakonczeniu-sesji) ·
[NBP API](https://api.nbp.pl/) ·
[WIG methodology summary](https://gpwbenchmark.pl/karta-indeksu?isin=PL9999999995)

For corporate actions, reconcile issuer notices with exchange records,
including splits, rights offerings and delistings. Record evidence of scope
and dates before setting `corporate_actions_complete`. For each distribution,
record the announced ex and payment dates, currency and gross amount.
Document the assumed withholding and treaty credit per account scenario.
The replay blocks unsupported actions. The existing catalog classifications
and tax model are documented in [the comparison guide](PAPER_ACCOUNT_COMPARISON.md)
and [the tax research notes](INVESTMENT_TAX.md).
[Vanguard VWCE](https://www.ie.vanguard/products/etf/equity/9679/ftse-all-world-ucits-etf-usd-accumulating) ·
[iShares EUNA](https://www.ishares.com/uk/individual/en/products/291770/ishares-core-global-aggregate-bond-ucits-etf) ·
[SAP investor calendar](https://www.sap.com/investors/en/financial-documents-and-events/events.html) ·
[PKO BP shares and dividends](https://www.pkobp.pl/relacje-inwestorskie/akcje-i-dywidendy/) ·
[IKE Act](https://eli.gov.pl/eli/DU/2026/91/ogl) ·
[2027 IKE limit notice](https://eli.gov.pl/eli/MP/2026/1081/ogl) ·
[OKI Act](https://eli.gov.pl/eli/DU/2026/1098/ogl) ·
[Poland–Germany tax treaty](https://eli.gov.pl/eli/DU/2005/90/ogl)

## Files and offline checks

- [2027 calendar plan](paper_market_data/2027-calendar.json) records the weekday closures. Weekends are derived from the date. December 30 is the last planned GPW session before Jan 1.
- [December source sample](paper_market_data/2026-12-source-sample.json) records source URLs, EUR fixings, WIG closes and listing prices as exact decimal strings. The WIG chart request uses the JSON array containing the documented `request` object as its `req` query parameter. The Xetra observations record timestamps from Dec 17 and the `closingPricePrevTradingDay` field. The three unknown openings are `null`.

Run the check from the repository root.

```sh
python -m ops.paper_market_data.check \
  --plan ops/paper_market_data/2027-calendar.json --as-of 2026-12-17
```

The reported status is `blocked` with exit code 1. The check counts missing
prices, session flags, FX, event assertions and benchmark levels. For
reviewed sources, supply the existing `--market-days` and
`--configuration` JSON files and use `--end YYYY-MM-DD` to check a prefix
starting Jan 1. The as-of date is the first unfinished civil date in Warsaw.
The benchmark fields `name`, `source` and `prior_session` must match the plan,
and `prior_close` must be a positive level. The check validates coverage and
consistency, including benchmark carry on GPW closures. Source verification
still requires the archive payloads, point-in-time listing and account
evidence, prior NBP publication dates and corporate-action records. Keep
these alongside the input data when reviewing a tape. After source review
and complete coverage, replay the configuration with `global_agent.account_paper`
in a dedicated state directory.

The offline smoke replay used 56 **synthetic test** days on the published
session plan, with invented prices, benchmark, FX and cash. It ran all 20
reference portfolios in five pooled OKI scenarios and recorded 555
simulated fills. Rebuilding the report in a new CLI process from the same
SQLite journal produced identical JSON. The regression suite also exercises
56 synthetic days in four journal batches, including restarts.
