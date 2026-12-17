# Offline paper account comparison

`global_agent.account_comparison.compare_accounts` replays one tax year for
synthetic portfolios. `global_agent.account_paper` journals the shared tape
in a private SQLite file and produces the same report after a restart. It
has no broker access or production ledger dependency. All portfolios use
the same market inputs in one process.

## Instrument evidence

The 2026-12-16 eMakler snapshot contains six verified EUR Xetra listings.
EUNK (`IE00B4K48X80`) and VUSA (`IE00B3XXRP09`) extend the existing four.
The records use exact ISIN, market and currency, the broker's ETF exclusions
and the tariff effective 2026-03-20. The published online commission for
these listings is zero. The research estimate still applies the FX margin
and configured market impact. Sources [eMakler offer](https://www.mbank.pl/indywidualny/inwestycje-i-oszczednosci/emerytura/ike-emakler/),
[official listing snapshot](https://www.mdm.pl/bm/g/uOdhuGhZhU6oJPIdXBx5rA),
[ETF exclusions](https://pdf.mbank.pl/mbankpl/of/gielda/rachunek_mbm/lista_instrumentow_etf.pdf),
[EUNK issuer](https://www.ishares.com/uk/individual/en/products/251861/ishares-msci-europe-ucits-etf-acc-fund),
[VUSA issuer KID](https://fund-docs.vanguard.com/ie00b3xxrp09-en.pdf).

For the IKE paper gate, the catalog treats the electronic interests recorded
by eMakler as the holdings. The two fund prospectuses describe global share
certificates held by the central depositary and electronic settlement of
investor interests, distinct from issuing uncertificated shares under Irish
law. Sources [eMakler rules, sections XII and XIII](https://pdf.mbank.pl/mbankpl/of/gielda/emakler/regulamin_swiadczenia_uslug_maklerskich_w_ramach_uslugi_emakler.pdf),
[iShares III prospectus](https://www.ishares.com/gls-download/literature/prospectus/ishares-iii-plc-prospectus-en.pdf),
[Vanguard ETF prospectus](https://fund-docs.vanguard.com/etf-prospectus-en.pdf).

The 2027 OKI securities evidence covers PKO BP (`PLPKO0000016`, XWAR, PLN)
and SAP (`DE0007164600`, XETR, EUR). PKO BP is listed on the GPW main market
and its statutory share capital is denominated in PLN, so its shares enter
the investment exemption group. SAP is listed on a regulated Xetra market
and its articles specify share capital in EUR, so it enters the group without
an exemption. These are legal classifications for a simulated OKI securities
account. The catalog requires distinct proof of IKE availability and the OKI
classification for each listing. The built-in OKI scenarios do not admit the
ETF rows while their OKI exemption evidence is incomplete. Sources
[OKI Act, art. 2, 12, 14 and 26](https://eli.gov.pl/eli/DU/2026/1098/ogl),
[GPW PKO BP listing](https://www.gpw.pl/spolka?isin=PLPKO0000016),
[PKO BP statute](https://www.pkobp.pl/relacje-inwestorskie/lad-korporacyjny/statut/),
[Deutsche Börse SAP listing](https://live.deutsche-boerse.com/equity/sap-se),
[SAP articles, section 4](https://www.sap.com/docs/download/investors/2026/sap-2026-governance-articles-of-incorporation.pdf).

## Chronology and accounting

- Select the universe once using evidence available on `selected_on`.
  The engine checks validity throughout the run. Provide point-in-time
  listings and complete historical coverage from the source for any
  backtest. The current offer snapshot is not a reconstruction of past
  membership. A missing bar, FX rate, corporate-action coverage flag or
  eligibility decision aborts the common batch. An explicitly closed
  instrument carries its last closing price without executing trades.
- Strategies A–D reuse the existing 20-session rules and take signals from
  previous closes before filling at the next available opening price.
  Strategy E buys and holds a configurable weighted basket. The reference
  configuration creates each strategy in IKE, OKI Poland, OKI Global and an
  ordinary account. Weights, fee assumptions and portfolio names can be
  overridden. Fill quantities are whole units.
- Each alternative receives the same PLN contributions. A named OKI pool
  splits each contribution across its accounts and aggregates their statutory
  average values under one taxpayer exemption. The report attributes the
  pooled tax across accounts by their taxable portions. In independent
  scenarios each OKI branch is an alternative investor budget.
- Dividends use the units held before the ex-date opening and settle on the
  supplied payment date. Supply verified or synthetic withholding and treaty
  credit amounts separately. Payment yields cash only after that day's trade
  phase. A foreign currency cash dividend uses the scenario's FX margin on
  the amount remaining after withholding. Unpaid dividends are economic receivables in portfolio equity but
  stay outside the statutory OKI valuation in this simplified broker model
  until credited. Unsupported splits and other corporate actions stop replay.
- Ordinary accounts reserve Polish PIT on realized gains and dividends.
  The all-unit sale policy uses the accumulated acquisition cost of the entire
  position. The cash simulation separately tracks spread, slippage, commissions
  and FX margin. IKE reports the value inside the account, with foreign
  withholding and without modeling a withdrawal. OKI reserves asset tax from
  year-to-date calendar-day averages using the existing OKI rules. These tax
  estimates reduce reported net equity and do not fund or block trades.
  This comparison covers one tax year, synthetic contributions and paper
  activity. Transfers, withdrawals and prior-year losses are outside the replay.
- Supply an independent total-return benchmark, normalized to PLN, including
  the preceding close and one close per calendar day. Benchmark contributions
  are applied before each close-to-close return. The report includes net and
  benchmark equity, time-weighted returns after contributions, drawdown,
  annualized volatility on calendar-day returns and gross turnover divided by
  mean equity. Returns, drawdown, volatility and turnover are decimal ratios.

## Local use

`--state-dir` points to a dedicated local directory. Each call accepts a
complete new batch or an exact replay of prior dates. A changed prior date,
gap or incomplete batch rolls back atomically. An empty array rebuilds the
report from the journal. The configuration, catalog, benchmark and tariff
are sealed when the journal starts. A changed experiment uses another state
directory. Existing Global and Crypto ledgers are outside this journal.

```sh
python -m global_agent.account_paper \
  --state-dir ./research/paper-2027 \
  --configuration ./research/config.json \
  --market-days ./research/days.json
```

`config.json` example with synthetic amounts and a synthetic benchmark. Omit
`portfolios` for all 20 reference portfolios. For other account types supply
`costs` in order as `[commission_rate, minimum_pln, fx_margin, full_spread,
slippage_per_side]`. An `oki_pool` value shared across distinct OKIs pools them.

```json
{
  "selected_on": "2026-12-16",
  "benchmark": {
    "name": "Synthetic PLN total return",
    "source": "https://example.test/synthetic-TR",
    "prior_close": "100"
  },
  "portfolios": [
    {"name": "ike:E", "account": "ike", "strategy": "E", "weights": {"VWCE": "1"}}
  ]
}
```

`days.json` example. The synthetic close values are not market observations.
`prior_nbp_day` is the independently verified preceding business day for the
provided daily NBP mean quote. `closed` and `bars` together cover every listing
used by the selected strategies, including days with no sessions. An empty
`dividends` array asserts that the covered calendar day has no ex-dividends.

```json
[
  {
    "day": "2027-01-04",
    "bars": {"VWCE": {"opening": "100", "closing": "101"}},
    "closed": [],
    "prior_nbp_day": "2026-12-31",
    "fx": {"EUR": {"published_on": "2026-12-31", "pln_per_unit": "4.20"}},
    "benchmark_close": "100.50",
    "contribution_pln": "1000",
    "dividends": [],
    "corporate_actions_complete": true
  }
]
```

The full historical comparison needs a separately qualified tape with dated
prices, FX, corporate actions and an independent total-return benchmark. The
multiweek automated check replays synthetic observations to establish
determinism and isolation. It says nothing about investment performance.

The [2027 market data review](PAPER_MARKET_DATA.md) records the published
session plan, completed source checks and remaining qualification gaps.
