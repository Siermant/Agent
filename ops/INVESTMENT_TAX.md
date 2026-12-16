# Polish investment tax research rules

Sources verified on 2026-12-16. Select the rules by tax year with
`global_agent.tax_rules.rules_for(year)`. The model covers IKE and the listed
ordinary-account calculations for 2026–2027 and OKI for 2027. Unsupported years
raise an error. All monetary inputs are `Decimal`. The modules run offline and
are intended for research and simulations.

## IKE

- The annual direct contribution limit is PLN 28,260 in 2026 and PLN 30,099 in
  2027. Qualifying incoming transfers are outside the cap. A minor who is at
  least 16 can contribute up to their annual employment-contract income within
  the published cap. `ike_contribution_room` takes direct deposits and, for a
  minor, their verified eligible income. Sources [IKE Act, art. 3 and 13,
  consolidated text of 2026-01-21](https://eli.gov.pl/eli/DU/2026/91/ogl),
  [2026 notice published on 2025-11-24](https://eli.gov.pl/eli/MP/2025/1202/ogl),
  [2027 notice published on 2026-11-03](https://eli.gov.pl/eli/MP/2026/1081/ogl).
- A holder's qualifying payout requires age 60, or age 55 with pension rights,
  and deposits in five distinct calendar years or strictly over half of total
  contributions at least five years before the request. The history test is
  three years for births through 1945 and four years for births in 1946–1948
  under art. 46. The contribution test is waived for funds transferred from a
  PPE. A beneficiary's request after the holder's death is a separate legal
  route. The model tests the holder's request, using the underlying contribution
  history and the PPE exception for the relevant funds. Apply the Polish PIT
  exemption only to verified IKE arrangements satisfying the single-account
  rule and its legal exceptions. A first payout also limits future deposits or
  opening another IKE. Sources [IKE Act, art. 4, 34 and 46](https://eli.gov.pl/eli/DU/2026/91/ogl),
  [PIT Act, art. 21(1)(58a)](https://eli.gov.pl/eli/DU/2026/592/ogl),
  [Civil Code, art. 112](https://eli.gov.pl/eli/DU/2026/795/ogl).
- The full early return estimate uses 19% on positive income over the remaining
  contribution basis. For a full return after partial returns, supply the basis
  adjusted for those returns. Model partial returns and any 30% PPE basic
  contribution transfer to ZUS separately. For brokerage eligibility, verify
  that the security is legally dematerialized or that all art. 27(2) hedge
  criteria apply, and check the actual IKE agreement and broker offer. Sources
  [PIT Act, art. 30a(1)(10), (8)–(8d)](https://eli.gov.pl/eli/DU/2026/592/ogl),
  [IKE Act, art. 27 and 37](https://eli.gov.pl/eli/DU/2026/91/ogl).

## OKI

- The act was published on 2026-08-18 and takes effect on 2027-01-01. It excludes
  income from OKI assets from Polish PIT and charges an annual tax on the value
  of assets, including in loss-making years. The 2027 rate is 0.85%. From 2028
  art. 25 uses 19% of the prior 31 October NBP reference rate with a 0.10% floor,
  rounded down to two decimal places in percentage units. Add future rates to
  the model from the applicable official notices. Exemption indexation starts
  in 2030 under art. 44. Source [OKI Act, art. 21–26, 32, 43–44 and 46](https://eli.gov.pl/eli/DU/2026/1098/ogl).
- Asset admission and exemption classification require distinct evidence.
  Confirm legal type, eligible market or offer where applicable, account form
  and eligible currency under art. 2, 10, 12 and 14. For shares, check the
  denomination of the issuer's share capital. For bonds and covered bonds,
  check the nominal denomination in the offering documents and, for bonds,
  verify structured status. For a fund, verify its statutory type, the PRIIPs
  indicator where relevant, and the required minimum of 70% qualifying assets
  in the documented investment policy. Use art. 26(4) to verify the qualifying
  assets. An ETF's exchange, trading currency or marketing description cannot
  establish the exemption. Missing evidence yields `requires_verification`.
  Use `AssetKind.OTHER` for a verified admitted asset outside the listed classes.
  Source [OKI Act, art. 2, 10, 12, 14 and 26](https://eli.gov.pl/eli/DU/2026/1098/ogl).
- `oki_asset_tax` takes all of one investor's statutory per-account annual PLN
  averages for the three groups in art. 23(3). It applies a shared PLN 100,000
  exemption across all their OKIs, first using up to PLN 25,000 for the savings
  group. Unclassified assets require review before building these inputs. The
  taxable value and resulting tax use whole-PLN rounding under art. 63 § 1.
  Sources [OKI Act, art. 23, 25 and 26](https://eli.gov.pl/eli/DU/2026/1098/ogl),
  [Ordynacja podatkowa, art. 63](https://eli.gov.pl/eli/DU/2026/622/ogl),
  [OKI-ZR, effective 2027-01-01](https://eli.gov.pl/eli/DU/2026/1578/ogl).

For the next batch, derive those statutory averages from complete end-of-day
PLN values, including non-trading days, and divide by calendar days of account
ownership in the tax year. The adjusted contribution component in art. 23(2)
and (4) retains up to the amount of withdrawals on the same day. In a mixed
account, allocate that component in proportion to each group's total daily
valuations under art. 26(3). Implement the art. 23(5) fund exception and the
asset-specific valuation, carry-forward, unsettled sale and transfer rules of
art. 24 before producing averages from price series. Validate against the three
groups in the OKI-IN institution report. Sources [OKI Act, art. 23, 24 and 26](https://eli.gov.pl/eli/DU/2026/1098/ogl),
[OKI-IN, effective 2027-01-01](https://eli.gov.pl/eli/DU/2026/1569/ogl).

## Ordinary accounts, foreign tax and currency conversion

- `ordinary_disposal_pit` estimates 19% PIT on positive realized annual Art.
  30b(1) income from verified proceeds and deductible costs, before prior-year
  loss deductions and applicable foreign tax credits. Include fees only when
  they qualify as deductible expenses. Keep other broker commissions and FX
  costs in the economic model. Apply any separate provisions, including the
  solidarity levy, outside this calculation. Sources [PIT Act, art. 22, 23 and
  30b](https://eli.gov.pl/eli/DU/2026/592/ogl),
  [2027 amendment, including art. 30h](https://eli.gov.pl/eli/DU/2026/1585/ogl).
- `ordinary_foreign_dividend` takes verified foreign tax paid and a separate
  verified creditable amount for a Polish resident. It caps the credit at
  Polish tax on the gross dividend, using research precision before filing
  rounding. Establish any treaty restriction separately for the investor and
  income type. Source-country withholding on IKE or OKI remains an economic
  cost unless relief or recovery is confirmed. Sources [PIT Act, art. 30a(1)(4)
  and (9)](https://eli.gov.pl/eli/DU/2026/592/ogl), [Poland–US treaty, art. 11
  and 20](https://eli.gov.pl/eli/DU/1976/178/ogl).
- Use `nbp_to_pln` with official mean rates for the specific currency and the
  verified business day immediately preceding the event. Convert proceeds,
  costs, foreign tax paid, OKI valuations and OKI contributions on their
  respective statutory dates. Keep execution FX and any spread as separate
  economic inputs. Sources [PIT Act, art. 11a](https://eli.gov.pl/eli/DU/2026/592/ogl),
  [OKI Act, art. 24(6)](https://eli.gov.pl/eli/DU/2026/1098/ogl), [NBP API](https://api.nbp.pl/).
