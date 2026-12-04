import unittest
from global_agent.dividend_tax import estimate, from_simulated_credit

PROFILE=dict(account_type="global_ordinary_pl_resident_us",
             treaty_eligible=True,same_day_withholding=True)

class DividendTaxTests(unittest.TestCase):
    def test_treaty_model(self):
        r=estimate("2.65","0.40","4",**PROFILE)
        self.assertEqual(r["gross_pln"],"10.60")
        self.assertEqual(r["modeled_foreign_withholding_pln"],"1.60")
        self.assertEqual(r["modeled_cash_after_foreign_withholding_pln"],"9.00")
        self.assertEqual(r["modeled_polish_tax_pln"],"2.01")
        self.assertEqual(r["modeled_polish_tax_reserve_pln"],"0.41")
        self.assertEqual(r["modeled_cash_after_reserve_pln"],"8.59")
        self.assertFalse(r["cash_posting_allowed"])
        self.assertFalse(r["foreign_tax_paid_confirmed"])
        self.assertFalse(r["tax_return_ready"])

    def test_zero_withholding(self):
        r=estimate("100","0","4",**PROFILE)
        self.assertEqual(r["modeled_polish_tax_reserve_pln"],"76.00")
        self.assertEqual(r["modeled_cash_after_reserve_pln"],"324.00")

    def test_ike_and_unknown_residency_rejected(self):
        for kind in ("ike","unknown"):
            with self.assertRaises(ValueError):
                estimate("2.65","0.40","4",**dict(PROFILE,account_type=kind))

    def test_excess_withholding_requires_review(self):
        with self.assertRaises(ValueError):
            estimate("100","30","4",**PROFILE)

    def test_different_tax_date_requires_review(self):
        with self.assertRaises(ValueError):
            estimate("2.65","0.40","4",**dict(PROFILE,same_day_withholding=False))

    def test_no_assumed_treaty_eligibility(self):
        with self.assertRaises(ValueError):
            estimate("2.65","0.40","4",**dict(PROFILE,treaty_eligible=False))

    def test_invalid_inputs(self):
        for gross,tax,fx in (("0","0","4"),("2.65","-1","4"),("2.65","0.4","0"),
                             ("NaN","0","4"),("2.655","0","4")):
            with self.assertRaises((ValueError,ArithmeticError)):
                estimate(gross,tax,fx,**PROFILE)

    def test_bridge_validates_simulated_credit(self):
        row={"simulation_only":True,"payment_confirmed":False,"account":"A:global",
             "settlement_id":"fixture","gross_usd":"2.65","modeled_withholding_usd":"0.40",
             "reference_pln_per_usd":"4","net_usd":"2.25","modeled_net_pln":"9.00"}
        r=from_simulated_credit(row,**PROFILE)
        self.assertEqual(r["modeled_cash_after_reserve_pln"],"8.59")
        for changed in (dict(row,modeled_net_pln="10"),dict(row,payment_confirmed=True)):
            with self.assertRaises(ValueError):
                from_simulated_credit(changed,**PROFILE)
