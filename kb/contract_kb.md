# Contract Risk KB

Use:
- This file is the local knowledge context for `contract_risk_subgraph`.
- It is a compact rule base for demo use, not a full legal text archive.
- When facts are missing, prefer `medium` confidence and recommend follow-up review.

Core review rules:
1. If one party is required to bear all safety accident liability regardless of actual control, flag `liability_allocation_risk` as `high`.
2. If the contract pushes all site safety duties to the subcontractor but the general contractor still controls schedule, site, and coordination, flag a responsibility mismatch.
3. If payment milestones are vague or depend on subjective acceptance, flag `payment_terms_risk`.
4. If advance payment, progress payment, retention, and final settlement are not clearly separated, flag settlement ambiguity.
5. If there is no clear payment time limit after invoice or settlement confirmation, flag collection risk.
6. If the contract allows unilateral deduction without a defined basis, flag unfair setoff risk.
7. If insurance obligations are missing or only described in general terms, flag `insurance_gap_risk`.
8. If work injury, third-party injury, or property loss allocation is not described, flag claims-handling risk.
9. If the contract lacks a clear dispute-resolution path, flag `dispute_resolution_gap`.
10. If quality standards, acceptance criteria, or acceptance documents are not specified, flag evidence risk for later disputes.
11. If project scope is broad but change-order rules are missing, flag variation and price-adjustment risk.
12. If schedule obligations are strict but extension-of-time conditions are absent, flag delay-claim risk.
13. If force majeure exists only as a label but notification, mitigation, and loss-sharing rules are absent, flag clause incompleteness.
14. If termination rights are one-sided and cure periods are not defined, flag enforcement imbalance.
15. If the contract involves subcontracting but qualification requirements are unclear, flag qualification and invalidity risk.
16. If illegal subcontracting, layered subcontracting, or affiliation risk appears in facts, raise `illegal_subcontracting_risk` to at least `high`.
17. If the contract text conflicts with mandatory safety obligations, do not treat private agreement as sufficient to avoid public-law responsibility.
18. If the employer requires compressed schedule but the contract does not allocate acceleration cost or safety impact, flag execution pressure risk.
19. If the subcontract price is unusually low and no safety-cost arrangement is visible, flag underpricing and safety-input risk.
20. If the contract does not identify who provides temporary power, equipment, or protective facilities, flag interface-responsibility risk.
21. If seal, signature, appendix list, or effective-date language is inconsistent, flag document-validity risk.
22. If hidden side agreements or off-contract payment arrangements are suggested, flag enforceability risk.
23. If completion settlement depends on a chain of approvals without fallback timing, flag cash-flow delay risk.
24. If clauses are missing but the facts already imply a likely dispute over payment, safety duty, or qualification, set `needs_arbitration=true`.

Common red flags:
- "Subcontractor bears all safety responsibility" without matching control rights.
- "Payment after final audit" with no long-stop date.
- Missing insurance, accident reporting, or emergency coordination clauses.
- No change-order pricing rule.
- No dispute forum or governing law language.

Suggested labels:
- payment_terms_risk
- liability_allocation_risk
- illegal_subcontracting_risk
- qualification_risk
- insurance_gap_risk
- dispute_resolution_gap
- scope_change_risk
- schedule_claim_risk

Suggested output patterns:
- `high`: clause likely creates serious liability, payment, or enforceability exposure.
- `critical`: clause may conflict with mandatory obligations or indicate illegal contracting structure.
- `needs_arbitration=true`: use when contract risk and site-safety feasibility point in different directions.

Source notes:
- Based on the 2017 construction contract model-text ecosystem announced by Chinese authorities.
- Informed by the Supreme People's Court interpretation on construction contract disputes (effective 2021-01-01).
- Intended for demo review of construction contracts, subcontracts, and related commercial terms.
