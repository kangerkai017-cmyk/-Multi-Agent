# contract_risk_subgraph report

## Task
Dispatch to both subgraphs simultaneously:
- contract_risk_subgraph: Analyze breach of PPE compliance clauses, potential liability for non-compliance, payment/settlement implications
- safety_plan_subgraph: Assess immediate physical hazards from improper PPE at height, required controls and permits

## Conclusion
- Summary: Improper PPE usage during high-altitude work breaches subcontractor safety obligations but reveals responsibility mismatch with general contractor's control, creating shared liability risks and payment dispute potential.
- Position: Contractual responsibility mismatch exists; arbitration required to determine liability allocation and payment adjustments due to safety non-compliance.
- Risk/Status: critical
- Confidence: 0.95

## Evidence
- Subcontractor bears safety responsibility without matching control rights [contract_risk:31]
- General contractor retains schedule/site control creating responsibility mismatch [contract_risk:7]
- Compressed schedule without safety impact allocation indicates execution pressure [contract_risk:23]

## Sources
- `contract_risk:7` Contract Risk KB: 2. If the contract pushes all site safety duties to the subcontractor but the general contractor still controls schedule, site, and coordination, flag a responsibility mismatch.
- `contract_risk:31` Contract Risk KB: - "Subcontractor bears all safety responsibility" without matching control rights.
- `contract_risk:23` Contract Risk KB: 18. If the employer requires compressed schedule but the contract does not allocate acceleration cost or safety impact, flag execution pressure risk.