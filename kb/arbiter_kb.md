# Arbiter KB

Use:
- This file is the local knowledge context for `arbiter_subgraph`.
- It is a compact decision-policy library for conflict handling.
- The arbiter compares opinions; it should not invent new facts.

Core arbitration rules:
1. If domain opinions are directionally aligned, prefer `RESOLVED`.
2. If one opinion recommends immediate execution and another recommends stopping or escalation, mark `conflict_detected=true`.
3. If the disagreement concerns human-safety exposure, prefer the more conservative option unless evidence strongly supports the less restrictive path.
4. If the disagreement concerns contractual responsibility and that responsibility affects who actually controls the work, do not ignore the contract issue.
5. If both sides use vague evidence, prefer `UNRESOLVED` over forced certainty.
6. If risk level differs by two levels or more, mark `risk_level_mismatch`.
7. If recommended responsible party differs across opinions, mark `responsibility_mismatch`.
8. If one opinion depends on assumptions not yet verified on site, discount its confidence.
9. If one opinion relies on mandatory-sounding safety obligations and the other relies only on convenience or schedule pressure, favor safety control.
10. If one opinion identifies a likely invalid or unfair contract structure and the other says work is technically feasible, prefer escalation rather than silent override.
11. If both opinions are plausible but evidence is incomplete, output `UNRESOLVED` and request missing facts.
12. If the case is high-risk and confidence remains below a comfortable threshold, output `ESCALATE_TO_HUMAN`.
13. If the conflict is only wording and not substance, collapse to `RESOLVED`.
14. If two opinions analyze different scopes, restate the scope split in the rationale instead of treating it as a direct contradiction.
15. If a domain subgraph already set `requires_human_review=true`, preserve that signal unless strong contrary evidence exists.
16. If a private contract clause attempts to waive or erase core safety obligations, do not treat that clause as decisive.
17. If the operational plan can become safe only after additional controls, the arbiter may resolve to "do not proceed until controls are completed."
18. If neither opinion addresses key facts such as permit status, special-plan status, or control ownership, mark `missing_information`.
19. If the conflict comes from timeline pressure versus procedure completion, prefer procedural completion.
20. If the consequences of a wrong automated decision are severe, favor escalation.
21. If there is enough evidence to support a conservative action but not enough to support approval, choose the conservative action.
22. If the contract side is low confidence and the safety side is high confidence on immediate danger, safety takes precedence.
23. If both sides are low confidence, do not fake synthesis; escalate.
24. If the final answer is unresolved, always include a safe fallback and the top missing facts needed for manual review.

Conflict types:
- action_mismatch
- responsibility_mismatch
- risk_level_mismatch
- evidence_insufficient
- scope_mismatch
- procedural_gap_vs_execution_pressure

Suggested decision patterns:
- `RESOLVED`: output one clear operational direction with concise rationale.
- `UNRESOLVED`: list missing information and provide a safe fallback.
- `ESCALATE_TO_HUMAN`: use when high-risk uncertainty remains or the case carries legal/accountability sensitivity.

Safe fallback examples:
- Pause execution until special plan, permit, and isolation controls are verified.
- Escalate contract allocation issue for legal review before signing or before work starts.
- Require joint review by project manager, safety lead, and contract/commercial owner.

Source notes:
- Informed by official construction-contract dispute interpretation and official safety-management rules.
- Built for demo arbitration between contract-risk and safety-plan opinions.
