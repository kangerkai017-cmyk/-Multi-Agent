# Safety Plan KB

Use:
- This file is the local knowledge context for `safety_plan_subgraph`.
- It is a compact rule base for demo use, centered on hazardous construction work.
- When operational facts are incomplete, prefer conservative output and consider escalation.

Core safety rules:
1. If high-altitude work is planned and edge protection, anchorage, or fall prevention is not described, flag `high_altitude_operation_risk`.
2. If cross operations are planned at height and vertical isolation is missing, raise risk at least to `high`.
3. If lifting work is near energized lines or temporary power routes, flag dual-risk interaction.
4. If temporary power is mentioned but no isolation, inspection, or authorized electrician is identified, flag `temporary_power_risk`.
5. If hot work is planned and permit, fire watch, or extinguishing measures are absent, flag `permit_gap`.
6. If confined-space work is mentioned without gas testing, rescue plan, and standby personnel, raise risk to `critical`.
7. If excavation, deep pit, or support work is described without a special plan, flag dangerous-subproject noncompliance.
8. If lifting work involves heavy loads, limited space, or blind zones without a lifting scheme, flag major control gap.
9. If scaffold, formwork, or support system changes are planned without approval and inspection, flag structural-control risk.
10. If work continues during rain, wind, night, or other adverse conditions without adjusted controls, flag environmental-exposure risk.
11. If emergency response is mentioned only generally and no reporting or rescue path is described, flag emergency-preparedness gap.
12. If multiple contractors operate in the same area and coordination responsibility is unclear, flag interface-control risk.
13. If PPE is mentioned but task-specific protections are missing, do not treat generic PPE as sufficient control.
14. If the task belongs to a dangerous subproject category, check for special construction plan, review, disclosure, and on-site implementation.
15. If a plan says "can proceed after strengthening management" but gives no concrete controls, treat that as inadequate.
16. If work permit logic exists on paper but no stop-work trigger is described, flag execution-discipline risk.
17. If the schedule is urgent and safety controls are conditional on future preparation, recommend against immediate execution.
18. If monitoring is required for the scenario but no threshold or response rule is given, flag monitoring gap.
19. If temporary power, lifting, height, hot work, or confined-space risks overlap, increase the final risk one level.
20. If the site can be made safe only under assumptions not yet verified, set `requires_human_review=true`.
21. If the user asks whether work can start today and key controls are missing, recommend `stop_work_recommended`.
22. If a special plan should exist but there is no sign of disclosure to workers, flag communication and implementation risk.
23. If contractor qualifications or special-operation certificates are not stated for high-risk work, flag personnel-competency risk.
24. If the work description includes high-altitude cross operation near live temporary power, default to `high` or above unless detailed controls are present.

Common red flags:
- Work at height without anchorage or edge protection.
- Temporary power without isolation, inspection record, or licensed electrician.
- Lifting near live power or in narrow workspace without lifting scheme.
- "Proceed first, complete paperwork later."
- Emergency plan exists only as a title.

Suggested labels:
- high_altitude_operation_risk
- lifting_operation_risk
- temporary_power_risk
- permit_gap
- control_measure_gap
- interface_control_risk
- emergency_preparedness_gap
- stop_work_recommended

Suggested output patterns:
- `high`: important controls are missing or work should not proceed until clarified.
- `critical`: immediate life-safety exposure or mandatory control path is absent.
- `needs_arbitration=true`: use when contract allocation or managerial responsibility conflicts with technical execution judgment.

Source notes:
- Informed by the regulation on safety management of high-risk subprojects.
- Informed by the Work Safety Law and the construction engineering safety production management regulation.
- Intended for demo review of plans, work descriptions, permits, and pre-task safety checks.
