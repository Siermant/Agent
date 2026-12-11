# Automatic dividend candidate discovery

The scheduled dividend job derives its scan universe from the actual initial Global holdings rather than a fixed ticker list. It builds a separate dividend-candidates.json queue for every held ticker with a provider cash-dividend event, keyed by ticker and event dates rather than only the provider event ID.

Candidate states are separated:
- issuer_verified_*: exact issuer evidence and corporate-action audit checks passed.
- issuer_evidence_required: provider candidate exists but no reviewed issuer document is registered.
- review_required: overlapping events, conflicting revisions, incomplete provider fields, or a non-cash corporate action prevents safe qualification.

Unknown events never become USD entitlements, cash, tax credits, or rebalance permissions. The separate candidate queue is validated and allowlisted before private GitHub publication, and is displayed in the local dividend panel. Provider coverage is explicitly not guaranteed; the queue is a discovery aid, not proof that no other events exist.
