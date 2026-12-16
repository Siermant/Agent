# Global Trading Agent — instructions for coding agents

Read PROJECT_STATE.md first. Read only the active issue, relevant modules/tests and git diff since the recorded baseline. ROADMAP.md is historical context, not mandatory full reading. Do not repeat completed audits unless evidence changes.

Work incrementally: one coherent batch, one owner per task, small focused diffs. Use a separate branch for concurrent work; do not overwrite another agent's work. Run focused unittest tests while developing, full suite once before integration. Record actual test results, commit SHA, changed files, blockers and next action in PROJECT_STATE.md and the issue. Never claim tests not run. Avoid repeated full logs; report failures and summaries. Reuse shared market data, FX and tax functions; measure resource usage before optimizing. No unnecessary dependencies or polling.

Scope: IKE and OKI 2027, existing Global and Crypto retained. No IKZE. Verify legal rules against official dated sources before encoding; unknown eligibility fails closed. Distinguish asset-value tax, realized gains, withholding, fees and withdrawal rules. No guaranteed returns. Do not assume broker API access.

Paper/research only. No real orders, credentials, paid services, private-data publication, risk-limit changes, destructive actions or production deployment without separate explicit approval. Never auto-deploy develop. Keep existing ledgers and history intact. No remote command channel. Use pinned releases, backups and rollback for approved deployment.
