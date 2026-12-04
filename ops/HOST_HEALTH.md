# Host health check (read-only)

Run on the systemd host from a separately checked-out, approved development commit:

```sh
python3 -B -m unittest discover -s tests -p test_host_health.py -v
python3 -B -m global_agent.host_health
```

Exit 0 = OK; 1 = degraded (including jobs not yet run); 2 = failed or unknown. A successful inactive oneshot is normal. The check covers ten scheduled jobs, not Docker, API freshness, database integrity, or actual investment performance. It does not read logs, credentials or ledgers, does not send anything, and does not install timers, restart jobs or change trading flags. Inspect locally first. No automatic deployment or repair is included.
