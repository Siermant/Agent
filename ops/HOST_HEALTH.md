# Host health v2
Read-only monitor of ten scheduled jobs and six dependent services. CLI exits 0/1/2 for OK/degraded/failed. Run tests before installation:
```sh
python3 -B -m unittest discover -s tests -p test_host_health.py -v
python3 -B -m global_agent.host_health
```
For the optional host timer, stage the exact approved code under /opt/gta-host-health-v2 with root-owned readable files and install only gta-host-health.service and gta-host-health.timer. Verify the unit and run the service once before enabling the timer. The service writes an atomic private report /var/lib/private/gta-host-health/health.json and logs a bounded summary. Successful collection returns 0 even if the report indicates an unhealthy job. Read the report for the monitored health, not the monitor's own exit code. No API credentials, database access, Docker socket, network, automatic restarts, trading, remote publishing or valuation freshness checks. The historical one-time initializer is intentionally excluded.
