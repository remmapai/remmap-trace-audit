# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Reporting a Vulnerability

Please report security issues to **contact@remmap.com** with:
- A description of the issue and affected component.
- Steps to reproduce (using synthetic or redacted trace samples).
- Expected vs. actual behavior.

Do not open public GitHub issues for undisclosed vulnerabilities. We aim to acknowledge reports within 48 hours.

## Privacy & Offline Guarantee

`remmap-trace-audit` runs 100% offline with zero runtime dependencies and makes no outbound network requests. Detected secrets and credentials in trace payloads are automatically scrubbed before any report output is rendered.
