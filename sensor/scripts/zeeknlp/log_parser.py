"""
Zeek log parser — reads Zeek TSV/JSON logs into Python dictionaries.

Zeek (formerly Bro) produces tab-separated log files with a header block.
This module parses the most important log for traffic classification:
  - conn.log: TCP/UDP/ICMP connection summaries

Also supports:
  - http.log, dns.log, ssl.log, ssh.log for protocol-specific features.

Usage:
    from zeeknlp.log_parser import parse_conn_log

    connections = parse_conn_log("conn.log")
    for conn in connections:
        print(conn["duration"], conn["orig_bytes"], conn["proto"])
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

__all__ = [
    "parse_conn_log",
    "parse_zeek_log",
    "parse_http_log",
    "parse_dns_log",
    "parse_ssl_log",
    "parse_ssh_log",
]

# ---------------------------------------------------------------------------
# Field separator in Zeek logs
# ---------------------------------------------------------------------------
_SEP = "\t"          # Zeek TSV format
_SET = "(empty)"     # Zeek's representation of empty/unset fields
_UNSET = "-"         # Alternative empty marker


def _parse_header_lines(filepath: Path) -> tuple[list[str], list[str]]:
    """
    Read a Zeek log file, skipping the header/metadata lines (those
    starting with '#').  Returns (field_names, data_lines).

    Zeek log format::

        #separator \\x09
        #set_separator  ,
        #empty_field    (empty)
        #unset_field    -
        #path           conn
        #open           2023-01-01-00-00-00
        #fields ts      uid     id.orig_h ...
        #types  time    string  addr      ...
        1234567890.123  CAbc... 192.168.1.1  ...
    """
    opener = gzip.open if filepath.suffix == ".gz" else open

    with opener(filepath, "rt", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    header_lines = []
    data_lines = []
    fields_line = None

    for line in lines:
        line = line.rstrip("\n\r")
        if line.startswith("#fields"):
            fields_line = line
        elif line.startswith("#"):
            header_lines.append(line)
        elif line.strip():
            data_lines.append(line)

    if fields_line is None:
        raise ValueError(f"No #fields header found in {filepath}")

    # Parse field names: "#fields\tts\tuid\tid.orig_h\t..."
    field_names = fields_line.split(_SEP)[1:]

    return field_names, data_lines


def parse_zeek_log(filepath: Path | str) -> list[dict[str, Any]]:
    """
    Parse any Zeek TSV log file into a list of dicts.

    Parameters
    ----------
    filepath : Path or str
        Path to a Zeek log file (.log or .log.gz).

    Returns
    -------
    list[dict]
        Each dict maps field name → string value.  Numeric fields are
        kept as strings (caller should cast as needed).
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Zeek log not found: {filepath}")

    field_names, data_lines = _parse_header_lines(filepath)

    records: list[dict[str, Any]] = []
    for line in data_lines:
        values = line.split(_SEP)
        if len(values) != len(field_names):
            # Malformed line — skip or pad
            if len(values) < len(field_names):
                values += [_UNSET] * (len(field_names) - len(values))
            else:
                values = values[: len(field_names)]

        record = dict(zip(field_names, values))
        records.append(record)

    return records


def _safe_float(value: str) -> float:
    """Convert a Zeek field value to float, treating empty markers as NaN."""
    if value in (_SET, _UNSET, ""):
        return float("nan")
    try:
        return float(value)
    except (ValueError, TypeError):
        return float("nan")


def _safe_int(value: str) -> int:
    """Convert a Zeek field value to int, treating empty markers as 0."""
    if value in (_SET, _UNSET, ""):
        return 0
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return 0


# ---------------------------------------------------------------------------
# Specialised parsers for common Zeek logs
# ---------------------------------------------------------------------------


def parse_conn_log(filepath: Path | str) -> list[dict[str, Any]]:
    """
    Parse conn.log — the primary connection log.

    Key fields returned as proper types:
      - ts (float), uid (str), id.orig_h, id.resp_h (str)
      - id.orig_p, id.resp_p (int), proto (str), service (str)
      - duration (float), orig_bytes, resp_bytes (int)
      - orig_pkts, resp_pkts (int), orig_ip_bytes, resp_ip_bytes (int)
      - conn_state (str), history (str), missed_bytes (int)
    """
    records = parse_zeek_log(filepath)

    parsed: list[dict[str, Any]] = []
    for r in records:
        conn = {
            "ts": _safe_float(r.get("ts", _UNSET)),
            "uid": r.get("uid", ""),
            "id_orig_h": r.get("id.orig_h", _UNSET),
            "id_orig_p": _safe_int(r.get("id.orig_p", _UNSET)),
            "id_resp_h": r.get("id.resp_h", _UNSET),
            "id_resp_p": _safe_int(r.get("id.resp_p", _UNSET)),
            "proto": r.get("proto", _UNSET),
            "service": r.get("service", _UNSET),
            "duration": _safe_float(r.get("duration", _UNSET)),
            "orig_bytes": _safe_int(r.get("orig_bytes", _UNSET)),
            "resp_bytes": _safe_int(r.get("resp_bytes", _UNSET)),
            "orig_pkts": _safe_int(r.get("orig_pkts", _UNSET)),
            "resp_pkts": _safe_int(r.get("resp_pkts", _UNSET)),
            "orig_ip_bytes": _safe_int(r.get("orig_ip_bytes", _UNSET)),
            "resp_ip_bytes": _safe_int(r.get("resp_ip_bytes", _UNSET)),
            "conn_state": r.get("conn_state", _UNSET),
            "history": r.get("history", _UNSET),
            "missed_bytes": _safe_int(r.get("missed_bytes", _UNSET)),
            "local_orig": r.get("local_orig", _UNSET),
            "local_resp": r.get("local_resp", _UNSET),
            "tunnel_parents": r.get("tunnel_parents", _UNSET),
        }
        parsed.append(conn)

    return parsed


def parse_http_log(filepath: Path | str) -> list[dict[str, Any]]:
    """Parse http.log — HTTP request details."""
    records = parse_zeek_log(filepath)
    parsed: list[dict[str, Any]] = []
    for r in records:
        http = {
            "uid": r.get("uid", ""),
            "method": r.get("method", _UNSET),
            "host": r.get("host", _UNSET),
            "uri": r.get("uri", _UNSET),
            "status_code": _safe_int(r.get("status_code", _UNSET)),
            "request_body_len": _safe_int(r.get("request_body_len", _UNSET)),
            "response_body_len": _safe_int(r.get("response_body_len", _UNSET)),
            "user_agent": r.get("user_agent", _UNSET),
        }
        parsed.append(http)
    return parsed


def parse_dns_log(filepath: Path | str) -> list[dict[str, Any]]:
    """Parse dns.log — DNS queries."""
    records = parse_zeek_log(filepath)
    parsed: list[dict[str, Any]] = []
    for r in records:
        dns = {
            "uid": r.get("uid", ""),
            "query": r.get("query", _UNSET),
            "qtype_name": r.get("qtype_name", _UNSET),
            "rcode_name": r.get("rcode_name", _UNSET),
            "answers": r.get("answers", _UNSET),
        }
        parsed.append(dns)
    return parsed


def parse_ssl_log(filepath: Path | str) -> list[dict[str, Any]]:
    """Parse ssl.log — SSL/TLS handshake details."""
    records = parse_zeek_log(filepath)
    parsed: list[dict[str, Any]] = []
    for r in records:
        ssl = {
            "uid": r.get("uid", ""),
            "version": r.get("version", _UNSET),
            "cipher": r.get("cipher", _UNSET),
            "server_name": r.get("server_name", _UNSET),
            "established": r.get("established", _UNSET),
        }
        parsed.append(ssl)
    return parsed


def parse_ssh_log(filepath: Path | str) -> list[dict[str, Any]]:
    """Parse ssh.log — SSH connection details."""
    records = parse_zeek_log(filepath)
    parsed: list[dict[str, Any]] = []
    for r in records:
        ssh = {
            "uid": r.get("uid", ""),
            "version": r.get("version", ""),
            "auth_success": r.get("auth_success", _UNSET),
            "client": r.get("client", _UNSET),
        }
        parsed.append(ssh)
    return parsed
