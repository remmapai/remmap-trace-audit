"""Pure-stdlib OpenTelemetry OTLP Protobuf wire-format decoder (ExportTraceServiceRequest / TracesData).

Decodes standard binary OTLP/HTTP or OTLP/gRPC trace payloads into the same
dict structure as OTLP/JSON ({"resourceSpans": [...]}) with zero external dependencies.
"""

from __future__ import annotations

import struct
from typing import Any

# Wire types per Protocol Buffers binary encoding spec
_WIRE_VARINT = 0
_WIRE_FIXED64 = 1
_WIRE_LEN = 2
_WIRE_FIXED32 = 5

_STATUS_CODE_MAP = {0: "STATUS_CODE_UNSET", 1: "STATUS_CODE_OK", 2: "STATUS_CODE_ERROR"}


def _read_varint(buf: bytes | memoryview, pos: int, end: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("malformed protobuf varint (exceeds 64 bits)")
    raise ValueError("truncated protobuf varint")


def _to_signed_int64(val: int) -> int:
    val &= 0xFFFFFFFFFFFFFFFF
    return val - 0x10000000000000000 if val >= 0x8000000000000000 else val


def _iter_fields(buf: bytes | memoryview, start: int = 0, end: int | None = None) -> list[tuple[int, int, Any]]:
    """Decode all (field_number, wire_type, value) entries from a protobuf message slice."""
    if end is None:
        end = len(buf)
    pos = start
    fields: list[tuple[int, int, Any]] = []
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0:
            raise ValueError("malformed protobuf field number 0")
        if wire_type == _WIRE_VARINT:
            val, pos = _read_varint(buf, pos, end)
            fields.append((field_num, wire_type, val))
        elif wire_type == _WIRE_FIXED64:
            if pos + 8 > end:
                raise ValueError("truncated protobuf fixed64")
            raw = bytes(buf[pos : pos + 8])
            pos += 8
            fields.append((field_num, wire_type, raw))
        elif wire_type == _WIRE_LEN:
            length, pos = _read_varint(buf, pos, end)
            if pos + length > end:
                raise ValueError("truncated protobuf length-delimited field")
            raw = bytes(buf[pos : pos + length])
            pos += length
            fields.append((field_num, wire_type, raw))
        elif wire_type == _WIRE_FIXED32:
            if pos + 4 > end:
                raise ValueError("truncated protobuf fixed32")
            raw = bytes(buf[pos : pos + 4])
            pos += 4
            fields.append((field_num, wire_type, raw))
        else:
            raise ValueError(f"unsupported protobuf wire type: {wire_type}")
    return fields


def _decode_any_value(data: bytes) -> dict[str, Any]:
    for fnum, wtype, val in _iter_fields(data):
        if fnum == 1 and wtype == _WIRE_LEN:
            return {"stringValue": val.decode("utf-8", errors="replace")}
        if fnum == 2 and wtype == _WIRE_VARINT:
            return {"boolValue": bool(val)}
        if fnum == 3 and wtype == _WIRE_VARINT:
            return {"intValue": str(_to_signed_int64(val))}
        if fnum == 4 and wtype == _WIRE_FIXED64:
            return {"doubleValue": struct.unpack("<d", val)[0]}
        if fnum == 5 and wtype == _WIRE_LEN:
            arr = [_decode_any_value(v) for fn, wt, v in _iter_fields(val) if fn == 1 and wt == _WIRE_LEN]
            return {"arrayValue": {"values": arr}}
        if fnum == 6 and wtype == _WIRE_LEN:
            kvs = [_decode_key_value(v) for fn, wt, v in _iter_fields(val) if fn == 1 and wt == _WIRE_LEN]
            return {"kvlistValue": {"values": kvs}}
        if fnum == 7 and wtype == _WIRE_LEN:
            return {"bytesValue": val.hex()}
    return {}


def _decode_key_value(data: bytes) -> dict[str, Any]:
    key = ""
    value: dict[str, Any] = {}
    for fnum, wtype, val in _iter_fields(data):
        if fnum == 1 and wtype == _WIRE_LEN:
            key = val.decode("utf-8", errors="replace")
        elif fnum == 2 and wtype == _WIRE_LEN:
            value = _decode_any_value(val)
    return {"key": key, "value": value}


def _decode_event(data: bytes) -> dict[str, Any]:
    ev: dict[str, Any] = {"name": "", "attributes": []}
    for fnum, wtype, val in _iter_fields(data):
        if fnum == 1 and wtype == _WIRE_FIXED64:
            ev["timeUnixNano"] = str(struct.unpack("<Q", val)[0])
        elif fnum == 2 and wtype == _WIRE_LEN:
            ev["name"] = val.decode("utf-8", errors="replace")
        elif fnum == 3 and wtype == _WIRE_LEN:
            ev["attributes"].append(_decode_key_value(val))
    return ev


def _decode_status(data: bytes) -> dict[str, Any]:
    st: dict[str, Any] = {}
    for fnum, wtype, val in _iter_fields(data):
        if fnum == 2 and wtype == _WIRE_LEN:
            st["message"] = val.decode("utf-8", errors="replace")
        elif fnum == 3 and wtype == _WIRE_VARINT:
            st["code"] = _STATUS_CODE_MAP.get(val, val)
    return st


def _decode_span(data: bytes) -> dict[str, Any]:
    sp: dict[str, Any] = {"attributes": [], "events": []}
    for fnum, wtype, val in _iter_fields(data):
        if fnum == 1 and wtype == _WIRE_LEN:
            sp["traceId"] = val.hex()
        elif fnum == 2 and wtype == _WIRE_LEN:
            sp["spanId"] = val.hex()
        elif fnum == 3 and wtype == _WIRE_LEN:
            sp["traceState"] = val.decode("utf-8", errors="replace")
        elif fnum == 4 and wtype == _WIRE_LEN:
            sp["parentSpanId"] = val.hex()
        elif fnum == 5 and wtype == _WIRE_LEN:
            sp["name"] = val.decode("utf-8", errors="replace")
        elif fnum == 6 and wtype == _WIRE_VARINT:
            sp["kind"] = val
        elif fnum == 7 and wtype == _WIRE_FIXED64:
            sp["startTimeUnixNano"] = str(struct.unpack("<Q", val)[0])
        elif fnum == 8 and wtype == _WIRE_FIXED64:
            sp["endTimeUnixNano"] = str(struct.unpack("<Q", val)[0])
        elif fnum == 9 and wtype == _WIRE_LEN:
            sp["attributes"].append(_decode_key_value(val))
        elif fnum == 11 and wtype == _WIRE_LEN:
            sp["events"].append(_decode_event(val))
        elif fnum == 15 and wtype == _WIRE_LEN:
            sp["status"] = _decode_status(val)
    return sp


def _decode_scope_spans(data: bytes) -> dict[str, Any]:
    ss: dict[str, Any] = {"spans": []}
    for fnum, wtype, val in _iter_fields(data):
        if fnum == 1 and wtype == _WIRE_LEN:
            scope: dict[str, str] = {}
            for sfn, swt, sval in _iter_fields(val):
                if sfn == 1 and swt == _WIRE_LEN:
                    scope["name"] = sval.decode("utf-8", errors="replace")
                elif sfn == 2 and swt == _WIRE_LEN:
                    scope["version"] = sval.decode("utf-8", errors="replace")
            ss["scope"] = scope
        elif fnum == 2 and wtype == _WIRE_LEN:
            ss["spans"].append(_decode_span(val))
    return ss


def _decode_resource_spans(data: bytes) -> dict[str, Any]:
    rs: dict[str, Any] = {"resource": {"attributes": []}, "scopeSpans": []}
    for fnum, wtype, val in _iter_fields(data):
        if fnum == 1 and wtype == _WIRE_LEN:
            for rfn, rwt, rval in _iter_fields(val):
                if rfn == 1 and rwt == _WIRE_LEN:
                    rs["resource"]["attributes"].append(_decode_key_value(rval))
        elif fnum == 2 and wtype == _WIRE_LEN:
            rs["scopeSpans"].append(_decode_scope_spans(val))
    return rs


def decode_otlp_protobuf(data: bytes) -> dict[str, Any]:
    """Decode binary OTLP ExportTraceServiceRequest / TracesData into OTLP JSON-like dict."""
    if not data:
        raise ValueError("empty OTLP protobuf payload")
    resource_spans: list[dict[str, Any]] = []
    for fnum, wtype, val in _iter_fields(data):
        if fnum == 1 and wtype == _WIRE_LEN:
            resource_spans.append(_decode_resource_spans(val))
    if not resource_spans:
        raise ValueError("no ResourceSpans found in OTLP protobuf payload")
    return {"resourceSpans": resource_spans}
