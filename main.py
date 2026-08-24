import hashlib
import json
import math
import re
from datetime import datetime, timezone, timedelta
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


app = FastAPI()


# ============================================================
# Constants
# ============================================================

SAFE_INTEGER_MAX = 9007199254740991

OBJECT_CODES = {
    "URI_INVALID",
    "GENERATION_INVALID",
    "GENERATION_MISMATCH",
    "CRC32C_INVALID",
    "CRC32C_MISMATCH",
    "SCHEMA_INVALID",
    "JSONL_INVALID",
}

ROW_CODES = {
    "DUPLICATE",
    "POLICY_INVALID",
    "OUT_OF_WINDOW",
    "TRAIN_CONTAMINATION",
}


# URI: gs://bucket/object
URI_RE = re.compile(r"^gs://[^/]+/.+$")

# YYYY-MM-DDTHH:mm:ss[.sss](Z|+HH:mm|-HH:mm)
TIME_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T"
    r"(\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,3}))?"
    r"(Z|[+-]\d{2}:\d{2})$"
)

GENERATION_RE = re.compile(r"^[0-9]+$")

CRC32C_RE = re.compile(r"^[0-9a-f]{8}$")


# ============================================================
# CRC32C - Castagnoli
# ============================================================

def crc32c(data: bytes) -> int:
    """
    CRC32C using the Castagnoli polynomial.
    """

    crc = 0xFFFFFFFF
    polynomial = 0x82F63B78

    for byte in data:
        crc ^= byte

        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ polynomial
            else:
                crc >>= 1

    return crc ^ 0xFFFFFFFF


def crc32c_hex(data: str) -> str:
    return f"{crc32c(data.encode('utf-8')):08x}"


# ============================================================
# UTF-8 sorting
# ============================================================

def utf8_key(value: str) -> bytes:
    return value.encode("utf-8")


# ============================================================
# Time parsing
# ============================================================

def parse_time(value: Any):
    """
    Strictly accepts:

    YYYY-MM-DDTHH:mm:ssZ
    YYYY-MM-DDTHH:mm:ss.sZ
    YYYY-MM-DDTHH:mm:ss.ssZ
    YYYY-MM-DDTHH:mm:ss.sssZ

    or the same with +/-HH:mm.
    """

    if not isinstance(value, str):
        return None

    match = TIME_RE.fullmatch(value)

    if not match:
        return None

    (
        year,
        month,
        day,
        hour,
        minute,
        second,
        fraction,
        offset,
    ) = match.groups()

    year = int(year)
    month = int(month)
    day = int(day)
    hour = int(hour)
    minute = int(minute)
    second = int(second)

    # Convert 1/2/3 digit fraction to milliseconds.
    if fraction is None:
        milliseconds = 0
    elif len(fraction) == 1:
        milliseconds = int(fraction) * 100
    elif len(fraction) == 2:
        milliseconds = int(fraction) * 10
    else:
        milliseconds = int(fraction)

    # Validate offset.
    if offset == "Z":
        tz = timezone.utc
    else:
        sign = 1 if offset[0] == "+" else -1
        offset_hour = int(offset[1:3])
        offset_minute = int(offset[4:6])

        if offset_hour > 14:
            return None

        if offset_hour == 14 and offset_minute != 0:
            return None

        if offset_minute > 59:
            return None

        tz = timezone(
            sign * timedelta(
                hours=offset_hour,
                minutes=offset_minute
            )
        )

    try:
        dt = datetime(
            year,
            month,
            day,
            hour,
            minute,
            second,
            milliseconds * 1000,
            tzinfo=tz,
        )
    except ValueError:
        return None

    return dt.astimezone(timezone.utc)


def canonical_time(value: str):
    dt = parse_time(value)

    if dt is None:
        return None

    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + \
        f"{dt.microsecond // 1000:03d}Z"


# ============================================================
# Unicode canonicalization
# ============================================================

def canonicalize_text(value: str) -> str:
    import unicodedata

    value = unicodedata.normalize("NFKC", value)
    value = value.lower()
    value = " ".join(value.split())

    return value


# ============================================================
# Word-set contamination
# ============================================================

def word_set(value: str):
    """
    Extract Unicode letter/number words.

    A word consists of consecutive Unicode letters/numbers.
    """

    import unicodedata

    words = []
    current = []

    for ch in value.lower():
        category = unicodedata.category(ch)

        if category.startswith("L") or category.startswith("N"):
            current.append(ch)
        else:
            if current:
                words.append("".join(current))
                current = []

    if current:
        words.append("".join(current))

    return set(words)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0

    union = a | b

    if not union:
        return 1.0

    return len(a & b) / len(union)


# ============================================================
# SHA-256
# ============================================================

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ============================================================
# Compact JSON
# ============================================================

def compact_json(value) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":")
    )


# ============================================================
# Exact canonical row
# ============================================================

def canonical_row(row):
    """
    Exact key order:

    id, entity, eventTime, revision, text
    """

    return {
        "id": row["id"],
        "entity": row["entity"],
        "eventTime": row["eventTime"],
        "revision": row["revision"],
        "text": row["text"],
    }


# ============================================================
# Policy validation
# ============================================================

def validate_policy(policy):
    if not isinstance(policy, dict):
        return False, None, None, None

    min_time = parse_time(policy.get("minTime"))
    max_time = parse_time(policy.get("maxTime"))

    threshold = policy.get("contaminationThreshold")

    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        return False, min_time, max_time, threshold

    if not math.isfinite(float(threshold)):
        return False, min_time, max_time, threshold

    if not 0 <= float(threshold) <= 1:
        return False, min_time, max_time, threshold

    if min_time is None or max_time is None:
        return False, min_time, max_time, threshold

    if min_time > max_time:
        return False, min_time, max_time, threshold

    return True, min_time, max_time, float(threshold)


# ============================================================
# Object validation
# ============================================================

def validate_object(obj):
    """
    Returns:
        reason_codes
        parsed_rows
    """

    if not isinstance(obj, dict):
        return ["SCHEMA_INVALID"], []

    codes = []

    # --------------------------------------------------------
    # URI
    # --------------------------------------------------------

    uri = obj.get("uri")

    if not isinstance(uri, str) or URI_RE.fullmatch(uri) is None:
        codes.append("URI_INVALID")

    # --------------------------------------------------------
    # Generations
    # --------------------------------------------------------

    generation = obj.get("generation")
    fetched_generation = obj.get("fetchedGeneration")

    generation_valid = (
        isinstance(generation, str)
        and GENERATION_RE.fullmatch(generation) is not None
    )

    fetched_valid = (
        isinstance(fetched_generation, str)
        and GENERATION_RE.fullmatch(fetched_generation) is not None
    )

    if not generation_valid or not fetched_valid:
        codes.append("GENERATION_INVALID")

    if (
        generation_valid
        and fetched_valid
        and generation != fetched_generation
    ):
        codes.append("GENERATION_MISMATCH")

    # --------------------------------------------------------
    # CRC32C
    # --------------------------------------------------------

    supplied_crc = obj.get("crc32c")

    crc_valid = (
        isinstance(supplied_crc, str)
        and CRC32C_RE.fullmatch(supplied_crc) is not None
    )

    if not crc_valid:
        codes.append("CRC32C_INVALID")

    # --------------------------------------------------------
    # Schema
    # --------------------------------------------------------

    content = obj.get("content")
    schema_id = obj.get("schemaId")

    if not isinstance(content, str):
        codes.append("SCHEMA_INVALID")

    if schema_id != "training-v1":
        codes.append("SCHEMA_INVALID")

    if isinstance(content, str) and content == "":
        codes.append("SCHEMA_INVALID")

    # --------------------------------------------------------
    # JSONL parsing
    # --------------------------------------------------------

    parsed_rows = []

    if isinstance(content, str) and content != "":
        lines = content.splitlines()

        for line in lines:
            if line.strip() == "":
                continue

            try:
                parsed = json.loads(line)
            except Exception:
                codes.append("JSONL_INVALID")
                parsed_rows = []
                break

            parsed_rows.append(parsed)

        if isinstance(content, str):
            nonblank = [
                line for line in content.splitlines()
                if line.strip() != ""
            ]

            if len(nonblank) == 0:
                codes.append("SCHEMA_INVALID")

    # --------------------------------------------------------
    # Row schema validation
    # --------------------------------------------------------

    valid_rows = []

    for row in parsed_rows:
        if not isinstance(row, dict):
            codes.append("SCHEMA_INVALID")
            continue

        if set(row.keys()) != {
            "id",
            "entity",
            "eventTime",
            "revision",
            "text",
        }:
            codes.append("SCHEMA_INVALID")
            continue

        if not isinstance(row["id"], str):
            codes.append("SCHEMA_INVALID")
            continue

        if not isinstance(row["entity"], str):
            codes.append("SCHEMA_INVALID")
            continue

        if not isinstance(row["eventTime"], str):
            codes.append("SCHEMA_INVALID")
            continue

        if not isinstance(row["text"], str):
            codes.append("SCHEMA_INVALID")
            continue

        revision = row["revision"]

        if (
            isinstance(revision, bool)
            or not isinstance(revision, int)
            or revision < 0
            or revision > SAFE_INTEGER_MAX
        ):
            codes.append("SCHEMA_INVALID")
            continue

        if parse_time(row["eventTime"]) is None:
            codes.append("SCHEMA_INVALID")
            continue

        valid_rows.append(row)

    # --------------------------------------------------------
    # CRC mismatch
    # --------------------------------------------------------

    if (
        isinstance(content, str)
        and crc_valid
        and supplied_crc != crc32c_hex(content)
    ):
        codes.append("CRC32C_MISMATCH")

    return sorted(
        set(codes),
        key=utf8_key
    ), valid_rows


# ============================================================
# Main endpoint
# ============================================================

@app.post("/build-corpus")
async def build_corpus(request: Request):

    # --------------------------------------------------------
    # Parse request JSON
    # --------------------------------------------------------

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    # Missing policy OR non-array objects = exact 400 response.
    if (
        not isinstance(body, dict)
        or "policy" not in body
        or "objects" not in body
        or not isinstance(body["objects"], list)
    ):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    policy = body["policy"]

    policy_valid, min_time, max_time, threshold = validate_policy(
        policy
    )

    # --------------------------------------------------------
    # Validate every object
    # --------------------------------------------------------

    accepted_objects = []
    rejected_objects = []

    for obj in body["objects"]:

        codes, rows = validate_object(obj)

        uri = obj.get("uri") if isinstance(obj, dict) else None

        if codes:
            rejected_objects.append({
                "uri": uri if isinstance(uri, str) else None,
                "reasonCodes": sorted(set(codes), key=utf8_key)
            })
            continue

        accepted_objects.append({
            "object": obj,
            "rows": rows
        })

    # --------------------------------------------------------
    # Lineage
    # --------------------------------------------------------

    lineage = []

    for item in accepted_objects:
        obj = item["object"]

        lineage.append({
            "uri": obj["uri"],
            "generation": obj["generation"],
            "crc32c": obj["crc32c"],
            "schemaId": obj["schemaId"]
        })

    # --------------------------------------------------------
    # Flatten all accepted rows
    # --------------------------------------------------------

    candidates = []

    for item in accepted_objects:
        obj = item["object"]

        for row in item["rows"]:

            canonical_entity = canonicalize_text(row["entity"])
            canonical_text = canonicalize_text(row["text"])

            canonical_event_time = canonical_time(
                row["eventTime"]
            )

            canonical = {
                "id": row["id"],
                "entity": canonical_entity,
                "eventTime": canonical_event_time,
                "revision": row["revision"],
                "text": canonical_text,
            }

            candidates.append(canonical)

    # --------------------------------------------------------
    # Deduplicate
    #
    # Key = [entity,eventTime,text]
    #
    # Highest revision wins.
    # If same revision, UTF-8-smallest ID wins.
    # --------------------------------------------------------

    groups = {}

    for row in candidates:

        key = (
            row["entity"],
            row["eventTime"],
            row["text"],
        )

        groups.setdefault(key, []).append(row)

    retained = []
    rejected_rows = []

    for key, rows in groups.items():

        winner = sorted(
            rows,
            key=lambda r: (
                -r["revision"],
                utf8_key(r["id"])
            )
        )[0]

        retained.append(winner)

        for loser in rows:
            if loser is winner:
                continue

            rejected_rows.append({
                "id": loser["id"],
                "reasonCodes": ["DUPLICATE"]
            })

    # --------------------------------------------------------
    # Policy and time window
    # --------------------------------------------------------

    after_policy = []

    for row in retained:

        reasons = []

        if not policy_valid:
            reasons.append("POLICY_INVALID")

        else:
            dt = parse_time(row["eventTime"])

            if dt < min_time or dt > max_time:
                reasons.append("OUT_OF_WINDOW")

        if reasons:
            rejected_rows.append({
                "id": row["id"],
                "reasonCodes": sorted(
                    set(reasons),
                    key=utf8_key
                )
            })
        else:
            after_policy.append(row)

    # --------------------------------------------------------
    # Split by SHA-256(entity)
    # --------------------------------------------------------

    train = []
    validation = []
    test = []

    for row in after_policy:

        entity_bytes = row["entity"].encode("utf-8")

        digest = hashlib.sha256(entity_bytes).digest()

        bucket = digest[0] % 10

        if bucket <= 5:
            row["_split"] = "train"
            train.append(row)

        elif bucket <= 7:
            row["_split"] = "validation"
            validation.append(row)

        else:
            row["_split"] = "test"
            test.append(row)

    # --------------------------------------------------------
    # Contamination detection
    # --------------------------------------------------------

    train_word_sets = [
        word_set(row["text"])
        for row in train
    ]

    clean_validation = []
    clean_test = []

    for row in validation + test:

        current_words = word_set(row["text"])

        contaminated = False

        for train_words in train_word_sets:

            similarity = jaccard(
                current_words,
                train_words
            )

            if similarity >= threshold:
                contaminated = True
                break

        if contaminated:

            rejected_rows.append({
                "id": row["id"],
                "reasonCodes": ["TRAIN_CONTAMINATION"]
            })

        else:

            if row["_split"] == "validation":
                clean_validation.append(row)
            else:
                clean_test.append(row)

    validation = clean_validation
    test = clean_test

    # --------------------------------------------------------
    # Remove internal _split field
    # --------------------------------------------------------

    def clean(row):
        return {
            "id": row["id"],
            "entity": row["entity"],
            "eventTime": row["eventTime"],
            "revision": row["revision"],
            "text": row["text"],
        }

    train = [clean(r) for r in train]
    validation = [clean(r) for r in validation]
    test = [clean(r) for r in test]

    # --------------------------------------------------------
    # Sort split rows:
    #
    # UTF-8 bytes of ID,
    # then compact row JSON as tie breaker.
    # --------------------------------------------------------

    def row_sort_key(row):
        serialized = compact_json(row).encode("utf-8")

        return (
            utf8_key(row["id"]),
            serialized
        )

    train.sort(key=row_sort_key)
    validation.sort(key=row_sort_key)
    test.sort(key=row_sort_key)

    # --------------------------------------------------------
    # Serialize exact JSONL bytes
    # --------------------------------------------------------

    def serialize_split(rows):

        data = b""

        for row in rows:

            line = compact_json(row)

            data += line.encode("utf-8")
            data += b"\n"

        return data

    train_bytes = serialize_split(train)
    validation_bytes = serialize_split(validation)
    test_bytes = serialize_split(test)

    # --------------------------------------------------------
    # SHA-256 digests
    # --------------------------------------------------------

    digests = {
        "train": sha256_bytes(train_bytes),
        "validation": sha256_bytes(validation_bytes),
        "test": sha256_bytes(test_bytes),
    }

    # --------------------------------------------------------
    # Combine duplicate rejection reasons by ID
    # --------------------------------------------------------

    def merge_rejections(items):

        merged = {}

        for item in items:

            item_id = item["id"]

            if item_id not in merged:
                merged[item_id] = set()

            merged[item_id].update(
                item["reasonCodes"]
            )

        result = []

        for item_id, reasons in merged.items():

            result.append({
                "id": item_id,
                "reasonCodes": sorted(
                    reasons,
                    key=utf8_key
                )
            })

        result.sort(
            key=lambda x: (
                utf8_key(x["id"]),
                compact_json(x).encode("utf-8")
            )
        )

        return result

    rejected_rows = merge_rejections(rejected_rows)

    # --------------------------------------------------------
    # Sort rejected objects
    # --------------------------------------------------------

    for item in rejected_objects:
        item["reasonCodes"] = sorted(
            set(item["reasonCodes"]),
            key=utf8_key
        )

    rejected_objects.sort(
        key=lambda x: (
            utf8_key(x["uri"])
            if isinstance(x["uri"], str)
            else b"",
            compact_json(x).encode("utf-8")
        )
    )

    # --------------------------------------------------------
    # Sort lineage
    # --------------------------------------------------------

    lineage.sort(
        key=lambda x: (
            utf8_key(x["uri"]),
            compact_json(x).encode("utf-8")
        )
    )

    # --------------------------------------------------------
    # Final response
    # --------------------------------------------------------

    return {
        "splits": {
            "train": train,
            "validation": validation,
            "test": test,
        },
        "rejectedObjects": rejected_objects,
        "rejectedRows": rejected_rows,
        "digests": digests,
        "lineage": lineage,
    }


# ============================================================
# Health endpoint - useful for deployment testing
# ============================================================

@app.get("/")
def root():
    return {
        "status": "running"
    }
