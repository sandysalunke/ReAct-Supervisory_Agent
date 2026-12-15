"""Acceptance tests for the age-based chat message time label.

The label every chat message shows is produced by ``formatSentAt`` in
frontend/src/app/chat/sent-at.ts; the Chat component calls it with the message's ``sent_at``
and nothing else. These tests run that real function in Node.js, called exactly as the
component calls it (one argument). Only the surroundings are controlled: the system clock
(``Date`` is pinned to a fixed instant) and the user's time zone (the ``TZ`` variable).
Nothing of the formatter is rebuilt here.

Node.js is required, because the code under test is TypeScript: there is no way to execute
it from Python alone. It is looked up on PATH, in the NODE_BINARY / NODE variables and in
the usual install locations. Where no Node.js exists these tests cannot reach the code and
fail saying so; they do not skip, because a skipped test would hide that the criteria are
unverified. No network and no npm packages are needed: the TypeScript file is loaded with
Node's own type stripping, with a fallback to the frontend's TypeScript compiler when it is
installed.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SENT_AT_SOURCE = ROOT / "frontend" / "src" / "app" / "chat" / "sent-at.ts"

MARKER = "SENT_AT_RESULT:"
UNDEFINED = "__undefined__"

# A Thursday, midday UTC. Used as "now" unless a test says otherwise.
NOW = "2026-05-14T12:00:00+00:00"

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

HARNESS = r"""
import fs from 'node:fs';
import path from 'node:path';
import * as nodeModule from 'node:module';
import { pathToFileURL } from 'node:url';

const request = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));

// Pin the clock: `new Date()` and `Date.now()` give the requested instant. Everything else
// about Date is the real thing.
const RealDate = Date;
const fixedNow = RealDate.parse(request.now);
if (Number.isNaN(fixedNow)) {
  throw new Error('The test asked for an unusable "now": ' + request.now);
}
class FixedClockDate extends RealDate {
  constructor(...args) {
    if (args.length === 0) {
      super(fixedNow);
    } else {
      super(...args);
    }
  }
  static now() {
    return fixedNow;
  }
}
globalThis.Date = FixedClockDate;

async function importCompiled(code, tag) {
  const file = path.join(request.workdir, 'sent-at.' + tag + '.mjs');
  fs.writeFileSync(file, code);
  return import(pathToFileURL(file).href);
}

async function loadModule(source) {
  const failures = [];
  try {
    return await import(pathToFileURL(source).href);
  } catch (error) {
    failures.push('direct import: ' + error);
  }
  const text = fs.readFileSync(source, 'utf8');
  try {
    if (typeof nodeModule.stripTypeScriptTypes !== 'function') {
      throw new Error('this Node.js has no stripTypeScriptTypes');
    }
    return await importCompiled(nodeModule.stripTypeScriptTypes(text), 'stripped');
  } catch (error) {
    failures.push('type stripping: ' + error);
  }
  try {
    const ts = nodeModule.createRequire(source)('typescript');
    const output = ts.transpileModule(text, {
      compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
    });
    return await importCompiled(output.outputText, 'transpiled');
  } catch (error) {
    failures.push('typescript compiler: ' + error);
  }
  throw new Error('Could not load ' + source + '\n' + failures.join('\n'));
}

const loaded = await loadModule(request.source);
if (typeof loaded.formatSentAt !== 'function') {
  throw new Error('sent-at.ts does not export a function named formatSentAt');
}

// Called as the Chat component calls it: the message's sent_at and nothing else.
const labels = request.values.map((value) =>
  loaded.formatSentAt(value === request.undefinedMarker ? undefined : value),
);
process.stdout.write(request.marker + JSON.stringify({ labels }) + '\n');
"""


def _find_node():
    """Path of a Node.js executable, or None. PATH first, then the usual install places."""
    candidates = [os.environ.get("NODE_BINARY"), os.environ.get("NODE")]
    candidates += [shutil.which("node"), shutil.which("nodejs")]

    patterns = [
        (ROOT / "frontend" / "node_modules" / "node" / "bin", "node"),
        (ROOT / "frontend" / "node_modules" / ".bin", "node"),
        (Path("/usr/local/bin"), "node"),
        (Path("/usr/bin"), "node"),
        (Path("/usr/bin"), "nodejs"),
        (Path("/opt/homebrew/bin"), "node"),
        (Path("/snap/bin"), "node"),
        (Path("/usr/local/lib/nodejs"), "*/bin/node"),
        (Path("/opt"), "node*/bin/node"),
    ]
    try:
        home = Path.home()
    except (RuntimeError, OSError):
        home = None
    if home is not None:
        patterns += [
            (home / ".nvm" / "versions" / "node", "*/bin/node"),
            (home / ".volta" / "bin", "node"),
            (home / ".asdf" / "shims", "node"),
            (home / ".local" / "bin", "node"),
            (home / ".local" / "share" / "fnm" / "aliases" / "default" / "bin", "node"),
        ]
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(variable):
            patterns.append((Path(os.environ[variable]) / "nodejs", "node.exe"))

    for base, pattern in patterns:
        try:
            if base.is_dir():
                candidates += [str(found) for found in sorted(base.glob(pattern), reverse=True)]
        except OSError:
            continue

    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _labels(values, *, now=NOW, time_zone="UTC"):
    """The label formatSentAt gives each value, with the clock at `now` and the user's time
    zone set to `time_zone`. All values are formatted in one process, in the given order."""
    node = _find_node()
    if node is None:
        pytest.fail(
            "Node.js ('node') was not found on PATH or in the usual install locations; it is "
            "needed to run frontend/src/app/chat/sent-at.ts. Without it this test cannot "
            "check the chat time label at all."
        )
    assert SENT_AT_SOURCE.is_file(), f"{SENT_AT_SOURCE} is missing"

    with tempfile.TemporaryDirectory() as workdir:
        work = Path(workdir)
        harness = work / "harness.mjs"
        harness.write_text(HARNESS, encoding="utf-8")
        request = work / "request.json"
        request.write_text(
            json.dumps(
                {
                    "source": str(SENT_AT_SOURCE),
                    "workdir": str(work),
                    "now": now,
                    "values": list(values),
                    "marker": MARKER,
                    "undefinedMarker": UNDEFINED,
                }
            ),
            encoding="utf-8",
        )
        env = dict(os.environ)
        env.update({"TZ": time_zone, "LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8"})

        problems = []
        # Newer Node.js loads TypeScript on its own; some 22.x releases need the flag.
        for flags in ([], ["--experimental-strip-types"]):
            completed = subprocess.run(
                [node, *flags, str(harness), str(request)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                cwd=workdir,
                timeout=120,
            )
            if completed.returncode == 0:
                for line in completed.stdout.splitlines():
                    if line.startswith(MARKER):
                        labels = json.loads(line[len(MARKER):])["labels"]
                        assert len(labels) == len(values)
                        return labels
            problems.append(
                f"node {' '.join(flags)} exited with {completed.returncode}:\n"
                f"{completed.stderr[-3000:]}"
            )
    pytest.fail("Could not run formatSentAt from sent-at.ts in Node.js.\n" + "\n".join(problems))


def _label(value, **context):
    return _labels([value], **context)[0]


def _time(hour, minute, meridiem):
    """Pattern for a 12-hour time such as '09:15 AM'. A leading zero, the kind of space before
    AM/PM and its letter case are not pinned."""
    hour_part = f"0?{hour}" if hour < 10 else str(hour)
    return rf"(?<!\d){hour_part}:{minute:02d}\s?(?i:{meridiem})(?![A-Za-z])"


def _assert_time_only(label, hour, minute, meridiem):
    assert isinstance(label, str), label
    assert re.fullmatch(_time(hour, minute, meridiem), label.strip()), (
        f"expected only the time {hour}:{minute:02d} {meridiem}, got {label!r}"
    )


def _assert_yesterday(label, hour, minute, meridiem):
    assert isinstance(label, str), label
    assert "Yesterday" in label, f"expected 'Yesterday' in {label!r}"
    assert re.search(_time(hour, minute, meridiem), label), (
        f"expected the time {hour}:{minute:02d} {meridiem} in {label!r}"
    )
    assert not re.search(r"\d{4}", label), f"expected no date in {label!r}"
    assert not any(day in label for day in WEEKDAYS), f"expected no weekday in {label!r}"


def _assert_weekday(label, weekday, hour, minute, meridiem):
    assert isinstance(label, str), label
    assert weekday in label, f"expected the weekday {weekday} in {label!r}"
    assert not any(day in label for day in WEEKDAYS if day != weekday), label
    assert "Yesterday" not in label, label
    assert re.search(_time(hour, minute, meridiem), label), (
        f"expected the time {hour}:{minute:02d} {meridiem} in {label!r}"
    )
    # No full date: no year and no month name.
    assert not re.search(r"\d{4}", label), f"expected no full date in {label!r}"
    assert "May" not in label, f"expected no full date in {label!r}"


def _assert_dated(label, day, month, year, hour, minute, meridiem):
    """Date as day, month, year in digits (product owner: 'dd:mm:yyyy hh:mm AM'); the
    separator character itself is not pinned."""
    assert isinstance(label, str), label
    assert re.search(rf"(?<!\d){day:02d}\D{month:02d}\D{year}(?!\d)", label), (
        f"expected the date {day:02d}:{month:02d}:{year} in {label!r}"
    )
    assert re.search(_time(hour, minute, meridiem), label), (
        f"expected the time {hour}:{minute:02d} {meridiem} in {label!r}"
    )
    assert "Yesterday" not in label, label


# --- AC-1: today -> time only -------------------------------------------------------------


def test_message_sent_today_shows_only_the_time():
    labels = _labels(
        [
            "2026-05-14T09:15:30.123456+00:00",
            "2026-05-14T10:05:00+00:00",
            "2026-05-14T11:59:00+00:00",
        ]
    )
    _assert_time_only(labels[0], 9, 15, "AM")
    _assert_time_only(labels[1], 10, 5, "AM")
    _assert_time_only(labels[2], 11, 59, "AM")


def test_today_is_the_calendar_day_in_the_users_time_zone():
    # 13 May 23:50 UTC is already 14 May 08:50 in Tokyo, and "now" is 14 May 09:30 there:
    # for a user in Tokyo the message was sent today.
    label = _label(
        "2026-05-13T23:50:00+00:00",
        now="2026-05-14T00:30:00+00:00",
        time_zone="Asia/Tokyo",
    )
    _assert_time_only(label, 8, 50, "AM")


# --- AC-2: yesterday -> 'Yesterday' and the time ------------------------------------------


def test_message_sent_yesterday_shows_yesterday_and_the_time():
    labels = _labels(
        [
            "2026-05-13T21:05:00+00:00",
            "2026-05-13T09:15:00.000001+00:00",
            "2026-05-13T13:40:00+00:00",
        ]
    )
    _assert_yesterday(labels[0], 9, 5, "PM")
    _assert_yesterday(labels[1], 9, 15, "AM")
    _assert_yesterday(labels[2], 1, 40, "PM")


def test_yesterday_is_the_previous_calendar_day_not_the_last_24_hours():
    # Sent 40 minutes ago, but before midnight: for a user in UTC that is yesterday.
    label = _label(
        "2026-05-13T23:50:00+00:00",
        now="2026-05-14T00:30:00+00:00",
        time_zone="UTC",
    )
    _assert_yesterday(label, 11, 50, "PM")


# --- AC-3: earlier in the last 7 days -> weekday and the time -----------------------------


def test_message_from_earlier_in_the_last_week_shows_weekday_and_time():
    labels = _labels(
        [
            "2026-05-12T09:15:00+00:00",  # 2 calendar days ago
            "2026-05-10T16:30:00+00:00",  # 4 calendar days ago
            "2026-05-08T09:15:00+00:00",  # 6 calendar days ago
        ]
    )
    _assert_weekday(labels[0], "Tuesday", 9, 15, "AM")
    _assert_weekday(labels[1], "Sunday", 4, 30, "PM")
    _assert_weekday(labels[2], "Friday", 9, 15, "AM")


# --- AC-4: older -> date and the time -----------------------------------------------------


def test_message_older_than_the_last_week_shows_date_and_time():
    labels = _labels(
        [
            "2026-05-06T09:15:00+00:00",  # 8 calendar days ago
            "2026-04-20T18:45:00+00:00",
            "2025-12-25T10:30:00+00:00",
        ]
    )
    _assert_dated(labels[0], 6, 5, 2026, 9, 15, "AM")
    _assert_dated(labels[1], 20, 4, 2026, 6, 45, "PM")
    _assert_dated(labels[2], 25, 12, 2025, 10, 30, "AM")


# --- AC-6: a session with every category --------------------------------------------------


def test_each_message_in_a_mixed_session_gets_the_label_of_its_own_age():
    session = [
        ("2025-12-25T10:30:00+00:00", lambda label: _assert_dated(label, 25, 12, 2025, 10, 30, "AM")),
        ("2026-05-14T09:15:30.123456+00:00", lambda label: _assert_time_only(label, 9, 15, "AM")),
        ("2026-05-08T09:15:00+00:00", lambda label: _assert_weekday(label, "Friday", 9, 15, "AM")),
        ("2026-05-13T21:05:00+00:00", lambda label: _assert_yesterday(label, 9, 5, "PM")),
        ("2026-05-14T11:59:00+00:00", lambda label: _assert_time_only(label, 11, 59, "AM")),
        ("2026-05-12T16:30:00+00:00", lambda label: _assert_weekday(label, "Tuesday", 4, 30, "PM")),
        ("2026-05-06T09:15:00+00:00", lambda label: _assert_dated(label, 6, 5, 2026, 9, 15, "AM")),
        ("2026-05-14T09:15:30.123456+00:00", lambda label: _assert_time_only(label, 9, 15, "AM")),
    ]
    values = [sent_at for sent_at, _ in session]

    labels = _labels(values)
    for (sent_at, check), label in zip(session, labels):
        check(label)

    # The same message gets the same label wherever it stands in the conversation.
    assert labels[1] == labels[-1]
    # Rendering the conversation in another order changes no message's label.
    assert _labels(list(reversed(values))) == list(reversed(labels))


# --- AC-5: under the new rules, nothing else about the conversation changes ---------------


def test_new_labels_stay_with_their_own_messages_and_untimed_messages_stay_unlabelled():
    # A conversation as the API returns it, all from today: timed messages (Python
    # microseconds) with an untimed and an unreadable one in between.
    values = [
        "2026-05-14T09:15:30.123456+00:00",
        UNDEFINED,
        "2026-05-14T09:17:42.654321+00:00",
        "not a date",
        "2026-05-14T09:26:05.000001+00:00",
        None,
        "",
    ]
    labels = _labels(values)

    assert len(labels) == len(values)
    # Messages without a usable time still show no time at all.
    assert [labels[1], labels[3], labels[5], labels[6]] == ["", "", "", ""]
    # Each timed message keeps its own time, in the conversation's order, in the new format.
    _assert_time_only(labels[0], 9, 15, "AM")
    _assert_time_only(labels[2], 9, 17, "AM")
    _assert_time_only(labels[4], 9, 26, "AM")
    # Microsecond precision is still read, and gives the same label as milliseconds.
    assert labels[0] == _label("2026-05-14T09:15:30.123+00:00")
