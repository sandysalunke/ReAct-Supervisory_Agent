"""Acceptance tests for the user-friendly chat message timestamps.

The label shown next to a chat message is produced by ``formatSentAt`` in
frontend/src/app/chat/sent-at.ts; the Chat component calls it with the message's
``sent_at`` only. These tests run that real function exactly that way (one argument),
with the clock frozen and the process time zone set, and check the text a user would
see. Nothing is rebuilt here: the TypeScript file of the repository is loaded as it is.

The function is TypeScript, so a JavaScript runtime is required: Node.js (also looked
for outside PATH and in Python packages that bundle it), Bun or Deno. Where none is
installed these tests fail with a message that says so, and that failure says nothing
about the criteria.
"""
import functools
import glob
import importlib.util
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

# Stands for calling formatSentAt(undefined).
UNDEFINED = "__undefined__"

# Wednesday 22 December 2021, 3 PM UTC.
NOW = "2021-12-22T15:00:00Z"

NO_RUNTIME = (
    "NO JAVASCRIPT RUNTIME: Node.js, Bun or Deno is needed to run "
    "frontend/src/app/chat/sent-at.ts and none was found. This failure is about the "
    "test environment, not about the timestamp format."
)

DRIVER = r"""
import process from 'node:process';
import { pathToFileURL } from 'node:url';
import { readFileSync, writeFileSync } from 'node:fs';
import * as nodeModule from 'node:module';
import path from 'node:path';

const [sourcePath, payloadPath] = process.argv.slice(2);
const payload = JSON.parse(readFileSync(payloadPath, 'utf8'));
const workDir = path.dirname(payloadPath);

// Freeze the clock: `new Date()` and `Date.now()` give the test's "now".
const RealDate = Date;
const frozenNow = RealDate.parse(payload.now);
class FrozenDate extends RealDate {
  constructor(...args) {
    if (args.length === 0) {
      super(frozenNow);
    } else {
      super(...args);
    }
  }
  static now() {
    return frozenNow;
  }
}
globalThis.Date = FrozenDate;

// Intl formatters called without a date also read the clock; give them the same "now".
try {
  const proto = Intl.DateTimeFormat.prototype;
  const originalParts = proto.formatToParts;
  proto.formatToParts = function (date) {
    return originalParts.call(this, date === undefined ? new RealDate(frozenNow) : date);
  };
  const descriptor = Object.getOwnPropertyDescriptor(proto, 'format');
  if (descriptor && typeof descriptor.get === 'function') {
    Object.defineProperty(proto, 'format', {
      configurable: true,
      enumerable: descriptor.enumerable,
      get() {
        const bound = descriptor.get.call(this);
        return (date) => bound(date === undefined ? new RealDate(frozenNow) : date);
      },
    });
  }
} catch (error) {
  // Not essential: only matters if the formatter is called without a date.
}

async function loadModule() {
  const errors = [];
  try {
    return await import(pathToFileURL(sourcePath).href);
  } catch (error) {
    errors.push('direct import: ' + error);
  }
  const source = readFileSync(sourcePath, 'utf8');
  if (typeof nodeModule.stripTypeScriptTypes === 'function') {
    try {
      const file = path.join(workDir, 'sent-at.stripped.mjs');
      writeFileSync(file, nodeModule.stripTypeScriptTypes(source));
      return await import(pathToFileURL(file).href);
    } catch (error) {
      errors.push('stripTypeScriptTypes: ' + error);
    }
  }
  try {
    const requireFromFrontend = nodeModule.createRequire(payload.frontendPackageJson);
    const ts = requireFromFrontend('typescript');
    const output = ts.transpileModule(source, {
      compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
    }).outputText;
    const file = path.join(workDir, 'sent-at.transpiled.mjs');
    writeFileSync(file, output);
    return await import(pathToFileURL(file).href);
  } catch (error) {
    errors.push('typescript transpile: ' + error);
  }
  console.error('COULD_NOT_LOAD sent-at.ts\n' + errors.join('\n'));
  process.exit(3);
}

const loaded = await loadModule();
const formatSentAt = loaded.formatSentAt ?? (loaded.default && loaded.default.formatSentAt);
if (typeof formatSentAt !== 'function') {
  console.error('sent-at.ts does not export a formatSentAt function');
  process.exit(4);
}

const results = payload.sentAt.map((value) => {
  const argument = value === '__undefined__' ? undefined : value;
  try {
    // Called the way the Chat component calls it: with the message's sent_at only.
    const label = formatSentAt(argument);
    return typeof label === 'string' ? { label } : { error: 'returned a ' + typeof label };
  } catch (error) {
    return { error: String(error) };
  }
});
process.stdout.write('RESULT ' + JSON.stringify(results) + '\n');
"""


def _package_dir(name):
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError, AttributeError):
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        return Path(list(spec.submodule_search_locations)[0])
    if spec.origin:
        return Path(spec.origin).parent
    return None


@functools.lru_cache(maxsize=1)
def _runtimes():
    """JavaScript runtimes that start on this machine, as (kind, executable), best first."""
    home = Path.home()
    offered = []

    def offer(kind, path):
        if not path:
            return
        path = str(path)
        if (kind, path) in offered:
            return
        if os.path.isfile(path) and os.access(path, os.X_OK):
            offered.append((kind, path))

    for variable in ("NODE_BINARY", "NODE", "NODE_EXECUTABLE"):
        offer("node", os.environ.get(variable))
    for name in ("node", "nodejs"):
        offer("node", shutil.which(name))

    # Python packages that ship a Node.js binary.
    for package in ("nodejs_wheel", "nodejs", "playwright"):
        directory = _package_dir(package)
        if directory is None:
            continue
        for relative in (
            "bin/node",
            "node",
            "node.exe",
            "bin/node.exe",
            "driver/node",
            "driver/node.exe",
        ):
            offer("node", directory / relative)

    patterns = [
        "/usr/local/bin/node",
        "/usr/bin/node",
        "/usr/bin/nodejs",
        "/opt/homebrew/bin/node",
        "/snap/bin/node",
        "/usr/local/n/versions/node/*/bin/node",
        "/usr/local/lib/nodejs/*/bin/node",
        "/opt/node*/bin/node",
        "/opt/nodejs*/bin/node",
        str(home / ".nvm/versions/node/*/bin/node"),
        "/usr/local/nvm/versions/node/*/bin/node",
        "/usr/local/share/nvm/versions/node/*/bin/node",
        str(home / ".volta/bin/node"),
        str(home / ".local/share/fnm/node-versions/*/installation/bin/node"),
        str(home / ".fnm/node-versions/*/installation/bin/node"),
        str(home / ".asdf/installs/nodejs/*/bin/node"),
        str(home / ".local/share/mise/installs/node/*/bin/node"),
        str(home / ".local/bin/node"),
        str(ROOT / "frontend/node_modules/.bin/node"),
        str(ROOT / "frontend/node_modules/node/bin/node"),
        "C:/Program Files/nodejs/node.exe",
        "C:/Program Files (x86)/nodejs/node.exe",
    ]
    for pattern in patterns:
        for match in sorted(glob.glob(pattern), reverse=True):
            offer("node", match)

    offer("bun", shutil.which("bun"))
    offer("bun", home / ".bun/bin/bun")
    offer("deno", shutil.which("deno"))
    offer("deno", home / ".deno/bin/deno")

    working = []
    for kind, executable in offered:
        try:
            check = subprocess.run(
                [executable, "--version"], capture_output=True, timeout=60
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if check.returncode == 0:
            working.append((kind, executable))
    return tuple(working)


def _commands(kind, executable, arguments):
    if kind == "bun":
        return [[executable, *arguments]]
    if kind == "deno":
        return [[executable, "run", "-A", *arguments]]
    # Older Node versions need the flag to read TypeScript; others reject or ignore it.
    return [
        [executable, "--experimental-strip-types", *arguments],
        [executable, *arguments],
    ]


def _labels(now, sent_at_values, time_zone="UTC"):
    """What the chat shows for each sent_at, in order, at the moment `now` for a user whose
    browser is in `time_zone`. All values are formatted in one process, like one chat
    session. Whitespace is normalised to plain single spaces."""
    assert SENT_AT_SOURCE.is_file(), f"{SENT_AT_SOURCE} is missing"
    runtimes = _runtimes()
    if not runtimes:
        pytest.fail(NO_RUNTIME)

    results = None
    problems = []
    with tempfile.TemporaryDirectory() as work_dir:
        driver = Path(work_dir) / "driver.mjs"
        driver.write_text(DRIVER, encoding="utf-8")
        payload = Path(work_dir) / "payload.json"
        payload.write_text(
            json.dumps(
                {
                    "now": now,
                    "sentAt": list(sent_at_values),
                    "frontendPackageJson": str(ROOT / "frontend" / "package.json"),
                }
            ),
            encoding="utf-8",
        )
        env = dict(os.environ, TZ=time_zone)
        arguments = [str(driver), str(SENT_AT_SOURCE), str(payload)]
        for kind, executable in runtimes:
            for command in _commands(kind, executable, arguments):
                try:
                    process = subprocess.run(
                        command,
                        capture_output=True,
                        encoding="utf-8",
                        errors="replace",
                        env=env,
                        timeout=180,
                    )
                except (OSError, subprocess.SubprocessError) as error:
                    problems.append(f"{executable}: {error}")
                    continue
                result_lines = [
                    line
                    for line in (process.stdout or "").splitlines()
                    if line.startswith("RESULT ")
                ]
                if process.returncode == 0 and result_lines:
                    results = json.loads(result_lines[-1][len("RESULT "):])
                    break
                problems.append(
                    f"{' '.join(command[:2])} (exit code {process.returncode}):\n"
                    f"{process.stderr}\n{process.stdout}"
                )
            if results is not None:
                break

    if results is None:
        pytest.fail(
            "Could not run formatSentAt from sent-at.ts with the JavaScript runtime(s) "
            "found:\n" + "\n".join(problems)
        )
    assert len(results) == len(sent_at_values)

    labels = []
    for value, result in zip(sent_at_values, results):
        if "error" in result:
            pytest.fail(f"formatSentAt({value!r}) did not return a label: {result['error']}")
        labels.append(re.sub(r"\s+", " ", result["label"]).strip())
    return labels


# --- AC-1: today -> time only ---------------------------------------------------------


def test_message_from_today_shows_time_only():
    assert _labels(NOW, ["2021-12-22T10:10:00+00:00"]) == ["10:10 AM"]


def test_today_messages_use_a_12_hour_clock_with_am_pm():
    # Late in the evening of the 22nd; the API writes microseconds.
    labels = _labels(
        "2021-12-22T23:50:00Z",
        [
            "2021-12-22T10:10:30.123456+00:00",
            "2021-12-22T12:30:00.000001+00:00",
            "2021-12-22T22:45:59.999999+00:00",
        ],
    )
    assert labels == ["10:10 AM", "12:30 PM", "10:45 PM"]


def test_today_is_decided_in_the_users_local_time_zone():
    # For a user in Los Angeles it is 6 PM on 21 December, and the message was sent at
    # 10:10 AM the same local day, although in UTC the date has already changed.
    labels = _labels(
        "2021-12-22T02:00:00Z",
        ["2021-12-21T18:10:00+00:00"],
        time_zone="America/Los_Angeles",
    )
    assert labels == ["10:10 AM"]


# --- AC-2: previous calendar day -> 'Yesterday, <time>' -------------------------------


def test_message_from_yesterday_shows_yesterday_and_time():
    assert _labels(NOW, ["2021-12-21T10:10:00+00:00"]) == ["Yesterday, 10:10 AM"]


def test_yesterday_means_the_previous_calendar_day_not_the_last_24_hours():
    # Sent 45 minutes ago, but before midnight: that is yesterday.
    assert _labels("2021-12-22T00:30:00Z", ["2021-12-21T23:45:00+00:00"]) == [
        "Yesterday, 11:45 PM"
    ]
    # Sent more than 24 hours ago, but on the previous calendar day: still yesterday.
    # A message from the current day keeps the time-only form.
    assert _labels(
        "2021-12-22T23:50:00Z",
        ["2021-12-21T10:10:00+00:00", "2021-12-22T10:10:00+00:00"],
    ) == ["Yesterday, 10:10 AM", "10:10 AM"]
    # The previous calendar day can be the last day of the previous month.
    assert _labels("2021-12-01T15:00:00Z", ["2021-11-30T10:10:00+00:00"]) == [
        "Yesterday, 10:10 AM"
    ]


def test_yesterday_is_decided_in_the_users_local_time_zone():
    # For a user in Tokyo it is 1 AM on 23 December; the message was sent at 10:10 AM on
    # 22 December local time, although both moments are on the same UTC date.
    labels = _labels(
        "2021-12-22T16:00:00Z",
        ["2021-12-22T01:10:00+00:00"],
        time_zone="Asia/Tokyo",
    )
    assert labels == ["Yesterday, 10:10 AM"]


# --- AC-3: older than yesterday, within the last 6 days -> weekday and time ------------


def test_message_from_two_days_ago_shows_weekday_and_time():
    # Friday 17 December; the message is from Wednesday 15 December.
    assert _labels("2021-12-17T15:00:00Z", ["2021-12-15T10:10:00+00:00"]) == [
        "Wednesday, 10:10 AM"
    ]


def test_each_day_between_two_and_five_days_ago_shows_its_own_weekday():
    labels = _labels(
        NOW,
        [
            "2021-12-20T10:10:00+00:00",
            "2021-12-19T10:10:00+00:00",
            "2021-12-18T22:45:00+00:00",
            "2021-12-17T12:30:00+00:00",
        ],
    )
    assert labels == [
        "Monday, 10:10 AM",
        "Sunday, 10:10 AM",
        "Saturday, 10:45 PM",
        "Friday, 12:30 PM",
    ]


def test_message_from_six_days_ago_still_shows_weekday_and_time():
    # Wednesday 22 December, 9 AM. The message is from Thursday 16 December 10:10 AM:
    # six calendar days back and less than six full days ago.
    assert _labels("2021-12-22T09:00:00Z", ["2021-12-16T10:10:00+00:00"]) == [
        "Thursday, 10:10 AM"
    ]


# --- AC-4: older than 6 days, in the current month -> weekday, date and time -----------


def test_message_older_than_six_days_in_current_month_shows_weekday_date_and_time():
    assert _labels(NOW, ["2021-12-15T10:10:00+00:00"]) == ["Wednesday, 15 December 10:10 AM"]


def test_older_messages_in_the_current_month_each_show_their_own_weekday_and_date():
    assert _labels(NOW, ["2021-12-10T22:45:00+00:00"]) == ["Friday, 10 December 10:45 PM"]
    # Friday 31 December, noon.
    labels = _labels(
        "2021-12-31T12:00:00Z",
        ["2021-12-13T11:45:00+00:00", "2021-12-24T10:10:00+00:00"],
    )
    assert labels == ["Monday, 13 December 11:45 AM", "Friday, 24 December 10:10 AM"]


# --- AC-6: every message gets the format of its own age --------------------------------

MIXED_SESSION = [
    ("2021-12-10T22:45:00.000001+00:00", "Friday, 10 December 10:45 PM"),
    ("2021-12-15T10:10:30.123456+00:00", "Wednesday, 15 December 10:10 AM"),
    ("2021-12-20T10:10:00.500000+00:00", "Monday, 10:10 AM"),
    ("2021-12-21T11:45:00.000000+00:00", "Yesterday, 11:45 AM"),
    ("2021-12-22T10:10:00.654321+00:00", "10:10 AM"),
    ("2021-12-22T12:30:00.000001+00:00", "12:30 PM"),
]


def test_session_with_mixed_ages_formats_each_message_by_its_own_age():
    labels = _labels(NOW, [sent_at for sent_at, _ in MIXED_SESSION])
    assert labels == [expected for _, expected in MIXED_SESSION]


def test_label_of_a_message_does_not_depend_on_the_messages_around_it():
    # Newest first, with messages without a usable time in between (they still get no
    # label) and the oldest repeated at the end.
    newest_first = list(reversed(MIXED_SESSION))
    values = [sent_at for sent_at, _ in newest_first]
    expected = [label for _, label in newest_first]
    for unusable in (None, UNDEFINED, "not a date"):
        values.insert(3, unusable)
        expected.insert(3, "")
    values.append(MIXED_SESSION[0][0])
    expected.append(MIXED_SESSION[0][1])
    assert _labels(NOW, values) == expected
