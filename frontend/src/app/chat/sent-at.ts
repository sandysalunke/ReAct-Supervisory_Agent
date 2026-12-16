/** The labels are always in English with a 12-hour clock, whatever the browser's locale. */
const LOCALE = 'en-US';

const MS_PER_DAY = 86_400_000;

interface Formatters {
  /** Numeric year, month and day, to count calendar days. */
  day: Intl.DateTimeFormat;
  /** The weekday, month, day and time that the label is built from. */
  label: Intl.DateTimeFormat;
}

/** One pair per time zone ('' is the browser's zone). Built on first use and reused. */
const formatters = new Map<string, Formatters>();

function formattersFor(timeZone: string | undefined): Formatters {
  const key = timeZone ?? '';
  let cached = formatters.get(key);
  if (!cached) {
    cached = {
      day: new Intl.DateTimeFormat(LOCALE, {
        timeZone,
        year: 'numeric',
        month: 'numeric',
        day: 'numeric',
      }),
      label: new Intl.DateTimeFormat(LOCALE, {
        timeZone,
        weekday: 'long',
        month: 'long',
        day: 'numeric',
        hour: 'numeric',
        minute: '2-digit',
        hourCycle: 'h12',
      }),
    };
    formatters.set(key, cached);
  }
  return cached;
}

function partsOf(formatter: Intl.DateTimeFormat, date: Date): Record<string, string> {
  const parts: Record<string, string> = {};
  for (const part of formatter.formatToParts(date)) {
    parts[part.type] = part.value;
  }
  return parts;
}

/** The calendar day of `date` in the formatter's time zone, as a whole number of days. */
function dayNumber(formatter: Intl.DateTimeFormat, date: Date): number {
  const parts = partsOf(formatter, date);
  const utc = Date.UTC(Number(parts['year']), Number(parts['month']) - 1, Number(parts['day']));
  return utc / MS_PER_DAY;
}

/**
 * Formats a message's `sent_at` (ISO-8601, as the chat API returns it) as a label that depends
 * on how many calendar days before `now` the message was sent, counted in `timeZone`:
 *
 * - the same day: `10:10 AM`
 * - the day before: `Yesterday, 10:10 AM`
 * - 2 to 6 days before: `Wednesday, 10:10 AM`
 * - 7 or more days before, in this month or an earlier one: `Wednesday, 15 December 10:10 AM`
 *
 * A time after today (the server's clock can be ahead of the browser's) gets the last, full
 * format. The label is always in English with a 12-hour clock. Without `timeZone` it follows
 * the browser's time zone. Returns an empty string when there is no value or it is not a date,
 * so nothing is shown.
 */
export function formatSentAt(
  sentAt: string | null | undefined,
  now: Date = new Date(),
  timeZone?: string,
): string {
  if (!sentAt) {
    return '';
  }

  // Python writes microseconds; the ECMAScript date format only promises milliseconds.
  const date = new Date(sentAt.replace(/(:\d{2}\.\d{3})\d+/, '$1'));
  if (Number.isNaN(date.getTime())) {
    return '';
  }

  const { day, label } = formattersFor(timeZone);
  // The parts are joined by hand: the separators that format() writes differ between browsers.
  const parts = partsOf(label, date);
  const minute = parts['minute'].padStart(2, '0');
  const time = `${Number(parts['hour'])}:${minute} ${parts['dayPeriod'].toUpperCase()}`;

  // Without a usable `now` the age is unknown (NaN), which gives the full format.
  const daysAgo = Number.isNaN(now.getTime()) ? NaN : dayNumber(day, now) - dayNumber(day, date);
  if (daysAgo === 0) {
    return time;
  }
  if (daysAgo === 1) {
    return `Yesterday, ${time}`;
  }
  if (daysAgo >= 2 && daysAgo <= 6) {
    return `${parts['weekday']}, ${time}`;
  }
  return `${parts['weekday']}, ${parts['day']} ${parts['month']} ${time}`;
}
