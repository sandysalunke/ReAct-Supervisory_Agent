/**
 * The calendar fields of a moment, read in one time zone. The output format is fixed, so the
 * fields are always read with English weekday names and a 24-hour clock, whatever the browser
 * locale; the 12-hour time is built from them in `formatTime`.
 */
const PART_OPTIONS: Intl.DateTimeFormatOptions = {
  weekday: 'long',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  hourCycle: 'h23',
};

/** Separator between day, month and year of the full date: `dd:mm:yyyy`. */
const DATE_SEPARATOR = ':';

const MS_PER_DAY = 86_400_000;

/** A message this many calendar days old, or older, is shown with its full date. */
const FULL_DATE_FROM_DAYS = 7;

export interface SentAtOptions {
  /** The moment the age of the message is measured from. Defaults to the current time. */
  now?: Date;
  /** IANA time zone whose calendar days decide the label. Defaults to the browser's zone. */
  timeZone?: string;
}

interface CalendarParts {
  year: number;
  month: number;
  day: number;
  weekday: string;
  hour: number;
  minute: number;
}

/** Browser time zone. Built on first use and reused for every message. */
let defaultFormatter: Intl.DateTimeFormat | undefined;

function partsFormatter(timeZone: string | undefined): Intl.DateTimeFormat {
  if (timeZone === undefined) {
    defaultFormatter ??= new Intl.DateTimeFormat('en-US', PART_OPTIONS);
    return defaultFormatter;
  }
  return new Intl.DateTimeFormat('en-US', { ...PART_OPTIONS, timeZone });
}

function calendarParts(formatter: Intl.DateTimeFormat, date: Date): CalendarParts {
  const parts: CalendarParts = { year: 0, month: 0, day: 0, weekday: '', hour: 0, minute: 0 };
  for (const { type, value } of formatter.formatToParts(date)) {
    switch (type) {
      case 'year':
        parts.year = Number(value);
        break;
      case 'month':
        parts.month = Number(value);
        break;
      case 'day':
        parts.day = Number(value);
        break;
      case 'weekday':
        parts.weekday = value;
        break;
      case 'hour':
        // Some engines write midnight as 24 on a 24-hour clock.
        parts.hour = Number(value) % 24;
        break;
      case 'minute':
        parts.minute = Number(value);
        break;
    }
  }
  return parts;
}

function twoDigits(value: number): string {
  return String(value).padStart(2, '0');
}

/** `hh:mm AM`: two-digit 12-hour clock, a plain space, upper-case AM or PM. */
function formatTime(parts: CalendarParts): string {
  const hour = parts.hour % 12 || 12;
  const period = parts.hour < 12 ? 'AM' : 'PM';
  return `${twoDigits(hour)}:${twoDigits(parts.minute)} ${period}`;
}

/** `dd:mm:yyyy`. */
function formatDate(parts: CalendarParts): string {
  const year = String(parts.year).padStart(4, '0');
  return [twoDigits(parts.day), twoDigits(parts.month), year].join(DATE_SEPARATOR);
}

/** Whole calendar days from `earlier` to `later`; negative when `earlier` is the later day. */
function calendarDaysBetween(earlier: CalendarParts, later: CalendarParts): number {
  const earlierDay = Date.UTC(earlier.year, earlier.month - 1, earlier.day);
  const laterDay = Date.UTC(later.year, later.month - 1, later.day);
  return Math.round((laterDay - earlierDay) / MS_PER_DAY);
}

/**
 * Formats a message's `sent_at` (ISO-8601, as the chat API returns it) as a label that depends
 * on how many calendar days ago the message was sent, counted in the user's time zone:
 *
 * - today: the time, `09:15 AM`
 * - yesterday: `Yesterday 09:15 AM`
 * - two to six days ago: the weekday and the time, `Friday 09:15 AM`
 * - seven or more days ago: the date and the time, `07:05:2026 09:15 AM`
 *
 * A message dated on a later day than `now` (clock skew) also gets the date and the time.
 * Without options it uses the current time and the browser's time zone.
 * Returns an empty string when there is no value or it is not a date, so nothing is shown.
 */
export function formatSentAt(sentAt: string | null | undefined, options?: SentAtOptions): string {
  if (!sentAt) {
    return '';
  }

  // Python writes microseconds; the ECMAScript date format only promises milliseconds.
  const date = new Date(sentAt.replace(/(:\d{2}\.\d{3})\d+/, '$1'));
  if (Number.isNaN(date.getTime())) {
    return '';
  }

  const formatter = partsFormatter(options?.timeZone);
  const sent = calendarParts(formatter, date);
  const time = formatTime(sent);

  const now = options?.now ?? new Date();
  // Without a usable `now` the age is unknown, so the full date is shown.
  const daysAgo = Number.isNaN(now.getTime())
    ? Number.NaN
    : calendarDaysBetween(sent, calendarParts(formatter, now));

  if (daysAgo === 0) {
    return time;
  }
  if (daysAgo === 1) {
    return `Yesterday ${time}`;
  }
  if (daysAgo > 1 && daysAgo < FULL_DATE_FROM_DAYS) {
    return `${sent.weekday} ${time}`;
  }
  return `${formatDate(sent)} ${time}`;
}
