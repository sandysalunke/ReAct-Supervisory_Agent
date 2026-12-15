import { formatSentAt } from './sent-at';

/** Wednesday 22 December 2021, 6 PM in UTC. */
const NOW = new Date('2021-12-22T18:00:00Z');

describe('formatSentAt', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('shows only the time for a message sent today', () => {
    expect(formatSentAt('2021-12-22T10:10:00+00:00', NOW, 'UTC')).toBe('10:10 AM');
    // Also later the same day than `now`.
    expect(formatSentAt('2021-12-22T23:59:00+00:00', NOW, 'UTC')).toBe('11:59 PM');
  });

  it('writes a 12-hour clock with no leading zero on the hour and two-digit minutes', () => {
    expect(formatSentAt('2021-12-22T00:05:00+00:00', NOW, 'UTC')).toBe('12:05 AM');
    expect(formatSentAt('2021-12-22T09:00:00+00:00', NOW, 'UTC')).toBe('9:00 AM');
    expect(formatSentAt('2021-12-22T12:00:00+00:00', NOW, 'UTC')).toBe('12:00 PM');
    expect(formatSentAt('2021-12-22T15:07:00+00:00', NOW, 'UTC')).toBe('3:07 PM');
  });

  it('shows "Yesterday" and the time for a message sent the day before', () => {
    expect(formatSentAt('2021-12-21T10:10:00+00:00', NOW, 'UTC')).toBe('Yesterday, 10:10 AM');
  });

  it('counts calendar days, not periods of 24 hours', () => {
    const justAfterMidnight = new Date('2021-12-22T00:01:00Z');
    // Two minutes earlier, but on the previous day.
    expect(formatSentAt('2021-12-21T23:59:00+00:00', justAfterMidnight, 'UTC')).toBe(
      'Yesterday, 11:59 PM',
    );
    // More than 24 hours earlier, but still the previous day.
    expect(formatSentAt('2021-12-21T00:00:00+00:00', NOW, 'UTC')).toBe('Yesterday, 12:00 AM');
  });

  it('shows the weekday and the time for a message sent 2 to 6 days ago', () => {
    expect(formatSentAt('2021-12-20T10:10:00+00:00', NOW, 'UTC')).toBe('Monday, 10:10 AM');
    expect(formatSentAt('2021-12-18T10:10:00+00:00', NOW, 'UTC')).toBe('Saturday, 10:10 AM');
    expect(formatSentAt('2021-12-16T10:10:00+00:00', NOW, 'UTC')).toBe('Thursday, 10:10 AM');
  });

  it('shows the weekday for 2 to 6 days ago even when that is in the previous month', () => {
    const secondOfDecember = new Date('2021-12-02T18:00:00Z');
    expect(formatSentAt('2021-11-29T10:10:00+00:00', secondOfDecember, 'UTC')).toBe(
      'Monday, 10:10 AM',
    );
  });

  it('shows the weekday, date and time for a message sent 7 or more days ago', () => {
    expect(formatSentAt('2021-12-15T10:10:00+00:00', NOW, 'UTC')).toBe(
      'Wednesday, 15 December 10:10 AM',
    );
    expect(formatSentAt('2021-12-01T10:10:00+00:00', NOW, 'UTC')).toBe(
      'Wednesday, 1 December 10:10 AM',
    );
  });

  it('uses the same weekday, date and time format outside the current month', () => {
    expect(formatSentAt('2021-11-30T10:10:00+00:00', NOW, 'UTC')).toBe(
      'Tuesday, 30 November 10:10 AM',
    );
    expect(formatSentAt('2020-12-22T10:10:00+00:00', NOW, 'UTC')).toBe(
      'Tuesday, 22 December 10:10 AM',
    );
  });

  it('shows the full format for a time after today, so a fast clock is not mislabelled', () => {
    expect(formatSentAt('2021-12-23T10:10:00+00:00', NOW, 'UTC')).toBe(
      'Thursday, 23 December 10:10 AM',
    );
  });

  it('decides the day and the time in the requested time zone', () => {
    // 3:30 PM on the 21st in UTC is 12:30 AM on the 22nd in Tokyo.
    const sentAt = '2021-12-21T15:30:00+00:00';
    const now = new Date('2021-12-22T01:00:00Z');
    expect(formatSentAt(sentAt, now, 'UTC')).toBe('Yesterday, 3:30 PM');
    expect(formatSentAt(sentAt, now, 'Asia/Tokyo')).toBe('12:30 AM');

    // 4:30 AM on the 22nd in UTC is 11:30 PM on the 21st in New York.
    const early = '2021-12-22T04:30:00+00:00';
    const afternoon = new Date('2021-12-22T15:00:00Z');
    expect(formatSentAt(early, afternoon, 'UTC')).toBe('4:30 AM');
    expect(formatSentAt(early, afternoon, 'America/New_York')).toBe('Yesterday, 11:30 PM');
  });

  it('counts the days correctly across a daylight-saving change', () => {
    // New York left daylight-saving time on Sunday 7 November 2021.
    const monday = new Date('2021-11-08T17:00:00Z');
    expect(formatSentAt('2021-11-06T16:00:00+00:00', monday, 'America/New_York')).toBe(
      'Saturday, 12:00 PM',
    );
  });

  it('reads the microsecond precision that Python writes', () => {
    const fromPython = formatSentAt('2021-12-22T09:15:30.123456+00:00', NOW, 'UTC');
    expect(fromPython).toBe('9:15 AM');
    expect(fromPython).toBe(formatSentAt('2021-12-22T09:15:30.123+00:00', NOW, 'UTC'));
  });

  it('uses the browser time zone by default', () => {
    // Local-time constructors, so the result is the same in whatever zone the tests run.
    const now = new Date(2021, 11, 22, 18, 0);
    expect(formatSentAt(new Date(2021, 11, 22, 10, 10).toISOString(), now)).toBe('10:10 AM');
    expect(formatSentAt(new Date(2021, 11, 21, 23, 45).toISOString(), now)).toBe(
      'Yesterday, 11:45 PM',
    );
    // The cached formatters give the same answer on later calls.
    expect(formatSentAt(new Date(2021, 11, 22, 10, 10).toISOString(), now)).toBe('10:10 AM');
  });

  it('uses the current time by default', () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date(2021, 11, 22, 18, 0));
    const sentAt = new Date(2021, 11, 21, 10, 10).toISOString();
    expect(formatSentAt(sentAt)).toBe('Yesterday, 10:10 AM');

    vi.setSystemTime(new Date(2021, 11, 24, 18, 0));
    expect(formatSentAt(sentAt)).toBe('Tuesday, 10:10 AM');
  });

  it('returns an empty string when there is no usable value', () => {
    expect(formatSentAt(undefined)).toBe('');
    expect(formatSentAt(null)).toBe('');
    expect(formatSentAt('')).toBe('');
    expect(formatSentAt('not a date')).toBe('');
    expect(formatSentAt('not a date', NOW, 'UTC')).toBe('');
  });

  it('shows the full format when the current time is not usable', () => {
    expect(formatSentAt('2021-12-22T10:10:00+00:00', new Date(NaN), 'UTC')).toBe(
      'Wednesday, 22 December 10:10 AM',
    );
  });
});
