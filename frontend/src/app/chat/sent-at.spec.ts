import { formatSentAt } from './sent-at';

describe('formatSentAt', () => {
  // Thursday 14 May 2026, midday in UTC.
  const NOW = new Date('2026-05-14T12:00:00Z');
  const UTC = { now: NOW, timeZone: 'UTC' };

  afterEach(() => {
    vi.useRealTimers();
  });

  it('shows only the time for a message sent today', () => {
    expect(formatSentAt('2026-05-14T09:15:30+00:00', UTC)).toBe('09:15 AM');
    expect(formatSentAt('2026-05-14T13:05:00+00:00', UTC)).toBe('01:05 PM');
    // The first minute of the day, and a time later today than `now`.
    expect(formatSentAt('2026-05-14T00:00:00+00:00', UTC)).toBe('12:00 AM');
    expect(formatSentAt('2026-05-14T23:59:59+00:00', UTC)).toBe('11:59 PM');
  });

  it('writes the time as a two-digit 12-hour clock with a plain space before AM or PM', () => {
    expect(formatSentAt('2026-05-14T00:30:00+00:00', UTC)).toBe('12:30 AM');
    expect(formatSentAt('2026-05-14T01:02:00+00:00', UTC)).toBe('01:02 AM');
    expect(formatSentAt('2026-05-14T11:59:00+00:00', UTC)).toBe('11:59 AM');
    expect(formatSentAt('2026-05-14T12:30:00+00:00', UTC)).toBe('12:30 PM');
    expect(formatSentAt('2026-05-14T22:20:00+00:00', UTC)).toBe('10:20 PM');
  });

  it('shows Yesterday and the time for a message sent on the previous calendar day', () => {
    expect(formatSentAt('2026-05-13T21:05:00+00:00', UTC)).toBe('Yesterday 09:05 PM');
    // The whole previous day counts, however many hours ago it was.
    expect(formatSentAt('2026-05-13T00:00:00+00:00', UTC)).toBe('Yesterday 12:00 AM');
    expect(formatSentAt('2026-05-13T23:59:59+00:00', UTC)).toBe('Yesterday 11:59 PM');
  });

  it('shows the weekday and the time for a message sent two to six calendar days ago', () => {
    expect(formatSentAt('2026-05-12T09:15:00+00:00', UTC)).toBe('Tuesday 09:15 AM');
    expect(formatSentAt('2026-05-11T09:15:00+00:00', UTC)).toBe('Monday 09:15 AM');
    expect(formatSentAt('2026-05-10T09:15:00+00:00', UTC)).toBe('Sunday 09:15 AM');
    expect(formatSentAt('2026-05-09T09:15:00+00:00', UTC)).toBe('Saturday 09:15 AM');
    expect(formatSentAt('2026-05-08T09:15:00+00:00', UTC)).toBe('Friday 09:15 AM');
    expect(formatSentAt('2026-05-08T00:00:00+00:00', UTC)).toBe('Friday 12:00 AM');
  });

  it('shows the date and the time for a message sent seven or more calendar days ago', () => {
    // Seven days ago has the same weekday name as today, so it gets the date.
    expect(formatSentAt('2026-05-07T09:15:00+00:00', UTC)).toBe('07:05:2026 09:15 AM');
    expect(formatSentAt('2026-05-07T23:59:59+00:00', UTC)).toBe('07:05:2026 11:59 PM');
    expect(formatSentAt('2026-05-06T18:45:00+00:00', UTC)).toBe('06:05:2026 06:45 PM');
    expect(formatSentAt('2025-12-31T23:59:00+00:00', UTC)).toBe('31:12:2025 11:59 PM');
  });

  it('counts calendar days, not 24-hour periods', () => {
    const justAfterMidnight = { now: new Date('2026-05-14T00:05:00Z'), timeZone: 'UTC' };
    // Ten minutes ago, but on the previous day.
    expect(formatSentAt('2026-05-13T23:55:00+00:00', justAfterMidnight)).toBe('Yesterday 11:55 PM');
    // Less than 7 x 24 hours ago, but seven calendar days back.
    expect(formatSentAt('2026-05-07T00:10:00+00:00', justAfterMidnight)).toBe(
      '07:05:2026 12:10 AM',
    );

    const justBeforeMidnight = { now: new Date('2026-05-14T23:59:00Z'), timeZone: 'UTC' };
    // Nearly 7 x 24 hours ago, but six calendar days back.
    expect(formatSentAt('2026-05-08T00:00:00+00:00', justBeforeMidnight)).toBe('Friday 12:00 AM');
    expect(formatSentAt('2026-05-14T00:00:00+00:00', justBeforeMidnight)).toBe('12:00 AM');
  });

  it('shows the date and the time for a message dated on a later day than now', () => {
    expect(formatSentAt('2026-05-15T00:00:00+00:00', UTC)).toBe('15:05:2026 12:00 AM');
    expect(formatSentAt('2026-05-21T09:15:00+00:00', UTC)).toBe('21:05:2026 09:15 AM');
  });

  it('reads the day and the time of the message in the requested time zone', () => {
    const sentAt = '2026-05-13T15:30:00+00:00';
    expect(formatSentAt(sentAt, UTC)).toBe('Yesterday 03:30 PM');
    // In Tokyo it is already 00:30 on the 14th, the same day as `now` there.
    expect(formatSentAt(sentAt, { now: NOW, timeZone: 'Asia/Tokyo' })).toBe('12:30 AM');
  });

  it('reads the current day in the requested time zone', () => {
    const now = new Date('2026-05-14T16:00:00Z');
    const sentAt = '2026-05-14T09:15:00+00:00';
    expect(formatSentAt(sentAt, { now, timeZone: 'UTC' })).toBe('09:15 AM');
    // In Tokyo `now` is 01:00 on the 15th and the message was sent at 18:15 on the 14th.
    expect(formatSentAt(sentAt, { now, timeZone: 'Asia/Tokyo' })).toBe('Yesterday 06:15 PM');
  });

  it('counts calendar days across a daylight saving change', () => {
    // New York moved its clocks forward on 8 March 2026, so that day had 23 hours.
    const newYork = { now: new Date('2026-03-09T04:30:00Z'), timeZone: 'America/New_York' };
    // 00:15 on the 8th local time, 23 hours 15 minutes before `now`.
    expect(formatSentAt('2026-03-08T05:15:00+00:00', newYork)).toBe('Yesterday 12:15 AM');
    // 23:45 on the 7th local time, under 24 hours before `now` but two calendar days back.
    expect(formatSentAt('2026-03-08T04:45:00+00:00', newYork)).toBe('Saturday 11:45 PM');
  });

  it('accepts a value written with another UTC offset', () => {
    expect(formatSentAt('2026-05-14T11:15:30+02:00', UTC)).toBe('09:15 AM');
    expect(formatSentAt('2026-05-14T09:15:30Z', UTC)).toBe('09:15 AM');
  });

  it('reads the microsecond precision that Python writes', () => {
    const fromPython = formatSentAt('2026-05-14T09:15:30.123456+00:00', UTC);
    expect(fromPython).toBe('09:15 AM');
    expect(fromPython).toBe(formatSentAt('2026-05-14T09:15:30.123+00:00', UTC));
    expect(formatSentAt('2026-05-07T09:15:30.123456+00:00', UTC)).toBe('07:05:2026 09:15 AM');
  });

  it('uses the current time and the browser time zone by default', () => {
    const twoDigits = (value: number) => String(value).padStart(2, '0');
    const localTime = (date: Date) =>
      `${twoDigits(date.getHours() % 12 || 12)}:${twoDigits(date.getMinutes())} ` +
      (date.getHours() < 12 ? 'AM' : 'PM');

    // Local times, so the expected labels hold in whatever zone the tests run in.
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date(2026, 4, 14, 12, 0, 0));

    const today = new Date(2026, 4, 14, 9, 15, 30);
    expect(formatSentAt(today.toISOString())).toBe(localTime(today));
    expect(formatSentAt(today.toISOString())).toBe('09:15 AM');
    // The cached formatter gives the same answer on later calls.
    expect(formatSentAt(today.toISOString())).toBe('09:15 AM');

    expect(formatSentAt(new Date(2026, 4, 13, 21, 5).toISOString())).toBe('Yesterday 09:05 PM');
    expect(formatSentAt(new Date(2026, 4, 8, 9, 15).toISOString())).toBe('Friday 09:15 AM');
    expect(formatSentAt(new Date(2026, 4, 7, 9, 15).toISOString())).toBe('07:05:2026 09:15 AM');

    // The label follows the clock: a week later the same message shows its date.
    vi.setSystemTime(new Date(2026, 4, 21, 12, 0, 0));
    expect(formatSentAt(today.toISOString())).toBe('14:05:2026 09:15 AM');
  });

  it('never puts a date, a weekday or a special space in the label for today', () => {
    expect(formatSentAt('2026-05-14T09:15:30+00:00', UTC)).toMatch(/^\d{2}:\d{2} (AM|PM)$/);
  });

  it('returns an empty string when there is no usable value', () => {
    expect(formatSentAt(undefined)).toBe('');
    expect(formatSentAt(null)).toBe('');
    expect(formatSentAt('')).toBe('');
    expect(formatSentAt('not a date')).toBe('');
    expect(formatSentAt('not a date', UTC)).toBe('');
    expect(formatSentAt(undefined, UTC)).toBe('');
  });
});
