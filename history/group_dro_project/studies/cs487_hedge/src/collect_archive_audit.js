// Archive audit of the weekly CFTC reports (Traders in Financial Futures, futures only).
//
// cftc.gov refuses scripted requests, so this runs inside a browser tab that is
// already on https://www.cftc.gov (same origin). Paste it into the page's console
// or run it through a browser automation tool. It fetches each weekly report file,
// and for each one records:
//   - the HTTP status and the Last-Modified header (UTC, compact form),
//   - whether the file's "Positions as of" date equals the report date,
//   - the first 8 hex characters of SHA-256("long|short") for Leveraged Funds in
//     market 133741, read from the file's Positions row.
// The digest lets API values be compared with the published reports without
// displaying any position.
//
// The result is CSV text plus its SHA-256. Save the text as
// raw/cftc_archive_audit/archive_audit.csv and confirm the file's SHA-256 equals
// the one computed here. Run of 2026-11-25T23:39:20Z:
// 3d8908adcc3d2f85df7a2327f7a9d9c274c0d90d000862a184bf974ae8c2d0e6 (322 reports).
(async () => {
  const dates = [];
  // Reports dated Monday because the Tuesday was a holiday.
  const swap = {'2020-12-22': '2020-12-21', '2023-07-04': '2023-07-03', '2025-11-11': '2025-11-10'};
  for (let d = new Date(Date.UTC(2019, 10, 5)); d <= new Date(Date.UTC(2025, 11, 30)); d = new Date(d.getTime() + 7 * 864e5)) {
    const s = d.toISOString().slice(0, 10);
    dates.push(swap[s] || s);
  }
  const base = 'https://www.cftc.gov/sites/default/files/files/dea/cotarchives/';
  // The report of 2019-12-24 is filed under its publication date.
  const fileOverride = {'2019-12-24': '123019'};
  const MONTHS = {January: '01', February: '02', March: '03', April: '04', May: '05', June: '06', July: '07', August: '08', September: '09', October: '10', November: '11', December: '12'};
  const hex = async (s) => { const b = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s)); return [...new Uint8Array(b)].map(x => x.toString(16).padStart(2, '0')).join(''); };
  const parse = (t) => {
    const i = t.indexOf('CFTC Code #133741');
    if (i < 0) return null;
    const j = t.indexOf('Positions', i);
    if (j < 0 || j - i > 400) return null;
    const line = t.slice(j + 9).split(/\r?\n/).map(s => s.trim()).filter(s => s.length)[0];
    const nums = line.split(/\s+/).map(s => s.replace(/,/g, ''));
    // 14 columns: Dealer, Asset Manager, Leveraged Funds, Other Reportables (long, short, spreading each), Nonreportable (long, short)
    if (nums.length !== 14 || !/^\d+$/.test(nums[6]) || !/^\d+$/.test(nums[7])) return null;
    return nums[6] + '|' + nums[7];
  };
  const asof = (t) => { const m = t.match(/Futures Only Positions as of ([A-Za-z]+) (\d{1,2}), (\d{4})/); return m && MONTHS[m[1]] ? `${m[3]}-${MONTHS[m[1]]}-${m[2].padStart(2, '0')}` : null; };
  const lines = [];
  for (const d of dates) {
    const [y, m, dd] = d.split('-');
    const tok = fileOverride[d] || `${m}${dd}${y.slice(2)}`;
    try {
      const r = await fetch(`${base}${y}/futures/financial_lf${tok}.htm`);
      const lm = r.headers.get('last-modified');
      const iso = lm ? new Date(lm).toISOString().slice(0, 19).replace(/[-:]/g, '') : 'NOHEADER';
      let dig = 'NA', ok = 0;
      if (r.status === 200) { const t = await r.text(); const p = parse(t); dig = p ? (await hex(p)).slice(0, 8) : 'PARSEFAIL'; ok = asof(t) === d ? 1 : 0; }
      lines.push(`${d},${tok},${r.status},${iso},${ok},${dig}`);
    } catch (e) { lines.push(`${d},${tok},ERR,NOHEADER,0,NA`); }
  }
  const text = 'report_date,file_token,http_status,last_modified_utc,asof_matches,lev_long_short_digest8\n' + lines.join('\n') + '\n';
  return {reports: lines.length, sha256: await hex(text), retrieved_utc: new Date().toISOString().slice(0, 19) + 'Z', text};
})()
