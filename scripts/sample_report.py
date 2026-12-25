"""usage: sample_report.py <samples> <linker map>  - lists the functions a PS2_SAMPLE run spent its time in"""
import bisect, collections, re, sys
symbols, base = [], 0
for line in open(sys.argv[2], errors='replace'):
    m = re.match(r'\s*Preferred load address is ([0-9a-fA-F]+)', line)
    if m: base = int(m.group(1), 16)
    m = re.match(r'\s*[0-9a-fA-F]{4}:[0-9a-fA-F]{8}\s+(\S+)\s+([0-9a-fA-F]{16})\s', line)
    if m: symbols.append((int(m.group(2), 16) - base, m.group(1)))
symbols.sort()
starts = [s[0] for s in symbols]
hits, total = collections.Counter(), 0
for line in open(sys.argv[1]):
    rva, n = line.split(); rva, n = int(rva, 16), int(n); total += n
    i = bisect.bisect_right(starts, rva) - 1
    outside = i < 0 or rva > starts[-1] + 0x100000
    hits['[system library]' if outside else symbols[i][1]] += n
print('samples', total)
for name, n in hits.most_common(30): print('%5.1f%%  %s' % (100.0 * n / max(total, 1), name[:130]))
