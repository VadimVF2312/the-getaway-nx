"""usage: switch_samples.py <samples.txt> <build/switch/ps2run> [first vblank] [last vblank]
Names the places the console spent its time in, for each thread: where it was, and which functions led there.
The program has to be the very build that ran on the console."""
import bisect, collections, subprocess, sys
nm = 'C:/devkitPro/devkitA64/bin/aarch64-none-elf-nm.exe'
symbols = []
for line in subprocess.run([nm, '-C', '--defined-only', sys.argv[2]], capture_output=True, text=True, errors='replace', check=True).stdout.splitlines():
    p = line.split(' ', 2)
    if len(p) == 3 and p[1] in 'tTwW': symbols.append((int(p[0], 16), p[2]))
symbols.sort()
starts = [s[0] for s in symbols]
def name(a):
    return symbols[bisect.bisect_right(starts, a) - 1][1].replace('(anonymous namespace)::', '').split('(')[0][:90] if a else '?'
first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
last = int(sys.argv[4]) if len(sys.argv) > 4 else 1 << 60
use, total = False, collections.Counter()
own, within, waits = (collections.defaultdict(collections.Counter) for _ in range(3))
for line in open(sys.argv[1]):
    p = line.split()
    if not p or p[0] == 'getaway': continue
    if p[0] == 'window':
        use = int(p[1]) < last and int(p[2]) > first
        print(line.strip(), '' if use else '(left out)')
        continue
    if not use: continue
    n, names = int(p[1]), [name(int(x, 16)) for x in p[2:]]
    total[p[0]] += n
    own[p[0]][names[0]] += n
    for f in set(names): within[p[0]][f] += n
    if names[0].startswith('svc'): waits[p[0]][' < '.join(dict.fromkeys(names[1:]))] += n
for t in total:
    print(f'\n=== {t}: {total[t]} samples')
    for title, c, k in (('in the function itself', own, 28), ('in it or up to four calls below', within, 24), ('waiting', waits, 10)):
        print('--', title)
        for f, n in c[t].most_common(k): print('%5.1f%%  %s' % (100 * n / total[t], f))